"""harness.py — the six stages, consolidated into one reusable engine.

Where each lesson ended up:

  stage 1  stateless API, response anatomy   -> Agent owns `messages`; loop
                                                branches on stop_reason
  stage 2  agent loop, tool security         -> Agent.run(); Tool carries its
                                                own executor; errors feed back
                                                as is_error results
  stage 3  streaming                         -> every request streams; pass
                                                on_text to watch live
  stage 4  prompt caching                    -> top-level cache_control on
                                                every request; frozen system
                                                prompt; Usage tracks the
                                                three input fields
  stage 5  tool surface design               -> Tool dataclass; tools compose
                                                as plain lists
  stage 6  compaction                        -> opt-in via compaction_trigger;
                                                full response.content is
                                                always appended, so the
                                                compaction block survives

Plus the robustness items the stages deliberately skipped (and the agent
itself kept pointing out): bounded turns, and explicit handling for
max_tokens / refusal / pause_turn / model_context_window_exceeded.

Usage:

    from harness import Agent, Tool

    agent = Agent(system="...", tools=[Tool(...), ...])
    answer = agent.run("do the thing", on_text=print_chunk)
    answer2 = agent.run("follow-up")   # same transcript, cache-warm
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import anthropic

DEFAULT_MODEL = "claude-opus-4-8"

# Custom instructions REPLACE the default summarization prompt entirely.
# Two jobs (stage 6): forbid tool calls mid-summary, and name what the
# lossy step must preserve.
DEFAULT_COMPACTION_INSTRUCTIONS = (
    "Summarize this conversation for your own future reference: the task, "
    "every concrete fact established so far (preserve exact names, "
    "identifiers, numbers, and timestamps), and what remains to be done. "
    "Respond with text only; do not call any tools while writing this "
    "summary."
)


def terminal_confirm(name: str, tool_input: dict) -> bool | str:
    """Default confirmation gate: ask on the terminal.

    Contract for any confirm callback: return True to allow; return False
    or a string (the reason) to deny. The reason is fed back to the model,
    which can adapt — so a good denial says what to do instead.
    """
    print(f"\n  ⚠ {name} wants to run with input:")
    preview = json.dumps(tool_input, indent=2)
    print("    " + preview[:2000].replace("\n", "\n    "))
    if input("  allow? [y/N] ").strip().lower() in ("y", "yes"):
        return True
    return input("  reason for denying (optional): ").strip() or False


class AgentError(RuntimeError):
    """The run could not complete (turn limit, truncation, context full)."""


class AgentRefused(AgentError):
    """Safety classifiers or the model declined the request."""

    def __init__(self, category: str | None, explanation: str | None):
        self.category, self.explanation = category, explanation
        super().__init__(f"refused (category={category}): {explanation}")


@dataclass
class Tool:
    """A tool definition and its executor, together (stage 5).

    The description is load-bearing: say WHEN to call it, not just what
    it does. The executor receives the model's input dict as kwargs and
    must return a string — and must bound its own output, because every
    byte it returns lives in the transcript for the rest of the run.

    Set requires_confirmation=True on any tool with side effects (writes,
    sends, deletes). Prompts steer, but only the harness enforces: a gated
    tool cannot run without the Agent's confirm callback saying yes.
    """

    name: str
    description: str
    input_schema: dict
    fn: Callable[..., str]
    requires_confirmation: bool = False

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass
class Usage:
    """Token accounting. Total prompt size per request is the SUM of the
    three input fields — `uncached` alone is only the cache-miss remainder
    (stage 4)."""

    uncached: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    def add(self, u) -> None:
        # Compaction bills its summarization pass under usage.iterations;
        # when present, that list is the source of truth (stage 6).
        iterations = getattr(u, "iterations", None)
        entries = iterations if iterations else [u]
        for e in entries:
            self.uncached += getattr(e, "input_tokens", 0) or 0
            self.cache_write += getattr(e, "cache_creation_input_tokens", 0) or 0
            self.cache_read += getattr(e, "cache_read_input_tokens", 0) or 0
            self.output += getattr(e, "output_tokens", 0) or 0

    def input_token_equivalents(self) -> float:
        """Effective input cost in full-price-token units
        (write ~1.25x, read ~0.10x)."""
        return self.uncached + self.cache_write * 1.25 + self.cache_read * 0.10


class Agent:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        system: str | None = None,
        tools: list[Tool] = (),
        max_tokens: int = 16000,
        max_turns: int = 25,
        cache: bool = True,
        compaction_trigger: int | None = None,
        compaction_instructions: str = DEFAULT_COMPACTION_INSTRUCTIONS,
        confirm: Callable[[str, dict], bool | str] = terminal_confirm,
        verbose: bool = True,
        client: anthropic.Anthropic | None = None,
    ):
        if compaction_trigger is not None and compaction_trigger < 50_000:
            raise ValueError("compaction trigger minimum is 50,000 tokens")
        self.model = model
        self.system = system  # frozen — never interpolate anything dynamic
        self.tools = {t.name: t for t in tools}
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.cache = cache
        self.compaction_trigger = compaction_trigger
        self.compaction_instructions = compaction_instructions
        self.confirm = confirm
        self.verbose = verbose
        self.client = client or anthropic.Anthropic()
        self.messages: list = []  # the transcript — the agent's only state
        self.usage = Usage()

    def reset(self) -> None:
        self.messages = []

    # -- the loop (stage 2's shape, with every stop_reason handled) --------

    def run(self, task: str, on_text: Callable[[str], None] | None = None) -> str:
        self.messages.append({"role": "user", "content": task})

        for _ in range(self.max_turns):
            response = self._request(on_text)
            self.usage.add(response.usage)

            # Always append the FULL content: tool_use blocks must be in
            # history for tool_results to validate (stage 2), and the
            # compaction block is the compacted state itself (stage 6).
            self.messages.append({"role": "assistant", "content": response.content})

            if self.verbose:
                for block in response.content:
                    if block.type == "compaction":
                        print(f"  ⟲ compacted: {len(block.content or '')} char "
                              "summary replaced prior history")

            match response.stop_reason:
                case "tool_use":
                    self.messages.append(
                        {"role": "user", "content": self._run_tools(response)}
                    )
                case "pause_turn":
                    continue  # server-side pause: re-send to resume
                case "refusal":
                    d = response.stop_details
                    raise AgentRefused(
                        getattr(d, "category", None), getattr(d, "explanation", None)
                    )
                case "max_tokens":
                    raise AgentError(
                        "response truncated at max_tokens="
                        f"{self.max_tokens}; raise it or split the task"
                    )
                case "model_context_window_exceeded":
                    raise AgentError(
                        "context window exhausted; enable compaction_trigger"
                    )
                case _:  # end_turn
                    return next(
                        (b.text for b in response.content if b.type == "text"), ""
                    )

        raise AgentError(f"did not finish within {self.max_turns} turns")

    # -- one streamed request (stage 3 + 4 + 6) -----------------------------

    def _request(self, on_text):
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self.messages,
        }
        if self.cache:
            # Breakpoint lands on the last block of each request; the next
            # request — a strict prefix-extension — reads it back (stage 4).
            # Prefixes under the model's minimum (4096 tokens on Opus 4.8)
            # silently don't cache; expect zeros early in a run.
            # Disable for local servers: cache_control is an Anthropic
            # billing feature; local engines do KV prefix caching for free.
            kwargs["cache_control"] = {"type": "ephemeral"}
        if self.system:
            kwargs["system"] = self.system
        if self.tools:
            kwargs["tools"] = [t.definition() for t in self.tools.values()]
        if self.compaction_trigger:
            kwargs["betas"] = ["compact-2026-01-12"]
            kwargs["context_management"] = {
                "edits": [
                    {
                        "type": "compact_20260112",
                        "trigger": {
                            "type": "input_tokens",
                            "value": self.compaction_trigger,
                        },
                        "instructions": self.compaction_instructions,
                    }
                ]
            }

        with self.client.beta.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                if on_text:
                    on_text(text)
            return stream.get_final_message()

    # -- tool dispatch (stage 2's contract, stage 5's composition) ----------

    def _run_tools(self, response) -> list:
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if self.verbose:
                # Truncate: write_file-style inputs carry whole file bodies.
                print(f"  → {block.name}({json.dumps(block.input)[:200]})")
            try:
                tool = self.tools.get(block.name)
                if tool is None:
                    raise ValueError(f"unknown tool: {block.name}")

                # The gate. This is enforcement, not steering: a gated tool
                # call that isn't approved never executes, no matter what
                # the model (or its prompt) wants. The denial — with reason
                # — goes back into the conversation so the model can adapt
                # instead of crashing or silently stalling.
                if tool.requires_confirmation:
                    decision = self.confirm(block.name, block.input)
                    if decision is not True:
                        reason = decision if isinstance(decision, str) else (
                            "no reason given"
                        )
                        if self.verbose:
                            print(f"    ⊘ denied: {reason}")
                        results.append(
                            {"type": "tool_result", "tool_use_id": block.id,
                             "content": "The user declined this tool call. "
                             f"Reason: {reason}", "is_error": True}
                        )
                        continue

                content = tool.fn(**block.input)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id,
                     "content": content}
                )
            except Exception as e:
                # Untrusted input, fallible tools: failures go back INTO
                # the conversation so the model can read and adapt.
                if self.verbose:
                    print(f"    ✗ fed back as error: {e}")
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id,
                     "content": f"Error: {e}", "is_error": True}
                )
        return results
