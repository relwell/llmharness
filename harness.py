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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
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
        name: str | None = None,
        model: str = DEFAULT_MODEL,
        system: str | None = None,
        tools: list[Tool] = (),
        max_tokens: int = 16000,
        max_turns: int = 25,
        cache: bool = True,
        thinking: bool = False,
        compaction_trigger: int | None = None,
        compaction_instructions: str = DEFAULT_COMPACTION_INSTRUCTIONS,
        confirm: Callable[[str, dict], bool | str] = terminal_confirm,
        verbose: bool = True,
        client: anthropic.Anthropic | None = None,
    ):
        if compaction_trigger is not None and compaction_trigger < 50_000:
            raise ValueError("compaction trigger minimum is 50,000 tokens")
        self.name = name
        self.model = model
        self.system = system  # frozen — never interpolate anything dynamic
        self.tools = {t.name: t for t in tools}
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.cache = cache
        self.thinking = thinking
        self.compaction_trigger = compaction_trigger
        self.compaction_instructions = compaction_instructions
        self.confirm = confirm
        self.verbose = verbose
        self.client = client or anthropic.Anthropic()
        self.messages: list = []  # the transcript — the agent's only state
        self.usage = Usage()

    def reset(self) -> None:
        self.messages = []

    def save(self, path: str | Path) -> None:
        """Serialize the transcript and usage counters to a JSON file.

        response.content stores SDK typed objects (TextBlock, ToolUseBlock,
        ThinkingBlock, etc.) that aren't JSON-serializable. model_dump()
        converts each to the plain dict the API accepts on replay — the wire
        format was always a dict; the SDK just wraps it in a typed class for
        convenience. exclude_none strips empty optional fields (citations,
        etc.) that would otherwise clutter the saved file.
        """
        def _ser(content):
            if isinstance(content, str):
                return content
            return [
                b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b
                for b in content
            ]

        Path(path).write_text(json.dumps({
            "model":   self.model,
            "system":  self.system,
            "usage":   {
                "uncached":    self.usage.uncached,
                "cache_write": self.usage.cache_write,
                "cache_read":  self.usage.cache_read,
                "output":      self.usage.output,
            },
            "messages": [
                {"role": m["role"], "content": _ser(m["content"])}
                for m in self.messages
            ],
        }, indent=2))

    def load(self, path: str | Path) -> None:
        """Replace the current transcript with one loaded from a JSON file.

        The loaded messages are plain dicts. The API accepts them identically
        to the original typed objects — MessageParam is a TypedDict, so the
        SDK never required typed objects; it just returns them for convenience.
        Usage counters are restored so accounting stays accurate across runs.
        """
        data = json.loads(Path(path).read_text())
        self.messages = data["messages"]
        u = data.get("usage", {})
        self.usage = Usage(
            uncached=    u.get("uncached",    0),
            cache_write= u.get("cache_write", 0),
            cache_read=  u.get("cache_read",  0),
            output=      u.get("output",      0),
        )

    # -- the loop (stage 2's shape, with every stop_reason handled) --------

    def run(self, task: str | list, on_text: Callable[[str], None] | None = None) -> str:
        # task can be a plain string or a list of content blocks (text, image,
        # etc.) — the API accepts both for the "content" field of a user message.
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
                    if block.type == "thinking":
                        print(f"  ✦ thinking: {len(block.thinking or '')} chars")
                    elif block.type == "redacted_thinking":
                        print("  ✦ thinking: [redacted]")
                    elif block.type == "compaction":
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

    def run_typed(self, task: str | list, response_model, *, on_text=None):
        """Run the agent and return a validated typed response.

        Injects a hidden 'respond' tool whose JSON schema matches
        response_model. The model can use all its other tools freely, then
        calls respond() to submit its final structured answer. The harness
        validates the input and returns a typed instance.

        Why a tool instead of asking for JSON in a prompt:
          - Tool input schema IS JSON Schema — the same format Pydantic's
            model_json_schema() produces.
          - The model MUST call the tool; prose is not an alternative.
          - Pydantic validation happens in the harness on every field.

        response_model must be a Pydantic BaseModel subclass (or any class
        with model_json_schema() and a **kwargs-compatible constructor).
        """
        captured: dict = {}

        def _capture(**kwargs) -> str:
            captured["result"] = response_model(**kwargs)
            return "Recorded. Your work is complete — do not call more tools."

        schema = response_model.model_json_schema()
        model_name = getattr(response_model, "__name__", "structured answer")

        self.tools["respond"] = Tool(
            name="respond",
            description=(
                f"Submit your final {model_name}. Call this once when you "
                "have everything you need. Do not call other tools after this."
            ),
            input_schema=schema,
            fn=_capture,
        )
        try:
            self.run(task, on_text=on_text)
        finally:
            del self.tools["respond"]

        if "result" not in captured:
            raise AgentError("model did not call the respond tool")
        return captured["result"]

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
        if self.thinking:
            # Adaptive: the model decides when and how long to think.
            # Thinking tokens count as OUTPUT tokens (billed at output rates).
            # They appear as type="thinking" blocks in response.content and
            # MUST be replayed in subsequent turns — the harness already does
            # this by appending response.content in full (same rule as
            # tool_use blocks and compaction blocks).
            # display="summarized": the raw chain-of-thought is always
            # protected (thinking field is empty by default); "summarized"
            # returns a readable condensed version of the reasoning.
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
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
        blocks = [b for b in response.content if b.type == "tool_use"]

        # Split on requires_confirmation. Gated tools prompt the user
        # interactively, so they must run one at a time (you can't multiplex
        # stdin). Free tools are independent — run them concurrently so N
        # parallel calls take max(t_i) instead of sum(t_i).
        def _is_gated(block):
            t = self.tools.get(block.name)
            return t is not None and t.requires_confirmation

        free  = [b for b in blocks if not _is_gated(b)]
        gated = [b for b in blocks if     _is_gated(b)]
        results: dict = {}

        def _run_free(block) -> dict:
            if self.verbose:
                prefix = f"[{self.name}] " if self.name else ""
                print(f"  {prefix}→ {block.name}({json.dumps(block.input)[:200]})")
            try:
                tool = self.tools.get(block.name)
                if tool is None:
                    raise ValueError(f"unknown tool: {block.name}")
                content = tool.fn(**block.input)
                return {"type": "tool_result", "tool_use_id": block.id,
                        "content": content}
            except Exception as e:
                if self.verbose:
                    print(f"    ✗ fed back as error: {e}")
                return {"type": "tool_result", "tool_use_id": block.id,
                        "content": f"Error: {e}", "is_error": True}

        if free:
            with ThreadPoolExecutor(max_workers=len(free)) as ex:
                for r in ex.map(_run_free, free):
                    results[r["tool_use_id"]] = r

        for block in gated:
            if self.verbose:
                prefix = f"[{self.name}] " if self.name else ""
                print(f"  {prefix}→ {block.name}({json.dumps(block.input)[:200]})")
            tool = self.tools.get(block.name)
            if tool is None:
                results[block.id] = {"type": "tool_result", "tool_use_id": block.id,
                                     "content": "Error: unknown tool", "is_error": True}
                continue
            # The gate: enforcement, not steering (stage 5). Denial with reason
            # goes back into the conversation so the model can adapt.
            decision = self.confirm(block.name, block.input)
            if decision is not True:
                reason = decision if isinstance(decision, str) else "no reason given"
                if self.verbose:
                    print(f"    ⊘ denied: {reason}")
                results[block.id] = {
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": f"The user declined this tool call. Reason: {reason}",
                    "is_error": True,
                }
                continue
            try:
                content = tool.fn(**block.input)
                results[block.id] = {"type": "tool_result", "tool_use_id": block.id,
                                     "content": content}
            except Exception as e:
                if self.verbose:
                    print(f"    ✗ fed back as error: {e}")
                results[block.id] = {"type": "tool_result", "tool_use_id": block.id,
                                     "content": f"Error: {e}", "is_error": True}

        # Preserve original call order — the API ties results to calls via
        # tool_use_id, but returning them out of order is technically valid
        # yet confusing; keep it deterministic.
        return [results[b.id] for b in blocks]


def make_subagent_tool(
    name: str,
    description: str,
    *,
    system: str | None = None,
    tools: list[Tool] = (),
    model: str = DEFAULT_MODEL,
    max_tokens: int = 8000,
    max_turns: int = 10,
    cache: bool = True,
    verbose: bool = False,
    client: anthropic.Anthropic | None = None,
) -> Tool:
    """Wrap a child Agent as a Tool so a parent agent can delegate subtasks.

    The child is isolated: its own transcript, its own tool surface, and its
    own turn budget. The parent sees only the result string as a tool result.

    Key properties:
    - Isolation: the child cannot see the parent's conversation history.
      Everything the child needs must be in the `task` string.
    - Least privilege: pass a restricted tool list (e.g., read-only tools
      to a file-analysis sub-agent; no write_file, no network).
    - Bounded cost: max_turns caps the child independently of the parent —
      a runaway child cannot consume the parent's turn budget.
    - Labeled output: the child's verbose tool calls are prefixed with
      [name] so you can tell parent and child apart in the terminal.
    """
    _client = client  # capture for closure; None → each child builds its own

    def _run(task: str) -> str:
        child = Agent(
            name=name,
            model=model,
            system=system,
            tools=list(tools),
            max_tokens=max_tokens,
            max_turns=max_turns,
            cache=cache,
            verbose=verbose,
            client=_client,
        )
        return child.run(task)

    return Tool(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "The complete, self-contained subtask to delegate. "
                        "Include all context the sub-agent will need — it "
                        "cannot see the parent's conversation history."
                    ),
                }
            },
            "required": ["task"],
        },
        fn=_run,
    )
