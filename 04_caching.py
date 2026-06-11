"""Stage 4: Prompt caching — stop re-paying for the transcript.

Stage 2's loop has a cost bug you can't see in the code: the API is
stateless, so every iteration re-sends (and re-bills) the ENTIRE history.
A 10-turn agent run pays for turn 1's tokens ten times. Cost grows
roughly quadratically with turns.

Prompt caching fixes this. The one rule that everything follows from:

    THE CACHE IS A PREFIX MATCH. Any byte change anywhere in the prefix
    invalidates everything after it.

The prompt renders in a fixed order: tools -> system -> messages. Our loop
only ever APPENDS to messages, so each request's prompt is a strict
extension of the previous one — the ideal caching shape. We mark a cache
breakpoint at the end of each request; the next request finds that prefix
in the cache and reads it at ~10% of the normal input price.

Pricing (relative to normal input tokens):
    cache WRITE  ~1.25x   (one-time premium when a prefix is stored)
    cache READ   ~0.10x   (every time that prefix is reused)

Two gotchas this file demonstrates / designs around:

  * Minimum cacheable prefix: 4096 tokens on Opus 4.8. Shorter prefixes
    silently don't cache — no error, just cache_creation_input_tokens: 0.
    Watch the early iterations in the output.
  * The system prompt must be FROZEN. Interpolating a timestamp, user ID,
    or anything dynamic into it changes the first bytes of the prefix and
    invalidates the whole cache every request. (Same reason: never build
    tools non-deterministically.) Dynamic context belongs in messages,
    at the END.

Run it:  uv run 04_caching.py
"""

import anthropic

# Reuse stage 2's tools and executor.
from importlib import import_module

stage2 = import_module("02_agent_loop")
TOOLS, execute_tool = stage2.TOOLS, stage2.execute_tool

client = anthropic.Anthropic()

# A real harness has a substantial system prompt (Claude Code's is tens of
# thousands of tokens), and it sits at the front of every request — which is
# exactly why it must be stable and why caching it pays off so much.
# Note what is NOT here: no date, no session ID, nothing per-request.
SYSTEM = """\
You are a code-analysis agent operating inside a small Python project.

# How to work
- Ground every claim in file contents you actually read with your tools.
  Never describe a file you have not opened in this session.
- Read files before forming conclusions; list the directory first if you
  are unsure what exists.
- If a tool call fails, read the error, adjust, and try a different
  approach rather than repeating the same call.
- Be concise in your final answer: lead with the conclusion, then the
  supporting detail. Plain prose, no headers unless asked.

# Style for code discussion
- Quote identifiers and file names in backticks.
- When you reference behavior, name the function it lives in.
- Distinguish facts (what the code does) from judgments (whether it is
  good) and label the judgments as such.
"""


def run_conversation(tasks: list[str], max_turns: int = 15) -> None:
    """Run several tasks in ONE growing transcript.

    This is where caching earns its keep: task 2 starts with task 1's
    entire history (including those big file reads) already cached, and
    reads it back at ~10% price instead of re-paying full freight.
    Caveat: the default cache TTL is 5 minutes — fine inside a live
    conversation, but a follow-up an hour later starts cold.
    """
    messages: list = []
    totals = {"uncached": 0, "write": 0, "read": 0}

    for i, task in enumerate(tasks, 1):
        print(f"\n--- task {i}: {task[:60]}...")
        print(f"{'iter':>4} {'uncached':>9} {'cache write':>12} {'cache read':>11}")
        messages.append({"role": "user", "content": task})
        answer = run_task(messages, totals, max_turns)
        print(f"\n{answer}")

    report(totals)


def run_task(messages: list, totals: dict, max_turns: int) -> str:
    for turn in range(1, max_turns + 1):
        response = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
            # Top-level cache_control: the SDK puts the breakpoint on the
            # LAST cacheable block of this request. Next iteration, this
            # entire prompt is a prefix of the new one -> cache read.
            cache_control={"type": "ephemeral"},
        )

        # The three usage fields tell the whole story. Total prompt size is
        # their SUM — input_tokens alone is only the uncached remainder.
        u = response.usage
        print(
            f"{turn:>4} {u.input_tokens:>9} "
            f"{u.cache_creation_input_tokens:>12} "
            f"{u.cache_read_input_tokens:>11}"
        )
        totals["uncached"] += u.input_tokens
        totals["write"] += u.cache_creation_input_tokens
        totals["read"] += u.cache_read_input_tokens

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return next(
                (b.text for b in response.content if b.type == "text"), ""
            )

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                result = execute_tool(block.name, block.input)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
            except Exception as e:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {e}",
                        "is_error": True,
                    }
                )
        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError(f"agent did not finish within {max_turns} turns")


def report(t: dict) -> None:
    """Compare what we paid vs. what the same run costs with no caching.

    Units: input-token-equivalents (multiply by the model's input price).
    """
    with_cache = t["uncached"] * 1.0 + t["write"] * 1.25 + t["read"] * 0.10
    without_cache = (t["uncached"] + t["write"] + t["read"]) * 1.0
    print(
        f"\ninput cost, cache vs none: {with_cache:,.0f} vs "
        f"{without_cache:,.0f} token-equivalents "
        f"({1 - with_cache / without_cache:.0%} saved)\n"
    )


if __name__ == "__main__":
    run_conversation(
        [
            # Task 1 does the expensive work: reading every file pulls
            # thousands of tokens into the transcript.
            "Read all four numbered stage files in this project and write a "
            "short changelog-style summary (one line per stage) of how the "
            "harness evolved.",
            # Tasks 2 and 3 ride on the cached transcript — watch the
            # 'cache read' column.
            "Which single function across those files is doing the most "
            "load-bearing work for the whole harness? One short paragraph.",
            "If you could add one tool to TOOLS to make this agent more "
            "capable, what would it be? Give just the tool definition dict.",
        ]
    )
