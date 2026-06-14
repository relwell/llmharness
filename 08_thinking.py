"""Stage 8: Extended thinking — making reasoning visible.

When you pass thinking=True to Agent, each response may include a
`type="thinking"` content block before the text. That block is the model's
scratchpad: it can contradict itself, back up, try multiple approaches. Only
the following text block is the "official" answer.

Three things are non-obvious:

  1. Thinking tokens are OUTPUT tokens, billed at output rates. A 3,000-token
     thinking block costs more than 3,000 tokens of input. Don't leave it on
     for cheap lookup tasks.

  2. Thinking blocks MUST be replayed in subsequent turns, exactly as received.
     The harness already does this (same rule as tool_use blocks and compaction
     blocks — response.content is always appended in full). If you strip them,
     the API rejects the next request with a validation error.

  3. On Opus 4.8, thinking is adaptive: the model decides when to think and
     for how long. There is no budget_tokens knob. You get what the model
     judges necessary. (On older models, budget_tokens existed; on Opus 4.8+
     sending budget_tokens returns a 400.)

When does thinking help?

  * Multi-step deductive problems (logic puzzles, proof checking)
  * Code debugging where you need to trace a non-obvious control flow
  * Constraint satisfaction (scheduling, planning, math)
  * Any task where the intuitive first answer is often wrong

When NOT to use it:

  * Simple retrieval or classification — thinking adds cost, no accuracy gain
  * Tasks where the response itself IS the reasoning (creative writing, summaries)
  * Very short max_tokens — thinking + text must both fit under the cap

This demo runs the same Knights-and-Knaves logic puzzle twice: once without
thinking, once with. After the thinking run, we extract the thinking block
from the transcript and print a preview — it's sitting in agent.messages[-1]
exactly as it was received, ready to be replayed.

Run it:  uv run 08_thinking.py
"""

from harness import Agent

PROBLEM = """\
On an island, every person is either a knight (always tells the truth) or a
knave (always lies). Three people A, B, and C make these statements:

  A says: "B is a knave."
  B says: "A and C are the same type."
  C says: "A is a knight."

Determine whether each person is a knight or a knave. Show your reasoning.
"""

# Correct solution (use this to check the model's answer):
#   A=knave, B=knight, C=knave
#
# Proof:
#   Case A=knight → A's statement true → B is a knave
#                 → B's statement false → A and C are NOT same type → C is a knave
#                 → C's statement false → A is NOT a knight. Contradiction.
#   Case A=knave  → A's statement false → B is a knight
#                 → B's statement true  → A and C are same type → C is also a knave
#                 → C's statement false → A is not a knight. Consistent. ✓


def separator(label: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"{'─' * 60}")


# ── Run 1: no thinking ────────────────────────────────────────────────────────

separator("WITHOUT thinking")

agent_plain = Agent(thinking=False, verbose=False, cache=False)
answer_plain = agent_plain.run(PROBLEM, on_text=lambda t: print(t, end="", flush=True))

u = agent_plain.usage
print(f"\n\n[usage] output={u.output:,} tokens")


# ── Run 2: thinking enabled ───────────────────────────────────────────────────

separator("WITH thinking  (thinking tokens count as output)")

agent_think = Agent(thinking=True, verbose=True, cache=False)
answer_think = agent_think.run(PROBLEM, on_text=lambda t: print(t, end="", flush=True))

u = agent_think.usage
print(f"\n\n[usage] output={u.output:,} tokens  (includes thinking tokens)")


# ── Extract thinking block from transcript ────────────────────────────────────
# The last assistant turn is agent_think.messages[-1].
# Its "content" is the raw list of SDK blocks — type="thinking" + type="text".
# This is exactly what gets replayed in a multi-turn conversation.

separator("Thinking block (from agent.messages[-1])")

last_content = agent_think.messages[-1]["content"]
for block in last_content:
    if block.type == "thinking":
        text = block.thinking or ""
        preview = text[:1500] + ("\n... (truncated)" if len(text) > 1500 else "")
        print(f"[{len(text):,} chars total]\n")
        print(preview)
        break
    elif block.type == "redacted_thinking":
        print("[redacted — model marked this reasoning confidential]")
        break
else:
    print("[no thinking block in this response]")

separator("Replay check")
print(
    "The thinking block is in agent_think.messages and would be sent back\n"
    "on the next agent_think.run() call automatically — same mechanism\n"
    "as tool_use blocks (stage 2) and compaction blocks (stage 6)."
)
print(
    f"\nBlock types in last turn: "
    + ", ".join(b.type for b in last_content)
)
