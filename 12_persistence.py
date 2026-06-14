"""Stage 12: Transcript persistence — pause, save, resume.

The transcript is the agent's only state — that's been true since stage 1.
If you can serialize it to disk and reload it, you get:

  * Pause and resume: crash in the middle of a 40-turn run, reload the
    transcript, continue without re-doing any work.
  * Cross-process handoff: one process gathers information, saves state,
    another process picks up and acts on it.
  * Auditing: the saved file is a complete record of every file read, every
    tool call, every model response — exactly what happened and in what order.

The serialization challenge: response.content stores SDK typed objects —
TextBlock, ToolUseBlock, ThinkingBlock — not plain dicts. json.dumps fails
on them. The fix is model_dump(): every SDK content block is a Pydantic
model, and model_dump() produces exactly the dict the API accepts on replay.
Plain dicts satisfy MessageParam (a TypedDict) — the SDK never required
typed objects, it just returns them for convenience.

This demo has two phases, with a "process boundary" between them:

  Phase 1: agent reads harness.py, answers a question, saves transcript.
  Phase 2: fresh agent, load transcript, follow-up question answered
           WITHOUT reading any files — the content is already in context.

Watch the verbose output: Phase 1 shows a read_file call; Phase 2 has none.

Run it:  uv run 12_persistence.py
"""

import json
from pathlib import Path

from harness import Agent, Tool

ROOT = Path(__file__).parent
SAVE_PATH = ROOT / "transcript.json"


def read_file(path: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("path escapes the project directory")
    return target.read_text()


TOOLS = [
    Tool(
        name="read_file",
        description="Read a file from the project directory.",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative path"}},
            "required": ["path"],
        },
        fn=read_file,
    ),
]


def sep(label: str) -> None:
    print(f"\n{'─' * 60}\n  {label}\n{'─' * 60}")


# ── Phase 1 ───────────────────────────────────────────────────────────────────

sep("Phase 1: run, then save")

agent1 = Agent(tools=TOOLS, cache=False, verbose=True)

agent1.run(
    "Read harness.py. List every keyword-only parameter in Agent.__init__, "
    "one per line, with its default value (or 'required' if it has none).",
    on_text=lambda t: print(t, end="", flush=True),
)

print(f"\n\n[{len(agent1.messages)} messages in transcript]")

agent1.save(SAVE_PATH)
size = SAVE_PATH.stat().st_size
print(f"Saved → {SAVE_PATH.name}  ({size:,} bytes)")


# ── Inspect the saved file ────────────────────────────────────────────────────

sep("What's inside transcript.json")

raw = json.loads(SAVE_PATH.read_text())
print(f"Top-level keys: {list(raw.keys())}")
print(f"Messages saved: {len(raw['messages'])}\n")

for i, msg in enumerate(raw["messages"]):
    content = msg["content"]
    if isinstance(content, str):
        preview = repr(content[:60]) + "..."
    else:
        block_types = [b.get("type", "?") for b in content]
        # Show a content preview for tool_result blocks
        previews = []
        for b in content:
            if b.get("type") == "tool_result":
                text = b.get("content", "")[:40]
                previews.append(f'tool_result("{text}...")')
            else:
                previews.append(b.get("type", "?"))
        preview = str(previews)
    print(f"  [{i}] {msg['role']:<10}  {preview}")

# The tool_result blocks carry the full file contents — that's why
# Phase 2 won't need to read anything.
tool_result_sizes = [
    len(b.get("content", ""))
    for m in raw["messages"]
    if isinstance(m["content"], list)
    for b in m["content"]
    if b.get("type") == "tool_result"
]
if tool_result_sizes:
    print(f"\ntool_result content: {sum(tool_result_sizes):,} chars "
          f"(file contents embedded in transcript)")


# ── Phase 2 ───────────────────────────────────────────────────────────────────

sep("Phase 2: fresh agent, load transcript, continue")
print("(The file contents are already in the loaded transcript —")
print(" no read_file call should appear below.)\n")

agent2 = Agent(tools=TOOLS, cache=False, verbose=True)
print(f"Before load: {len(agent2.messages)} messages")
agent2.load(SAVE_PATH)
print(f"After  load: {len(agent2.messages)} messages  "
      f"(usage restored: {agent2.usage.uncached:,} uncached tokens from Phase 1)\n")

agent2.run(
    "Without reading any files — you already have harness.py in context — "
    "which single parameter from that list is the most important architectural "
    "decision, and in one sentence why?",
    on_text=lambda t: print(t, end="", flush=True),
)

print(f"\n\n[total messages after Phase 2: {len(agent2.messages)}]")
u = agent2.usage
print(
    f"[combined usage] uncached={u.uncached:,}  "
    f"write={u.cache_write:,}  read={u.cache_read:,}  output={u.output:,}"
)
