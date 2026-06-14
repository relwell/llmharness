"""Stage 10: Structured outputs — typed contracts between model and code.

Every stage so far returned strings. Strings are flexible but fragile:
the harness trusts the model to format them correctly, and any downstream
code has to re-parse and re-validate them. Structured outputs move that
contract into types.

Two patterns, each with a different job:

  1. client.messages.parse(output_format=Model)
     For single-shot extraction with no tool loop. Pass a Pydantic class;
     get .parsed_output back. The SDK generates the JSON Schema constraint
     and validates the response. Use it when the task is purely
     "turn text → typed struct."

  2. Agent.run_typed(task, response_model=Model)
     For structured output AT THE END of an agentic run. The model can
     still use all its normal tools; when it's done it calls a hidden
     'respond' tool whose input schema is model_json_schema(). The harness
     validates the call and returns the typed instance.

     Why a tool and not a prompt? Because tool input is JSON Schema — the
     same format Pydantic produces. The model MUST call the tool; it
     has no prose fallback. Validation runs in the harness, not in
     post-processing.

The two patterns compose: parse() for leaf tasks, run_typed() for any
task that needs tool use before returning structure.

Run it:  uv run 10_structured_outputs.py
"""

from __future__ import annotations

from pathlib import Path

import anthropic
from pydantic import BaseModel

from harness import Agent, AgentError, Tool

client = anthropic.Anthropic()
ROOT = Path(__file__).parent


# ── Shared schemas ────────────────────────────────────────────────────────────

class StageEntry(BaseModel):
    filename: str
    lesson: str        # one phrase: what the stage teaches


class ProjectSnapshot(BaseModel):
    stage_count: int
    stages: list[StageEntry]
    engine_file: str   # the consolidated harness filename
    key_insight: str   # one sentence on why a harness is worth building


# ── Part 1: client.messages.parse() ──────────────────────────────────────────
# No agent loop. One API call; validated typed result back.

def separator(label: str) -> None:
    print(f"\n{'─' * 60}\n  {label}\n{'─' * 60}")

separator("Part 1: client.messages.parse()  — single-shot extraction")

LISTING = """\
01_basic_call.py     stateless API call, content blocks, stop_reason
02_agent_loop.py     tool loop, transcript ownership, is_error feedback
03_streaming.py      on_text callback, stream.get_final_message()
04_caching.py        cache_control, prefix invariant, three-token-type billing
05_search_tool.py    bounded output, description as steering, skip-dirs
06_compaction.py     lossy summarization, compaction block replay
07_subagents.py      agents-as-tools, isolation, least-privilege surfaces
08_thinking.py       adaptive thinking, display=summarized, replay contract
09_parallel_tools.py ThreadPoolExecutor for free tools, gated stays serial
harness.py           consolidated engine: loop + tools + cache + compaction
main.py              application layer: tools, gate UX, system prompt
"""

msg = client.messages.parse(
    model="claude-opus-4-8",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": f"Parse this project listing into a ProjectSnapshot:\n\n{LISTING}",
    }],
    output_format=ProjectSnapshot,
)

snap = msg.parsed_output
print(f"stage_count:  {snap.stage_count}")
print(f"engine_file:  {snap.engine_file}")
print(f"key_insight:  {snap.key_insight}")
print(f"\nStages ({len(snap.stages)}):")
for s in snap.stages:
    print(f"  {s.filename:28s} {s.lesson}")

u = msg.usage
print(f"\n[usage] input={u.input_tokens:,}  output={u.output_tokens:,}")


# ── Part 2: agent.run_typed() ─────────────────────────────────────────────────
# Agent can use tools first, then calls respond() to submit structured output.

separator("Part 2: agent.run_typed()  — tools → structured output")


def list_files() -> str:
    return "\n".join(
        p.name for p in sorted(ROOT.iterdir())
        if p.suffix == ".py" and not p.name.startswith(".")
    )


def read_file(path: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("path escapes the project directory")
    return target.read_text()


TOOLS = [
    Tool(
        name="list_files",
        description="List all Python files in the project.",
        input_schema={"type": "object", "properties": {}},
        fn=list_files,
    ),
    Tool(
        name="read_file",
        description="Read a file. Use this to inspect contents before answering.",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative path"}},
            "required": ["path"],
        },
        fn=read_file,
    ),
]

agent = Agent(tools=TOOLS, max_turns=8, cache=False, verbose=True)

result = agent.run_typed(
    "List the project files to count the numbered stage files (0N_*.py). "
    "Read harness.py to understand what it does. "
    "Then call respond() with a ProjectSnapshot: "
    "stage_count = how many 0N_*.py files exist, "
    "stages = entries for only the last three stage files you saw (08, 09, 10), "
    "engine_file = 'harness.py', "
    "key_insight = one sentence from harness.py's own docstring about what it does.",
    response_model=ProjectSnapshot,
)

print(f"\nTyped result  ({type(result).__name__}):")
print(f"  stage_count:  {result.stage_count}")
print(f"  engine_file:  {result.engine_file}")
print(f"  key_insight:  {result.key_insight}")
print(f"  stages:")
for s in result.stages:
    print(f"    {s.filename}: {s.lesson}")

u = agent.usage
print(
    f"\n[orchestrator usage] uncached={u.uncached:,} "
    f"write={u.cache_write:,} read={u.cache_read:,} output={u.output:,}"
)
