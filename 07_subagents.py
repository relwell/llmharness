"""Stage 7: Sub-agents — agents as tools.

The insight that unlocks this: an Agent is just a function str -> str.
make_subagent_tool wraps that function as a Tool, so any Agent can delegate
subtasks to isolated child agents.

Why use sub-agents?

  * Isolation: the child gets its own transcript. It cannot see the parent's
    history — every fact it needs must be in the task string. That clean
    boundary is both a constraint AND a feature: the child's context stays
    small and focused.

  * Least privilege: you control the child's tool surface. A file-analysis
    sub-agent gets read_file. It gets no write_file, no search, no network.
    The parent, whose job is to orchestrate, doesn't do the reading itself.

  * Independent turn budget: max_turns on the child is enforced separately.
    A runaway sub-agent cannot drain the parent's 20 remaining turns — it
    raises AgentError inside the tool call, which becomes an is_error result
    the parent can read and handle.

  * Clean context: the parent's transcript stays tight. Instead of 7 full
    file reads and their associated tool_result blocks, the parent's history
    contains 7 short summary strings.

When NOT to use sub-agents: when a single well-prompted agent can do the job
in one pass. Sub-agents add round trips. A parent that spawns N sub-agents
makes at least N+1 API calls. If the orchestration logic is simple enough to
fit in one system prompt, stay flat.

This demo: an orchestrator lists stage files (01 through 06 + harness.py),
then asks an analyst sub-agent — equipped with only read_file — to answer one
focused question per file. The orchestrator synthesizes the results into a
comparison table.

Watch the terminal output. Orchestrator tool calls print without a prefix;
analyst calls are labeled [analyze_file]. That hierarchy is the sub-agent
pattern made visible.

Run it:  uv run 07_subagents.py   (makes ~10 API calls; costs roughly $0.15)
"""

from importlib import import_module
from pathlib import Path

from harness import Agent, Tool, make_subagent_tool

stage2 = import_module("02_agent_loop")
ROOT = stage2.ROOT


# --- Sub-agent's tools: read-only, no search, no write -----------------------

def read_file(path: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("path escapes the project directory")
    return target.read_text()


READ_TOOL = Tool(
    name="read_file",
    description="Read a file from the project directory.",
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Relative path"}},
        "required": ["path"],
    },
    fn=read_file,
)


# --- The sub-agent tool -------------------------------------------------------
# verbose=True: the analyst's tool calls print in the parent terminal, labeled
# [analyze_file], so you can see the parent/child boundary in real time.

ANALYST = make_subagent_tool(
    name="analyze_file",
    description=(
        "Delegate a focused code-analysis question to a specialist sub-agent "
        "that can read files. Give it the filename AND the specific question — "
        "it cannot see your conversation. Use once per file."
    ),
    system=(
        "You are a focused code analyst. Answer only what is asked, in two "
        "sentences or fewer. If quoting code, keep it to one short snippet. "
        "Do not summarize the whole file."
    ),
    tools=[READ_TOOL],
    max_turns=4,   # read the file, answer, done — 4 turns is plenty
    verbose=True,  # show sub-agent tool calls prefixed with [analyze_file]
)


# --- Orchestrator tools -------------------------------------------------------

def list_stage_files() -> str:
    """Return the stage files and harness.py — the orchestrator's work list."""
    stage_files = sorted(ROOT.glob("[0-9][0-9]_*.py"))
    return "\n".join(p.name for p in stage_files) + "\nharness.py"


ORCHESTRATOR_TOOLS = [
    Tool(
        name="list_stage_files",
        description=(
            "List the numbered stage files (01_*.py through 07_*.py) plus "
            "harness.py. Call this first to get the work list."
        ),
        input_schema={"type": "object", "properties": {}},
        fn=list_stage_files,
    ),
    ANALYST,
]


ORCHESTRATOR_SYSTEM = """\
You are an orchestrator. Your job is to delegate, not to read files yourself.
For each file in the work list, call analyze_file with a self-contained task.
After all files are analyzed, synthesize the results into a table.
"""


if __name__ == "__main__":
    orchestrator = Agent(
        system=ORCHESTRATOR_SYSTEM,
        tools=ORCHESTRATOR_TOOLS,
        max_turns=25,
    )

    answer = orchestrator.run(
        "List the stage files, then for each one ask the analyst: "
        "'Does this file handle stop_reason=max_tokens explicitly? "
        "Quote the relevant code if yes; if no, say what it does when the "
        "response is truncated.' "
        "Finally, produce a markdown table: File | Handles max_tokens? | Detail",
        on_text=lambda t: print(t, end="", flush=True),
    )

    u = orchestrator.usage
    print(
        f"\n\n[orchestrator usage] uncached={u.uncached:,} "
        f"write={u.cache_write:,} read={u.cache_read:,} output={u.output:,}"
    )
