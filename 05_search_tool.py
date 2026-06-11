"""Stage 5: A search tool — growing the tool surface, carefully.

Adding a tool is easy. Adding a GOOD tool means getting three things right:

  1. The description steers the model. A tool the model never picks (or
     overuses) is a description problem before it's a code problem. Ours
     explicitly says "instead of reading every file in full" — that one
     phrase changes the agent's strategy from read-everything to grep-first.
  2. Output must be BOUNDED. Tool results land in the transcript, stay
     there for the rest of the run, and get re-sent (and re-billed, even
     if cache-discounted) on every subsequent iteration. An unbounded
     grep over a big repo could dump megabytes into context. We cap
     matches and truncate long lines, and SAY SO in the output so the
     model knows the results are incomplete and can narrow the pattern.
  3. Model input is untrusted. A bad regex shouldn't crash the harness —
     it becomes an is_error tool_result the model can read and fix.

Design note ("bash vs dedicated tools"): a real harness could expose a
bash tool and let the model run actual grep — maximum breadth, but the
harness then sees only an opaque command string it can't easily gate,
audit, or sandbox. A dedicated search tool is the opposite trade: narrow,
but with typed arguments the harness fully controls (we enforce ROOT
confinement, caps, and skip-lists in code). Production harnesses use both:
bash for breadth, dedicated tools where they need control. We're staying
dedicated-only while the harness has no approval gates.

Run it:  uv run 05_search_tool.py
"""

import json
import re
from importlib import import_module
from pathlib import Path

import anthropic

stage2 = import_module("02_agent_loop")
ROOT = stage2.ROOT

client = anthropic.Anthropic()

MAX_MATCHES = 50
MAX_LINE_CHARS = 200
SKIP_DIRS = {".venv", "__pycache__", ".git"}

SEARCH_TOOL = {
    "name": "search_files",
    "description": (
        "Search the project's text files for a regular-expression pattern "
        "and return matching lines as 'file:line_number: text'. Call this "
        "to locate where an identifier, string, or pattern appears instead "
        "of reading every file in full. Results are capped at "
        f"{MAX_MATCHES} matches — narrow the pattern if you hit the cap."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regular expression to search for.",
            },
            "path_glob": {
                "type": "string",
                "description": "Optional glob restricting which files are "
                "searched, e.g. '*.py'. Defaults to all files.",
            },
        },
        "required": ["pattern"],
    },
}


def search_files(pattern: str, path_glob: str = "*") -> str:
    # Untrusted input: a malformed regex raises here, and the loop turns
    # that into an is_error tool_result — the model reads it and adjusts.
    rx = re.compile(pattern)

    matches = []
    for path in sorted(ROOT.rglob(path_glob)):
        if not path.is_file() or SKIP_DIRS.intersection(path.parts):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable — not our problem
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                matches.append(f"{rel}:{lineno}: {line.strip()[:MAX_LINE_CHARS]}")
                if len(matches) >= MAX_MATCHES:
                    matches.append(
                        f"[capped at {MAX_MATCHES} matches — narrow the pattern]"
                    )
                    return "\n".join(matches)
    return "\n".join(matches) if matches else "No matches."


# --- Compose the tool surface: stage 2's tools + the new one ---------------

TOOLS = stage2.TOOLS + [SEARCH_TOOL]


def execute_tool(name: str, tool_input: dict) -> str:
    if name == "search_files":
        return search_files(**tool_input)
    return stage2.execute_tool(name, tool_input)


# --- The loop, now generic over (tools, executor) ---------------------------
# Same body as stage 4's, but parameterized: the loop is the harness's
# fixed machinery; capability lives entirely in what you pass it.

def run_agent(task: str, tools: list, executor, max_turns: int = 15) -> str:
    messages = [{"role": "user", "content": task}]

    for _ in range(max_turns):
        response = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=16000,
            tools=tools,
            messages=messages,
            cache_control={"type": "ephemeral"},
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return next(
                (b.text for b in response.content if b.type == "text"), ""
            )

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  → {block.name}({json.dumps(block.input)})")
            try:
                result = executor(block.name, block.input)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
            except Exception as e:
                print(f"    ✗ error fed back to model: {e}")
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


if __name__ == "__main__":
    answer = run_agent(
        "Without reading any file in full: find every place this project "
        "checks or branches on stop_reason, and summarize in a few sentences "
        "how the handling differs across the stage files.",
        tools=TOOLS,
        executor=execute_tool,
    )
    print(f"\n{answer}")
