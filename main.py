"""What application code looks like on top of harness.py.

The engine (harness.py) knows nothing about this project. Everything
project-specific — the persona, the tools, their sandbox — lives here.

Run it:  uv run main.py
"""

import difflib
import re
from pathlib import Path

from harness import Agent, Tool, terminal_confirm

ROOT = Path(__file__).parent
SKIP_DIRS = {".venv", "__pycache__", ".git"}
MAX_MATCHES = 50


def list_files() -> str:
    return "\n".join(
        p.name for p in sorted(ROOT.iterdir()) if not p.name.startswith(".")
    )


def read_file(path: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):  # model input is untrusted
        raise ValueError("path escapes the project directory")
    return target.read_text()


def search_files(pattern: str, path_glob: str = "*") -> str:
    rx = re.compile(pattern)
    matches = []
    for path in sorted(ROOT.rglob(path_glob)):
        if not path.is_file() or SKIP_DIRS.intersection(path.parts):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                matches.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:200]}")
                if len(matches) >= MAX_MATCHES:
                    matches.append(f"[capped at {MAX_MATCHES} — narrow the pattern]")
                    return "\n".join(matches)
    return "\n".join(matches) if matches else "No matches."


def write_file(path: str, content: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):  # model input is untrusted
        raise ValueError("path escapes the project directory")
    existed = target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return f"{'Overwrote' if existed else 'Created'} {path} ({len(content)} chars)"


def confirm_with_preview(name: str, tool_input: dict) -> bool | str:
    """App-level gate UX: the harness enforces, but only the app knows that
    a write_file deserves a diff. Falls back to the generic prompt for any
    other gated tool."""
    if name != "write_file":
        return terminal_confirm(name, tool_input)

    path, content = tool_input["path"], tool_input["content"]
    target = ROOT / path
    if target.exists():
        preview = "\n".join(
            difflib.unified_diff(
                target.read_text().splitlines(), content.splitlines(),
                f"{path} (current)", f"{path} (proposed)", lineterm="",
            )
        )
        action = "OVERWRITE"
    else:
        preview, action = content, "create"

    print(f"\n  ⚠ write_file wants to {action} {path}:")
    print("  | " + preview[:3000].replace("\n", "\n  | "))
    if input("  allow? [y/N] ").strip().lower() in ("y", "yes"):
        return True
    return input("  reason for denying (optional): ").strip() or False


TOOLS = [
    Tool(
        name="list_files",
        description="List the files in the project directory.",
        input_schema={"type": "object", "properties": {}},
        fn=list_files,
    ),
    Tool(
        name="read_file",
        description="Read a text file from the project directory. Call this "
        "when you need a file's full contents.",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Relative path"}},
            "required": ["path"],
        },
        fn=read_file,
    ),
    Tool(
        name="search_files",
        description="Search project files for a regex; returns "
        "'file:line: text' matches. Call this to locate identifiers or "
        f"patterns instead of reading every file in full. Capped at "
        f"{MAX_MATCHES} matches.",
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression"},
                "path_glob": {"type": "string", "description": "e.g. '*.py'"},
            },
            "required": ["pattern"],
        },
        fn=search_files,
    ),
    Tool(
        name="write_file",
        description="Create or overwrite a text file in the project "
        "directory. The user will be shown the content (or a diff) and "
        "asked to approve before anything is written.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path"},
                "content": {"type": "string", "description": "Full file content"},
            },
            "required": ["path", "content"],
        },
        fn=write_file,
        requires_confirmation=True,  # side effects don't run unapproved
    ),
]

SYSTEM = """\
You are a code-analysis agent for a small Python project.
Ground every claim in file contents you actually read this session; use
search to locate things before reading files in full. Be concise: lead
with the conclusion, label judgments as judgments.
"""


DEFAULT_TASK = (
    "Write a README.md for this project: one paragraph on what it is, "
    "a stage-by-stage map (one line each, 01 through 06, plus "
    "harness.py and main.py), and how to run things. Under 50 lines. "
    "Skim the files as needed first."
)

if __name__ == "__main__":
    import argparse
    import os

    import anthropic

    parser = argparse.ArgumentParser(description="Run the demo agent.")
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use a local Anthropic-compatible server (Ollama, llama.cpp, "
        "LM Studio). Reads LLM_BASE_URL (default http://localhost:11434) "
        "and LLM_MODEL.",
    )
    parser.add_argument("--model", help="Override the model name.")
    args = parser.parse_args()

    agent_kwargs: dict = {}
    if args.local:
        agent_kwargs["client"] = anthropic.Anthropic(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434"),
            api_key="local",  # local servers don't check it; SDK needs one
        )
        agent_kwargs["model"] = args.model or os.environ.get("LLM_MODEL", "qwen3.6:27b")
        # cache_control is an Anthropic billing feature; local engines do
        # KV prefix caching on their own.
        agent_kwargs["cache"] = False
    elif args.model:
        agent_kwargs["model"] = args.model

    agent = Agent(
        system=SYSTEM, tools=TOOLS, confirm=confirm_with_preview, **agent_kwargs
    )

    answer = agent.run(args.task, on_text=lambda t: print(t, end="", flush=True))

    u = agent.usage
    print(
        f"\n\n[usage] uncached={u.uncached:,} write={u.cache_write:,} "
        f"read={u.cache_read:,} output={u.output:,} "
        f"(effective input: {u.input_token_equivalents():,.0f} token-equivalents)"
    )
