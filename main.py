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

# Case-insensitive glob for AGENTS.md: Path.glob is case-sensitive on
# Linux/macOS, so we fold each letter into a [Xx] class to match any
# casing on every platform.
AGENTS_MD_GLOB = "[Aa][Gg][Ee][Nn][Tt][Ss].[Mm][Dd]"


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


def load_agents_md() -> str | None:
    """Return the AGENTS.md contents (case-insensitive filename), or None.

    Project convention forbids interpolating dynamic content into the
    frozen system prompt, so this is injected into the first user turn
    (the transcript) instead — see inject_agents_md below."""
    for path in sorted(ROOT.glob(AGENTS_MD_GLOB)):
        if not path.is_file():
            continue
        try:
            text = path.read_text().strip()
        except (UnicodeDecodeError, OSError):
            return None
        return text or None
    return None


def inject_agents_md(prompt: str) -> str:
    """Prepend project conventions (AGENTS.md) to a prompt.

    Lives in the user turn, not self.system, because the harness keeps the
    system prompt frozen and carries all dynamic state in the transcript.
    Call this once per session (the model retains it across later turns)."""
    agents = load_agents_md()
    if not agents:
        return prompt
    return (
        "Project conventions from AGENTS.md (follow these):\n\n"
        f"{agents}\n\n"
        "---\n\n"
        f"{prompt}"
    )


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


def read_prompt(prompt: str) -> str | None:
    """Read one prompt from the terminal, submitted on a single Enter.

    Returns the prompt text, or None when the user closes the session
    (Ctrl+D / EOF, or an empty submission). On submit, echo an ellipsis
    as immediate receipt feedback so the user knows the prompt landed."""
    try:
        text = input(prompt).strip()
    except EOFError:
        return None
    if not text:
        return None
    print("…")  # immediate "got it" feedback before the model responds
    return text


if __name__ == "__main__":
    import argparse
    import os

    import anthropic

    from harness import AgentError

    parser = argparse.ArgumentParser(description="Run the demo agent.")
    parser.add_argument("task", nargs="?", default=None,
                        help="The prompt/task for the agent (interactive if omitted).")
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

    def report_usage() -> None:
        u = agent.usage
        print(
            f"\n\n[usage] uncached={u.uncached:,} write={u.cache_write:,} "
            f"read={u.cache_read:,} output={u.output:,} "
            f"(effective input: {u.input_token_equivalents():,.0f} token-equivalents)"
        )

    # A single positional task runs once and exits, preserving the old
    # one-shot behavior. With no task, drop into an interactive session
    # that keeps the same agent — and therefore the same context — across
    # turns until the user closes it (Ctrl+D or an empty prompt).
    #
    # AGENTS.md is injected into the FIRST user turn only (inject_agents_md):
    # the convention keeps the system prompt frozen and dynamic state in the
    # transcript, and the model retains the conventions across later turns.
    if args.task is not None:
        try:
            agent.run(
                inject_agents_md(args.task),
                on_text=lambda t: print(t, end="", flush=True),
            )
        except (AgentError, KeyboardInterrupt) as e:
            print(f"\n[aborted] {e}")
        report_usage()
        raise SystemExit(0)

    print("Interactive session. Submit a prompt with Enter; "
          "close the session with Ctrl+D or an empty prompt.")
    turn = 0
    while True:
        prompt = read_prompt(
            "\nYou (Enter to send, Ctrl+D to exit): "
            if turn == 0
            else "\nYou: "
        )
        if prompt is None:
            print("\nSession closed.")
            break

        # Inject AGENTS.md once, on the first turn; later turns inherit it
        # from the transcript.
        if turn == 0:
            prompt = inject_agents_md(prompt)

        print()  # separate the prompt from the streamed reply
        try:
            agent.run(prompt, on_text=lambda t: print(t, end="", flush=True))
        except (AgentError, KeyboardInterrupt) as e:
            # Keep the session alive: one failed turn shouldn't end it. The
            # transcript still holds prior turns, so context carries on.
            print(f"\n[turn failed] {e}")
        turn += 1

    report_usage()
