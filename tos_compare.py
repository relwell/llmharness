"""tos_compare.py — diff two terms-of-service pages and summarise changes.

Extracts clean plain text from each HTML source, computes a line-level diff
with difflib, then feeds the diff to a local model for a structured semantic
summary.  The model only sees the diff (not both full documents), so token
usage stays low even for large ToS pages.

Output:
  • Structured JSON: is_different, summary, key_changes list
  • Raw unified diff printed to stdout

Usage:
    uv run tos_compare.py old.html new.html
    uv run tos_compare.py https://example.com/tos-v1 https://example.com/tos-v2
    uv run tos_compare.py old.html new.html --model qwen2.5:14b
    uv run tos_compare.py old.html new.html --save
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys

import anthropic
from pydantic import BaseModel

from harness import Agent
from html_extractor import load_html, preprocess

# ── Text extraction ────────────────────────────────────────────────────────────

def extract_text(source: str) -> str:
    """Load HTML, strip boilerplate, return plain text (no markup)."""
    from bs4 import BeautifulSoup
    html = load_html(source)
    clean_html = preprocess(html)
    soup = BeautifulSoup(clean_html, "html.parser")
    lines = [
        line.strip()
        for line in soup.get_text(separator="\n").splitlines()
        if line.strip()
    ]
    return "\n".join(lines)


# ── Structured output ──────────────────────────────────────────────────────────

class Change(BaseModel):
    section: str
    description: str


class TosComparison(BaseModel):
    is_different: bool
    summary: str
    key_changes: list[Change]


# ── Diff helpers ───────────────────────────────────────────────────────────────

MAX_DIFF_CHARS = 12_000  # cap fed to the model; full diff always printed

def unified_diff(text_a: str, text_b: str, label_a: str, label_b: str) -> str:
    lines_a = text_a.splitlines(keepends=True)
    lines_b = text_b.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b)
    )


SYSTEM = """\
You are a legal document analyst specialising in terms-of-service changes.
You will be given a unified diff between two versions of a ToS document.
Identify every meaningful change — additions, removals, and rewordings that
could affect user rights or obligations. Ignore purely cosmetic whitespace
or punctuation changes unless they alter meaning.

Always respond with a single JSON object and nothing else. No prose before or
after the JSON. The object must match this schema exactly:

{
  "summary": "<one paragraph describing what changed overall>",
  "key_changes": [
    {"section": "<section or topic name>", "description": "<what changed>"},
    ...
  ]
}
"""


def parse_json_response(text: str) -> dict:
    """Extract JSON from a model response, tolerating common LLM formatting quirks."""
    from json_repair import repair_json

    text = text.strip()

    # Unwrap markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text

    # Find the outermost { ... } block if the model added prose
    braces = re.search(r"\{.*\}", candidate, re.DOTALL)
    candidate = braces.group() if braces else candidate

    repaired = repair_json(candidate)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        raise ValueError(
            f"Could not parse model response as JSON.\nRaw response:\n{text}"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two ToS HTML pages and summarise differences."
    )
    parser.add_argument("source_a", help="Original: local file path or http(s) URL")
    parser.add_argument("source_b", help="Revised:  local file path or http(s) URL")
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL", "gemma3:4b"),
        help="Local model name (default: gemma3:4b)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "http://localhost:11434"),
    )
    parser.add_argument(
        "--save", metavar="FILE", nargs="?", const="tos_transcript.json",
        help="Save agent transcript (default filename: tos_transcript.json)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    # ── Extract text ──────────────────────────────────────────────────────────
    print(f"Loading {args.source_a} …", file=sys.stderr)
    text_a = extract_text(args.source_a)
    print(f"  {len(text_a):,} chars of plain text", file=sys.stderr)

    print(f"Loading {args.source_b} …", file=sys.stderr)
    text_b = extract_text(args.source_b)
    print(f"  {len(text_b):,} chars of plain text\n", file=sys.stderr)

    # ── Diff ──────────────────────────────────────────────────────────────────
    label_a = args.source_a.split("/")[-1] or "version-a"
    label_b = args.source_b.split("/")[-1] or "version-b"
    diff = unified_diff(text_a, text_b, label_a, label_b)

    if not diff:
        result = TosComparison(
            is_different=False,
            summary="The two documents are identical after preprocessing.",
            key_changes=[],
        )
        print(json.dumps(result.model_dump(), indent=2))
        return

    # ── LLM analysis ─────────────────────────────────────────────────────────
    diff_for_model = diff
    truncated = False
    if len(diff) > MAX_DIFF_CHARS:
        diff_for_model = diff[:MAX_DIFF_CHARS] + "\n[... diff truncated for model ...]"
        truncated = True

    print(f"Diff: {len(diff):,} chars ({diff.count(chr(10))} lines)"
          + (" — truncated for model" if truncated else "")
          + "\n", file=sys.stderr)

    agent = Agent(
        system=SYSTEM,
        cache=False,
        client=anthropic.Anthropic(base_url=args.base_url, api_key="local"),
        model=args.model,
        verbose=args.verbose,
    )

    task = (
        f"Here is a unified diff between two versions of a terms-of-service document.\n\n"
        f"```diff\n{diff_for_model}\n```\n\n"
        f"Analyse every change and respond with the JSON object described in your instructions."
    )

    print(f"Analysing with {args.model} …\n", file=sys.stderr)
    raw_response = agent.run(task)
    data = parse_json_response(raw_response)
    result = TosComparison(is_different=True, **data)

    # ── Output ────────────────────────────────────────────────────────────────
    print(json.dumps(result.model_dump(), indent=2))
    print()
    print("─── raw diff ───────────────────────────────────────────────────────")
    print(diff)

    if args.save:
        agent.save(args.save)
        print(f"\nTranscript saved → {args.save}", file=sys.stderr)


if __name__ == "__main__":
    main()
