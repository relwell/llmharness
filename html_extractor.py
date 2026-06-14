"""html_extractor.py — interrogate an HTML document interactively.

Loads an HTML file or URL, strips noise (scripts, styles, comments),
feeds the cleaned markup to qwen3.6:27b via Ollama, and opens a Q&A
session. The full HTML stays in context for the whole conversation —
follow-up questions reference earlier answers without re-sending the page.

During the session, slash commands trigger structured extraction:
  /meta       dump title, description, author, date, OG tags as JSON
  /links      dump internal / external / nav links as JSON
  /article    dump title, byline, body text, word count as JSON
  /structure  dump heading hierarchy and content summary as JSON
  /save       save transcript to html_transcript.json
  /quit       exit

Usage:
    uv run html_extractor.py page.html
    uv run html_extractor.py https://example.com
    uv run html_extractor.py page.html --model qwen2.5-coder:14b
    uv run html_extractor.py page.html --verbose
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import anthropic
import httpx
from bs4 import BeautifulSoup, Comment, Tag
from pydantic import BaseModel

from harness import Agent

# ── Extraction schemas (for slash commands) ───────────────────────────────────

class PageMeta(BaseModel):
    title: str
    description: str | None = None
    author: str | None = None
    published_date: str | None = None
    canonical_url: str | None = None
    keywords: list[str] = []
    og_title: str | None = None
    og_description: str | None = None


class LinkItem(BaseModel):
    text: str
    href: str


class Links(BaseModel):
    internal: list[LinkItem]
    external: list[LinkItem]
    nav_links: list[LinkItem]


class Article(BaseModel):
    title: str
    byline: str | None = None
    published_date: str | None = None
    body_text: str
    word_count: int


class HeadingItem(BaseModel):
    level: int
    text: str


class Structure(BaseModel):
    page_title: str
    headings: list[HeadingItem]
    nav_sections: list[str]
    main_content_summary: str


SCHEMAS: dict[str, type[BaseModel]] = {
    "/meta":      PageMeta,
    "/links":     Links,
    "/article":   Article,
    "/structure": Structure,
}

# Tags always removed wholesale (content discarded)
_REMOVE_TAGS = {
    "script", "style", "noscript", "iframe",
    "nav", "header", "footer", "aside", "form",
}

# Class/id substrings that mark boilerplate containers
_BOILERPLATE = {
    "nav", "menu", "header", "footer", "sidebar", "breadcrumb",
    "cookie", "banner", "modal", "overlay", "drawer", "flyout",
    "skip", "alert", "promo",
}

# ── HTML loading and preprocessing ────────────────────────────────────────────

def load_html(source: str) -> str:
    if source.startswith(("http://", "https://")):
        with httpx.Client(follow_redirects=True, timeout=30) as client:
            resp = client.get(source, headers={"User-Agent": "html-extractor/1.0"})
            resp.raise_for_status()
        return resp.text
    return Path(source).read_text()


def preprocess(html: str, max_chars: int | None = None) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove structural noise tags entirely
    for tag in soup.find_all(_REMOVE_TAGS):
        tag.decompose()

    # Remove elements whose class/id smells like boilerplate
    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        combined = " ".join(tag.get("class") or []) + " " + (tag.get("id") or "")
        if any(kw in combined.lower() for kw in _BOILERPLATE):
            tag.decompose()

    # Strip HTML comments
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        comment.extract()

    cleaned = re.sub(r"\n{3,}", "\n\n", str(soup))
    if max_chars is not None and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + f"\n\n[... truncated at {max_chars:,} chars]"
    return cleaned.strip()

# ── Main ──────────────────────────────────────────────────────────────────────

SYSTEM = """\
You are a precise HTML analyst. The user has loaded an HTML document for you
to help interrogate. Answer questions based only on what is in the document.
Be specific — quote relevant text, attribute values, or tag structures when
they support your answer. If something isn't in the document, say so.
"""

HELP = """
Commands:
  /meta       extract page metadata as JSON
  /links      extract all links as JSON
  /article    extract article content as JSON
  /structure  extract heading structure as JSON
  /save       save transcript to html_transcript.json
  /help       show this message
  /quit       exit  (or Ctrl-D / blank line)
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interrogate an HTML document interactively."
    )
    parser.add_argument("source", help="Local HTML file path or http(s) URL")
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL", "gemma3:4b"),
        help="Local model name (default: qwen3.6:27b)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "http://localhost:11434"),
        help="Ollama/LM Studio base URL",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show agent internals (tool calls, etc.)",
    )
    args = parser.parse_args()

    # Load and preprocess
    print(f"Loading {args.source} …", file=sys.stderr)
    raw = load_html(args.source)
    clean = preprocess(raw)
    pct = len(clean) / len(raw) * 100
    print(
        f"HTML: {len(raw):,} chars raw → {len(clean):,} chars after stripping"
        f" ({pct:.0f}% of original)\n",
        file=sys.stderr,
    )

    agent = Agent(
        system=SYSTEM,
        cache=False,
        client=anthropic.Anthropic(base_url=args.base_url, api_key="local"),
        model=args.model,
        verbose=args.verbose,
    )

    # Prime the agent: load the HTML into context with one real API call
    # so the model actually reads and acknowledges it before we ask anything.
    print(f"[priming {args.model} with the document…]\n")
    agent.run(
        f"Here is the HTML document we'll be working with:\n\n{clean}\n\n"
        "Briefly confirm you've read it (one sentence) so we can start.",
        on_text=lambda t: print(t, end="", flush=True),
    )
    print(f"\n{HELP}")

    # Interactive loop
    while True:
        try:
            line = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not line or line in ("/quit", "/exit", "quit", "exit"):
            break

        if line == "/help":
            print(HELP)
            continue

        if line == "/save":
            path = "html_transcript.json"
            agent.save(path)
            print(f"Saved → {path}\n")
            continue

        if line in SCHEMAS:
            schema = SCHEMAS[line]
            print(f"\n[extracting {schema.__name__}…]\n")
            # run_typed shares the same transcript — model already has the HTML
            result = agent.run_typed(
                f"Using the HTML document already in context, extract a {schema.__name__}.",
                response_model=schema,
            )
            print(json.dumps(result.model_dump(), indent=2))
            print()
            continue

        # Plain question — stream the answer
        print()
        agent.run(line, on_text=lambda t: print(t, end="", flush=True))
        print("\n")


if __name__ == "__main__":
    main()
