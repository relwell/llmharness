"""image_agent.py — describe images using the multimodal harness.

Images are passed as content blocks alongside text in the user message.
A content block list replaces the plain string that run() normally takes:

    agent.run([
        {"type": "image", "source": {"type": "base64",
                                      "media_type": "image/png",
                                      "data": "<base64>"}},
        {"type": "text", "text": "What do you see?"},
    ])

The harness doesn't change — content is stored verbatim in the transcript,
and follow-up turns are plain strings. The image stays in context for the
whole conversation without being re-sent, exactly like any other turn.

Supported media types: image/jpeg  image/png  image/gif  image/webp

Usage:
    uv run image_agent.py <url>              # single description
    uv run image_agent.py <url> -i           # interactive follow-ups
    uv run image_agent.py <url> --save       # save transcript to JSON
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import sys
from pathlib import Path

import httpx

from harness import Agent

SYSTEM = """\
You are a precise visual analyst. Describe images clearly and specifically:
lead with the most important elements, note colors, composition, any text
visible, and context. Be direct — no hedging phrases like "it appears to be".
"""

SUPPORTED = {"image/jpeg", "image/png", "image/gif", "image/webp"}


def fetch(url: str) -> tuple[str, str]:
    """Download url, return (base64_data, media_type)."""
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        resp = client.get(url)
        resp.raise_for_status()

    # Prefer Content-Type header; fall back to URL extension
    ct = resp.headers.get("content-type", "").split(";")[0].strip()
    if ct not in SUPPORTED:
        guessed, _ = mimetypes.guess_type(url)
        ct = guessed if guessed in SUPPORTED else "image/jpeg"

    return base64.standard_b64encode(resp.content).decode(), ct


def image_block(url: str) -> dict:
    data, media_type = fetch(url)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe an image with Claude.")
    parser.add_argument("url", help="Public URL of the image to analyse")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Ask follow-up questions after the initial description")
    parser.add_argument("--save", metavar="FILE", nargs="?", const="transcript.json",
                        help="Save the transcript to a JSON file (default: transcript.json)")
    args = parser.parse_args()

    print(f"Downloading {args.url} …", file=sys.stderr)
    img = image_block(args.url)

    agent = Agent(system=SYSTEM, cache=False)

    # First turn: image block + prompt together
    print()
    agent.run(
        [img, {"type": "text", "text": "Describe this image in detail."}],
        on_text=lambda t: print(t, end="", flush=True),
    )
    print()

    if args.interactive:
        print("\nFollow-up questions (Ctrl-D or blank line to quit):\n")
        while True:
            try:
                q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            # Plain string — image is already in the transcript
            print("\nClaude: ", end="")
            agent.run(q, on_text=lambda t: print(t, end="", flush=True))
            print()

    if args.save:
        agent.save(args.save)
        print(f"\nTranscript saved → {args.save}", file=sys.stderr)


if __name__ == "__main__":
    main()
