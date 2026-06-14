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
    uv run image_agent.py <url>                        # cloud (Opus 4.8)
    uv run image_agent.py <url> -i                    # interactive follow-ups
    uv run image_agent.py <url> --save                # save transcript
    uv run image_agent.py <url> --local               # local via Ollama (qwen2.5vl:7b)
    uv run image_agent.py <url> --local --model X     # any other pulled vision model

Note: --local requires a vision-capable model. Text-only models (qwen3.6,
most LLaMA variants) will error when the image block arrives. Known-good
local vision models: qwen2.5vl:7b, llava:7b, moondream.
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import sys
from pathlib import Path

import httpx

import anthropic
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
    parser.add_argument("--local", action="store_true",
                        help="Use a local Anthropic-compatible server (Ollama, LM Studio). "
                             "Reads LLM_BASE_URL (default http://localhost:11434) and LLM_MODEL. "
                             "The model must support vision — text-only models will error.")
    parser.add_argument("--model", help="Override the model name.")
    args = parser.parse_args()

    print(f"Downloading {args.url} …", file=sys.stderr)
    img = image_block(args.url)

    agent_kwargs: dict = {"cache": False}
    if args.local:
        agent_kwargs["client"] = anthropic.Anthropic(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434"),
            api_key="local",
        )
        agent_kwargs["model"] = args.model or os.environ.get("LLM_MODEL", "qwen2.5vl:7b")
        print(f"Local model: {agent_kwargs['model']}", file=sys.stderr)
    elif args.model:
        agent_kwargs["model"] = args.model

    agent = Agent(system=SYSTEM, **agent_kwargs)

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
