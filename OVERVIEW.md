# llmharness

A teaching project that builds an LLM agent harness on the Anthropic API from
first principles. Each numbered file is a self-contained stage that adds one
concept on top of the last — from a single stateless API call up to a
tool-using agent loop with streaming, prompt caching, and context compaction.
`harness.py` then consolidates every lesson into one reusable `Agent` engine,
and `main.py` shows what real application code looks like on top of it (a
code-analysis agent over this very directory). The harness is project-agnostic:
persona, tools, and sandbox all live in the app layer.

## Stage map

- `01_basic_call.py` — one stateless `messages.create` call; the anatomy of a response (`content` blocks, `stop_reason`, `usage`).
- `02_agent_loop.py` — the core loop: declare tools, execute the model's `tool_use` requests, feed `tool_result`s back, repeat until `end_turn`.
- `03_streaming.py` — same loop with live token output via `messages.stream()`; `get_final_message()` keeps the loop logic unchanged.
- `04_caching.py` — prompt caching: append-only transcript + a frozen system prompt make each request a cacheable prefix (~10% read price).
- `05_search_tool.py` — growing the tool surface well: a bounded, sandboxed `search_files` regex tool with a load-bearing description.
- `06_compaction.py` — surviving the context window via server-side compaction; the key rule is appending the *full* `response.content`.
- `harness.py` — all six stages as one engine: `Agent` (loop + every `stop_reason` handled), `Tool`, `Usage`, confirmation gates.
- `main.py` — the application layer: project-specific tools (incl. gated `write_file` with diff preview), persona, and entry point.

## Running

Requires Python ≥3.13 and `ANTHROPIC_API_KEY` in your environment. Using
[uv](https://docs.astral.sh/uv/):

```sh
export ANTHROPIC_API_KEY=sk-...
uv run main.py            # the full harness in action
uv run 01_basic_call.py   # or any individual stage, 01 through 06
```

Note: `06_compaction.py` generates ~70K tokens and costs roughly $1 per run.
