# llmharness

A teaching project that builds an LLM agent harness on the Anthropic API from
first principles. Each numbered file is a self-contained stage that adds one
concept on top of the last — from a single stateless API call up to a
tool-using agent loop with streaming, prompt caching, and context compaction.
`harness.py` consolidates every lesson into one reusable `Agent` engine, and
`main.py` is real application code on top of it: a code-analysis agent over
this very directory. The harness is project-agnostic — persona, tools, and
sandbox all live in the app layer.

## Stage map

- `01_basic_call.py` — one stateless `messages.create`; anatomy of a response (`content` blocks, `stop_reason`, `usage`).
- `02_agent_loop.py` — the core loop: declare tools, run `tool_use` requests, feed `tool_result`s back until `end_turn`.
- `03_streaming.py` — the same loop with live tokens via `messages.stream()`; `get_final_message()` leaves the logic unchanged.
- `04_caching.py` — prompt caching: append-only transcript + frozen system prompt make each request a cacheable prefix.
- `05_search_tool.py` — growing the tool surface: a bounded, sandboxed `search_files` regex tool with a load-bearing description.
- `06_compaction.py` — surviving the context window via server-side compaction; always append the *full* `response.content`.
- `harness.py` — all six stages as one engine: `Agent` (loop + every `stop_reason` handled), `Tool`, `Usage`, confirmation gates.
- `main.py` — the application layer: project tools (incl. gated `write_file` with diff preview), persona, and entry point.

## Running

Requires Python ≥3.13 and `ANTHROPIC_API_KEY` in your environment. Using
[uv](https://docs.astral.sh/uv/):

```sh
export ANTHROPIC_API_KEY=sk-...
uv run main.py            # the full harness in action
uv run 01_basic_call.py   # or any individual stage, 01 through 06
```

Note: `06_compaction.py` generates ~70K tokens and costs roughly $1 per run.

### Running with a local model via Ollama

The default harness ships against Anthropic's API (`anthropic.Anthropic()`). To
run with a free local model instead, swap the client for one that talks to
Ollama — for example, the OpenAI-compatible endpoint or the `ollama` Python
library.

**Install Ollama and start it:**

```sh
# macOS / Linux
brew install ollama          # or follow https://ollama.com/download
ollama serve                 # runs locally on http://localhost:11434
```

**Pull a model:**

```sh
ollama pull llama3.2         # lightweight, good for tool use
ollama pull mistral          # another solid general-purpose option
```

See <https://ollama.com/library> for the full catalogue of available models.
Filter by tag (e.g. `:latest`, `:8b`, `:70b`) to pick a quantisation level that
fits your VRAM/RAM.

**List locally-pulled models:**

```sh
ollama list
```

This shows every model currently cached on disk, its ID/tag, and approximate
size — useful for confirming what you have before pointing the harness at it.

**Wire it up:**

Because `harness.py` uses the Anthropic SDK, you'll need to pass an alternate
client when constructing the `Agent`. A minimal example using the OpenAI
compatibility layer built into Ollama:

```python
from openai import OpenAI
from harness import Agent

# Point at localhost; model name must match a pulled image exactly
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
agent = Agent(client=client, model="llama3.2", cache=False)
answer = agent.run("explain this codebase")
```

> **Tip:** disable `cache=True` (the default) when using Ollama — prompt
> caching is an Anthropic billing feature and local engines handle KV-cache
> eviction automatically. The `Agent.__init__` already respects this flag.
