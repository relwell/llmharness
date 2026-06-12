# Agent Conventions for llmharness

## Project Shape

A teaching project that builds an LLM agent harness on the Anthropic API
from first principles. Each numbered file (`01_` through `06_`) is a
self-contained stage; `harness.py` consolidates everything into one
reusable engine; `main.py` is the application layer on top of it.

## Key Rules

- **Harness stays project-agnostic.** Persona, tools, and sandbox live in
  `main.py`, never in `harness.py`.
- **System prompt is frozen.** Dynamic content is never interpolated into
  `self.system`; the transcript (`self.messages`) carries all state.
- **Always append full `response.content`.** Required for tool-result
  validation and so compaction blocks survive the history rewrite.
- **Tool descriptions are load-bearing.** Say *when* to call a tool, not
  just what it does.
- **Tools bound their own output.** Every byte returned by a tool lives
  in the transcript for the rest of the run — keep it concise.

## Tool Safety

- Any tool with side effects (writes, sends, deletes) must set
  `requires_confirmation=True`. The harness enforces; prompts only steer.
- A denied tool call feeds the denial reason back into the conversation
  so the model can adapt instead of crashing or stalling.
