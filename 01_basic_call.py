"""Stage 1: One request, one response.

Every harness — no matter how fancy — bottoms out in this single operation:
POST /v1/messages with a list of messages, get back a Message object.
The agent loop in stage 2 is just this call repeated in a while-loop.

Run it:  uv run 01_basic_call.py
"""

import anthropic

# Reads ANTHROPIC_API_KEY from the environment. Never hardcode the key.
client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-opus-4-8",
    max_tokens=1024,
    # The API is STATELESS. There is no server-side conversation — you send
    # the full message history on every call. This is the single most
    # important fact for harness design: the harness owns the transcript.
    messages=[
        {"role": "user", "content": "In one sentence: what is an LLM agent harness?"}
    ],
)

# --- Anatomy of the response ---------------------------------------------

# 1. content: a LIST of typed blocks, not a string. Today it's just text
#    blocks; once we add tools (stage 2) it will contain tool_use blocks,
#    and with thinking enabled, thinking blocks. Always check .type.
for block in response.content:
    if block.type == "text":
        print(block.text)

# 2. stop_reason: WHY the model stopped. The agent loop is driven entirely
#    by this field — "end_turn" means done, "tool_use" means the model wants
#    you to run a tool and call again.
print(f"\nstop_reason: {response.stop_reason}")

# 3. usage: token accounting. Harnesses watch this for cost tracking and to
#    know when the context window is filling up.
print(f"input tokens:  {response.usage.input_tokens}")
print(f"output tokens: {response.usage.output_tokens}")
