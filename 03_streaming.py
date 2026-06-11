"""Stage 3: Streaming — same agent loop, live output.

Stage 2 has a UX problem: each API call blocks silently until the full
response arrives. Real harnesses stream — tokens render as they're
generated. Streaming also has a practical purpose: long generations over
a non-streaming connection can hit HTTP timeouts, so for big max_tokens
you effectively MUST stream.

The wire format is Server-Sent Events: message_start, content_block_start,
content_block_delta (one per chunk), content_block_stop, message_delta,
message_stop. The SDK's `client.messages.stream()` helper wraps all of
that: it gives you `text_stream` for live text, and accumulates the
events so `get_final_message()` returns the same complete Message object
stage 2 got from `create()` — meaning the agent loop logic is UNCHANGED.

Run it:  uv run 03_streaming.py
"""

import json

import anthropic

# Reuse stage 2's tools and executor — the harness pieces compose.
from importlib import import_module

stage2 = import_module("02_agent_loop")
TOOLS, execute_tool = stage2.TOOLS, stage2.execute_tool

client = anthropic.Anthropic()


def run_agent_streaming(task: str) -> None:
    messages = [{"role": "user", "content": task}]

    while True:
        # stream() is a context manager; max_tokens can be generous now
        # because timeouts are no longer a concern.
        with client.messages.stream(
            model="claude-opus-4-8",
            max_tokens=64000,
            tools=TOOLS,
            messages=messages,
        ) as stream:
            # Live text, chunk by chunk. flush=True so it renders
            # immediately instead of sitting in the stdout buffer.
            for text in stream.text_stream:
                print(text, end="", flush=True)

            # After the stream ends, get the assembled Message — same
            # object shape as stage 2. Everything below is identical.
            response = stream.get_final_message()

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            print()  # final newline
            return

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"\n  → tool call: {block.name}({json.dumps(block.input)})")
            try:
                result = execute_tool(block.name, block.input)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
            except Exception as e:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {e}",
                        "is_error": True,
                    }
                )
        messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    run_agent_streaming(
        "Read 02_agent_loop.py and tell me one concrete improvement that "
        "would make it more like a production harness. Be specific."
    )
