"""Stage 2: The agent loop — the heart of every harness.

The model can't touch your filesystem. What actually happens:

  1. You declare tools (name + description + JSON schema for the input).
  2. The model responds with tool_use blocks: "please run read_file
     with {'path': '01_basic_call.py'}" — a REQUEST, not an action.
  3. YOUR code executes the tool. This is the harness's whole job — and
     its security boundary. You decide what runs, you can gate or refuse.
  4. You append the result as a tool_result block and call the API again.
  5. Repeat until stop_reason == "end_turn".

Claude Code, Cursor, etc. are this loop with more tools and more polish.

Run it:  uv run 02_agent_loop.py
"""

import json
from pathlib import Path

import anthropic

client = anthropic.Anthropic()
ROOT = Path(__file__).parent  # confine file access to the project dir

# --- 1. Tool definitions ---------------------------------------------------
# The description is load-bearing: it's how the model decides WHEN to call
# the tool. The input_schema is plain JSON Schema.

TOOLS = [
    {
        "name": "list_files",
        "description": "List the files in the project directory.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_file",
        "description": "Read a text file from the project directory. "
        "Call this when you need to see a file's contents.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the file"}
            },
            "required": ["path"],
        },
    },
]


# --- 2. Tool execution (your side of the contract) -------------------------

def execute_tool(name: str, tool_input: dict) -> str:
    if name == "list_files":
        return "\n".join(
            p.name for p in sorted(ROOT.iterdir()) if not p.name.startswith(".")
        )
    if name == "read_file":
        target = (ROOT / tool_input["path"]).resolve()
        # The model's input is untrusted — enforce the sandbox boundary.
        if not target.is_relative_to(ROOT):
            raise ValueError("path escapes the project directory")
        return target.read_text()
    raise ValueError(f"unknown tool: {name}")


# --- 3. The loop ------------------------------------------------------------

def run_agent(task: str) -> str:
    messages = [{"role": "user", "content": task}]

    while True:
        response = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=16000,
            tools=TOOLS,
            messages=messages,
        )

        # Echo the assistant's full content back into history — including
        # the tool_use blocks. The API rejects a tool_result whose
        # tool_use_id doesn't match a tool_use block in the prior turn.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            # "end_turn" — the model is done. (A real harness would also
            # handle "max_tokens", "refusal", and "pause_turn" here.)
            return next(b.text for b in response.content if b.type == "text")

        # The model may request SEVERAL tools in one response. Run them all
        # and send all results back in a single user message.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  → tool call: {block.name}({json.dumps(block.input)})")
            try:
                result = execute_tool(block.name, block.input)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
            except Exception as e:
                # Report failures INSIDE the conversation — the model reads
                # the error and adapts (retries, picks another path, asks).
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
    answer = run_agent(
        "Look at the Python files in this project and explain, in a short "
        "paragraph, what this project is and what stage it's at."
    )
    print(f"\n{answer}")
