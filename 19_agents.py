"""19_agents.py — The agent loop: tools, chaining, parallel calls, subagents.

WHAT AN AGENT IS
    An agent is a model called in a loop. Each iteration the model either:
      (a) produces text and stops    → run is done
      (b) calls one or more tools    → harness executes them, results go back
                                       into the conversation, loop continues

    That's it. The intelligence is in the model; the harness just drives the
    loop and routes tool results.

THE MESSAGE STRUCTURE
    Every turn in an agent run looks like this in the conversation:

        [user]      "What is 42 * 17?"
        [assistant] [tool_use: calculator(expr="42 * 17")]
        [user]      [tool_result: "714"]
        [assistant] "42 * 17 is 714."

    The model never "calls" a tool — it outputs a structured JSON block
    that says "I want to call calculator with this input." The harness reads
    that block, runs the real function, and appends the result as a new user
    message. On the next iteration the model sees its own tool call and the
    result, and decides what to do next.

    This is why tool results come back as "user" messages: the API is strict
    about turn alternation (user/assistant/user/assistant...), so tool results
    are always wrapped in a user turn.

WHAT THIS LESSON COVERS
    1. Minimal loop from scratch — 35 lines to show the bare mechanism
    2. Tool definitions — what the JSON schema is for
    3. Single-tool demo — calculator
    4. Multi-step chaining — wikipedia lookup → calculator
    5. Parallel tool calls — two lookups in one turn, run concurrently
    6. Typed output — Pydantic schema forces structured final answer
    7. Subagents — a tool that is itself an agent

    The harness.py we built earlier implements everything in sections 1-7
    and more (streaming, caching, confirmation gates, compaction). The demos
    use it directly; the "from scratch" section shows what it's doing inside.

Usage:
    uv run python 19_agents.py                  # all demos
    uv run python 19_agents.py --demo loop      # bare loop only
    uv run python 19_agents.py --demo tools     # single tool
    uv run python 19_agents.py --demo chain     # multi-step
    uv run python 19_agents.py --demo parallel  # parallel calls
    uv run python 19_agents.py --demo typed     # pydantic output
    uv run python 19_agents.py --demo subagent  # multi-agent
    uv run python 19_agents.py --interactive    # ask anything
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import textwrap
import urllib.parse
import urllib.request
from typing import Any

import anthropic
from pydantic import BaseModel, Field

from harness import Agent, Tool, make_subagent_tool

# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------

# claude-haiku-4-5 is fast and cheap for these demos (~$0.001/run).
# Swap to claude-sonnet-4-6 for harder problems; claude-opus-4-8 for
# the most demanding multi-step reasoning.
MODEL = "claude-haiku-4-5-20251001"

# ---------------------------------------------------------------------------
# Section 1 — Minimal agent loop from scratch
# ---------------------------------------------------------------------------

def bare_agent_loop(
    question: str,
    tools: list[dict],          # JSON schema dicts
    executors: dict[str, Any],  # name → callable(**input) → str
    max_turns: int = 10,
) -> str:
    """The agent loop in ~35 lines — no harness, no abstractions.

    This is exactly what Agent.run() does internally, minus streaming,
    caching, error handling, confirmation gates, and compaction.

    The return value is the model's final text response.
    """
    client   = anthropic.Anthropic()
    messages = [{"role": "user", "content": question}]

    for turn in range(max_turns):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            tools=tools,
            messages=messages,
        )

        # Always append the full assistant turn (contains both text and tool_use blocks).
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Done — extract the text block and return it.
            return next((b.text for b in response.content if b.type == "text"), "")

        if response.stop_reason == "tool_use":
            # Execute each requested tool and collect results.
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(f"    → {block.name}({json.dumps(block.input)[:80]})")
                try:
                    result = executors[block.name](**block.input)
                except Exception as e:
                    result = f"Error: {e}"
                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     str(result),
                })
            # Tool results go back as a user turn.
            messages.append({"role": "user", "content": tool_results})
            continue

        # stop_reason is something unexpected (max_tokens, etc.)
        break

    return ""

# ---------------------------------------------------------------------------
# Section 2 — Tool implementations
# ---------------------------------------------------------------------------

# --- Calculator (safe AST-based eval, no exec/eval) ---

_SAFE_OPS = {
    ast.Add:  operator.add,
    ast.Sub:  operator.sub,
    ast.Mult: operator.mul,
    ast.Div:  operator.truediv,
    ast.Pow:  operator.pow,
    ast.Mod:  operator.mod,
    ast.USub: operator.neg,
}

def _ast_eval(node) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_ast_eval(node.left), _ast_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_ast_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")

def calculator(expression: str) -> str:
    """Evaluate a math expression. Returns the numeric result as a string."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _ast_eval(tree.body)
        # Round floats that are very close to integers
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return f"{result:.6g}"
    except Exception as e:
        return f"Error: {e}"

CALCULATOR_TOOL = Tool(
    name="calculator",
    description=(
        "Evaluate a mathematical expression and return the result. "
        "Supports +, -, *, /, **, % and parentheses. "
        "Use this whenever you need to compute a number — do not do math in your head."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A Python-style math expression, e.g. '(42 * 17) / 3.14'",
            }
        },
        "required": ["expression"],
    },
    fn=calculator,
)


# --- Wikipedia summary (public REST API, no key required) ---

def wikipedia(topic: str, sentences: int = 5) -> str:
    """Fetch the opening summary of a Wikipedia article."""
    encoded = urllib.parse.quote(topic.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "llmharness-lesson/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        extract = data.get("extract", "")
        if not extract:
            return f"No article found for '{topic}'."
        # Return only the first N sentences to keep context window manageable
        sentence_list = extract.split(". ")
        return ". ".join(sentence_list[:sentences]) + "."
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return f"No Wikipedia article found for '{topic}'."
        return f"HTTP error {e.code} fetching '{topic}'."
    except Exception as e:
        return f"Error: {e}"

WIKIPEDIA_TOOL = Tool(
    name="wikipedia",
    description=(
        "Look up a topic on Wikipedia and return a short summary. "
        "Use this to find factual information: populations, dates, historical events, "
        "scientific concepts, notable people. "
        "Call once per topic — do not call it for the same topic twice."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "The Wikipedia article title to look up, e.g. 'Japan' or 'photosynthesis'",
            }
        },
        "required": ["topic"],
    },
    fn=wikipedia,
)

# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def _wrap(text: str, prefix: str = "  ", width: int = 63) -> None:
    for paragraph in text.split("\n"):
        for line in textwrap.wrap(paragraph, width) or [""]:
            print(prefix + line)


def demo_bare_loop() -> None:
    """Section 1: shows the raw message loop with no harness."""
    _banner("DEMO 1 — Minimal Loop From Scratch")
    print()
    print("This calls the Anthropic API directly, no harness.")
    print("Question: 'What is 127 * 34, then divide by 7?'\n")

    tools_json = [{
        "name": "calculator",
        "description": "Evaluate a math expression.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    }]

    answer = bare_agent_loop(
        question="What is 127 * 34, then divide that result by 7? Round to 2 decimal places.",
        tools=tools_json,
        executors={"calculator": calculator},
    )
    print(f"\nFinal answer: {answer}")
    print()
    print("What just happened:")
    print("  Turn 1: model outputs tool_use block → harness runs calculator")
    print("  Turn 2: model sees result, may call calculator again or answer")
    print("  Turn N: model outputs end_turn → loop exits, text is returned")


def demo_single_tool() -> None:
    """Section 3: harness + one tool."""
    _banner("DEMO 2 — Single Tool (Calculator)")
    print()

    agent = Agent(
        model=MODEL,
        system="You are a precise calculator assistant. Always use the calculator tool for arithmetic.",
        tools=[CALCULATOR_TOOL],
        verbose=True,
    )

    problems = [
        "What is (2^10 - 1) / 3?",
        "If I invest $5000 at 7% annual interest compounded yearly for 20 years, how much do I have?",
    ]

    for q in problems:
        print(f"\nQ: {q}")
        agent.reset()
        answer = agent.run(q)
        print(f"\nA:", end=" ")
        _wrap(answer, prefix="  ")


def demo_chaining() -> None:
    """Section 4: multi-step chaining — wikipedia → calculator."""
    _banner("DEMO 3 — Multi-Step Chaining")
    print()
    print("The agent needs to look something up, then compute with the result.")
    print("Question: 'How many times bigger is the population of India than Canada?'\n")

    agent = Agent(
        model=MODEL,
        system=(
            "You are a research assistant. "
            "Use wikipedia to look up facts and calculator for any arithmetic. "
            "Show your reasoning step by step."
        ),
        tools=[WIKIPEDIA_TOOL, CALCULATOR_TOOL],
        verbose=True,
    )

    answer = agent.run(
        "How many times bigger is the population of India than Canada? "
        "Round to one decimal place."
    )
    print(f"\nAnswer:")
    _wrap(answer)


def demo_parallel() -> None:
    """Section 5: parallel tool calls — model requests two tools in one turn."""
    _banner("DEMO 4 — Parallel Tool Calls")
    print()
    print("A model can request multiple tools in a single turn.")
    print("The harness runs non-gated tools concurrently via ThreadPoolExecutor.")
    print("Time for 2 concurrent lookups ≈ max(t1, t2) instead of t1 + t2.\n")
    print("Question: 'Compare the areas of Brazil and Australia.'\n")

    agent = Agent(
        model=MODEL,
        system=(
            "You are a geography assistant. Use wikipedia to look up facts. "
            "When you need multiple facts, request all lookups in a single turn."
        ),
        tools=[WIKIPEDIA_TOOL, CALCULATOR_TOOL],
        verbose=True,
    )

    answer = agent.run(
        "Compare the total areas of Brazil and Australia. "
        "Which is larger and by what percentage?"
    )
    print(f"\nAnswer:")
    _wrap(answer)


def demo_typed_output() -> None:
    """Section 6: structured output via run_typed — Pydantic schema as hidden tool."""
    _banner("DEMO 5 — Typed Output (Pydantic)")
    print()
    print("run_typed() injects a hidden 'respond' tool whose schema IS the Pydantic model.")
    print("The model must call it to finish — prose-only responses are not accepted.\n")

    class CountryProfile(BaseModel):
        name: str = Field(description="Country name")
        capital: str = Field(description="Capital city")
        population_millions: float = Field(description="Population in millions, rounded to 1 decimal")
        area_km2: int = Field(description="Total area in square kilometres")
        one_line_summary: str = Field(description="One sentence describing the country")

    agent = Agent(
        model=MODEL,
        system=(
            "You are a geography researcher. Use wikipedia to look up accurate facts. "
            "Fill in the structured profile with information from wikipedia, not from memory."
        ),
        tools=[WIKIPEDIA_TOOL],
        verbose=True,
    )

    for country in ["Japan", "Brazil"]:
        print(f"\nBuilding profile for: {country}")
        agent.reset()
        profile = agent.run_typed(
            f"Build a profile for {country} using wikipedia.",
            CountryProfile,
        )
        print(f"\nResult (typed CountryProfile):")
        print(f"  name:                {profile.name}")
        print(f"  capital:             {profile.capital}")
        print(f"  population_millions: {profile.population_millions}")
        print(f"  area_km2:            {profile.area_km2:,}")
        print(f"  summary:             {profile.one_line_summary}")


def demo_subagents() -> None:
    """Section 7: make_subagent_tool — a parent agent delegates to child agents."""
    _banner("DEMO 6 — Subagents (Multi-Agent)")
    print()
    print("A subagent is a tool that IS an agent — it gets its own transcript,")
    print("its own tool surface, and its own turn budget.")
    print("The parent sees only the child's final answer as a tool result.\n")
    print("Task: compare two countries' economies using separate research agents.\n")

    # Child agents only have wikipedia — no calculator, no write tools
    research_tool = make_subagent_tool(
        name="research_agent",
        description=(
            "Delegate a focused research task to a sub-agent that has access to wikipedia. "
            "The sub-agent works independently and returns a concise summary. "
            "Provide all context in the task string — the sub-agent cannot see this conversation."
        ),
        system=(
            "You are a research assistant. Use wikipedia to look up facts and "
            "return a concise factual summary. Be brief: 3-5 sentences."
        ),
        tools=[WIKIPEDIA_TOOL],
        model=MODEL,
        max_turns=5,
        verbose=True,
    )

    parent = Agent(
        model=MODEL,
        system=(
            "You are an economic analysis coordinator. "
            "Delegate research tasks to research_agent, then synthesize the findings yourself."
        ),
        tools=[research_tool, CALCULATOR_TOOL],
        verbose=True,
    )

    answer = parent.run(
        "Compare the GDP of Germany and South Korea. "
        "Which is larger, and roughly how much bigger as a ratio? "
        "Use research_agent to look up each country separately."
    )
    print(f"\nSynthesis:")
    _wrap(answer)


def demo_interactive() -> None:
    """Free-form interactive mode with wikipedia + calculator."""
    print("\nInteractive agent (wikipedia + calculator). Empty input to exit.\n")

    agent = Agent(
        model=MODEL,
        system=(
            "You are a helpful research assistant. "
            "Use wikipedia to look up facts and calculator for arithmetic. "
            "Be concise and cite which tool gave you each fact."
        ),
        tools=[WIKIPEDIA_TOOL, CALCULATOR_TOOL],
        verbose=True,
    )

    while True:
        try:
            q = input("\nYou> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q:
            break

        agent.reset()
        answer = agent.run(q)
        print(f"\nAgent: {answer}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo",
        choices=["loop", "tools", "chain", "parallel", "typed", "subagent", "all"],
        default="all",
    )
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    # Print concept preamble
    print(__doc__.split("Usage:")[0].strip())

    if args.interactive:
        demo_interactive()
        return

    run_all = args.demo == "all"

    if run_all or args.demo == "loop":
        demo_bare_loop()

    if run_all or args.demo == "tools":
        demo_single_tool()

    if run_all or args.demo == "chain":
        demo_chaining()

    if run_all or args.demo == "parallel":
        demo_parallel()

    if run_all or args.demo == "typed":
        demo_typed_output()

    if run_all or args.demo == "subagent":
        demo_subagents()

    if run_all:
        _banner("SUMMARY")
        print("""
  Concept               What you saw
  ─────────────────     ────────────────────────────────────────────────
  Bare loop             35 lines: messages list + stop_reason branch
  Tool definition       JSON schema + Python function, kept together
  Single tool           Model knows WHEN to call (description matters)
  Multi-step chaining   Model decides the order without being told
  Parallel calls        Two wikipedia lookups in one turn, concurrent
  Typed output          Pydantic schema = hidden 'respond' tool schema
  Subagents             A tool that is itself an agent; isolated transcript

  Key invariants (harness enforces all of these):
    - Tool results are always user-role messages
    - The full assistant turn (including tool_use blocks) must be in
      history before the tool_result — the API validates this
    - max_turns bounds the loop; unbounded agents are a DoS risk
    - Tool errors are fed back as is_error results — the model adapts
    - run_typed enforces structured output; the model cannot skip the
      respond tool and just write prose
""")


if __name__ == "__main__":
    main()
