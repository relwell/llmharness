"""Stage 9: Parallel tool execution — running independent calls concurrently.

The model already requests parallel execution: when multiple tool calls are
independent, it returns all of them as tool_use blocks in a single response.
Stages 1–8 ran those blocks sequentially even so. The harness was the
bottleneck.

The fix is in _run_tools in harness.py: free tools (no gate) go into a
ThreadPoolExecutor; gated tools stay sequential because confirm() is
interactive and can't be multiplexed.

  sequential:  time = t_A + t_B + t_C + ...  (sum)
  parallel:    time = max(t_A, t_B, t_C, ...)  (slowest wins)

For fast in-process tools the difference is noise. For anything with real
latency — network calls, database queries, subprocess execution — it compounds
with every turn. An agent that makes 5 parallel 200ms tool calls per turn
saves 800ms per iteration. Over 20 turns, that's 16 seconds.

Ordering guarantee: the API ties tool_results to tool_use blocks via
tool_use_id, so results can arrive in any order. But harness.py collects
them into a dict and re-sorts by original block order before returning — the
transcript stays deterministic even when execution is concurrent.

This demo wraps read_file with an artificial 0.5s delay so the timing is
unambiguous. With 4 parallel reads, you should see ~0.5s total instead of
~2.0s. The verbose output will show all four → lines interleaving, which is
the concurrency made visible in text.

Run it:  uv run 09_parallel_tools.py
"""

import time
from pathlib import Path

from harness import Agent, Tool

ROOT = Path(__file__).parent
DELAY = 0.5  # simulated I/O latency per call


def slow_read_file(path: str) -> str:
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("path escapes the project directory")
    t0 = time.perf_counter()
    time.sleep(DELAY)
    content = target.read_text()
    elapsed = time.perf_counter() - t0
    # Tag the result with timing so you can see when each call finished.
    first_line = next(
        (ln for ln in content.splitlines() if ln.strip() and not ln.startswith('"""')),
        "(empty)",
    )
    return f"[read in {elapsed:.2f}s] first code line: {first_line}"


TOOLS = [
    Tool(
        name="read_file",
        description=(
            "Read a file from the project directory. When you need multiple "
            "files, call this tool for all of them at once — they run in "
            "parallel and the wait time is the slowest single read, not the sum."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to file"},
            },
            "required": ["path"],
        },
        fn=slow_read_file,
    ),
]

TASK = (
    "Read 01_basic_call.py, 02_agent_loop.py, 03_streaming.py, and "
    "04_caching.py simultaneously. For each file, report what the first "
    "non-comment line of code is."
)

print(f"Simulated I/O latency: {DELAY}s per read")
print(f"Sequential would take: ~{4 * DELAY:.1f}s for 4 reads")
print(f"Parallel should take:  ~{DELAY:.1f}s for 4 reads")
print()

agent = Agent(tools=TOOLS, max_turns=5, cache=False)

t0 = time.perf_counter()
answer = agent.run(TASK, on_text=lambda t: print(t, end="", flush=True))
elapsed = time.perf_counter() - t0

print(f"\n\n[wall-clock: {elapsed:.2f}s total]")
print(f"[tool time: ~{DELAY:.1f}s if parallel, ~{4 * DELAY:.1f}s if sequential]")
