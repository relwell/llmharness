"""21_observability.py — Traces, spans, cost accounting, and waterfall visualization.

THE PROBLEM
    Your agent from lesson 19 makes 3 wikipedia calls, 1 calculator call, and 2
    LLM calls to answer a single question — and you have no idea which step took
    the longest, how many tokens each LLM call consumed, or what the whole run
    cost. `verbose=True` gives you log lines; it doesn't give you structure.

    Observability means: after a run completes, you can answer
      - Where did the time go?         (waterfall timeline per span)
      - Where did the tokens go?       (per-turn token growth)
      - Where did the money go?        (cost per span, per model)
      - What failed and what recovered? (error spans with context)

CONCEPTS
    Trace  — one complete agent run, from first user message to final answer.
    Span   — one unit of work inside a trace: an LLM call, a tool call, a
             memory retrieval, a RAG query. Each span has:
               start_ms    : when it started, relative to trace start
               duration_ms : how long it took
               tokens_in/out: token counts (LLM spans only)
               cost_usd    : dollar cost (LLM spans only)
               error       : exception message if it failed, else None

    Waterfall — a timeline visualization where each span is a bar whose
                position and width encode when it started and how long it ran.
                Parallel tool calls appear side-by-side in time.

IMPLEMENTATION STRATEGY
    We don't modify harness.py. Instead, TracedAgent subclasses Agent and
    overrides two private methods:
      _request()    → wraps the Anthropic API call to record LLM spans
      _run_tools()  → re-implements the dispatch to record per-tool spans
    Everything else (run(), run_typed(), compaction, etc.) is inherited.

TOKEN COST FORMULAS (Anthropic, as of mid-2025 — check pricing page for updates)
    claude-haiku-4-5:   $0.80/M in,  $4.00/M out
    claude-sonnet-4-6:  $3.00/M in, $15.00/M out
    claude-opus-4-8:   $15.00/M in, $75.00/M out

    Cache read tokens are 10× cheaper than uncached input.
    Cache write tokens are 1.25× the uncached input price.
    Cost grows with every turn because context accumulates.

WHAT THIS LESSON COVERS
    1. Span and Trace data structures
    2. TracedAgent — instrumented Agent subclass
    3. ASCII waterfall with real timing
    4. Per-turn token and cost breakdown
    5. Model comparison — same task, haiku vs sonnet, cost delta
    6. JSONL export for offline analysis

Usage:
    uv run python 21_observability.py                 # all demos
    uv run python 21_observability.py --demo trace    # waterfall only
    uv run python 21_observability.py --demo cost     # per-turn cost growth
    uv run python 21_observability.py --demo compare  # haiku vs sonnet
    uv run python 21_observability.py --interactive   # traced interactive chat
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import anthropic

from harness import Agent, Tool

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

HAIKU  = "claude-haiku-4-5-20251001"
SONNET = "claude-sonnet-4-6"

# Pricing per million tokens (mid-2025 — verify at console.anthropic.com)
_PRICING: dict[str, dict[str, float]] = {
    HAIKU:  {"input": 0.80,  "output": 4.00,  "cache_read": 0.08,  "cache_write": 1.00},
    SONNET: {"input": 3.00,  "output": 15.00, "cache_read": 0.30,  "cache_write": 3.75},
    "claude-opus-4-8": {"input": 15.00, "output": 75.00, "cache_read": 1.50, "cache_write": 18.75},
}

def _cost(model: str, usage) -> float:
    p = _PRICING.get(model, _PRICING[HAIKU])
    uncached    = getattr(usage, "input_tokens", 0) or 0
    cache_read  = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    out         = getattr(usage, "output_tokens", 0) or 0
    return (uncached * p["input"] + cache_read * p["cache_read"] +
            cache_write * p["cache_write"] + out * p["output"]) / 1_000_000

# ---------------------------------------------------------------------------
# Span and Trace
# ---------------------------------------------------------------------------

@dataclass
class Span:
    kind:         str           # "llm" | "tool"
    name:         str           # model name or tool name
    start_ms:     float         # ms since trace start
    duration_ms:  float
    tokens_in:    int   = 0
    tokens_out:   int   = 0
    cost_usd:     float = 0.0
    error:        str | None = None
    metadata:     dict  = field(default_factory=dict)

    @property
    def end_ms(self) -> float:
        return self.start_ms + self.duration_ms


@dataclass
class Trace:
    trace_id:  str
    spans:     list[Span] = field(default_factory=list)
    _t0:       float      = field(default_factory=time.perf_counter, repr=False)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def total_ms(self) -> float:
        return max((s.end_ms for s in self.spans), default=0.0)

    def total_cost(self) -> float:
        return sum(s.cost_usd for s in self.spans)

    def total_tokens_in(self) -> int:
        return sum(s.tokens_in for s in self.spans)

    def total_tokens_out(self) -> int:
        return sum(s.tokens_out for s in self.spans)

    def llm_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "llm"]

    def tool_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "tool"]

    def to_dict(self) -> dict:
        return {
            "trace_id":  self.trace_id,
            "total_ms":  round(self.total_ms(), 1),
            "total_cost": round(self.total_cost(), 6),
            "tokens_in": self.total_tokens_in(),
            "tokens_out": self.total_tokens_out(),
            "spans": [
                {k: v for k, v in s.__dict__.items() if not k.startswith("_")}
                for s in self.spans
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

# ---------------------------------------------------------------------------
# Waterfall renderer
# ---------------------------------------------------------------------------

BAR_WIDTH = 48   # characters in the timeline bar


def _bar(start_ms: float, duration_ms: float, total_ms: float,
         fill: str = "█", empty: str = "░") -> str:
    if total_ms == 0:
        return empty * BAR_WIDTH
    scale  = BAR_WIDTH / total_ms
    lo     = round(start_ms * scale)
    hi     = round((start_ms + duration_ms) * scale)
    hi     = max(hi, lo + 1)   # always at least one char wide
    lo     = min(lo, BAR_WIDTH - 1)
    hi     = min(hi, BAR_WIDTH)
    return empty * lo + fill * (hi - lo) + empty * (BAR_WIDTH - hi)


def print_waterfall(trace: Trace) -> None:
    total  = trace.total_ms()
    n_llm  = len(trace.llm_spans())
    n_tool = len(trace.tool_spans())
    errors = sum(1 for s in trace.spans if s.error)

    print(f"\n  TRACE {trace.trace_id[:8]}"
          f"  {total:,.0f}ms"
          f"  ${trace.total_cost():.5f}"
          f"  in={trace.total_tokens_in():,}"
          f"  out={trace.total_tokens_out():,}"
          f"  ({n_llm} LLM, {n_tool} tool"
          + (f", {errors} error{'s' if errors != 1 else ''}" if errors else "")
          + ")\n")

    # Timeline header
    left_col = 28
    print(f"  {'SPAN':<{left_col}}[{'timeline':^{BAR_WIDTH}}]  dur    cost")
    print("  " + "─" * (left_col + BAR_WIDTH + 20))

    # Group sequential LLM spans with their concurrent tool calls
    llm_turn = 0
    i = 0
    while i < len(trace.spans):
        s = trace.spans[i]
        if s.kind == "llm":
            llm_turn += 1
            tokens = f"  in={s.tokens_in:,} out={s.tokens_out:,}" if s.tokens_in else ""
            err    = "  ✗" if s.error else ""
            bar    = _bar(s.start_ms, s.duration_ms, total, fill="▓")
            label  = f"Turn {llm_turn} LLM ({s.name.split('-')[1]})"
            cost_s = f"${s.cost_usd:.5f}"
            print(f"  {label:<{left_col}}[{bar}]  {s.duration_ms:>5,.0f}ms  {cost_s}{tokens}{err}")
            i += 1
            # Print any tool spans that overlap with this LLM's window
            # (they ran after the LLM call, before the next one)
        elif s.kind == "tool":
            note = ""
            # Check if this tool ran in parallel with another tool span
            overlaps = [
                t for t in trace.spans
                if t.kind == "tool" and t is not s
                and t.start_ms < s.end_ms and t.end_ms > s.start_ms
            ]
            if overlaps:
                note = " ← parallel"
            bar   = _bar(s.start_ms, s.duration_ms, total, fill="░", empty=" ")
            err   = "  ✗" if s.error else ""
            label = f"  └ tool: {s.name}"
            print(f"  {label:<{left_col}}[{bar}]  {s.duration_ms:>5,.0f}ms{note}{err}")
            i += 1
        else:
            i += 1

    print()


def print_turn_breakdown(trace: Trace) -> None:
    """Show per-turn token accumulation (cost grows because context grows)."""
    print(f"\n  Per-turn token and cost breakdown:\n")
    print(f"  {'Turn':<6} {'tokens_in':>10} {'tokens_out':>11} {'cost':>10}  cumulative_in")
    print("  " + "─" * 55)
    cumulative_in = 0
    for i, s in enumerate(trace.llm_spans(), 1):
        cumulative_in += s.tokens_in
        print(f"  {i:<6} {s.tokens_in:>10,} {s.tokens_out:>11,} {s.cost_usd:>10.5f}  {cumulative_in:,}")
    print()
    print("  Why does tokens_in grow each turn?")
    print("  Because the context window accumulates: every tool result and assistant")
    print("  message is included in the next request. Turn 3 pays for turns 1 and 2.")

# ---------------------------------------------------------------------------
# TracedAgent
# ---------------------------------------------------------------------------

class TracedAgent(Agent):
    """Agent subclass that records a Span for every LLM call and tool execution.

    Drop-in replacement for Agent. Pass tracer= at construction time;
    the trace is populated during run() and available immediately after.
    """

    def __init__(self, *args, tracer: Trace, **kwargs):
        super().__init__(*args, **kwargs)
        self._trace = tracer

    def _request(self, on_text: Callable | None):
        t0       = time.perf_counter()
        response = super()._request(on_text)
        t1       = time.perf_counter()

        usage = response.usage
        tin   = ((getattr(usage, "input_tokens", 0) or 0) +
                 (getattr(usage, "cache_read_input_tokens", 0) or 0) +
                 (getattr(usage, "cache_creation_input_tokens", 0) or 0))
        tout  = getattr(usage, "output_tokens", 0) or 0

        self._trace.spans.append(Span(
            kind        = "llm",
            name        = self.model,
            start_ms    = (t0 - self._trace._t0) * 1000,
            duration_ms = (t1 - t0) * 1000,
            tokens_in   = tin,
            tokens_out  = tout,
            cost_usd    = _cost(self.model, usage),
            metadata    = {"stop_reason": response.stop_reason},
        ))
        return response

    def _run_tools(self, response) -> list:
        """Mirror the parent's dispatch logic, adding per-tool timing."""
        blocks = [b for b in response.content if b.type == "tool_use"]

        def _is_gated(block):
            t = self.tools.get(block.name)
            return t is not None and t.requires_confirmation

        free  = [b for b in blocks if not _is_gated(b)]
        gated = [b for b in blocks if     _is_gated(b)]
        results: dict = {}

        def _run_timed(block) -> dict:
            t0 = time.perf_counter()
            if self.verbose:
                print(f"  → {block.name}({json.dumps(block.input)[:120]})")
            try:
                tool    = self.tools.get(block.name)
                if tool is None:
                    raise ValueError(f"unknown tool: {block.name}")
                content = tool.fn(**block.input)
                err     = None
            except Exception as e:
                content = f"Error: {e}"
                err     = str(e)
                if self.verbose:
                    print(f"    ✗ {e}")
            t1 = time.perf_counter()

            self._trace.spans.append(Span(
                kind        = "tool",
                name        = block.name,
                start_ms    = (t0 - self._trace._t0) * 1000,
                duration_ms = (t1 - t0) * 1000,
                error       = err,
                metadata    = {"input": block.input},
            ))

            result = {"type": "tool_result", "tool_use_id": block.id, "content": content}
            if err:
                result["is_error"] = True
            return result

        if free:
            with ThreadPoolExecutor(max_workers=len(free)) as ex:
                for r in ex.map(_run_timed, free):
                    results[r["tool_use_id"]] = r

        # Gated tools: run sequentially with confirmation
        for block in gated:
            tool = self.tools.get(block.name)
            if tool is None:
                results[block.id] = {
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": "Error: unknown tool", "is_error": True,
                }
                continue
            decision = self.confirm(block.name, block.input)
            if decision is not True:
                reason = decision if isinstance(decision, str) else "no reason given"
                results[block.id] = {
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": f"The user declined this tool call. Reason: {reason}",
                    "is_error": True,
                }
                continue
            r = _run_timed(block)
            results[block.id] = r

        return [results[b.id] for b in blocks]


# ---------------------------------------------------------------------------
# Shared tools (reused from lesson 19)
# ---------------------------------------------------------------------------

import ast
import operator as op
import urllib.parse
import urllib.request

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
        ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg}

def _ast_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ast_eval(node.left), _ast_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ast_eval(node.operand))
    raise ValueError(f"Unsupported: {ast.dump(node)}")

def calculator(expression: str) -> str:
    try:
        result = _ast_eval(ast.parse(expression.strip(), mode="eval").body)
        return str(int(result)) if isinstance(result, float) and result.is_integer() else f"{result:.6g}"
    except Exception as e:
        return f"Error: {e}"

def wikipedia(topic: str) -> str:
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(topic.replace(' ', '_'))}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "llmharness/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        return ". ".join(data.get("extract", "").split(". ")[:5]) + "."
    except urllib.error.HTTPError as e:
        return f"Not found: {topic}" if e.code == 404 else f"HTTP {e.code}"
    except Exception as e:
        return f"Error: {e}"

CALCULATOR = Tool(
    name="calculator",
    description="Evaluate a math expression. Use for any arithmetic.",
    input_schema={"type": "object",
                  "properties": {"expression": {"type": "string"}},
                  "required": ["expression"]},
    fn=calculator,
)

WIKIPEDIA = Tool(
    name="wikipedia",
    description="Look up a topic on Wikipedia. One call per topic.",
    input_schema={"type": "object",
                  "properties": {"topic": {"type": "string"}},
                  "required": ["topic"]},
    fn=wikipedia,
)

# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------

SYSTEM = (
    "You are a research assistant. Use wikipedia for facts and calculator "
    "for arithmetic. Show your reasoning."
)


def _run_traced(question: str, model: str = HAIKU,
                extra_tools: list | None = None) -> tuple[str, Trace]:
    """Run a question through TracedAgent, return (answer, trace)."""
    trace = Trace(trace_id=str(uuid.uuid4()))
    tools = [WIKIPEDIA, CALCULATOR] + (extra_tools or [])
    agent = TracedAgent(
        model=model,
        system=SYSTEM,
        tools=tools,
        tracer=trace,
        verbose=False,    # suppress harness logs; waterfall shows it all
    )
    answer = agent.run(question)
    return answer, trace


def demo_trace() -> None:
    _banner("DEMO 1 — Waterfall Trace")
    print()
    print("Running a multi-step question through a traced agent.")
    print("Question: 'How many times bigger is India's population than Canada's?'\n")

    answer, trace = _run_traced(
        "How many times bigger is India's population than Canada's? Round to 1 decimal."
    )
    print_waterfall(trace)
    print(f"  Answer: {answer[:200]}")

    print()
    print("  Reading the waterfall:")
    print("  • LLM spans show tokens (growing across turns) and cost")
    print("  • Tool spans show real wall-clock time for each wikipedia fetch")
    print("  • Parallel tools appear overlapping in the timeline")
    print("  • Total time = sum of LLM spans + max(parallel tool spans) per turn")


def demo_cost_growth() -> None:
    _banner("DEMO 2 — Per-Turn Token Growth")
    print()
    print("Context accumulates every turn. Turn 3 pays for turns 1 and 2.")
    print("Running a 3-turn conversation...\n")

    trace  = Trace(trace_id=str(uuid.uuid4()))
    agent  = TracedAgent(
        model=HAIKU,
        system=SYSTEM,
        tools=[WIKIPEDIA, CALCULATOR],
        tracer=trace,
        verbose=False,
    )

    questions = [
        "What is the population of Japan?",
        "And Australia?",
        "What is their ratio, and what percent of the combined total is Japan?",
    ]

    for q in questions:
        print(f"  Q: {q}")
        resp = agent.run(q)
        print(f"  A: {resp[:120]}\n")

    print_turn_breakdown(trace)
    print_waterfall(trace)


def demo_model_compare() -> None:
    _banner("DEMO 3 — Model Comparison: Haiku vs Sonnet")
    print()
    print("Same question, two models. Sonnet costs ~5–6x more per token.")
    print("Is the quality improvement worth it for this task?\n")

    question = (
        "What are the three largest countries by area? "
        "What percentage of Earth's land surface do they collectively cover? "
        "(Earth's land area is 149 million km²)"
    )

    print(f"  Question: {question}\n")

    results = {}
    for model, label in [(HAIKU, "haiku-4-5"), (SONNET, "sonnet-4-6")]:
        print(f"  Running {label}...")
        answer, trace = _run_traced(question, model=model)
        results[label] = (answer, trace)
        print(f"  Done: {trace.total_ms():,.0f}ms  ${trace.total_cost():.5f}  "
              f"in={trace.total_tokens_in():,}  out={trace.total_tokens_out():,}")

    haiku_ans,  haiku_trace  = results["haiku-4-5"]
    sonnet_ans, sonnet_trace = results["sonnet-4-6"]

    print(f"\n  ┌─ haiku-4-5  ({haiku_trace.total_ms():,.0f}ms  ${haiku_trace.total_cost():.5f})")
    for line in haiku_ans.split("\n")[:4]:
        print(f"  │  {line[:75]}")

    print(f"\n  ├─ sonnet-4-6 ({sonnet_trace.total_ms():,.0f}ms  ${sonnet_trace.total_cost():.5f})")
    for line in sonnet_ans.split("\n")[:4]:
        print(f"  │  {line[:75]}")

    ratio = sonnet_trace.total_cost() / max(haiku_trace.total_cost(), 1e-9)
    print(f"\n  sonnet cost / haiku cost = {ratio:.1f}×")
    print()
    print("  Decision framework:")
    print("  • Draft/classify/extract → haiku (highest volume, lowest stakes)")
    print("  • Research/reasoning     → sonnet (balance of quality and cost)")
    print("  • Complex multi-step     → opus  (reserve for hardest problems)")


def demo_jsonl_export(path: str = "/tmp/llmharness_trace.json") -> None:
    _banner("DEMO 4 — JSONL Export for Offline Analysis")
    print()
    print("Traces are structured data — save them, query them, build dashboards.\n")

    _, trace = _run_traced(
        "What is the GDP per capita of Norway, and how does it compare to the global average of $13,000?"
    )
    trace.save(path)
    print(f"  Saved trace to {path}")
    print()

    data = json.loads(Path(path).read_text())
    print(f"  trace_id:   {data['trace_id'][:8]}...")
    print(f"  total_ms:   {data['total_ms']:,}")
    print(f"  total_cost: ${data['total_cost']:.6f}")
    print(f"  spans:      {len(data['spans'])}")
    print()
    print("  Tool spans:")
    for s in data["spans"]:
        if s["kind"] == "tool":
            print(f"    {s['name']:<20} {s['duration_ms']:>6.0f}ms"
                  + (f"  ✗ {s['error']}" if s.get("error") else ""))

    print()
    print("  What you can do with saved traces:")
    print("  • grep for errors:    jq '.spans[] | select(.error != null)' trace.json")
    print("  • find slow tools:    jq '.spans[] | select(.kind == \"tool\") | .duration_ms' trace.json")
    print("  • total cost over N runs: sum .total_cost across files")
    print("  • feed into dashboards (Grafana, Metabase, custom) for trend analysis")


def demo_interactive() -> None:
    print("\nInteractive traced chat. Empty input to exit.\n")
    while True:
        try:
            q = input("You> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q:
            break
        answer, trace = _run_traced(q)
        print(f"\nAgent: {answer}\n")
        print_waterfall(trace)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo",
        choices=["trace", "cost", "compare", "export", "all"],
        default="all",
    )
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    print(__doc__.split("Usage:")[0].strip())

    if args.interactive:
        demo_interactive()
        return

    run_all = args.demo == "all"

    if run_all or args.demo == "trace":
        demo_trace()

    if run_all or args.demo == "cost":
        demo_cost_growth()

    if run_all or args.demo == "compare":
        demo_model_compare()

    if run_all or args.demo == "export":
        demo_jsonl_export()

    if run_all:
        _banner("SUMMARY")
        print("""
  Concept               Implementation
  ───────────────────   ──────────────────────────────────────────────────
  Span                  Dataclass: kind, name, start_ms, duration_ms,
                        tokens_in/out, cost_usd, error, metadata
  Trace                 Collection of spans + wall-clock anchor (_t0)
  TracedAgent           Agent subclass; overrides _request + _run_tools
  Waterfall             ASCII bar: position=start_ms/total, width=duration
  Cost formula          (uncached·p_in + cache_read·p_read + out·p_out) / 1M
  Context growth        tokens_in grows each turn because history accumulates
  JSONL export          trace.save(path) → structured JSON for offline queries

  What to instrument in production beyond this lesson:
    Memory retrieval    span per MemoryStore.search() call
    RAG queries         span per vector_search() + BM25 call
    Extraction LLM      span for extract_memories() in lesson 20
    HTTP tool calls     span per outbound API call (retry count, status code)

  Red flags in traces:
    tokens_in grows 5× faster than expected  → memory/context bloat
    tool span >> llm span                    → tool is the bottleneck (cache it)
    many identical tool calls                → model is not using results
    error spans followed by correct answer   → graceful recovery (good)
    error spans at the end                   → unhandled failure (bad)
""")


if __name__ == "__main__":
    main()
