"""Stage 6: Compaction — surviving past the context window.

Stages 2-5 share an unspoken assumption: the transcript fits in the
model's context window. Long agent runs break it — every tool result
accumulates forever, and eventually the next request physically cannot
fit (stop_reason: "model_context_window_exceeded").

Compaction is the server-side fix (beta: compact-2026-01-12). When a
request's input crosses a trigger threshold, the API first has the model
write a SUMMARY of the conversation so far, returns it as a `compaction`
content block, then continues answering. On subsequent requests, every
block BEFORE the compaction block is ignored — the summary stands in for
the history it replaced.

The harness's one job (and the classic bug): append the FULL
response.content to the transcript, never just the text. Drop the
compaction block and you've silently lost the compaction state.

What compaction trades away: it's LOSSY. The summary keeps what the
summarizer judged important; everything else is gone for good. This demo
is rigged to expose that — a "needle" (an exact deploy version string)
appears once, early in ~70K tokens of logs, and after compaction we ask
for it back. Whether it survives depends on the summarization
instructions, which is why ours explicitly says to preserve version
strings and timestamps.

Two pitfalls from the docs, both handled below:
  * Trigger minimum is 50,000 input tokens (we use exactly that).
  * With tools defined, the model may try to CALL A TOOL mid-summary,
    yielding a null summary — the custom instructions forbid it.

Run it:  uv run 06_compaction.py     (~70K tokens; costs roughly $1)
"""

import json
import random

import anthropic

client = anthropic.Anthropic()

# --- Synthetic incident log (the prop, not the lesson — skim it) ------------
# ~8 chunks x ~250 lines of plausible service logs. Buried story: a bad
# deploy of payments-svc (v2.14.3, 02:14Z) leaks memory for hours, OOMs,
# takes checkout down with it, and is rolled back to v2.14.2.

N_CHUNKS = 8
LINES_PER_CHUNK = 250


def build_incident_log() -> list[str]:
    rng = random.Random(42)
    services = ["checkout-svc", "payments-svc", "inventory-svc", "auth-svc"]
    paths = ["/api/v1/charge", "/api/v1/cart", "/api/v1/stock", "/api/v1/token"]
    chunks = []
    minute = 120  # logs start at 02:00Z
    for c in range(N_CHUNKS):
        lines = []
        for i in range(LINES_PER_CHUNK):
            minute += rng.random() < 0.3
            hh, mm = divmod(minute % 1440, 60)
            ts = f"2026-06-11T{hh:02d}:{mm:02d}:{rng.randrange(60):02d}Z"
            svc = rng.choice(services)
            # the needle: one deploy line near the top of chunk 1
            if c == 0 and i == 40:
                lines.append(f"{ts} INFO  deployer rollout payments-svc "
                             f"v2.14.3 build=8842 actor=ci-bot canary=skipped")
                continue
            # the resolution: rollback near the top of the last chunk
            if c == N_CHUNKS - 1 and i == 30:
                lines.append(f"{ts} INFO  deployer rollout payments-svc "
                             f"v2.14.2 build=8791 actor=oncall reason=rollback")
                continue
            # memory ramp on payments-svc, then OOM/cascade in chunks 6-7
            if svc == "payments-svc" and rng.random() < 0.25:
                rss = 380 + c * 240 + rng.randrange(60)
                level = "WARN " if rss > 1200 else "INFO "
                lines.append(f"{ts} {level} payments-svc mem rss_mb={rss} "
                             f"heap_used_pct={min(34 + c * 9, 97)} gc_pause_ms="
                             f"{rng.randrange(5 + c * 20, 20 + c * 40)}")
                continue
            if c >= 5 and svc == "payments-svc" and rng.random() < 0.2:
                lines.append(f"{ts} ERROR payments-svc pod payments-7f{c}d "
                             f"OOMKilled restart_count={c - 4}")
                continue
            if c >= 6 and svc == "checkout-svc" and rng.random() < 0.3:
                lines.append(f"{ts} ERROR checkout-svc upstream timeout "
                             f"calling payments-svc after 5000ms "
                             f"retries={rng.randrange(1, 4)} req_id={rng.randrange(16**6):06x}")
                continue
            # filler: ordinary request logs
            lines.append(f"{ts} INFO  {svc} {rng.choice(['GET', 'POST'])} "
                         f"{rng.choice(paths)} 200 {rng.randrange(8, 90)}ms "
                         f"req_id={rng.randrange(16**6):06x}")
        chunks.append("\n".join(lines))
    return chunks


LOG_CHUNKS = build_incident_log()

TOOLS = [
    {
        "name": "read_log_chunk",
        "description": f"Read one chunk of the incident log archive. There "
        f"are {N_CHUNKS} chunks, numbered 1 to {N_CHUNKS}, in time order. "
        "Each is large; read them all to see the full incident.",
        "input_schema": {
            "type": "object",
            "properties": {"chunk": {"type": "integer", "minimum": 1, "maximum": N_CHUNKS}},
            "required": ["chunk"],
        },
    }
]


def execute_tool(name: str, tool_input: dict) -> str:
    if name == "read_log_chunk":
        return LOG_CHUNKS[tool_input["chunk"] - 1]
    raise ValueError(f"unknown tool: {name}")


# --- The loop, now compaction-aware -----------------------------------------

CONTEXT_MANAGEMENT = {
    "edits": [
        {
            "type": "compact_20260112",
            # Fire once the request input exceeds 50K tokens (the minimum).
            "trigger": {"type": "input_tokens", "value": 50_000},
            # Custom instructions REPLACE the default summarization prompt.
            # Two jobs: (1) forbid tool calls mid-summary (known pitfall),
            # (2) tell the summarizer what must survive — this is your only
            # lever over what the lossy step keeps.
            "instructions": (
                "Summarize this conversation for your own future reference: "
                "the task, every notable log event found so far with exact "
                "service names, version strings, build numbers, and "
                "timestamps, and what remains to be done. Respond with text "
                "only; do not call any tools while writing this summary."
            ),
        }
    ]
}


def run_task(messages: list, max_turns: int = 20) -> str:
    print(f"{'iter':>4} {'prompt total':>13} {'uncached':>9} {'cache read':>11}")

    for turn in range(1, max_turns + 1):
        response = client.beta.messages.create(
            betas=["compact-2026-01-12"],
            model="claude-opus-4-8",
            max_tokens=16000,
            tools=TOOLS,
            messages=messages,
            cache_control={"type": "ephemeral"},
            context_management=CONTEXT_MANAGEMENT,
        )

        u = response.usage
        prompt_total = (
            u.input_tokens
            + u.cache_creation_input_tokens
            + u.cache_read_input_tokens
        )
        compacted = any(b.type == "compaction" for b in response.content)
        marker = ""
        if compacted:
            summary = next(b for b in response.content if b.type == "compaction")
            n = len(summary.content or "")
            marker = f"  ← COMPACTED (summary: {n} chars replaces prior history)"
        print(f"{turn:>4} {prompt_total:>13,} {u.input_tokens:>9,} "
              f"{u.cache_read_input_tokens:>11,}{marker}")

        # THE critical line: full content back into history, compaction
        # block and all. `response.content` — never just the text.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return next(
                (b.text for b in response.content if b.type == "text"), ""
            )

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"     → {block.name}({json.dumps(block.input)})")
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": execute_tool(block.name, block.input),
                }
            )
        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError(f"agent did not finish within {max_turns} turns")


if __name__ == "__main__":
    messages: list = [
        {
            "role": "user",
            "content": "You are investigating a production incident. Read "
            "all 8 log chunks in order, then give a concise incident report: "
            "root cause, blast radius, and resolution.",
        }
    ]
    print(run_task(messages))

    # The needle test: this fact appeared exactly once, ~70K tokens ago,
    # in history that has since been replaced by the summary. If the answer
    # is right, the summarization instructions did their job.
    print("\n=== follow-up (after compaction) ===")
    messages.append(
        {
            "role": "user",
            "content": "From the logs you already read (do not re-read "
            "them): what exact version and build number of payments-svc "
            "was deployed at the start, and at what timestamp?",
        }
    )
    print(run_task(messages))
