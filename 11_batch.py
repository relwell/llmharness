"""Stage 11: Batch API — async bulk processing at half price.

Everything built so far is optimized for interactive, latency-sensitive work:
tokens stream as they arrive, tool calls run immediately, the user sees
progress. The Batch API is the opposite trade.

  Submit N independent requests in one call  →  get a batch ID back.
  Anthropic runs them in parallel.
  Poll for "ended".
  Stream results.
  Cost: 50% of normal pricing per request.
  SLA: up to 24 hours (small batches typically finish in 1–5 minutes).

What the batch API is NOT:
  * It's not an agent loop. No tools, no transcript, no streaming, no turns.
    Each request is a single Messages API call — same params as messages.create,
    but submitted as a list and executed offline.

When batch beats the agent loop:
  * N independent tasks: "summarize every file", "classify every ticket"
  * Cost matters, latency doesn't: end-of-day batch jobs, large datasets
  * You'd run the agent loop N times anyway: just batch it and save 50%

When NOT to use batch:
  * Tasks that need tool results (no tool loop in batch)
  * Interactive work where the user is waiting
  * When one task depends on another's output (requests are independent)

This demo: one summarization request per Python file in this project.
Submitted as a single batch call. Polled until done. Results retrieved
and printed in file order — even though the API may return them in a
different order (that's what custom_id is for).

Run it:  uv run 11_batch.py   (typically 1–3 min for ~13 requests)
"""

import time
from pathlib import Path

import anthropic

client = anthropic.Anthropic()
ROOT = Path(__file__).parent

# ── 1. Build one request per file ─────────────────────────────────────────

FILES = sorted(f for f in ROOT.glob("*.py") if not f.name.startswith("_"))

QUESTION = (
    "In exactly one sentence, what is the single most important thing "
    "this file teaches about building LLM-powered agents? "
    "Name the concept, not the file."
)

requests = [
    {
        "custom_id": f.stem,
        "params": {
            "model": "claude-opus-4-8",
            "max_tokens": 100,
            "messages": [{
                "role": "user",
                "content": (
                    f"File: {f.name}\n\n"
                    f"{f.read_text()[:3000]}\n\n"
                    f"{QUESTION}"
                ),
            }],
        },
    }
    for f in FILES
]

n = len(requests)
print(f"Preparing {n} requests (one per file in this project).")
print(f"Sequential agent calls: {n} × 1.0× cost, one at a time.")
print(f"This batch:             {n} × 0.5× cost, all in parallel on Anthropic's side.")
print()

# ── 2. Submit ──────────────────────────────────────────────────────────────

print("Submitting...")
batch = client.messages.batches.create(requests=requests)
c = batch.request_counts
print(f"  id:      {batch.id}")
print(f"  status:  {batch.processing_status}")
print(f"  counts:  processing={c.processing}  succeeded={c.succeeded}  errored={c.errored}")

# ── 3. Poll ────────────────────────────────────────────────────────────────

POLL_INTERVAL = 15   # seconds between checks
TIMEOUT       = 600  # give up after 10 min and print the batch ID for later

print("\nPolling every 15s...")
t0 = time.time()

while True:
    time.sleep(POLL_INTERVAL)
    batch = client.messages.batches.retrieve(batch.id)
    c = batch.request_counts
    elapsed = int(time.time() - t0)
    print(f"  [{elapsed:>3}s] {batch.processing_status:<12}  "
          f"processing={c.processing}  succeeded={c.succeeded}  errored={c.errored}")

    if batch.processing_status == "ended":
        break

    if elapsed > TIMEOUT:
        print(f"\nStill running after {TIMEOUT}s. Retrieve later with:")
        print(f"  BATCH_ID = {batch.id!r}")
        print(f"  for r in client.messages.batches.results(BATCH_ID): ...")
        raise SystemExit(1)

# ── 4. Retrieve results ────────────────────────────────────────────────────
# Results stream back in arbitrary order — use custom_id to match them to
# the original requests.

print(f"\nStreaming results...\n")

results: dict[str, str] = {}
total_input = total_output = 0

for item in client.messages.batches.results(batch.id):
    match item.result.type:
        case "succeeded":
            msg = item.result.message
            results[item.custom_id] = next(
                (b.text for b in msg.content if b.type == "text"), ""
            )
            total_input  += msg.usage.input_tokens
            total_output += msg.usage.output_tokens
        case other:
            results[item.custom_id] = f"[{other}]"

# Print in original file order, not arrival order.
for f in FILES:
    print(f"{f.name}:")
    print(f"  {results.get(f.stem, '[missing]')}")
    print()

elapsed_total = int(time.time() - t0)
print(f"── summary ──────────────────────────────────────────────")
print(f"  requests:    {c.succeeded} succeeded, {c.errored} errored")
print(f"  tokens:      input={total_input:,}  output={total_output:,}")
print(f"  wall-clock:  {elapsed_total}s from submit to results")
print(f"  cost:        0.5× of what {n} sequential messages.create calls would cost")
