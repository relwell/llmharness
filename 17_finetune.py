"""17_finetune.py — LoRA fine-tuning on SciFact with MLX (Apple Silicon).

THE CORE CONCEPT
    RAG injects knowledge at query time — you change what the model *sees*.
    Fine-tuning changes what the model *is* — new behavior is baked into the
    weights permanently.

    Practical rule of thumb:
      - Knowledge you can look up → RAG  (private docs, recent events)
      - Behavior you need reliably → fine-tune  (format, tone, task-specific
        reasoning style, domain vocabulary, response length)

    This demo fine-tunes for BEHAVIOR: given a scientific claim + evidence,
    always output SUPPORT or CONTRADICT, nothing else. A system prompt can
    ask for this, but models drift from format instructions; a fine-tuned
    model never forgets.

WHAT IS LoRA?
    Full fine-tuning updates all ~4 billion parameters. LoRA (Low-Rank
    Adaptation) instead inserts small adapter matrices next to certain
    weight matrices:

        W_new = W_pretrained + B × A
                               ↑   ↑
                               rank-r matrices, r << d

    For a 4096×4096 weight matrix (r=8):
        Full FT: 16.7M parameters to update
        LoRA:    4096×8 + 8×4096 = 65,536 parameters (0.4%)

    The pretrained weights stay frozen — only the adapters are trained.
    After training, adapters can be merged back or loaded separately.

SETUP
    Requires: .venv_mlx (arm64, see README)
    Run with: .venv_mlx/bin/python 17_finetune.py

    Training data: SciFact (957 train, 338 test)
    Model: mlx-community/gemma-3-4b-it-4bit (~2.3 GB download on first run)
    Time: ~10-15 min on M4 Max for 500 iterations
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_DIR    = Path.home() / ".llmharness" / "scifact"
FT_DIR      = Path.home() / ".llmharness" / "finetune"
ADAPTER_DIR = FT_DIR / "adapters"
MODEL_ID    = "mlx-community/gemma-3-4b-it-4bit"

SYSTEM_PROMPT = (
    "You are a scientific fact-checker. "
    "Given a claim and evidence, respond with exactly one word: "
    "SUPPORT or CONTRADICT."
)

# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_scifact_examples() -> tuple[list[dict], list[dict]]:
    """Return (train_examples, test_examples) from SciFact labeled data."""
    import csv

    corpus: dict[str, str] = {}
    with open(DATA_DIR / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            # Full abstract — not just sentences — gives the model enough context
            corpus[d["_id"]] = d["title"] + ". " + d["text"]

    train_qids, test_qids = set(), set()
    with open(DATA_DIR / "qrels/train.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            train_qids.add(row["query-id"])
    with open(DATA_DIR / "qrels/test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            test_qids.add(row["query-id"])

    train_ex, test_ex = [], []
    with open(DATA_DIR / "queries.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if not d["metadata"]:
                continue
            for doc_id, evs in d["metadata"].items():
                for ev in evs:
                    if doc_id not in corpus:
                        continue
                    ex = {
                        "claim":    d["text"],
                        "evidence": corpus[doc_id][:800],  # cap to avoid huge prompts
                        "label":    ev["label"],            # "SUPPORT" or "CONTRADICT"
                    }
                    if d["_id"] in train_qids:
                        train_ex.append(ex)
                    elif d["_id"] in test_qids:
                        test_ex.append(ex)

    return train_ex, test_ex


def to_chat_message(ex: dict) -> dict:
    """Convert a SciFact example to mlx-lm chat format.

    mlx-lm expects {"messages": [{role, content}, ...]} JSONL.
    The final assistant message IS the training target — only those tokens
    get gradients. The user+system turns are context, not trained on.
    """
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": f"Claim: {ex['claim']}\n\nEvidence: {ex['evidence']}"},
            {"role": "assistant", "content": ex["label"]},   # "SUPPORT" or "CONTRADICT"
        ]
    }


def prepare_data(train_ex: list[dict], test_ex: list[dict]) -> None:
    """Write train.jsonl and valid.jsonl to FT_DIR."""
    FT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

    # Hold back 10% of training set as validation (mlx-lm watches val loss
    # for early stopping and learning rate schedules)
    random.Random(42).shuffle(train_ex)
    split   = max(1, len(train_ex) // 10)
    valid   = train_ex[:split]
    train   = train_ex[split:]

    for name, examples in [("train", train), ("valid", valid)]:
        path = FT_DIR / f"{name}.jsonl"
        with open(path, "w") as f:
            for ex in examples:
                f.write(json.dumps(to_chat_message(ex)) + "\n")
        print(f"  {name}.jsonl: {len(examples)} examples → {path}")

    # Save test set too (used for eval below, not for training)
    test_path = FT_DIR / "test_examples.jsonl"
    with open(test_path, "w") as f:
        for ex in test_ex:
            f.write(json.dumps(ex) + "\n")
    print(f"  test_examples.jsonl: {len(test_ex)} examples (held out)")

# ---------------------------------------------------------------------------
# Evaluation (base and fine-tuned)
# ---------------------------------------------------------------------------

def build_prompt(tokenizer, ex: dict, system: str | None = SYSTEM_PROMPT) -> str:
    """Apply the model's chat template to build the exact prompt string."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({
        "role": "user",
        "content": f"Claim: {ex['claim']}\n\nEvidence: {ex['evidence']}",
    })
    # apply_chat_template with add_generation_prompt=True adds the
    # assistant turn opener so the model knows to generate a response
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def run_eval(label: str, examples: list[dict], adapter_path: str | None = None) -> float:
    """Load model (optionally with adapters) and evaluate on examples.

    Returns accuracy (fraction where first token is the correct label).
    """
    from mlx_lm import generate, load

    print(f"\nLoading model for [{label}] eval...")
    model, tokenizer = load(MODEL_ID, adapter_path=adapter_path)

    correct, total = 0, 0
    for ex in examples:
        prompt = build_prompt(tokenizer, ex)
        # max_tokens=5: we only need the first word (SUPPORT or CONTRADICT)
        response = generate(model, tokenizer, prompt=prompt, max_tokens=5, verbose=False)
        prediction = response.strip().split()[0].upper() if response.strip() else ""
        gold       = ex["label"]
        hit        = prediction == gold
        correct   += hit
        total     += 1
        status     = "✓" if hit else "✗"
        print(f"  {status} gold={gold:<12} pred={prediction[:12]:<12}  {ex['claim'][:55]}")

    acc = correct / total if total else 0
    print(f"\n  Accuracy: {correct}/{total} = {acc:.1%}")
    return acc

# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

def run_finetune(iters: int = 500) -> None:
    """Run LoRA fine-tuning via mlx_lm lora.

    Key hyperparameters explained:
      num_layers 16   : apply LoRA to 16 transformer layers (out of 46 in
                        Gemma 3 4B). More layers = more capacity but slower.
      rank 8          : rank of the LoRA matrices. r=8 is a safe default;
                        r=4 trains faster with slightly less capacity.
      batch_size 4    : sequences per gradient step. Larger = more stable
                        gradients but more memory. 4 fits comfortably on
                        36 GB for a 4B model.
      iters 500       : gradient steps. ~1.5 epochs over 860 examples at
                        batch=4. Enough to learn the format; more risks
                        overfitting the small training set.
      learning_rate 1e-4 : standard for LoRA. Higher values cause instability;
                           lower values converge too slowly.

    mlx_lm >=0.20 uses a YAML config file for LoRA-specific params
    (rank, alpha, dropout) that can't be passed as CLI flags.
    """
    import yaml

    config = {
        "model":          MODEL_ID,
        "train":          True,
        "data":           str(FT_DIR),
        "adapter_path":   str(ADAPTER_DIR),
        "num_layers":     16,
        "batch_size":     4,
        "iters":          iters,
        "learning_rate":  1e-4,
        "steps_per_eval": 50,
        "val_batches":    10,
        "save_every":     100,
        "fine_tune_type": "lora",
        "lora_parameters": {
            "rank":    8,
            "alpha":   16,   # alpha/rank = scaling factor; 2× rank is standard
            "dropout": 0.0,
            "scale":   10.0,
        },
    }
    config_path = FT_DIR / "lora_config.yaml"
    config_path.write_text(yaml.dump(config))

    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(config_path)]
    print(f"\nRunning LoRA fine-tuning ({iters} iters)...")
    print(f"  config: {config_path}")
    subprocess.run(cmd, check=True)

# ---------------------------------------------------------------------------
# Ollama export (bonus)
# ---------------------------------------------------------------------------

EXPORT_INSTRUCTIONS = """
─────────────────────────────────────────────────
TO EXPORT THE FINE-TUNED MODEL TO OLLAMA:

  # 1. Fuse LoRA adapters into the base model weights
  .venv_mlx/bin/python -m mlx_lm.fuse \\
      --model {model_id} \\
      --adapter-path {adapter_dir} \\
      --save-path ~/.llmharness/gemma3-scifact-fused

  # 2. Convert fused MLX model → GGUF (for Ollama)
  .venv_mlx/bin/python -m mlx_lm.convert \\
      --hf-path ~/.llmharness/gemma3-scifact-fused \\
      --mlx-path ~/.llmharness/gemma3-scifact-gguf \\
      --quantize --q-bits 4

  # 3. Create Ollama Modelfile
  echo 'FROM ~/.llmharness/gemma3-scifact-gguf/gguf-model.gguf' > /tmp/Modelfile
  ollama create gemma3-scifact -f /tmp/Modelfile

  # 4. Use it
  ollama run gemma3-scifact "Claim: ... Evidence: ..."
─────────────────────────────────────────────────
""".format(model_id=MODEL_ID, adapter_dir=ADAPTER_DIR)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters",     type=int, default=500)
    parser.add_argument("--eval-n",    type=int, default=30,
                        help="Number of test examples to evaluate on")
    parser.add_argument("--skip-base", action="store_true",
                        help="Skip base model eval (saves ~3 min)")
    args = parser.parse_args()

    # --- data ---
    print("Loading SciFact data...")
    train_ex, test_ex = load_scifact_examples()
    print(f"  train: {len(train_ex)}  test: {len(test_ex)}")
    prepare_data(train_ex, test_ex)

    # Subsample test set for speed
    sample = random.Random(42).sample(test_ex, min(args.eval_n, len(test_ex)))

    # --- base model ---
    if not args.skip_base:
        print("\n" + "="*55)
        print("BASE MODEL (gemma3:4b-it, with system prompt)")
        print("="*55)
        print("The base model knows what SUPPORT/CONTRADICT mean, but")
        print("will sometimes add explanation, hedging, or wrong format.")
        base_acc = run_eval("base", sample, adapter_path=None)
    else:
        print("\n[Skipping base eval — run without --skip-base to compare]")
        base_acc = None

    # --- fine-tune ---
    if args.iters > 0:
        print("\n" + "="*55)
        print("FINE-TUNING")
        print("="*55)
        run_finetune(iters=args.iters)
    else:
        print("\n[Skipping training — using existing adapters in ADAPTER_DIR]")

    # --- fine-tuned model ---
    print("\n" + "="*55)
    print("FINE-TUNED MODEL (LoRA adapters loaded)")
    print("="*55)
    print("Same system prompt, but the model has seen 860 (claim, label)")
    print("pairs. Format adherence should be near-perfect.")
    ft_acc = run_eval("fine-tuned", sample, adapter_path=str(ADAPTER_DIR))

    # --- summary ---
    print("\n" + "="*55)
    print("RESULTS")
    print("="*55)
    if base_acc is not None:
        print(f"  Base model accuracy : {base_acc:.1%}")
    print(f"  Fine-tuned accuracy : {ft_acc:.1%}")
    print()
    print("Note: accuracy measures format + label correctness combined.")
    print("Run with --eval-n 100 for a more stable estimate.")
    print(EXPORT_INSTRUCTIONS)


if __name__ == "__main__":
    main()
