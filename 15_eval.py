"""15_eval.py — Evaluating RAG: retrieval metrics + LLM-as-judge.

Two fundamentally different kinds of evaluation, both necessary:

  PART 1 — RETRIEVAL EVALUATION (objective, ground-truth-based)
    SciFact's 300 test queries have labeled relevant documents.
    We measure how often each retriever surfaces them.

    Recall@k  — fraction of relevant docs found in the top-k results.
                 This is the most important RAG metric: if the right
                 document isn't retrieved, the LLM cannot answer correctly
                 no matter how good it is.

    MRR@k     — Mean Reciprocal Rank: average of 1/rank_of_first_hit.
                 Rewards finding the right doc early. A hit at rank 1
                 scores 1.0; rank 5 scores 0.2; miss scores 0.

    NDCG@k    — Normalized Discounted Cumulative Gain. Accounts for
                 graded relevance (queries with multiple relevant docs).
                 Most complete single metric; important when k > 1 is
                 relevant.

  PART 2 — GENERATION EVALUATION (LLM-as-judge)
    Ground truth doesn't exist for open-ended answers, so we use a model
    to judge the model. This is the standard production pattern.

    Faithfulness — does every claim in the answer trace to the context?
                   Score 1 = hallucination, 5 = perfectly grounded.
                   This is the #1 failure mode in RAG.

    Relevance    — does the answer actually address the question?
                   Score 1 = off-topic, 5 = directly answers.

  KEY DESIGN CHOICES FOR RELIABLE LLM JUDGES:
    1. Rubric with anchors, not just "rate 1-5". Anchors reduce variance.
    2. Chain-of-thought before the score. Prevents snap judgments.
    3. Judge model different from answer model when possible (avoids
       self-serving bias — models tend to rate their own outputs higher).

Usage:
    uv run python 15_eval.py               # full retrieval eval + 20 judge samples
    uv run python 15_eval.py --judge-n 5   # fewer judge samples (faster)
    uv run python 15_eval.py --no-judge    # retrieval metrics only
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import ollama
import psycopg2
from pgvector.psycopg2 import register_vector
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Config (mirrors 14_hybrid_rag.py)
# ---------------------------------------------------------------------------

EMBED_MODEL = "nomic-embed-text"
GEN_MODEL   = "gemma3:4b"
JUDGE_MODEL = "gemma3:4b"   # swap for larger model (e.g. qwen3.6:27b) for
                             # better judge reliability — bigger is better here

DB_DSN  = "postgresql://localhost/postgres"
TABLE   = "scifact_chunks"
DATA_DIR = Path.home() / ".llmharness" / "scifact"

RRF_K   = 60
FETCH   = 50   # candidates per ranker before RRF/dedup

# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def load_ground_truth() -> tuple[dict[str, str], dict[str, set[str]]]:
    """Load SciFact test queries and qrels.

    Returns:
        queries: {query_id -> query_text}
        qrels:   {query_id -> set of relevant corpus doc_ids}
    """
    queries: dict[str, str] = {}
    with open(DATA_DIR / "queries.jsonl") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]

    qrels: dict[str, set[str]] = {}
    with open(DATA_DIR / "qrels" / "test.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])

    # Only keep queries that appear in both
    test_qids = set(queries) & set(qrels)
    return (
        {qid: queries[qid] for qid in test_qids},
        {qid: qrels[qid]   for qid in test_qids},
    )

# ---------------------------------------------------------------------------
# Search (returns doc_id so metrics can compare against qrels)
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str]) -> np.ndarray:
    resp = ollama.embed(model=EMBED_MODEL, input=texts)
    vecs = np.array(resp.embeddings, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / (norms + 1e-9)


def vector_search(conn, query: str, k: int) -> list[tuple[float, str, str]]:
    """Return (score, doc_id, chunk_text) for top-k chunks by cosine sim."""
    q_vec = embed_texts([query])[0].tolist()
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT doc_id, chunk_text,
                       1 - (embedding <=> %s::vector) AS score
                FROM {TABLE}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;""",
            (q_vec, q_vec, k),
        )
        return [(row[2], row[0], row[1]) for row in cur.fetchall()]
        # (score, doc_id, text)


class BM25Index:
    def __init__(self, conn):
        with conn.cursor() as cur:
            cur.execute(f"SELECT id, doc_id, chunk_text FROM {TABLE} ORDER BY id;")
            rows = cur.fetchall()
        self._doc_ids = [r[1] for r in rows]
        self._texts   = [r[2] for r in rows]
        self._bm25    = BM25Okapi([t.lower().split() for t in self._texts])

    def search(self, query: str, k: int) -> list[tuple[float, str, str]]:
        scores = self._bm25.get_scores(query.lower().split())
        top_k  = np.argsort(scores)[::-1][:k]
        return [(scores[i], self._doc_ids[i], self._texts[i]) for i in top_k]


def dedup_docs(results: list[tuple[float, str, str]], k: int) -> list[str]:
    """Deduplicate results to unique doc_ids, preserving rank order."""
    seen, doc_ids = set(), []
    for _, doc_id, _ in results:
        if doc_id not in seen:
            seen.add(doc_id)
            doc_ids.append(doc_id)
            if len(doc_ids) >= k:
                break
    return doc_ids


def hybrid_doc_ids(
    vec_results: list[tuple],
    bm25_results: list[tuple],
    k: int,
) -> list[str]:
    """RRF over chunk-level results, then dedup to doc_ids."""
    rrf: dict[str, float] = {}
    id_to_docid: dict[str, str] = {}

    # Build a fake chunk key from (doc_id, text[:20]) — good enough for dedup
    def key(item): return (item[1], item[2][:20])

    for rank, item in enumerate(vec_results):
        k_ = key(item)
        rrf[k_]         = rrf.get(k_, 0) + 1 / (RRF_K + rank + 1)
        id_to_docid[k_] = item[1]

    for rank, item in enumerate(bm25_results):
        k_ = key(item)
        rrf[k_]         = rrf.get(k_, 0) + 1 / (RRF_K + rank + 1)
        id_to_docid[k_] = item[1]

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
    results = [(0.0, id_to_docid[k_], "") for k_, _ in ranked]
    return dedup_docs(results, k)

# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / np.log2(i + 2)
        for i, doc_id in enumerate(retrieved[:k])
        if doc_id in relevant
    )
    ideal_dcg = sum(
        1.0 / np.log2(i + 2)
        for i in range(min(len(relevant), k))
    )
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0

# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------

FAITHFULNESS_PROMPT = """\
You are an impartial judge evaluating whether an AI answer is FAITHFUL to its source context — meaning every claim in the answer can be traced back to the provided context, with no hallucinated or invented information.

RUBRIC:
1 — Answer makes claims directly contradicted by or absent from the context
2 — Answer mostly faithful but contains at least one unsupported inference
3 — Answer is faithful but omits important nuance or is vague
4 — Answer is faithful and reasonably detailed
5 — Answer is perfectly faithful; every claim is traceable to the context

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
{answer}

Think step by step: identify specific claims in the answer and check each against the context. Then give your score.

End your response with exactly one line in this format:
SCORE: <number>"""

RELEVANCE_PROMPT = """\
You are an impartial judge evaluating whether an AI answer is RELEVANT — meaning it directly addresses what was asked.

RUBRIC:
1 — Answer does not address the question at all
2 — Answer touches the topic but misses the core question
3 — Answer partially addresses the question
4 — Answer addresses the question with minor gaps
5 — Answer directly and completely addresses the question

QUESTION:
{question}

ANSWER:
{answer}

Think step by step, then end your response with exactly one line:
SCORE: <number>"""


def judge(prompt: str) -> tuple[int, str]:
    """Call JUDGE_MODEL with prompt, parse 'SCORE: N' from the response."""
    resp = ollama.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.message.content
    match = re.search(r"SCORE:\s*([1-5])", text)
    score = int(match.group(1)) if match else -1
    return score, text


RAG_PROMPT = """\
You are a biomedical research assistant. Answer using ONLY the context below. \
If the answer isn't there, say so.

CONTEXT:
{context}

QUESTION: {question}"""


def generate_answer(conn, bm25: BM25Index, question: str, k: int = 5) -> tuple[str, str]:
    """Return (answer, context_text) for the question."""
    vec  = vector_search(conn, question, FETCH)
    bm25r = bm25.search(question, FETCH)

    # Use the hybrid doc_ids to find which chunks to include
    doc_ids = set(hybrid_doc_ids(vec, bm25r, k))

    # Pull the actual text from the hybrid-ordered results
    seen_docs, chunks = set(), []
    rrf: dict[str, float] = {}
    all_items: dict[str, tuple] = {}

    for rank, item in enumerate(vec):
        key = item[1]
        rrf[key]      = rrf.get(key, 0) + 1 / (RRF_K + rank + 1)
        all_items[key] = item
    for rank, item in enumerate(bm25r):
        key = item[1]
        rrf[key]      = rrf.get(key, 0) + 1 / (RRF_K + rank + 1)
        all_items[key] = item

    for doc_id, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True):
        if doc_id not in seen_docs and doc_id in doc_ids:
            seen_docs.add(doc_id)
            chunks.append(all_items[doc_id][2])   # chunk_text

    context = "\n\n---\n\n".join(chunks)
    prompt  = RAG_PROMPT.format(context=context, question=question)
    resp    = ollama.chat(model=GEN_MODEL, messages=[{"role": "user", "content": prompt}])
    return resp.message.content, context

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_retrieval_eval(conn, bm25: BM25Index, queries, qrels, k_values=(5, 10)):
    print(f"\n{'='*65}")
    print(f"PART 1 — RETRIEVAL EVALUATION  ({len(queries)} test queries)")
    print(f"{'='*65}")

    methods = {"vector": [], "bm25": [], "hybrid": []}
    metric_names = [f"Recall@{k}" for k in k_values] + \
                   [f"MRR@{k_values[-1]}"] + \
                   [f"NDCG@{k_values[-1]}"]

    scores: dict[str, dict[str, list[float]]] = {
        m: {n: [] for n in metric_names} for m in methods
    }

    for i, (qid, question) in enumerate(queries.items(), 1):
        relevant = qrels[qid]

        vec_raw  = vector_search(conn, question, FETCH)
        bm25_raw = bm25.search(question, FETCH)

        vec_docs    = dedup_docs(vec_raw, k_values[-1])
        bm25_docs   = dedup_docs(bm25_raw, k_values[-1])
        hybrid_docs = hybrid_doc_ids(vec_raw, bm25_raw, k_values[-1])

        for method, docs in [("vector", vec_docs), ("bm25", bm25_docs), ("hybrid", hybrid_docs)]:
            for k in k_values:
                scores[method][f"Recall@{k}"].append(recall_at_k(docs, relevant, k))
            scores[method][f"MRR@{k_values[-1]}"].append(mrr_at_k(docs, relevant, k_values[-1]))
            scores[method][f"NDCG@{k_values[-1]}"].append(ndcg_at_k(docs, relevant, k_values[-1]))

        if i % 50 == 0:
            print(f"  {i}/{len(queries)} queries evaluated...", flush=True)

    # Print results table
    col_w = 12
    print(f"\n{'Method':<10}", end="")
    for name in metric_names:
        print(f"{name:>{col_w}}", end="")
    print()
    print("-" * (10 + col_w * len(metric_names)))

    for method in methods:
        print(f"{method:<10}", end="")
        for name in metric_names:
            avg = np.mean(scores[method][name])
            print(f"{avg:>{col_w}.4f}", end="")
        print()

    print(f"\nKey insight: Recall@{k_values[0]} is the most RAG-critical metric.")
    print("If the right doc isn't in the top-k, the LLM can't answer correctly.")


def run_judge_eval(conn, bm25: BM25Index, queries, qrels, n: int):
    print(f"\n{'='*65}")
    print(f"PART 2 — GENERATION EVALUATION  (LLM-as-judge, {n} samples)")
    print(f"{'='*65}")
    print(f"  judge model: {JUDGE_MODEL}  |  answer model: {GEN_MODEL}\n")

    # Sample n queries that have exactly 1 relevant doc (cleanest for judging)
    sample_qids = [
        qid for qid, rel in qrels.items() if len(rel) == 1
    ][:n]

    faith_scores, rel_scores = [], []

    for i, qid in enumerate(sample_qids, 1):
        question = queries[qid]
        answer, context = generate_answer(conn, bm25, question)

        f_score, f_reasoning = judge(
            FAITHFULNESS_PROMPT.format(
                context=context[:3000],   # cap context for judge prompt length
                question=question,
                answer=answer,
            )
        )
        r_score, _ = judge(
            RELEVANCE_PROMPT.format(question=question, answer=answer)
        )

        faith_scores.append(f_score)
        rel_scores.append(r_score)

        print(f"[{i}/{n}] Q: {question[:70]}")
        print(f"        Faithfulness={f_score}/5  Relevance={r_score}/5")
        # Show reasoning excerpt for the first few
        if i <= 3:
            lines = [l for l in f_reasoning.strip().splitlines() if l.strip()]
            print(f"        Judge reasoning: {lines[0][:100]}")
        print()

    valid_f = [s for s in faith_scores if s > 0]
    valid_r = [s for s in rel_scores   if s > 0]
    print(f"Aggregate ({n} samples):")
    print(f"  Mean Faithfulness : {np.mean(valid_f):.2f}/5  (σ={np.std(valid_f):.2f})")
    print(f"  Mean Relevance    : {np.mean(valid_r):.2f}/5  (σ={np.std(valid_r):.2f})")
    print()
    print("Note: LLM judge scores are noisy. Variance across runs is normal.")
    print(f"For production: use a stronger judge model (e.g. qwen3.6:27b instead of {JUDGE_MODEL}),")
    print("run each sample through 3 judge calls and average, or use human spot-checks.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-n", type=int, default=20,
                        help="Number of samples for LLM-as-judge eval (default: 20)")
    parser.add_argument("--no-judge", action="store_true",
                        help="Skip generation eval, run retrieval metrics only")
    args = parser.parse_args()

    queries, qrels = load_ground_truth()
    print(f"Ground truth: {len(queries)} test queries, "
          f"{sum(len(v) for v in qrels.values())} relevance judgments")

    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)

    print("Loading BM25 index from DB...", end=" ", flush=True)
    bm25 = BM25Index(conn)
    print(f"{len(bm25._texts):,} chunks loaded.")

    run_retrieval_eval(conn, bm25, queries, qrels)

    if not args.no_judge:
        run_judge_eval(conn, bm25, queries, qrels, n=args.judge_n)

    conn.close()


if __name__ == "__main__":
    main()
