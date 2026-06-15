"""16_squad_rag.py — Hybrid RAG + eval on SQuAD (Wikipedia history/science).

Why SQuAD after SciFact?
  Different corpora expose different retrieval dynamics. SciFact showed
  vector search dominating because its queries are scientific paraphrases.
  SQuAD has:
    - 48 Wikipedia articles (history, science, geography)
    - Natural conversational questions ("Who invented X?", "When did Y happen?")
    - Specific proper nouns, dates, and numbers — lexical signals BM25 excels at

  Hypothesis: BM25 and hybrid should close the gap on SQuAD because
  exact-term matching matters more for "What year did the Normans invade
  England?" than for "Does MDSC expansion drive myelodysplasia?".

Ground truth in SQuAD:
  Each question was written about a specific paragraph. That paragraph is
  the "relevant document." Retrieval succeeds when we surface it.

  Comparison with SciFact results:
    SciFact  vector=0.738  bm25=0.615  hybrid=0.722   (Recall@5)
    SQuAD    [see below — prediction: hybrid wins or ties vector]

Usage:
    uv run python 16_squad_rag.py           # index + eval 500 questions
    uv run python 16_squad_rag.py --all     # eval all 10k questions (slower)
    uv run python 16_squad_rag.py --interactive
"""

from __future__ import annotations

import argparse
import json
import hashlib
import random
import textwrap
from pathlib import Path

import numpy as np
import ollama
import psycopg2
from pgvector.psycopg2 import register_vector
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

EMBED_MODEL = "nomic-embed-text"
GEN_MODEL   = "gemma3:4b"

DB_DSN  = "postgresql://localhost/postgres"
TABLE   = "squad_paragraphs"
EMBED_DIM = 768

SQUAD_PATH  = Path("/tmp/squad_dev.json")
EMBED_BATCH = 64
RRF_K       = 60
FETCH       = 50
EVAL_SAMPLE = 500   # questions to use for retrieval eval (use --all for 10k)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_squad() -> tuple[list[dict], list[dict]]:
    """Return (paragraphs, questions).

    paragraphs: [{para_id, article, text}]
    questions:  [{qid, question, para_id}]
    """
    data = json.loads(SQUAD_PATH.read_text())

    paragraphs, questions = [], []
    for article in data["data"]:
        title = article["title"]
        for p_idx, para in enumerate(article["paragraphs"]):
            # stable ID: deterministic hash of the text (paragraphs repeat
            # rarely in SQuAD but this guards against duplicates)
            para_id = hashlib.md5(para["context"].encode()).hexdigest()[:12]
            paragraphs.append({
                "para_id": para_id,
                "article": title,
                "text":    para["context"],
            })
            for qa in para["qas"]:
                if not qa.get("is_impossible", False):
                    questions.append({
                        "qid":      qa["id"],
                        "question": qa["question"],
                        "para_id":  para_id,
                    })

    # Deduplicate paragraphs (same text appears under multiple questions)
    seen, unique_paras = set(), []
    for p in paragraphs:
        if p["para_id"] not in seen:
            seen.add(p["para_id"])
            unique_paras.append(p)

    return unique_paras, questions

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def connect() -> psycopg2.extensions.connection:
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    return conn


def setup_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id        BIGSERIAL PRIMARY KEY,
                para_id   TEXT NOT NULL UNIQUE,
                article   TEXT NOT NULL,
                para_text TEXT NOT NULL,
                embedding vector({EMBED_DIM})
            );
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE}_hnsw
            ON {TABLE} USING hnsw (embedding vector_cosine_ops);
        """)
    conn.commit()


def indexed_count(conn) -> int:
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE};")
        return cur.fetchone()[0]


def build_index(conn, paragraphs: list[dict]) -> None:
    existing = indexed_count(conn)
    if existing > 0:
        print(f"Index already populated ({existing:,} paragraphs). Skipping embedding.")
        return

    total = len(paragraphs)
    print(f"Embedding {total:,} paragraphs in batches of {EMBED_BATCH}...")

    for i in range(0, total, EMBED_BATCH):
        batch = paragraphs[i : i + EMBED_BATCH]
        texts = [p["text"] for p in batch]
        resp  = ollama.embed(model=EMBED_MODEL, input=texts)
        vecs  = np.array(resp.embeddings, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs  = vecs / (norms + 1e-9)

        with conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {TABLE} (para_id, article, para_text, embedding)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (para_id) DO NOTHING;""",
                [(p["para_id"], p["article"], p["text"], vec.tolist())
                 for p, vec in zip(batch, vecs)],
            )
        conn.commit()

        pct = min(i + EMBED_BATCH, total) / total * 100
        print(f"  {min(i + EMBED_BATCH, total):,}/{total:,} ({pct:.0f}%)",
              end="\r", flush=True)

    print(f"\nDone. {indexed_count(conn):,} paragraphs in DB.")

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def embed_query(text: str) -> list[float]:
    resp = ollama.embed(model=EMBED_MODEL, input=[text])
    vec  = np.array(resp.embeddings[0], dtype=np.float32)
    return (vec / (np.linalg.norm(vec) + 1e-9)).tolist()


def vector_search(conn, query: str, k: int) -> list[tuple[float, str, str]]:
    """(score, para_id, text)"""
    q_vec = embed_query(query)
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT para_id, para_text,
                       1 - (embedding <=> %s::vector) AS score
                FROM {TABLE}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;""",
            (q_vec, q_vec, k),
        )
        return [(r[2], r[0], r[1]) for r in cur.fetchall()]


class BM25Index:
    def __init__(self, conn):
        with conn.cursor() as cur:
            cur.execute(f"SELECT para_id, para_text FROM {TABLE} ORDER BY id;")
            rows = cur.fetchall()
        self._para_ids = [r[0] for r in rows]
        self._texts    = [r[1] for r in rows]
        self._bm25     = BM25Okapi([t.lower().split() for t in self._texts])

    def search(self, query: str, k: int) -> list[tuple[float, str, str]]:
        scores = self._bm25.get_scores(query.lower().split())
        top_k  = np.argsort(scores)[::-1][:k]
        return [(scores[i], self._para_ids[i], self._texts[i]) for i in top_k]


def hybrid_search(
    vec_results:  list[tuple],
    bm25_results: list[tuple],
    k: int,
) -> list[tuple[float, str, str]]:
    rrf: dict[str, float] = {}
    items: dict[str, tuple] = {}

    for rank, item in enumerate(vec_results):
        pid = item[1]
        rrf[pid]   = rrf.get(pid, 0) + 1 / (RRF_K + rank + 1)
        items[pid] = item

    for rank, item in enumerate(bm25_results):
        pid = item[1]
        rrf[pid]   = rrf.get(pid, 0) + 1 / (RRF_K + rank + 1)
        items[pid] = item

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
    return [(score, pid, items[pid][2]) for pid, score in ranked]

# ---------------------------------------------------------------------------
# Retrieval metrics (same as 15_eval.py)
# ---------------------------------------------------------------------------

def recall_at_k(retrieved_ids: list[str], relevant_id: str, k: int) -> float:
    return 1.0 if relevant_id in retrieved_ids[:k] else 0.0


def mrr_at_k(retrieved_ids: list[str], relevant_id: str, k: int) -> float:
    for i, pid in enumerate(retrieved_ids[:k]):
        if pid == relevant_id:
            return 1.0 / (i + 1)
    return 0.0

# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

def run_eval(conn, bm25: BM25Index, questions: list[dict], k_values=(5, 10)) -> None:
    print(f"\n{'='*65}")
    print(f"RETRIEVAL EVALUATION — SQuAD ({len(questions)} questions)")
    print(f"{'='*65}")
    print(f"Corpus: {indexed_count(conn):,} paragraphs from 48 Wikipedia articles")
    print()

    metric_names = [f"Recall@{k}" for k in k_values] + [f"MRR@{k_values[-1]}"]
    scores: dict[str, dict[str, list[float]]] = {
        m: {n: [] for n in metric_names} for m in ("vector", "bm25", "hybrid")
    }

    for i, q in enumerate(questions, 1):
        question   = q["question"]
        relevant   = q["para_id"]

        vec_r   = vector_search(conn, question, FETCH)
        bm25_r  = bm25.search(question, FETCH)
        hyb_r   = hybrid_search(vec_r, bm25_r, FETCH)

        vec_ids  = [r[1] for r in vec_r]
        bm25_ids = [r[1] for r in bm25_r]
        hyb_ids  = [r[1] for r in hyb_r]

        for method, ids in [("vector", vec_ids), ("bm25", bm25_ids), ("hybrid", hyb_ids)]:
            for k in k_values:
                scores[method][f"Recall@{k}"].append(recall_at_k(ids, relevant, k))
            scores[method][f"MRR@{k_values[-1]}"].append(mrr_at_k(ids, relevant, k_values[-1]))

        if i % 100 == 0:
            print(f"  {i}/{len(questions)}...", flush=True)

    # Print comparison table
    col_w = 12
    print(f"\n{'Method':<10}", end="")
    for name in metric_names:
        print(f"{name:>{col_w}}", end="")
    print()
    print("-" * (10 + col_w * len(metric_names)))

    for method in ("vector", "bm25", "hybrid"):
        print(f"{method:<10}", end="")
        for name in metric_names:
            print(f"{np.mean(scores[method][name]):>{col_w}.4f}", end="")
        print()

    print()
    print("SciFact reference  (Recall@5): vector=0.738  bm25=0.615  hybrid=0.722")
    print(f"SQuAD              (Recall@5): "
          f"vector={np.mean(scores['vector']['Recall@5']):.3f}  "
          f"bm25={np.mean(scores['bm25']['Recall@5']):.3f}  "
          f"hybrid={np.mean(scores['hybrid']['Recall@5']):.3f}")

# ---------------------------------------------------------------------------
# Interactive
# ---------------------------------------------------------------------------

RAG_PROMPT = """\
Answer the question using ONLY the context below. Be concise and direct.

CONTEXT:
{context}

QUESTION: {question}"""


def interactive(conn, bm25: BM25Index) -> None:
    print("\nInteractive mode — Ctrl-C or empty input to exit.\n")
    while True:
        try:
            q = input("Question> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q:
            break

        vec_r  = vector_search(conn, q, FETCH)
        bm25_r = bm25.search(q, FETCH)
        hyb_r  = hybrid_search(vec_r, bm25_r, 5)

        context = "\n\n---\n\n".join(r[2] for r in hyb_r)
        prompt  = RAG_PROMPT.format(context=context, question=q)
        resp    = ollama.chat(model=GEN_MODEL,
                              messages=[{"role": "user", "content": prompt}])

        print(f"\n[top sources: {', '.join(set(r[1][:8] for r in hyb_r[:3]))}]")
        for line in textwrap.wrap(resp.message.content, 70):
            print(" ", line)
        print()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true",
                        help="Eval all 10k questions instead of 500")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    paragraphs, questions = load_squad()
    print(f"SQuAD dev: {len(paragraphs):,} unique paragraphs, "
          f"{len(questions):,} questions across "
          f"{len(set(p['article'] for p in paragraphs))} articles")

    conn = connect()
    setup_schema(conn)
    build_index(conn, paragraphs)

    print("Loading BM25 index...", end=" ", flush=True)
    bm25 = BM25Index(conn)
    print(f"{len(bm25._texts):,} paragraphs.")

    n = len(questions) if args.all else EVAL_SAMPLE
    sample = random.Random(42).sample(questions, min(n, len(questions)))
    run_eval(conn, bm25, sample)

    if args.interactive:
        interactive(conn, bm25)

    conn.close()


if __name__ == "__main__":
    main()
