"""14_hybrid_rag.py — Stateful hybrid RAG: pgvector + BM25 + RRF on SciFact.

Builds on 13_rag.py with three concrete upgrades:

  STATEFUL INDEX
    Embeddings and chunks live in PostgreSQL. Subsequent runs skip embedding
    and go straight to querying — no re-computation on restart.

  HYBRID SEARCH (BM25 + vector → RRF)
    Vector search captures semantic similarity (paraphrases, synonyms).
    BM25 captures lexical precision (rare terms, exact names, acronyms).
    Neither alone is best; combining them with Reciprocal Rank Fusion (RRF)
    reliably outperforms either in isolation on most retrieval benchmarks.

  REAL SPECIALTY CORPUS — SciFact (BEIR)
    5,183 biomedical paper abstracts. Claims like "MDSC expansion drives MDS"
    stress-test both retrieval modes: vector search for conceptual matches,
    BM25 for protein names and exact acronyms.

Architecture:

    PostgreSQL (pgvector)          Python
    ┌──────────────────────┐       ┌──────────────────────┐
    │  scifact_chunks      │       │  BM25Okapi           │
    │  ├ id                │ ─load─│  (rank-bm25, in-mem) │
    │  ├ doc_id            │       └──────────────────────┘
    │  ├ title             │             │
    │  ├ chunk_text        │             │ scores
    │  └ embedding vector  │             ▼
    │    (HNSW index)      │       RRF fusion → top-k chunks
    └──────────────────────┘             │
                                         ▼
                                   Ollama (gemma3:4b)
                                   augmented prompt → answer

RRF formula:  score(d) = Σ_i  1 / (k + rank_i(d))   (k=60 by convention)
Intuition: a document ranked 1st in both lists scores ≈2/61 ≈ 0.033, while
one ranked 1st in only one list scores ≈1/61 ≈ 0.016. Agreement is rewarded;
outliers from a single ranker are discounted.

Usage:
    # First run: downloads SciFact, embeds 5k abstracts (~3 min)
    uv run python 14_hybrid_rag.py

    # Subsequent runs: DB already populated, jumps straight to queries (<5s)
    uv run python 14_hybrid_rag.py

    # Interactive mode (last arg):
    uv run python 14_hybrid_rag.py --interactive
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import textwrap
import urllib.request
import zipfile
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
EMBED_DIM   = 768

DB_DSN      = "postgresql://localhost/postgres"
TABLE       = "scifact_chunks"

CORPUS_URL  = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATA_DIR    = Path.home() / ".llmharness" / "scifact"

CHUNK_WORDS   = 200
CHUNK_OVERLAP = 40
EMBED_BATCH   = 64    # abstracts per ollama call
RRF_K         = 60    # standard RRF constant

# ---------------------------------------------------------------------------
# Corpus download
# ---------------------------------------------------------------------------

def ensure_corpus() -> Path:
    corpus_path = DATA_DIR / "corpus.jsonl"
    if corpus_path.exists():
        return corpus_path

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SciFact corpus → {DATA_DIR} ...", flush=True)
    with urllib.request.urlopen(CORPUS_URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            if name.startswith("scifact/"):
                target = DATA_DIR / Path(name).relative_to("scifact")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not name.endswith("/"):
                    target.write_bytes(zf.read(name))
    print(f"Extracted {len(list(DATA_DIR.rglob('*')))} files.")
    return corpus_path


def load_corpus(path: Path) -> list[dict]:
    docs = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            docs.append({"id": d["_id"], "title": d["title"], "text": d["text"]})
    return docs

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_doc(doc: dict, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[tuple[int, str]]:
    """Return (chunk_idx, text) pairs. Title is prepended to chunk 0."""
    full_text = doc["title"] + ". " + doc["text"]
    words = full_text.split()
    chunks, start, idx = [], 0, 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append((idx, " ".join(words[start:end])))
        if end == len(words):
            break
        start += size - overlap
        idx   += 1
    return chunks

# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str]) -> np.ndarray:
    resp = ollama.embed(model=EMBED_MODEL, input=texts)
    vecs = np.array(resp.embeddings, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / (norms + 1e-9)

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def connect() -> psycopg2.extensions.connection:
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)   # teach psycopg2 to send/receive vector columns
    return conn


def setup_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id         BIGSERIAL PRIMARY KEY,
                doc_id     TEXT NOT NULL,
                title      TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                chunk_idx  INTEGER NOT NULL,
                embedding  vector({EMBED_DIM}),
                UNIQUE (doc_id, chunk_idx)
            );
        """)
        # HNSW: better recall than IVFFlat, no training phase required
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE}_hnsw
            ON {TABLE} USING hnsw (embedding vector_cosine_ops);
        """)
    conn.commit()


def indexed_count(conn) -> int:
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {TABLE};")
        return cur.fetchone()[0]


def insert_chunks(conn, rows: list[tuple]) -> None:
    """Bulk-insert (doc_id, title, chunk_text, chunk_idx, embedding)."""
    with conn.cursor() as cur:
        cur.executemany(
            f"""INSERT INTO {TABLE} (doc_id, title, chunk_text, chunk_idx, embedding)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (doc_id, chunk_idx) DO NOTHING;""",
            rows,
        )
    conn.commit()

# ---------------------------------------------------------------------------
# Index (stateful — skips if DB already populated)
# ---------------------------------------------------------------------------

def build_index(conn, docs: list[dict]) -> None:
    existing = indexed_count(conn)
    if existing > 0:
        print(f"Index already populated ({existing:,} chunks). Skipping embedding.")
        return

    print(f"Indexing {len(docs):,} documents in batches of {EMBED_BATCH}...")

    # Flatten all chunks first, then embed in batches
    all_chunks: list[tuple] = []   # (doc_id, title, chunk_text, chunk_idx)
    for doc in docs:
        for idx, text in chunk_doc(doc):
            all_chunks.append((doc["id"], doc["title"], text, idx))

    total = len(all_chunks)
    print(f"  {total:,} total chunks to embed.")

    for batch_start in range(0, total, EMBED_BATCH):
        batch = all_chunks[batch_start : batch_start + EMBED_BATCH]
        texts = [c[2] for c in batch]
        vecs  = embed_texts(texts)

        rows = [
            (c[0], c[1], c[2], c[3], vec.tolist())
            for c, vec in zip(batch, vecs)
        ]
        insert_chunks(conn, rows)

        pct = min(batch_start + EMBED_BATCH, total) / total * 100
        print(f"  {min(batch_start + EMBED_BATCH, total):,}/{total:,} ({pct:.0f}%)",
              end="\r", flush=True)

    print(f"\nDone. {indexed_count(conn):,} chunks in DB.")

# ---------------------------------------------------------------------------
# BM25 (in-memory, loaded from DB at startup)
# ---------------------------------------------------------------------------

class BM25Index:
    """Wraps rank-bm25 with DB-backed corpus loading."""

    def __init__(self, conn):
        print("Loading BM25 corpus from DB...", end=" ", flush=True)
        with conn.cursor() as cur:
            cur.execute(f"SELECT id, chunk_text FROM {TABLE} ORDER BY id;")
            rows = cur.fetchall()
        self._ids   = [r[0] for r in rows]
        self._texts = [r[1] for r in rows]
        tokenized = [t.lower().split() for t in self._texts]
        self._bm25 = BM25Okapi(tokenized)
        print(f"{len(self._ids):,} chunks indexed.")

    def search(self, query: str, k: int) -> list[tuple[float, int, str]]:
        """Return (score, db_row_id, chunk_text) sorted descending."""
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_k  = np.argsort(scores)[::-1][:k]
        return [(scores[i], self._ids[i], self._texts[i]) for i in top_k]

# ---------------------------------------------------------------------------
# Search functions
# ---------------------------------------------------------------------------

def vector_search(conn, query: str, k: int) -> list[tuple[float, int, str]]:
    """Cosine similarity via pgvector HNSW index."""
    q_vec = embed_texts([query])[0].tolist()
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT id, chunk_text,
                       1 - (embedding <=> %s::vector) AS score
                FROM {TABLE}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;""",
            (q_vec, q_vec, k),
        )
        return [(row[2], row[0], row[1]) for row in cur.fetchall()]


def rrf_fuse(
    vector_results: list[tuple[float, int, str]],
    bm25_results:   list[tuple[float, int, str]],
    k: int = RRF_K,
    top_n: int = 5,
) -> list[tuple[float, int, str]]:
    """Reciprocal Rank Fusion over two ranked lists.

    RRF is robust to score-scale differences between retrieval methods —
    it only cares about rank, not raw score values. That's why you can
    combine a cosine similarity (0-1) with a BM25 score (0-∞) without
    any normalisation.
    """
    rrf_scores: dict[int, float]   = {}
    id_to_text:  dict[int, str]    = {}

    for rank, (_, row_id, text) in enumerate(vector_results):
        rrf_scores[row_id] = rrf_scores.get(row_id, 0) + 1 / (k + rank + 1)
        id_to_text[row_id] = text

    for rank, (_, row_id, text) in enumerate(bm25_results):
        rrf_scores[row_id] = rrf_scores.get(row_id, 0) + 1 / (k + rank + 1)
        id_to_text[row_id] = text

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(score, row_id, id_to_text[row_id]) for row_id, score in ranked]

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

RAG_PROMPT = """\
You are a biomedical research assistant. Answer the question using ONLY the \
context below. If the answer isn't in the context, say so explicitly.

CONTEXT:
{context}

QUESTION: {question}
"""

def generate(chunks: list[tuple], question: str) -> str:
    context = "\n\n---\n\n".join(c[2] for c in chunks)
    prompt  = RAG_PROMPT.format(context=context, question=question)
    resp    = ollama.chat(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.message.content

# ---------------------------------------------------------------------------
# Demo / interactive loop
# ---------------------------------------------------------------------------

DEMO_QUERIES = [
    # Tests lexical precision (BM25 should win — exact acronym)
    "What is the role of MDSC in myelodysplastic syndromes?",
    # Tests semantic understanding (vector should win — paraphrase)
    "How does premature birth affect brain development?",
    # Tests hybrid advantage (needs both term match AND context)
    "Does S100A9 interact with CD33 to suppress hematopoiesis?",
    # Failure-mode test — not in corpus
    "What is the GDP of France in 2023?",
]


def run_query(conn, bm25: BM25Index, question: str, k: int = 5) -> None:
    FETCH = k * 4   # fetch more candidates for RRF to rerank

    vec_results    = vector_search(conn, question, FETCH)
    bm25_results   = bm25.search(question, FETCH)
    hybrid_results = rrf_fuse(vec_results, bm25_results, top_n=k)

    print(f"\n{'='*65}")
    print(f"Q: {question}")
    print(f"{'='*65}")

    print("\n[Vector top-3]")
    for score, _, text in vec_results[:3]:
        print(f"  {score:.3f}  {text[:120].replace(chr(10),' ')}...")

    print("\n[BM25 top-3]")
    for score, _, text in bm25_results[:3]:
        print(f"  {score:6.2f}  {text[:120].replace(chr(10),' ')}...")

    print("\n[Hybrid (RRF) top-3]")
    for score, _, text in hybrid_results[:3]:
        print(f"  {score:.4f}  {text[:120].replace(chr(10),' ')}...")

    print("\n[Answer]")
    answer = generate(hybrid_results[:k], question)
    for line in textwrap.wrap(answer, 70):
        print(" ", line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true",
                        help="Enter interactive query loop after demo")
    args = parser.parse_args()

    # --- setup ---
    corpus_path = ensure_corpus()
    docs = load_corpus(corpus_path)
    print(f"Corpus: {len(docs):,} documents")

    conn = connect()
    setup_schema(conn)
    build_index(conn, docs)

    bm25 = BM25Index(conn)

    # --- demo queries ---
    for q in DEMO_QUERIES:
        run_query(conn, bm25, q)

    # --- interactive ---
    if args.interactive:
        print("\n\nEntering interactive mode. Ctrl-C or empty input to exit.\n")
        while True:
            try:
                q = input("Query> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                break
            run_query(conn, bm25, q)

    conn.close()


if __name__ == "__main__":
    main()
