"""13_rag.py — Retrieval-Augmented Generation (RAG) with a local Ollama model.

RAG solves a core problem: LLMs have a fixed training cutoff and limited
context windows, so they can't know about your private documents. RAG fixes
this by retrieving relevant chunks at query time and injecting them into the
prompt — the model "sees" your data without being retrained.

The pipeline has three stages:

  INDEX TIME (run once)
  ┌──────────┐    ┌─────────┐    ┌──────────────┐    ┌───────────────┐
  │ Documents │ -> │  Chunk  │ -> │    Embed     │ -> │ Vector Store  │
  └──────────┘    └─────────┘    └──────────────┘    └───────────────┘
                  split into     turn each chunk      store (embedding,
                  overlapping    into a fixed-size    chunk) pairs for
                  passages       float vector         similarity search

  QUERY TIME (run per question)
  ┌───────┐    ┌─────────┐    ┌──────────────┐    ┌────────────────┐    ┌─────┐
  │ Query │ -> │  Embed  │ -> │   Retrieve   │ -> │ Augment Prompt │ -> │ LLM │
  └───────┘    └─────────┘    └──────────────┘    └────────────────┘    └─────┘
               same model     cosine similarity    inject top-k chunks   answer
               as indexing    against vector store before the question   grounded
                                                                         in docs

Key design choices demonstrated here:
  - Embedding model vs. generation model are separate concerns. A small,
    fast embedding model (nomic-embed-text, ~274 MB) can outperform using
    a large generation model for embeddings.
  - Chunk overlap preserves context across boundaries — a sentence split
    across chunks won't silently lose meaning.
  - The vector store here is deliberately simple (in-memory numpy). In
    production you'd swap it for ChromaDB, Qdrant, pgvector, etc.
  - Prompt construction is the most important tuning knob. The template
    below tells the model to stay grounded; tweak it for your use case.

Prerequisites:
    uv run python 13_rag.py          # uses gemma3:4b for both embed + generate
    ollama pull nomic-embed-text     # optional: dedicated small embedding model
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import numpy as np
import ollama

# ---------------------------------------------------------------------------
# Configuration — swap these for your available models
# ---------------------------------------------------------------------------

# Dedicated embedding model is strongly preferred: faster, smaller, better at
# semantic similarity than a generation model doubling as an embedder.
# If you don't have it: `ollama pull nomic-embed-text`
EMBED_MODEL  = "nomic-embed-text"   # 274 MB, very fast
GEN_MODEL    = "gemma3:4b"          # generation; use any model you have

# Fallback: use the generation model for embeddings if nomic isn't available.
# The quality is lower but it works for learning.
try:
    ollama.embed(model=EMBED_MODEL, input=["test"])
except Exception:
    print(f"[warn] {EMBED_MODEL} not found — falling back to {GEN_MODEL} for embeddings")
    print(f"       For better results: ollama pull {EMBED_MODEL}\n")
    EMBED_MODEL = GEN_MODEL

# ---------------------------------------------------------------------------
# Stage 1: Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-count windows.

    Why overlap? If a relevant sentence falls on a chunk boundary, you'd lose
    it without overlap. The duplicated tokens are a small price for boundary
    safety. Typical values: size=200-500 words, overlap=10-20% of size.

    Production alternatives: sentence-aware splitters (spaCy, NLTK), markdown-
    aware splitters (for code/docs), or recursive character splitters (LangChain
    TextSplitter). Word-count is the simplest start.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Stage 2: Embedding
# ---------------------------------------------------------------------------

def embed(texts: list[str]) -> np.ndarray:
    """Call Ollama's embed endpoint and return a (N, D) float32 array.

    Ollama's /api/embed accepts a batch of strings and returns a list of
    vectors. Batching is faster than one call per chunk because it amortizes
    model load time.

    The vector dimensionality (D) depends on the model:
      nomic-embed-text : 768 dims
      mxbai-embed-large: 1024 dims
      gemma3:4b (gen)  : varies

    Dimensionality doesn't matter here — cosine similarity is scale-invariant.
    """
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return np.array(response.embeddings, dtype=np.float32)


def cosine_similarity(query_vec: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Dot product of L2-normalised vectors = cosine similarity.

    Normalising once at index time (in VectorStore.add) keeps query-time fast:
    just a matrix multiply rather than repeated norm computation.
    """
    q = query_vec / (np.linalg.norm(query_vec) + 1e-9)
    return corpus @ q   # (N,) scores in [-1, 1]


# ---------------------------------------------------------------------------
# Stage 3: Vector store (in-memory)
# ---------------------------------------------------------------------------

@dataclass
class VectorStore:
    """Minimal in-memory vector store.

    Real systems (ChromaDB, Qdrant, pgvector, Pinecone) add:
      - Persistence to disk/server
      - ANN (approximate nearest-neighbour) for millions of vectors
      - Metadata filtering ("only search docs tagged finance")
      - Hybrid search (vector + BM25 keyword) for better recall

    For learning and small corpora (<10k chunks) this is sufficient.
    """
    chunks:   list[str]       = field(default_factory=list)
    vectors:  np.ndarray | None = field(default=None)

    def add(self, chunks: list[str]) -> None:
        """Embed and store a batch of chunks."""
        print(f"  embedding {len(chunks)} chunks with {EMBED_MODEL}...")
        vecs = embed(chunks)
        # L2-normalise at index time so retrieval is just a dot product.
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / (norms + 1e-9)
        self.chunks.extend(chunks)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])

    def retrieve(self, query: str, k: int = 3) -> list[str]:
        """Return the k chunks most similar to the query."""
        q_vec = embed([query])[0]
        scores = cosine_similarity(q_vec, self.vectors)
        top_k = np.argsort(scores)[::-1][:k]
        return [self.chunks[i] for i in top_k]


# ---------------------------------------------------------------------------
# Stage 4: Augmented generation
# ---------------------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """\
You are a helpful assistant. Answer the question using ONLY the context \
provided below. If the answer is not in the context, say "I don't have \
enough information to answer that."

CONTEXT:
{context}

QUESTION: {question}
"""

def ask(store: VectorStore, question: str, k: int = 3) -> str:
    """Retrieve relevant chunks, build an augmented prompt, call the LLM."""
    chunks = store.retrieve(question, k=k)
    context = "\n\n---\n\n".join(chunks)
    prompt  = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    print(f"\n[retrieved {k} chunks, {len(context)} chars of context]")

    response = ollama.chat(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.message.content


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

SAMPLE_DOCS = [
    # Document 1: fictional company policy
    """\
    Acme Corp Remote Work Policy (updated 2025-01-15)

    All employees may work remotely up to 3 days per week. The remaining 2 days
    must be spent in the office. Exceptions require written approval from the
    employee's direct manager and HR. Employees must be reachable during core
    hours of 10am–3pm in their local timezone.

    Home office equipment: Acme provides a one-time stipend of $800 for home
    office equipment for permanent employees after 90 days of employment.
    Contractors are not eligible for the stipend. Equipment purchased with the
    stipend remains company property.

    Internet reimbursement: Employees receive $50/month toward their home
    internet bill. Submit receipts through the Expensify portal by the last
    day of each month.
    """,

    # Document 2: fictional product changelog
    """\
    WidgetPro v3.2 Release Notes (2025-03-10)

    Breaking changes:
      - The /api/v1/widget endpoint has been removed. Migrate to /api/v2/widget.
        The v2 endpoint requires an `Authorization: Bearer <token>` header.
      - The `color` field is now required. Previously it defaulted to "blue".

    New features:
      - Dark mode support added to the dashboard.
      - Bulk export: up to 10,000 widgets can now be exported as CSV in a
        single request. Previously the limit was 500.
      - Webhook retry logic: failed webhook deliveries are retried up to 5 times
        with exponential backoff (1s, 2s, 4s, 8s, 16s).

    Bug fixes:
      - Fixed a crash when widget names contained emoji.
      - Fixed incorrect timezone handling for users in UTC-12.
    """,
]


def main() -> None:
    print("=== RAG Demo ===\n")
    print(f"  embed model : {EMBED_MODEL}")
    print(f"  gen model   : {GEN_MODEL}\n")

    # --- Index ---
    store = VectorStore()
    for i, doc in enumerate(SAMPLE_DOCS):
        chunks = chunk_text(doc, size=100, overlap=20)
        print(f"doc {i+1}: {len(chunks)} chunks")
        store.add(chunks)

    print(f"\nIndex ready: {len(store.chunks)} total chunks\n")
    print("=" * 60)

    # --- Query ---
    questions = [
        "How many days per week can employees work from home?",
        "What is the home office equipment stipend amount?",
        "What changed in the API in WidgetPro v3.2?",
        "How does webhook retry work?",
        "What is the capital of France?",   # not in docs — model should say so
    ]

    for q in questions:
        print(f"\nQ: {q}")
        answer = ask(store, q)
        # Wrap for readability
        print("A:", textwrap.fill(answer, width=70, subsequent_indent="   "))
        print("-" * 60)


if __name__ == "__main__":
    main()
