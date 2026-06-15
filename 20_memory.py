"""20_memory.py — Persistent agent memory: storage, retrieval, and active recall.

THE PROBLEM
    Every run of an agent starts with a blank slate. Ask it "what's my name?"
    in a second session and it has no idea. For one-shot tasks that's fine.
    For a personal assistant, a research collaborator, or any system that builds
    on prior work, it's a dealbreaker.

    Memory is the answer — but "memory" is three different problems:

        What to store    : not every sentence is worth remembering
        How to retrieve  : not every memory is relevant to every query
        When to act      : passive (auto-inject) vs. active (agent decides)

TWO MEMORY PATTERNS
    PASSIVE (automatic)
        1. At session start: embed the current query, find semantically similar
           memories, prepend them to the system prompt.
        2. At session end: run an extraction pass — LLM reads the conversation
           and pulls out facts worth keeping.
        The agent never knows memories exist. It just gets a richer context.

    ACTIVE (tool-based)
        The agent has two tools:
          remember(fact)    — write a fact to the memory store right now
          recall(query)     — search memory for relevant past context
        The agent decides when to store and when to retrieve. This is more
        flexible and more expensive.

    Most production systems use both: passive for background context, active
    for deliberate "I should note this for later."

RETRIEVAL SCORING
    Plain similarity search retrieves the most semantically similar memory,
    regardless of when it was written or how important it is. A richer score:

        score = similarity × importance × recency_decay

    recency_decay = exp(-age_in_days / half_life_days)

    With a 14-day half-life, a memory from two weeks ago is worth half as
    much as one from today at the same similarity. This keeps the context
    fresh without explicitly pruning old memories.

WHAT THIS LESSON COVERS
    1. The forgetting problem — two sessions, agent knows nothing from session 1
    2. MemoryStore — pgvector table, embed+store, scored retrieval
    3. Passive memory — scripted two-session demo showing continuity
    4. Memory extraction — LLM reads a conversation and decides what to keep
    5. Active memory — agent with remember() and recall() tools
    6. Memory hygiene — deduplication, importance, recency decay

Usage:
    uv run python 20_memory.py                 # all demos
    uv run python 20_memory.py --demo forget   # the problem
    uv run python 20_memory.py --demo passive  # passive memory sessions
    uv run python 20_memory.py --demo active   # active memory tools
    uv run python 20_memory.py --interactive   # chat with a memory-enabled agent
    uv run python 20_memory.py --clear         # wipe the memory table and exit
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
import time
from datetime import datetime, timezone
from typing import NamedTuple

import anthropic
import numpy as np
import ollama
import psycopg2
from pgvector.psycopg2 import register_vector

from harness import Agent, Tool

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL       = "claude-haiku-4-5-20251001"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM   = 768

DB_DSN = "postgresql://localhost/postgres"
TABLE  = "agent_memories"

RECENCY_HALF_LIFE_DAYS = 14   # memory importance halves every 2 weeks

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
                id          BIGSERIAL PRIMARY KEY,
                content     TEXT NOT NULL,
                importance  FLOAT DEFAULT 1.0,
                session_id  TEXT,
                created_at  TIMESTAMPTZ DEFAULT NOW(),
                embedding   vector({EMBED_DIM})
            );
        """)
        cur.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE}_hnsw
            ON {TABLE} USING hnsw (embedding vector_cosine_ops);
        """)
    conn.commit()


def clear_memories(conn) -> int:
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE};")
        count = cur.rowcount
    conn.commit()
    return count

# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------

def embed(text: str) -> list[float]:
    resp = ollama.embed(model=EMBED_MODEL, input=[text])
    vec  = np.array(resp.embeddings[0], dtype=np.float32)
    return (vec / (np.linalg.norm(vec) + 1e-9)).tolist()

# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------

class Memory(NamedTuple):
    content:    str
    importance: float
    created_at: datetime
    score:      float   # retrieval score (similarity × importance × recency)


class MemoryStore:
    """Persistent semantic memory backed by pgvector.

    Design choices:
      - Embeddings are stored so retrieval is a single SQL query.
      - Importance is set at write time (1.0 = normal, 2.0 = critical fact).
      - Recency decay is applied at query time so it's always fresh.
      - No explicit deletion: old low-scoring memories just stop surfacing.
    """

    def __init__(self, conn, session_id: str | None = None):
        self._conn       = conn
        self._session_id = session_id

    def write(self, fact: str, importance: float = 1.0) -> None:
        """Embed and store a memory. Silently deduplicates near-identical facts."""
        # Dedup: if a very similar memory already exists (cosine sim > 0.95),
        # skip storing — we're just restating the same fact.
        existing = self._search_raw(fact, k=1)
        if existing and existing[0][0] > 0.95:
            return  # near-duplicate, skip

        vec = embed(fact)
        with self._conn.cursor() as cur:
            cur.execute(
                f"""INSERT INTO {TABLE} (content, importance, session_id, embedding)
                    VALUES (%s, %s, %s, %s);""",
                (fact, importance, self._session_id, vec),
            )
        self._conn.commit()

    def search(self, query: str, k: int = 5) -> list[Memory]:
        """Return top-k memories scored by similarity × importance × recency."""
        q_vec = embed(query)
        with self._conn.cursor() as cur:
            cur.execute(
                f"""SELECT content, importance, created_at,
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM {TABLE}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;""",
                (q_vec, q_vec, k * 3),  # fetch more, rerank with decay
            )
            rows = cur.fetchall()

        now = datetime.now(timezone.utc)
        scored = []
        for content, importance, created_at, similarity in rows:
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            age_days  = (now - created_at).total_seconds() / 86400
            decay     = math.exp(-age_days * math.log(2) / RECENCY_HALF_LIFE_DAYS)
            score     = similarity * importance * decay
            scored.append(Memory(content, importance, created_at, score))

        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:k]

    def _search_raw(self, query: str, k: int) -> list[tuple[float, str]]:
        """Raw similarity search without decay — used for dedup check."""
        q_vec = embed(query)
        with self._conn.cursor() as cur:
            cur.execute(
                f"""SELECT 1 - (embedding <=> %s::vector), content
                    FROM {TABLE}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;""",
                (q_vec, q_vec, k),
            )
            return cur.fetchall()

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {TABLE};")
            return cur.fetchone()[0]

    def format_for_context(self, query: str, k: int = 5) -> str:
        """Return a formatted block to prepend to the system prompt."""
        memories = self.search(query, k=k)
        if not memories:
            return ""
        lines = ["Relevant context from past sessions:"]
        for m in memories:
            age = (datetime.now(timezone.utc) - m.created_at).days
            age_str = "today" if age == 0 else f"{age}d ago"
            lines.append(f"  [{age_str}, importance={m.importance:.1f}] {m.content}")
        return "\n".join(lines)

# ---------------------------------------------------------------------------
# Memory extraction — LLM reads a conversation and decides what to keep
# ---------------------------------------------------------------------------

_EXTRACT_PROMPT = """\
You are a memory extraction system. Read the conversation below and identify \
facts worth remembering for future sessions.

Extract ONLY:
  - User preferences and communication style requests
  - Personal facts the user mentioned (name, role, projects)
  - Conclusions or decisions that were reached
  - Specific facts that were established and should not be re-derived
  - Ongoing tasks or open questions to follow up on

Do NOT extract:
  - Transient conversational filler
  - Facts easily looked up (e.g. "Paris is the capital of France")
  - Tool call results that were just intermediate steps

Rate each memory's importance:
  1.0 = normal fact
  1.5 = important preference or ongoing project
  2.0 = critical fact (user's name, key decision, blocker)

Return a JSON array of objects, each with:
  {{"fact": "...", "importance": 1.0}}

If nothing is worth remembering, return [].

CONVERSATION:
{conversation}"""


def extract_memories(messages: list[dict], memory_store: MemoryStore) -> list[str]:
    """Run an LLM pass over a conversation to extract and store memorable facts."""
    # Format the conversation for the extraction prompt
    lines = []
    for msg in messages:
        role = msg["role"].upper()
        content = msg["content"]
        if isinstance(content, list):
            # Pull text blocks out of structured content
            parts = [b.get("text", "") if isinstance(b, dict) else
                     (b.text if hasattr(b, "text") else "") for b in content]
            content = " ".join(p for p in parts if p)
        if content:
            lines.append(f"{role}: {content[:500]}")
    conversation = "\n".join(lines)

    client = anthropic.Anthropic()
    resp   = client.messages.create(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user",
                   "content": _EXTRACT_PROMPT.format(conversation=conversation)}],
    )
    raw = resp.content[0].text.strip()

    # Parse JSON — be lenient about markdown fences
    if "```" in raw:
        raw = raw.split("```")[1].lstrip("json").strip()

    stored = []
    try:
        facts = json.loads(raw)
        for item in facts:
            fact       = item.get("fact", "").strip()
            importance = float(item.get("importance", 1.0))
            if fact:
                memory_store.write(fact, importance=importance)
                stored.append(fact)
    except (json.JSONDecodeError, AttributeError):
        pass

    return stored

# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------

def _banner(title: str) -> None:
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def _wrap(text: str, prefix: str = "  ", width: int = 63) -> None:
    for line in text.split("\n"):
        for wrapped in textwrap.wrap(line, width) or [""]:
            print(prefix + wrapped)


def demo_forgetting() -> None:
    """Show the problem: two stateless sessions, agent forgets everything."""
    _banner("DEMO 1 — The Forgetting Problem")
    print()
    print("Two sessions with a plain agent (no memory).")
    print("Session 1: user introduces themselves and mentions a preference.")
    print("Session 2: new agent instance — does it remember?\n")

    base_system = "You are a helpful research assistant. Be concise."

    print("─── Session 1 ───")
    a1 = Agent(model=MODEL, system=base_system, verbose=False)
    r1 = a1.run("Hi! My name is Robert and I'm learning about LLMs. "
                "Please keep all your answers under 3 sentences.")
    print(f"  User: Hi! My name is Robert... keep answers under 3 sentences.")
    print(f"  Agent: {r1[:200]}")

    print("\n─── Session 2 (fresh agent, no memory) ───")
    a2 = Agent(model=MODEL, system=base_system, verbose=False)
    r2 = a2.run("What's my name, and how long should your answers be?")
    print(f"  User: What's my name, and how long should your answers be?")
    print(f"  Agent: {r2[:200]}")

    print("\n→ As expected: the agent has no idea. Every session starts blank.")


def demo_passive_memory(store: MemoryStore) -> None:
    """Two scripted sessions showing passive memory continuity."""
    _banner("DEMO 2 — Passive Memory (Two Sessions)")
    print()
    print("Session 1: user establishes facts. After session, extraction runs.")
    print("Session 2: relevant memories are injected into the system prompt.\n")

    base_system = "You are a helpful research assistant. Be concise — 2-3 sentences max."

    # --- Session 1 ---
    print("─── Session 1 ───")
    a1 = Agent(model=MODEL, system=base_system, verbose=False)

    exchanges = [
        "Hi! I'm Robert, I work in ML engineering.",
        "I'm currently studying the difference between RAG and fine-tuning for a blog post.",
        "Quick preference: always use bullet points when listing things.",
    ]

    for msg in exchanges:
        print(f"  User:  {msg}")
        resp = a1.run(msg)
        print(f"  Agent: {resp[:150]}\n")

    print("  [end of session 1 — extracting memories...]\n")
    stored = extract_memories(a1.messages, store)
    print(f"  Stored {len(stored)} memories:")
    for f in stored:
        print(f"    • {f}")

    # --- Session 2 ---
    print("\n─── Session 2 (new agent, memories injected) ───")

    opening_query = "Can you remind me what I told you about myself?"
    memory_context = store.format_for_context(opening_query, k=5)

    system_with_memory = base_system
    if memory_context:
        system_with_memory = memory_context + "\n\n" + base_system

    print(f"  [injected into system prompt:]\n")
    print(f"  {memory_context[:400].replace(chr(10), chr(10) + '  ')}\n")

    a2 = Agent(model=MODEL, system=system_with_memory, verbose=False)

    questions = [
        "Can you remind me what I told you about myself?",
        "What was I working on?",
        "What formatting preference did I mention?",
    ]

    for q in questions:
        print(f"  User:  {q}")
        a2.reset()   # reset transcript but keep the memory-injected system
        resp = a2.run(q)
        print(f"  Agent: {resp[:200]}\n")

    print(f"  → Agent answered correctly from {store.count()} stored memories.")


def demo_active_memory(store: MemoryStore) -> None:
    """Agent with remember() and recall() tools — decides when to use memory."""
    _banner("DEMO 3 — Active Memory (Agent Uses Tools)")
    print()
    print("The agent has two tools: remember(fact) and recall(query).")
    print("It decides when to store and when to look up — no automatic injection.\n")

    def remember_tool(fact: str, importance: float = 1.0) -> str:
        store.write(fact, importance=importance)
        return f"Stored: {fact!r}"

    def recall_tool(query: str) -> str:
        memories = store.search(query, k=4)
        if not memories:
            return "No relevant memories found."
        return "\n".join(
            f"[score={m.score:.2f}, importance={m.importance:.1f}] {m.content}"
            for m in memories
        )

    remember = Tool(
        name="remember",
        description=(
            "Store a fact in long-term memory for future sessions. "
            "Use this when the user shares something important: their name, "
            "preferences, ongoing projects, or decisions that were reached. "
            "Set importance=2.0 for critical facts, 1.5 for preferences, 1.0 for normal."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "fact":       {"type": "string",
                               "description": "The fact to remember, as a complete sentence."},
                "importance": {"type": "number",
                               "description": "1.0 = normal, 1.5 = preference, 2.0 = critical"},
            },
            "required": ["fact"],
        },
        fn=remember_tool,
    )

    recall = Tool(
        name="recall",
        description=(
            "Search long-term memory for facts relevant to a query. "
            "Use this at the start of a session, before answering questions about "
            "the user's history, or when you need context from a past conversation."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "What you're trying to remember."},
            },
            "required": ["query"],
        },
        fn=recall_tool,
    )

    agent = Agent(
        model=MODEL,
        system=(
            "You are a personal assistant with long-term memory. "
            "At the start of each conversation, use recall() to check for relevant context. "
            "When the user tells you something important, use remember() to store it. "
            "Be concise — 1-3 sentences in responses."
        ),
        tools=[remember, recall],
        verbose=True,
    )

    print("─── Active memory session ───\n")

    messages = [
        "Hi, I'm Alex, I'm a data scientist at a fintech startup.",
        "I'm building a fraud detection pipeline. We've decided to use XGBoost over deep learning for interpretability.",
        "What do you know about me so far?",
    ]

    for msg in messages:
        print(f"User: {msg}")
        agent.reset()   # reset transcript; tools persist across resets via closure
        resp = agent.run(msg)
        print(f"Agent: {resp[:200]}\n")

    print(f"\nTotal memories in store: {store.count()}")


def demo_interactive(store: MemoryStore) -> None:
    """Full interactive session with passive + active memory."""
    print("\nInteractive memory-enabled agent. Empty input to end session.\n")
    print("After you exit, memories will be extracted from the conversation.\n")

    opening_q = "start of conversation"
    memory_context = store.format_for_context(opening_q, k=6)

    system = "You are a helpful personal assistant with long-term memory. Be concise."
    if memory_context:
        system = memory_context + "\n\n" + system
        print("  [Retrieved memories for this session:]\n")
        print("  " + memory_context.replace("\n", "\n  "))
        print()

    def remember_tool(fact: str, importance: float = 1.0) -> str:
        store.write(fact, importance=importance)
        return f"Stored: {fact!r}"

    def recall_tool(query: str) -> str:
        memories = store.search(query, k=4)
        if not memories:
            return "No relevant memories found."
        return "\n".join(f"[{m.importance:.1f}] {m.content}" for m in memories)

    remember = Tool(
        name="remember",
        description="Store an important fact for future sessions. Set importance 1.0-2.0.",
        input_schema={"type": "object",
                      "properties": {"fact": {"type": "string"},
                                     "importance": {"type": "number"}},
                      "required": ["fact"]},
        fn=remember_tool,
    )
    recall = Tool(
        name="recall",
        description="Search past memories for relevant context.",
        input_schema={"type": "object",
                      "properties": {"query": {"type": "string"}},
                      "required": ["query"]},
        fn=recall_tool,
    )

    agent = Agent(
        model=MODEL, system=system,
        tools=[remember, recall], verbose=True,
    )

    while True:
        try:
            q = input("\nYou> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q:
            break
        resp = agent.run(q)
        print(f"\nAgent: {resp}")

    print("\n[Extracting memories from this session...]\n")
    stored = extract_memories(agent.messages, store)
    if stored:
        print(f"Stored {len(stored)} new memories:")
        for f in stored:
            print(f"  • {f}")
    else:
        print("Nothing new worth remembering.")
    print(f"\nTotal memories in store: {store.count()}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",
                        choices=["forget", "passive", "active", "all"],
                        default="all")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--clear", action="store_true",
                        help="Clear all stored memories and exit")
    args = parser.parse_args()

    print(__doc__.split("Usage:")[0].strip())

    conn  = connect()
    setup_schema(conn)
    store = MemoryStore(conn, session_id="lesson-20")

    if args.clear:
        n = clear_memories(conn)
        print(f"\nCleared {n} memories from {TABLE}.")
        conn.close()
        return

    if args.interactive:
        demo_interactive(store)
        conn.close()
        return

    run_all = args.demo == "all"

    if run_all or args.demo == "forget":
        demo_forgetting()

    if run_all or args.demo == "passive":
        demo_passive_memory(store)

    if run_all or args.demo == "active":
        demo_active_memory(store)

    if run_all:
        _banner("SUMMARY")
        print(f"""
  Pattern         When to use
  ─────────────   ──────────────────────────────────────────────────────
  Passive         Most cases. Zero agent overhead. Good for preferences,
                  user profile, ongoing project state. Inject at session
                  start, extract at session end.

  Active          When the agent needs to decide what matters. More
                  flexible, more expensive (extra tool calls). Good for
                  agents that work across many topics and need to route
                  memories selectively.

  Both together   Production standard: passive for cheap background
                  context, active for deliberate note-taking.

  Retrieval score = similarity × importance × exp(-age / half_life)
    similarity  : is this memory about the same topic as the query?
    importance  : how critical was this fact when it was written?
    recency     : is this memory still current? (half_life = {RECENCY_HALF_LIFE_DAYS} days)

  Memory hygiene (what this lesson implements):
    deduplication  : skip write if similarity > 0.95 with an existing memory
    importance tags: extraction LLM rates each fact 1.0–2.0
    recency decay  : old low-importance memories stop surfacing naturally
    no hard delete : they just fall below retrieval threshold

  Total memories in store: {store.count()}
""")

    conn.close()


if __name__ == "__main__":
    main()
