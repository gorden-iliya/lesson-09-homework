"""
pgvector-backed retrieval for the MCP server — a drop-in for rag.py.

rag.py is NOT modified. This module extends it: it reuses rag.py's embedding
call, KB folder and constants, and only swaps WHERE the vectors live — from an
in-memory FAISS index to a table in the Postgres + pgvector container from
Lesson 7 (docker compose up -d --wait, in this folder or Lesson 7's).

Same public API as rag.py (warm_index, search_kb), so server.py runs unchanged:
launch it with  python server_pg.py  instead of  python server.py.
"""

import os

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

# Reuse, don't copy: the embedding call, KB path and constants come from rag.py.
from rag import EMBED_DIM, KB_DIR, TOP_K, embed_text

PG_DSN = os.environ.get("PG_DSN", "postgresql://novaops:novaops@localhost:5433/novaops")
TABLE = "it_kb"   # its own table: Lesson 7's `chunks` table is never touched


def _conn() -> psycopg.Connection:
    try:
        conn = psycopg.connect(PG_DSN, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as exc:
        raise SystemExit(
            f"Can't reach Postgres at {PG_DSN.split('@')[-1]}: {exc}\n"
            "Start it with:  docker compose up -d --wait"
        )
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def warm_index() -> int:
    """Create the table + HNSW index if needed, embed any KB article not stored yet.
    Idempotent: a restart re-embeds nothing. Returns the article count."""
    conn = _conn()
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} "
        f"(article text PRIMARY KEY, body text NOT NULL, embedding vector({EMBED_DIM}))"
    )
    conn.execute(f"CREATE INDEX IF NOT EXISTS {TABLE}_hnsw ON {TABLE} USING hnsw (embedding vector_cosine_ops)")
    have = {r[0] for r in conn.execute(f"SELECT article FROM {TABLE}")}
    for p in sorted(KB_DIR.glob("*.md")):
        if p.stem not in have:
            text = p.read_text(encoding="utf-8")
            conn.execute(f"INSERT INTO {TABLE} VALUES (%s, %s, %s)", (p.stem, text, Vector(embed_text(text))))
    return conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]


def search_kb(query: str, k: int = TOP_K) -> list[dict]:
    """Top-k KB articles by cosine similarity (1 - cosine distance), best first."""
    q = Vector(embed_text(query))
    rows = _conn().execute(
        f"SELECT article, 1 - (embedding <=> %s), body FROM {TABLE} ORDER BY embedding <=> %s LIMIT %s",
        (q, q, k),
    ).fetchall()
    return [{"article": a, "score": round(float(s), 3), "text": t} for a, s, t in rows]
