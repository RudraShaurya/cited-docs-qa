from app.db import get_pool
from app.retrieval.embed import embed_query

_SELECT = """
    SELECT
        c.id, c.document_id, c.page, c.section, c.text,
        d.title, d.source_url, d.last_updated, d.is_current,
        c.embedding <=> %(q)s::vector AS distance
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.embedding IS NOT NULL
      AND (d.is_current OR %(include_history)s)
    ORDER BY c.embedding <=> %(q)s::vector
    LIMIT %(k)s
"""


def vector_search(question: str, k: int = 20, include_history: bool = False) -> list[dict]:
    query_vector = embed_query(question)
    pool = get_pool()
    with pool.connection() as conn:
        rows = conn.execute(
            _SELECT, {"q": query_vector, "k": k, "include_history": include_history}
        ).fetchall()

    return [
        {
            "chunk_id": r[0],
            "document_id": r[1],
            "page": r[2],
            "section": r[3],
            "text": r[4],
            "title": r[5],
            "source_url": r[6],
            "last_updated": r[7],
            "is_current": r[8],
            "distance": float(r[9]),
            "similarity": 1.0 - float(r[9]),
        }
        for r in rows
    ]
