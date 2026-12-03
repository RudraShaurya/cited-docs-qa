from app.db import get_pool

_SELECT = """
    SELECT
        c.id, c.document_id, c.page, c.section, c.text,
        d.title, d.source_url, d.last_updated, d.is_current,
        ts_rank_cd(c.tsv, websearch_to_tsquery('english', %(q)s)) AS rank
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.tsv @@ websearch_to_tsquery('english', %(q)s)
      AND (d.is_current OR %(include_history)s)
    ORDER BY rank DESC
    LIMIT %(k)s
"""


def keyword_search(question: str, k: int = 20, include_history: bool = False) -> list[dict]:
    pool = get_pool()
    with pool.connection() as conn:
        rows = conn.execute(
            _SELECT, {"q": question, "k": k, "include_history": include_history}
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
            "rank": float(r[9]),
        }
        for r in rows
    ]
