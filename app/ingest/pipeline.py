import argparse
import hashlib
import sys
from pathlib import Path

from app.config import settings
from app.db import get_pool, run_migrations
from app.ingest.chunk import chunk_document
from app.ingest.parse import find_last_updated, parse_document
from app.retrieval.embed import backfill_missing_embeddings

SUPPORTED_SUFFIXES = {".pdf", ".docx"}

# Older editions are stored as "<family>--<YYYY-MM>.pdf", e.g.
# "Minimum-wages--2023-07.pdf" is an earlier edition of "Minimum-wages.pdf".
EDITION_SEPARATOR = "--"

# A document is current unless another edition in its family is newer. An
# undated edition counts as older than any dated one.
_REFRESH_CURRENT = """
    UPDATE documents d
    SET is_current = NOT EXISTS (
        SELECT 1 FROM documents o
        WHERE o.family = d.family AND o.id <> d.id
          AND (o.last_updated > d.last_updated
               OR (d.last_updated IS NULL AND o.last_updated IS NOT NULL))
    )
    WHERE d.family = %s
"""


def family_of(name: str) -> str:
    return name.split(EDITION_SEPARATOR, 1)[0]


def _insert_pages(conn, doc_id, blocks) -> None:
    for block in blocks:
        if block.page is not None:
            conn.execute(
                "INSERT INTO pages (document_id, page, text) VALUES (%s, %s, %s)",
                (doc_id, block.page, block.text),
            )


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def ingest_file(path: Path, title: str | None = None) -> dict:
    """Parse, chunk and store one file. Returns a summary dict.

    Skips (and reports) files whose sha256 is already in `documents`,
    so re-running ingestion over the same folder is a no-op for them.
    """
    digest = sha256_of(path)
    pool = get_pool()

    with pool.connection() as conn:
        existing = conn.execute(
            """
            SELECT d.id, d.family, d.last_updated,
                   EXISTS (SELECT 1 FROM pages p WHERE p.document_id = d.id)
            FROM documents d WHERE d.sha256 = %s
            """,
            (digest,),
        ).fetchone()
        if existing:
            doc_id, family, last_updated, has_pages = existing
            if last_updated is None or not has_pages:
                # Ingested before editions/pages were stored; fill them in now.
                blocks = parse_document(path)
                if last_updated is None and (found := find_last_updated(blocks)):
                    conn.execute(
                        "UPDATE documents SET last_updated = %s WHERE id = %s", (found, doc_id)
                    )
                    conn.execute(_REFRESH_CURRENT, (family,))
                if not has_pages:
                    _insert_pages(conn, doc_id, blocks)
                conn.commit()
            return {"file": path.name, "status": "skipped", "chunks": 0}

        blocks = parse_document(path)
        chunks = chunk_document(
            blocks,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )

        family = family_of(title or path.stem)
        doc_id = conn.execute(
            """
            INSERT INTO documents (title, source_url, licence, sha256, family, last_updated)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (family, None, None, digest, family, find_last_updated(blocks)),
        ).fetchone()[0]

        for c in chunks:
            conn.execute(
                """
                INSERT INTO chunks (document_id, chunk_index, page, section, text)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (doc_id, c.chunk_index, c.page, c.section, c.text),
            )

        _insert_pages(conn, doc_id, blocks)
        conn.execute(_REFRESH_CURRENT, (family,))
        conn.commit()
        return {"file": path.name, "status": "ingested", "chunks": len(chunks)}


def ingest_directory(directory: Path) -> None:
    run_migrations()

    files = sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        print(f"No supported files (.pdf, .docx) found under {directory}")
        return

    ingested = skipped = 0
    total_chunks = 0

    for path in files:
        result = ingest_file(path)
        if result["status"] == "ingested":
            ingested += 1
            total_chunks += result["chunks"]
            print(f"  ingested  {result['file']}  ({result['chunks']} chunks)")
        else:
            skipped += 1
            print(f"  skipped   {result['file']}  (already ingested)")

    embedded = backfill_missing_embeddings()
    print(f"  embedded  {embedded} chunk(s)")

    print(
        f"\nDone. {ingested} file(s) ingested ({total_chunks} chunks), "
        f"{skipped} skipped, {len(files)} total."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF/DOCX files into the document store.")
    parser.add_argument("directory", type=Path, help="Directory to scan for .pdf/.docx files")
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"Not a directory: {args.directory}", file=sys.stderr)
        sys.exit(1)

    ingest_directory(args.directory)


if __name__ == "__main__":
    main()
