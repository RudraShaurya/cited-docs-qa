import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pymupdf as fitz
from docx import Document as DocxDocument

HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
HEADING_STYLE_RE = re.compile(r"^Heading\s*\d*$", re.IGNORECASE)
LAST_UPDATED_RE = re.compile(r"Last updated:?\s*([A-Z][a-z]+)\s+(\d{4})")
# Lines whose tops are within this many points are treated as one row.
ROW_TOLERANCE_PT = 3


@dataclass
class ParsedBlock:
    page: int | None
    section: str | None
    text: str


def _dehyphenate(text: str) -> str:
    return HYPHEN_BREAK_RE.sub(r"\1\2", text)


def _strip_repeated_lines(pages: list[str]) -> list[str]:
    """Drop lines that repeat verbatim across most pages (headers/footers)."""
    if len(pages) < 3:
        return pages

    line_counts: dict[str, int] = {}
    per_page_lines = [p.splitlines() for p in pages]
    for lines in per_page_lines:
        for line in {line.strip() for line in lines if line.strip()}:
            line_counts[line] = line_counts.get(line, 0) + 1

    threshold = max(3, int(len(pages) * 0.6))
    repeated = {line for line, count in line_counts.items() if count >= threshold}

    cleaned_pages = []
    for lines in per_page_lines:
        kept = [line for line in lines if line.strip() not in repeated]
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def _center_in(bbox, rect) -> bool:
    return rect.contains(fitz.Point((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))


def _table_text(table, words) -> str:
    """One line per table row, cells joined by " | ", each cell's words in visual order."""
    lines = []
    for row in table.rows:
        cells, seen = [], set()
        for cell in row.cells:
            # Merged cells repeat the same box across columns; read each once.
            if cell is None or tuple(cell) in seen:
                continue
            seen.add(tuple(cell))
            rect = fitz.Rect(cell)
            inside = sorted(
                (w for w in words if _center_in(w[:4], rect)), key=lambda w: (round(w[3]), w[0])
            )
            if text := " ".join(w[4] for w in inside):
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _page_text(page) -> str:
    """Page text in visual reading order, with tables rendered row by row.

    Plain get_text() follows the PDF's internal order, which inside table
    cells can be scrambled ("At least / 5 years / 4 years but less than /
    8 weeks"). Sorting the whole page by position instead would interleave
    side-by-side columns. So: tables are detected and written one row per
    line; for everything else, keep PyMuPDF's block order and sort each
    block's lines top-to-bottom, joining lines on the same row left-to-right.
    """
    words = page.get_text("words")
    tables = [(fitz.Rect(t.bbox), _table_text(t, words)) for t in page.find_tables().tables]
    emitted: set[int] = set()

    out = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # 0 = text; skip images
            continue
        table_index = next(
            (i for i, (rect, _) in enumerate(tables) if _center_in(block["bbox"], rect)), None
        )
        if table_index is not None:
            # Replace the table's raw blocks with its rows, at the first one's position.
            if table_index not in emitted:
                emitted.add(table_index)
                out.append(tables[table_index][1])
            continue
        lines = []
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((line["bbox"][1], line["bbox"][0], text))
        lines.sort()

        rows: list[list[tuple[float, str]]] = []
        row_y: float | None = None
        for y, x, text in lines:
            if row_y is not None and abs(y - row_y) <= ROW_TOLERANCE_PT:
                rows[-1].append((x, text))
            else:
                rows.append([(x, text)])
                row_y = y
        out.append("\n".join(" ".join(t for _, t in sorted(row)) for row in rows))
    return "\n".join(out)


def parse_pdf(path: Path) -> list[ParsedBlock]:
    doc = fitz.open(path)
    try:
        raw_pages = [_page_text(page) for page in doc]
    finally:
        doc.close()

    cleaned_pages = _strip_repeated_lines(raw_pages)

    blocks = []
    for page_number, text in enumerate(cleaned_pages, start=1):
        text = _dehyphenate(text).strip()
        if text:
            blocks.append(ParsedBlock(page=page_number, section=None, text=text))
    return blocks


def parse_docx(path: Path) -> list[ParsedBlock]:
    doc = DocxDocument(path)

    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    buffer: list[str] = []

    def flush():
        if buffer:
            text = "\n".join(buffer).strip()
            if text:
                blocks.append(ParsedBlock(page=None, section=current_section, text=text))
            buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if HEADING_STYLE_RE.match(para.style.name or ""):
            flush()
            current_section = text
            continue
        buffer.append(text)

    flush()
    return blocks


def find_last_updated(blocks: list[ParsedBlock]) -> date | None:
    """Edition date from a "Last updated: <Month> <Year>" line, as the 1st of that month."""
    text = re.sub(r"\s+", " ", " ".join(b.text for b in blocks))
    match = LAST_UPDATED_RE.search(text)
    if not match:
        return None
    try:
        return datetime.strptime(f"{match.group(1)} {match.group(2)}", "%B %Y").date()
    except ValueError:
        return None


def parse_document(path: Path) -> list[ParsedBlock]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix == ".docx":
        return parse_docx(path)
    raise ValueError(f"Unsupported file type: {suffix}")
