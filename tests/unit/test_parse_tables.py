from pathlib import Path

from app.ingest.parse import parse_pdf

NES_PDF = (
    Path(__file__).resolve().parents[2] / "data/raw/Notice-of-termination-and-redundancy-pay.pdf"
)


def test_redundancy_table_rows_read_in_order():
    """The NES redundancy table's cells used to come out scrambled
    ("At least / 5 years / 4 years but less than / 8 weeks"), which made the
    model pick the wrong row. Each row must now read as one line."""
    text = "\n".join(block.text for block in parse_pdf(NES_PDF))

    assert "At least 4 years but less than 5 years | 8 weeks" in text
    assert "At least 1 year but less than 2 years | 4 weeks" in text
    assert "More than 3 years – 5 years | 3 weeks" in text
