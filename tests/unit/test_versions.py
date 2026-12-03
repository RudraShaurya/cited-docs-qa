from datetime import date

from app.ingest.parse import ParsedBlock, find_last_updated
from app.ingest.pipeline import family_of


def test_family_strips_edition_suffix():
    assert family_of("Minimum-wages--2023-07") == "Minimum-wages"


def test_family_of_current_edition_is_its_own_name():
    assert family_of("Minimum-wages") == "Minimum-wages"


def test_last_updated_parsed_as_first_of_month():
    blocks = [ParsedBlock(page=1, section=None, text="Some text.\nLast updated: July 2023")]
    assert find_last_updated(blocks) == date(2023, 7, 1)


def test_last_updated_survives_line_break():
    blocks = [ParsedBlock(page=2, section=None, text="Last updated:\nFebruary\n2024")]
    assert find_last_updated(blocks) == date(2024, 2, 1)


def test_missing_last_updated_is_none():
    blocks = [ParsedBlock(page=1, section=None, text="No edition date here.")]
    assert find_last_updated(blocks) is None
