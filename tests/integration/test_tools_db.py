from app.agent.tools import ToolContext, run_tool
from app.ingest.pipeline import ingest_file
from app.retrieval.embed import backfill_missing_embeddings
from tests.integration.fixtures import make_pdf


def _ingest_two_editions(tmp_path):
    ingest_file(
        make_pdf(
            tmp_path / "Wages--2023-07.pdf",
            [
                "The national minimum wage is $23.23 per hour.",
                "Page two of the old edition.\nLast updated: July 2023",
            ],
        )
    )
    ingest_file(
        make_pdf(
            tmp_path / "Wages.pdf",
            [
                "The national minimum wage is $26.44 per hour.",
                "Page two of the new edition.\nLast updated: July 2026",
            ],
        )
    )
    backfill_missing_embeddings()


def test_search_registers_sources_and_respects_history(clean_db, tmp_path):
    _ingest_two_editions(tmp_path)
    ctx = ToolContext(report_dir=tmp_path)

    current = run_tool("search_documents", {"query": "national minimum wage"}, ctx)
    assert current["results"]
    assert {r["edition"] for r in current["results"]} == {"2026-07"}

    history = run_tool(
        "search_documents", {"query": "national minimum wage", "include_history": True}, ctx
    )
    assert {r["edition"] for r in history["results"]} == {"2023-07", "2026-07"}
    # Every result is citable, and re-found passages keep their earlier marker.
    assert all(r["source"].startswith("S") for r in history["results"])
    assert len(ctx.sources) == len({(s.document_id, s.page, s.text) for s in ctx.sources.values()})


def test_get_page_defaults_to_current_edition(clean_db, tmp_path):
    _ingest_two_editions(tmp_path)
    ctx = ToolContext(report_dir=tmp_path)

    page = run_tool("get_page", {"document": "wages", "page": 1}, ctx)

    assert page["edition"] == "2026-07"
    assert page["current"] is True
    assert "$26.44" in page["text"]
    assert page["source"] == "S1"


def test_get_page_fetches_named_edition(clean_db, tmp_path):
    _ingest_two_editions(tmp_path)
    ctx = ToolContext(report_dir=tmp_path)

    page = run_tool("get_page", {"document": "Wages", "page": 1, "edition": "2023-07"}, ctx)

    assert page["current"] is False
    assert "$23.23" in page["text"]


def test_get_page_accepts_a_source_id(clean_db, tmp_path):
    _ingest_two_editions(tmp_path)
    ctx = ToolContext(report_dir=tmp_path)
    found = run_tool(
        "search_documents", {"query": "national minimum wage", "include_history": True}, ctx
    )
    old = next(r for r in found["results"] if r["edition"] == "2023-07")

    page = run_tool("get_page", {"document": old["source"], "page": 2}, ctx)

    # Resolves to the same document and edition as the cited source.
    assert page["document"] == "Wages"
    assert page["edition"] == "2023-07"
    assert "old edition" in page["text"]
    assert "Unknown source" in run_tool("get_page", {"document": "S99", "page": 1}, ctx)["error"]


def test_get_page_errors_are_actionable(clean_db, tmp_path):
    _ingest_two_editions(tmp_path)
    ctx = ToolContext(report_dir=tmp_path)

    assert "No document named" in run_tool("get_page", {"document": "Nope", "page": 1}, ctx)[
        "error"
    ]
    assert "pages 1 to 2" in run_tool("get_page", {"document": "Wages", "page": 9}, ctx)["error"]
    assert "Available: 2026-07, 2023-07" in run_tool(
        "get_page", {"document": "Wages", "page": 1, "edition": "2019-01"}, ctx
    )["error"]


def test_compare_two_editions_end_to_end(clean_db, tmp_path):
    _ingest_two_editions(tmp_path)
    ctx = ToolContext(report_dir=tmp_path)
    run_tool("get_page", {"document": "Wages", "page": 1, "edition": "2023-07"}, ctx)
    run_tool("get_page", {"document": "Wages", "page": 1}, ctx)

    diff = run_tool("compare_sections", {"source_a": "S1", "source_b": "S2"}, ctx)

    assert diff["figures_only_in_a"] == ["$23.23"]
    assert diff["figures_only_in_b"] == ["$26.44"]
