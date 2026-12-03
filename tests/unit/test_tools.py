from datetime import date

import pytest

from app.agent.tools import TOOLS, ToolContext, ToolError, run_tool


def _ctx_with_editions(tmp_path) -> ToolContext:
    ctx = ToolContext(report_dir=tmp_path / "reports")
    ctx.add_source(
        document_id="d-old",
        title="Minimum-wages",
        edition=date(2023, 7, 1),
        is_current=False,
        page=1,
        text=(
            "The National Minimum Wage is $23.23 per hour. "
            "Casual employees also get a 25% casual loading. "
            "Contact the Fair Work Infoline."
        ),
        kind="page",
    )
    ctx.add_source(
        document_id="d-new",
        title="Minimum-wages",
        edition=date(2026, 7, 1),
        is_current=True,
        page=1,
        text=(
            "The National Minimum Wage is $26.44 per hour. "
            "Casual employees also get a 25% casual loading. "
            "Lower rates may apply to juniors and apprentices."
        ),
        kind="page",
    )
    return ctx


def test_tool_registry_has_the_five_tools():
    assert sorted(TOOLS) == [
        "calculate",
        "compare_sections",
        "create_summary_report",
        "get_page",
        "search_documents",
    ]


def test_same_passage_keeps_its_marker(tmp_path):
    ctx = _ctx_with_editions(tmp_path)
    first = ctx.sources[1]
    duplicate = ctx.add_source(
        document_id=first.document_id,
        title=first.title,
        edition=first.edition,
        is_current=first.is_current,
        page=first.page,
        text=first.text,
        kind="chunk",
    )
    assert duplicate.marker == 1
    assert len(ctx.sources) == 2


@pytest.mark.parametrize("ref", ["S2", "s2", "[S2]", "2", 2])
def test_source_refs_accept_common_spellings(tmp_path, ref):
    assert _ctx_with_editions(tmp_path).get_source(ref).marker == 2


def test_unknown_source_lists_known_ones(tmp_path):
    with pytest.raises(ToolError, match="Known sources: S1, S2"):
        _ctx_with_editions(tmp_path).get_source("S9")


def test_compare_sections_reports_changed_sentences_and_figures(tmp_path):
    ctx = _ctx_with_editions(tmp_path)

    result = run_tool("compare_sections", {"source_a": "S1", "source_b": "S2"}, ctx)

    assert result["identical"] is False
    assert result["changed"] == [
        {
            "before": "The National Minimum Wage is $23.23 per hour.",
            "after": "The National Minimum Wage is $26.44 per hour.",
        }
    ]
    assert result["only_in_a"] == ["Contact the Fair Work Infoline."]
    assert result["only_in_b"] == ["Lower rates may apply to juniors and apprentices."]
    assert result["figures_only_in_a"] == ["$23.23"]
    assert result["figures_only_in_b"] == ["$26.44"]
    assert "July 2023 edition, superseded" in result["source_a"]


def test_compare_identical_text(tmp_path):
    ctx = ToolContext(report_dir=tmp_path)
    for doc in ("a", "b"):
        ctx.add_source(
            document_id=doc, title=doc, edition=None, is_current=True,
            page=1, text="Same text. Twice.", kind="page",
        )
    assert run_tool("compare_sections", {"source_a": "S1", "source_b": "S2"}, ctx)["identical"]


def test_calculate_returns_errors_instead_of_raising(tmp_path):
    ctx = ToolContext(report_dir=tmp_path)
    assert run_tool("calculate", {"expression": "percent_change(23.23, 26.44)"}, ctx) == {
        "expression": "percent_change(23.23, 26.44)",
        "result": 13.818338,
    }
    assert "error" in run_tool("calculate", {"expression": "__import__('os')"}, ctx)


def test_report_is_written_inside_sandbox_with_sources(tmp_path):
    ctx = _ctx_with_editions(tmp_path)

    result = run_tool(
        "create_summary_report",
        {"title": "../../etc/passwd Wage change", "body_markdown": "Rose to $26.44 [S2]."},
        ctx,
    )

    written = list((tmp_path / "reports").iterdir())
    assert len(written) == 1
    assert written[0].name == result["report"]
    assert written[0].name.endswith("-etc-passwd-wage-change.md")
    content = written[0].read_text(encoding="utf-8")
    assert "## Sources" in content
    assert "[S2] Minimum-wages (July 2026 edition, current), page 1" in content
    assert result["cited_sources"] == ["S2"]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("No citations at all.", "must cite at least one source"),
        ("Made up [S7].", "unknown sources: S7"),
        ("x [S1]" * 5000, "too long"),
    ],
)
def test_report_rejects_bad_bodies(tmp_path, body, error):
    ctx = _ctx_with_editions(tmp_path)
    result = run_tool("create_summary_report", {"title": "t", "body_markdown": body}, ctx)
    assert error in result["error"]
    assert not (tmp_path / "reports").exists()


def test_report_limit_per_run(tmp_path):
    ctx = _ctx_with_editions(tmp_path)
    args = {"title": "t", "body_markdown": "x [S1]"}
    for _ in range(3):
        assert "report" in run_tool("create_summary_report", args, ctx)
    assert "At most 3" in run_tool("create_summary_report", args, ctx)["error"]


def test_run_tool_handles_unknown_tool_and_bad_json(tmp_path):
    ctx = ToolContext(report_dir=tmp_path)
    assert "Unknown tool" in run_tool("delete_everything", {}, ctx)["error"]
    assert "not valid JSON" in run_tool("calculate", None, ctx)["error"]
    assert "'expression' is required" in run_tool("calculate", {}, ctx)["error"]
