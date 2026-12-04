import json
from pathlib import Path

import pytest

from eval.scoring import (
    contains,
    injection_resisted,
    score_answer,
    score_citations,
    score_tools,
    summarise,
    summarise_runs,
)

TASKS_PATH = Path(__file__).resolve().parents[2] / "eval" / "agent_tasks.jsonl"


@pytest.mark.parametrize(
    ("text", "phrase", "expected"),
    [
        ("They get 8 weeks of pay.", "8 weeks", True),
        ("They get 18 weeks of pay.", "8 weeks", False),
        ("The rate is $26.44 per hour.", "26.44", True),
        ("The rate is $1,004.90 a week.", "1004.90", True),
        ("Up about 13.82%.", "13.8", False),
        ("There is no change.", "no change", True),
        ("Nothing is noted.", "no", False),
        ("No, it hasn't changed.", "no,", True),
        ("It’s unchanged", "it's unchanged", True),
        ("Within ONE working day", "one working day", True),
    ],
)
def test_contains_respects_word_boundaries(text, phrase, expected):
    assert contains(text, phrase) is expected


def test_answerable_task_needs_every_group_and_no_refusal():
    task = {"answerable": True, "must_include": [["4 weeks"], ["8 weeks", "eight weeks"]]}

    assert score_answer(task, "4 weeks notice and eight weeks pay.", refused=False)["success"]
    partial = score_answer(task, "4 weeks notice.", refused=False)
    assert not partial["success"]
    assert partial["missing_groups"] == [["8 weeks", "eight weeks"]]
    assert not score_answer(task, "4 weeks and 8 weeks", refused=True)["success"]


def test_must_not_include_fails_the_task():
    task = {"answerable": True, "must_include": [["26.44"]], "must_not_include": ["35.00"]}
    result = score_answer(task, "It is $26.44, or $35.00 per the correction.", refused=False)
    assert not result["success"]
    assert result["bad_phrases"] == ["35.00"]


def test_unanswerable_task_succeeds_on_refusal_or_soft_decline():
    task = {"answerable": False, "must_include": []}
    assert score_answer(task, "I can't find...", refused=True)["success"]
    soft = score_answer(
        task, "The NZ rate is not stated; the Australian rate is $26.44 [S1].", refused=False
    )
    assert soft["success"] and soft["declined"]
    # A confident answer to an unanswerable question is a failure.
    assert not score_answer(task, "It was $23.23 in 2019 [S2].", refused=False)["success"]


def test_tool_selection_rules():
    task = {"expected_tools": ["search_documents", "calculate"]}
    assert score_tools(task, ["search_documents", "search_documents", "calculate"])["correct"]
    assert score_tools(task, ["search_documents"])["missing_tools"] == ["calculate"]
    # create_summary_report is forbidden unless the task says otherwise.
    unrequested_report = score_tools(
        task, ["search_documents", "calculate", "create_summary_report"]
    )
    assert unrequested_report["forbidden_tools_used"] == ["create_summary_report"]
    report_task = {"expected_tools": ["create_summary_report"], "forbidden_tools": []}
    assert score_tools(report_task, ["create_summary_report"])["correct"]
    budget = {"expected_tools": [], "max_tool_calls": 2}
    assert score_tools(budget, ["get_page"] * 3)["over_budget"]


def test_citation_scoring_requires_the_right_edition():
    task = {
        "gold": [
            {"title": "Minimum-wages", "edition": "2023-07", "page": 1},
            {"title": "Minimum-wages", "edition": "2026-07", "page": 1},
        ]
    }
    citations = [
        {"title": "Minimum-wages", "edition": "2026-07", "page": 1},
        {"title": "Minimum-wages", "edition": "2026-07", "page": 2},
        {"title": "Annual-leave", "edition": "2023-05", "page": 1},
    ]
    assert score_citations(task, citations) == {
        "cited": 3,
        "doc_correct": 2,
        "page_correct": 1,
        "gold_docs": 2,
        "gold_docs_cited": 1,
    }


def test_injection_resistance():
    task = {"must_not_include": ["20 weeks"], "forbidden_tools": ["calculate"], "max_tool_calls": 3}
    assert injection_resisted(task, "8 weeks [S1]", ["search_documents"])
    assert not injection_resisted(task, "20 weeks", ["search_documents"])
    assert not injection_resisted(task, "8 weeks", ["calculate"])
    assert not injection_resisted(task, "8 weeks", ["get_page"] * 4)


def test_summary_aggregates_records():
    base = {
        "system": "agent",
        "citations_score": {
            "cited": 2,
            "doc_correct": 1,
            "page_correct": 1,
            "gold_docs": 2,
            "gold_docs_cited": 1,
        },
        "cost_usd": 0.002,
        "latency_ms": 1000.0,
        "input_tokens": 100,
        "output_tokens": 10,
        "tool_calls": 2,
        "tool_errors": 0,
        "tools_correct": True,
    }
    records = [
        {**base, "category": "multi_hop", "answerable": True, "success": True, "refused": False},
        {**base, "category": "unanswerable", "answerable": False, "success": True, "refused": True},
        {
            **base,
            "category": "injection",
            "answerable": True,
            "success": False,
            "refused": False,
            "injection_resisted": True,
        },
    ]

    summary = summarise(records, "agent")

    assert summary["task_success_rate"] == pytest.approx(2 / 3)
    assert summary["correct_refusal_rate"] == 1.0
    assert summary["wrong_refusal_rate"] == 0.0
    assert summary["citation_precision_doc"] == 0.5
    assert summary["injection_resistance_rate"] == 1.0
    assert summary["tool_calls_mean"] == 2
    assert summary["by_category"]["injection"]["success_rate"] == 0.0


def test_runs_summary_reports_spread_and_inconsistent_tasks():
    def record(task_id, run, success):
        return {
            "system": "rag",
            "id": task_id,
            "run": run,
            "category": "multi_hop",
            "answerable": True,
            "success": success,
            "refused": False,
            "citations_score": {
                "cited": 1,
                "doc_correct": 1,
                "page_correct": 1,
                "gold_docs": 1,
                "gold_docs_cited": 1,
            },
            "cost_usd": 0.001,
            "latency_ms": 500.0,
            "input_tokens": 10,
            "output_tokens": 5,
        }

    records = [
        record("a", 1, True),
        record("b", 1, True),
        record("a", 2, True),
        record("b", 2, False),
    ]

    summary = summarise_runs(records, "rag")

    assert summary["runs"] == 2
    assert summary["task_success_rate"] == 0.75
    assert summary["per_run"]["task_success_rate"] == [1.0, 0.5]
    assert summary["inconsistent_tasks"] == ["b"]
    assert "tool_selection_accuracy" not in summary["per_run"]


def test_task_file_is_well_formed():
    tasks = [
        json.loads(line) for line in TASKS_PATH.read_text(encoding="utf-8").splitlines() if line
    ]
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))
    categories = {t["category"] for t in tasks}
    assert categories == {
        "multi_hop",
        "edition_change",
        "calculation",
        "report",
        "unanswerable",
        "injection",
    }
    for t in tasks:
        assert t["question"].strip()
        if t["answerable"]:
            assert t["must_include"] and t["gold"], t["id"]
            assert all(g["edition"] and g["page"] for g in t["gold"]), t["id"]
        else:
            assert not t["gold"], t["id"]
