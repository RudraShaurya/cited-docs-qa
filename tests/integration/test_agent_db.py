import pytest
from fastapi.testclient import TestClient

import app.api as api_module
from app.agent.loop import run_agent
from app.ingest.pipeline import ingest_file
from app.llm.base import AssistantTurn, FakeLLM, ScriptedToolLLM, ToolCall
from app.retrieval.embed import backfill_missing_embeddings
from tests.integration.fixtures import make_pdf


@pytest.fixture
def wages_corpus(clean_db, tmp_path):
    for name, text in [
        (
            "Wages--2023-07.pdf",
            "The national minimum wage is $23.23 per hour.\nLast updated: July 2023",
        ),
        ("Wages.pdf", "The national minimum wage is $26.44 per hour.\nLast updated: July 2026"),
    ]:
        ingest_file(make_pdf(tmp_path / name, [text]))
    backfill_missing_embeddings()


def _search_then(answer: str) -> ScriptedToolLLM:
    return ScriptedToolLLM(
        [
            AssistantTurn(
                text="",
                tool_calls=[
                    ToolCall(id="s", name="search_documents", arguments={"query": "minimum wage"})
                ],
            ),
            AssistantTurn(text=answer),
        ]
    )


def test_answer_citing_retrieved_source_is_accepted(wages_corpus, tmp_path):
    result = run_agent(
        "What is the minimum wage?", _search_then("It is $26.44 [S1]."), report_dir=tmp_path
    )

    assert not result.refused
    assert result.answer == "It is $26.44 [S1]."
    assert [(c.marker, c.title, c.edition, c.is_current) for c in result.citations] == [
        (1, "Wages", "2026-07", True)
    ]
    assert result.invalid_citations == []


def test_fabricated_marker_is_dropped_but_valid_one_kept(wages_corpus, tmp_path):
    result = run_agent(
        "q", _search_then("It is $26.44 [S1], up from before [S7]."), report_dir=tmp_path
    )

    assert not result.refused
    assert [c.marker for c in result.citations] == [1]
    assert result.invalid_citations == [7]


def test_agent_endpoint_returns_trace_and_citations(wages_corpus, monkeypatch):
    monkeypatch.setattr(api_module, "get_llm_client", lambda: _search_then("It is $26.44 [S1]."))
    with TestClient(api_module.app) as client:
        response = client.post("/agent", json={"question": "What is the minimum wage?"})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"][0]["edition"] == "2026-07"
    assert [t["name"] for t in body["trace"]] == ["search_documents"]
    assert body["trace"][0]["result"]["results"][0]["source"] == "S1"
    assert body["stopped_reason"] == "answered"


def test_agent_endpoint_rejects_provider_without_tool_calling(clean_db, monkeypatch):
    monkeypatch.setattr(api_module, "get_llm_client", lambda: FakeLLM())
    with TestClient(api_module.app) as client:
        response = client.post("/agent", json={"question": "q"})

    assert response.status_code == 503
    assert "does not support tool calling" in response.json()["detail"]
