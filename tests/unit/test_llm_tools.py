from types import SimpleNamespace

import pytest

from app.llm.base import AssistantTurn, ScriptedToolLLM, ToolCall, ToolSpec
from app.llm.openai_client import OpenAIClient

SEARCH = ToolSpec(
    name="search_documents",
    description="Search the documents.",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
)


class _FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.kwargs: dict | None = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _fake_openai(message, prompt_tokens=11, completion_tokens=7):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )
    completions = _FakeCompletions(response)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def _tool_call(id_, name, arguments):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=arguments))


def test_chat_parses_tool_calls_and_usage():
    message = SimpleNamespace(
        content=None,
        tool_calls=[_tool_call("call_1", "search_documents", '{"query": "annual leave"}')],
    )
    client, _ = _fake_openai(message)

    turn = OpenAIClient(model="dep", client=client).chat("sys", [], [SEARCH])

    assert turn.text == ""
    assert turn.tool_calls == [
        ToolCall(
            id="call_1",
            name="search_documents",
            arguments={"query": "annual leave"},
            raw_arguments='{"query": "annual leave"}',
        )
    ]
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (11, 7)


def test_invalid_json_arguments_become_none_but_keep_raw_text():
    message = SimpleNamespace(content=None, tool_calls=[_tool_call("c", "calculate", "{oops")])
    client, _ = _fake_openai(message)

    turn = OpenAIClient(model="dep", client=client).chat("sys", [], [SEARCH])

    assert turn.tool_calls[0].arguments is None
    assert turn.tool_calls[0].raw_arguments == "{oops"


def test_history_is_translated_to_openai_format():
    client, completions = _fake_openai(SimpleNamespace(content="Done [S1]", tool_calls=None))
    call = ToolCall(id="call_1", name="search_documents", arguments={"query": "x"})
    history = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "name": "search_documents", "content": "r"},
    ]

    turn = OpenAIClient(model="dep", client=client).chat("sys", history, [SEARCH])

    sent = completions.kwargs["messages"]
    assert sent[0] == {"role": "system", "content": "sys"}
    assert sent[1] == {"role": "user", "content": "question"}
    assert sent[2]["tool_calls"][0]["function"] == {
        "name": "search_documents",
        "arguments": '{"query": "x"}',
    }
    assert sent[2]["content"] is None
    assert sent[3] == {"role": "tool", "tool_call_id": "call_1", "content": "r"}
    assert completions.kwargs["tools"][0]["function"]["name"] == "search_documents"
    assert completions.kwargs["model"] == "dep"
    assert turn.text == "Done [S1]"


def test_generate_sends_no_tools():
    client, completions = _fake_openai(SimpleNamespace(content="hi", tool_calls=None))

    assert OpenAIClient(model="dep", client=client).generate("sys", "q") == "hi"
    assert "tools" not in completions.kwargs


def test_scripted_llm_replays_turns_and_records_requests():
    llm = ScriptedToolLLM([AssistantTurn(text="first"), AssistantTurn(text="second")])

    assert llm.chat("s", [{"role": "user", "content": "q"}], [SEARCH]).text == "first"
    assert llm.chat("s", [], []).text == "second"
    assert llm.requests[0]["tools"] == ["search_documents"]
    with pytest.raises(RuntimeError):
        llm.chat("s", [], [])


def test_azure_provider_reports_missing_settings(monkeypatch):
    from app.config import settings
    from app.llm.factory import get_llm_client

    monkeypatch.setattr(settings, "llm_provider", "azure_openai")
    monkeypatch.setattr(settings, "azure_openai_endpoint", "https://example.openai.azure.com/")
    monkeypatch.setattr(settings, "azure_openai_api_key", "")
    monkeypatch.setattr(settings, "azure_openai_deployment", "")

    with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT"):
        get_llm_client()


def test_azure_provider_uses_deployment_as_model(monkeypatch):
    from app.config import settings
    from app.llm.factory import get_llm_client

    monkeypatch.setattr(settings, "llm_provider", "azure_openai")
    monkeypatch.setattr(settings, "azure_openai_endpoint", "https://example.openai.azure.com/")
    monkeypatch.setattr(settings, "azure_openai_api_key", "test-key")
    monkeypatch.setattr(settings, "azure_openai_deployment", "gpt-4.1-mini")

    assert get_llm_client().model == "gpt-4.1-mini"


def test_azure_v1_endpoint_uses_plain_openai_client(monkeypatch):
    from openai import AzureOpenAI

    from app.config import settings
    from app.llm.factory import get_llm_client

    monkeypatch.setattr(settings, "llm_provider", "azure_openai")
    monkeypatch.setattr(
        settings, "azure_openai_endpoint", "https://res.services.ai.azure.com/openai/v1"
    )
    monkeypatch.setattr(settings, "azure_openai_api_key", "test-key")
    monkeypatch.setattr(settings, "azure_openai_deployment", "gpt-4.1-mini")

    client = get_llm_client()._client
    assert not isinstance(client, AzureOpenAI)
    assert str(client.base_url) == "https://res.services.ai.azure.com/openai/v1/"
