from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agent.loop import run_agent
from app.answer import REFUSAL_MESSAGE
from app.llm.base import AssistantTurn, ScriptedToolLLM, ToolCall, Usage
from app.telemetry import configure_telemetry

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
# The global provider can only be set once per process; the app's tracer is a
# proxy, so spans created after this go to the in-memory exporter.
trace.set_tracer_provider(_provider)


def test_telemetry_is_off_without_a_connection_string(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "applicationinsights_connection_string", "")
    assert configure_telemetry() is False


def test_agent_run_emits_run_llm_and_tool_spans(tmp_path):
    _exporter.clear()
    llm = ScriptedToolLLM(
        [
            AssistantTurn(
                text="",
                tool_calls=[ToolCall(id="c", name="calculate", arguments={"expression": "1+1"})],
                usage=Usage(input_tokens=50, output_tokens=5),
            ),
            AssistantTurn(text=REFUSAL_MESSAGE, usage=Usage(input_tokens=60, output_tokens=8)),
        ]
    )

    run_agent("q", llm, report_dir=tmp_path)

    spans = {s.name: s for s in _exporter.get_finished_spans()}
    assert set(spans) == {"agent.run", "agent.llm_call", "agent.tool.calculate"}
    assert spans["agent.tool.calculate"].attributes["tool.ok"] is True
    run = spans["agent.run"].attributes
    assert (run["agent.steps"], run["agent.tool_calls"], run["agent.refused"]) == (2, 1, True)
    # Tool and LLM spans are children of the run span.
    run_id = spans["agent.run"].context.span_id
    assert spans["agent.tool.calculate"].parent.span_id == run_id
