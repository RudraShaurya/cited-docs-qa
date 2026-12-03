from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ToolSpec:
    """A tool the model may call. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict


@dataclass
class ToolCall:
    id: str
    name: str
    # None when the model produced arguments that aren't valid JSON;
    # `raw_arguments` keeps the original text so the error can be reported back.
    arguments: dict | None
    raw_arguments: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class AssistantTurn:
    """One model response: final text, tool calls to run, or both."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


# Conversation history is a list of plain dicts in a provider-neutral shape:
#   {"role": "user", "content": str}
#   {"role": "assistant", "content": str, "tool_calls": list[ToolCall]}
#   {"role": "tool", "tool_call_id": str, "name": str, "content": str}
# Each client translates this into its own API format.
Message = dict


class LLMClient(ABC):
    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        """Generate a completion. Implementations use temperature 0."""
        raise NotImplementedError

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> AssistantTurn:
        """One tool-calling step. Providers that can't call tools leave this unimplemented."""
        raise NotImplementedError(f"{type(self).__name__} does not support tool calling")


class FakeLLM(LLMClient):
    """Deterministic stand-in for tests. Returns a scripted response, or
    echoes the user prompt with a trivial citation if none is scripted."""

    def __init__(self, response: str | None = None):
        self.response = response
        self.last_system: str | None = None
        self.last_user: str | None = None

    def generate(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        if self.response is not None:
            return self.response
        return "This is a test answer. [S1]"


class ScriptedToolLLM(LLMClient):
    """Tool-calling stand-in for tests: returns the scripted turns in order
    and records every request, so tests can check what the model was shown."""

    def __init__(self, turns: list[AssistantTurn], model: str = "scripted"):
        self.turns = list(turns)
        self.model = model
        self.requests: list[dict] = []

    def generate(self, system: str, user: str) -> str:
        return self.chat(system, [{"role": "user", "content": user}], []).text

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> AssistantTurn:
        self.requests.append(
            {"system": system, "messages": list(messages), "tools": [t.name for t in tools]}
        )
        if not self.turns:
            raise RuntimeError("ScriptedToolLLM ran out of scripted turns")
        return self.turns.pop(0)
