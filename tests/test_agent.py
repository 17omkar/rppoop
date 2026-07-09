import json

from minidev.agent import Agent
from minidev.config import Config
from minidev.llm import LLMResponse, ToolCall


class FakeLLM:
    """A scripted LLM client for deterministic agent tests."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def chat(self, messages, tools):
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self._responses:
            # Default to finishing so tests never loop forever.
            return LLMResponse(
                tool_calls=[ToolCall(id="auto", name="finish", arguments={"summary": "done"})]
            )
        return self._responses.pop(0)


def _tool_call(name, arguments, call_id="c1"):
    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)])


def test_agent_writes_file_and_finishes(tmp_path):
    llm = FakeLLM(
        [
            _tool_call("write_file", {"path": "out.txt", "content": "hello world\n"}),
            _tool_call("finish", {"summary": "wrote out.txt"}),
        ]
    )
    agent = Agent(config=Config(api_key="x", workspace=str(tmp_path)), llm=llm)
    result = agent.run("create out.txt")

    assert result.completed is True
    assert result.summary == "wrote out.txt"
    assert (tmp_path / "out.txt").read_text() == "hello world\n"


def test_agent_recovers_from_tool_error(tmp_path):
    # First edit fails (file missing); agent then writes the file and finishes.
    llm = FakeLLM(
        [
            _tool_call("edit_file", {"path": "x.py", "old_string": "a", "new_string": "b"}),
            _tool_call("write_file", {"path": "x.py", "content": "b\n"}),
            _tool_call("finish", {"summary": "recovered"}),
        ]
    )
    agent = Agent(config=Config(api_key="x", workspace=str(tmp_path)), llm=llm)
    result = agent.run("fix x.py")

    assert result.completed is True
    # The error observation must have been fed back to the model.
    tool_messages = [m for m in result.messages if m.get("role") == "tool"]
    assert any("ERROR" in m["content"] for m in tool_messages)


def test_agent_respects_max_steps(tmp_path):
    # Always asks to run a harmless command, never finishes.
    class Loop:
        def chat(self, messages, tools):
            return LLMResponse(
                tool_calls=[ToolCall(id="c", name="run_shell", arguments={"command": "true"})]
            )

    agent = Agent(config=Config(api_key="x", workspace=str(tmp_path), max_steps=3), llm=Loop())
    result = agent.run("loop forever")

    assert result.completed is False
    assert result.steps == 3


def test_agent_handles_bad_tool_arguments(tmp_path):
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c", name="write_file", arguments={"__error__": "invalid JSON arguments"})
                ]
            ),
            _tool_call("finish", {"summary": "ok"}),
        ]
    )
    agent = Agent(config=Config(api_key="x", workspace=str(tmp_path)), llm=llm)
    result = agent.run("do it")
    assert result.completed is True
    tool_messages = [m for m in result.messages if m.get("role") == "tool"]
    assert any("could not parse arguments" in m["content"] for m in tool_messages)


def test_agent_emits_events(tmp_path):
    events = []
    llm = FakeLLM([_tool_call("finish", {"summary": "done"})])
    agent = Agent(
        config=Config(api_key="x", workspace=str(tmp_path)),
        llm=llm,
        on_event=lambda kind, payload: events.append(kind),
    )
    agent.run("noop")
    assert "task" in events
    assert "finish" in events


def test_assistant_message_serializes_tool_calls(tmp_path):
    llm = FakeLLM([_tool_call("finish", {"summary": "done"})])
    agent = Agent(config=Config(api_key="x", workspace=str(tmp_path)), llm=llm)
    agent.run("noop")
    assistant_msgs = [m for m in agent.messages if m.get("role") == "assistant"]
    assert assistant_msgs
    call = assistant_msgs[0]["tool_calls"][0]
    assert call["function"]["name"] == "finish"
    # arguments must be a JSON string per the OpenAI schema
    assert json.loads(call["function"]["arguments"]) == {"summary": "done"}
