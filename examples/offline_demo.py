"""Offline demo of the Minidev agent loop -- no API key or network required.

This scripts a fake LLM that plays the role of the planner, driving the *real*
Minidev agent and tools to write a Fibonacci module plus a test, run the tests,
and finish. It demonstrates the full plan -> act -> observe -> verify loop.

Run it with:

    python examples/offline_demo.py
"""

from __future__ import annotations

import tempfile

from minidev.agent import Agent
from minidev.config import Config
from minidev.llm import LLMResponse, ToolCall

FIB_SOURCE = '''\
def fib(n: int) -> int:
    if n < 0:
        raise ValueError("n must be non-negative")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
'''

FIB_TEST = '''\
from fib import fib


def test_fib_sequence():
    assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]


def test_fib_negative():
    import pytest

    with pytest.raises(ValueError):
        fib(-1)
'''


class ScriptedLLM:
    """Plays a fixed sequence of tool calls -- like a very predictable model."""

    def __init__(self, script):
        self._script = list(script)

    def chat(self, messages, tools):
        name, arguments = self._script.pop(0)
        return LLMResponse(
            content=f"(planning) calling {name}",
            tool_calls=[ToolCall(id=f"call-{name}", name=name, arguments=arguments)],
        )


def main() -> None:
    script = [
        ("write_file", {"path": "fib.py", "content": FIB_SOURCE}),
        ("write_file", {"path": "test_fib.py", "content": FIB_TEST}),
        ("run_shell", {"command": "python -m pytest -q"}),
        ("finish", {"summary": "Implemented fib() with tests; pytest passed."}),
    ]

    with tempfile.TemporaryDirectory() as workspace:
        config = Config(api_key="offline", workspace=workspace)
        agent = Agent(config=config, llm=ScriptedLLM(script), on_event=_print_event)
        result = agent.run(
            "Write a Fibonacci function with tests and run them."
        )

    print("\n=== RESULT ===")
    print("completed:", result.completed)
    print("summary:  ", result.summary)
    print("steps:    ", result.steps)


def _print_event(kind: str, payload: dict) -> None:
    if kind == "tool_call":
        print(f"-> {payload['name']}({', '.join(payload['arguments'])})")
    elif kind == "observation":
        first_line = payload["output"].splitlines()[0] if payload["output"] else ""
        print(f"   {first_line}")


if __name__ == "__main__":
    main()
