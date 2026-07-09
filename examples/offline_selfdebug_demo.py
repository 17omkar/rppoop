"""Offline self-debugging demo -- no API key or network required.

This showcases the part that makes Minidev an *autonomous* developer: it writes
code, runs the tests, and when a test fails it reads the error and fixes the bug
before finishing. The planner is scripted (a stand-in for the LLM) so the run is
deterministic and free, but the agent, tools, file edits, and pytest runs are all
real.

Run it with:

    python examples/offline_selfdebug_demo.py
"""

from __future__ import annotations

import tempfile

from minidev.agent import Agent
from minidev.config import Config
from minidev.llm import LLMResponse, ToolCall

# A deliberately buggy factorial: range(1, n) misses the final factor, so
# factorial(5) returns 24 instead of 120. The test below will catch it.
BUGGY_SOURCE = '''\
def factorial(n: int) -> int:
    if n < 0:
        raise ValueError("n must be non-negative")
    result = 1
    for i in range(1, n):
        result *= i
    return result
'''

TEST_SOURCE = '''\
from factorial import factorial


def test_small_values():
    assert factorial(0) == 1
    assert factorial(1) == 1
    assert factorial(5) == 120
'''


class ScriptedPlanner:
    """A fake LLM that decides what to do based on what it has observed.

    It writes the buggy code + test, runs pytest, and -- only if it sees a
    failure in the observation -- applies the fix and re-runs. This mirrors how a
    real model would react to the test output fed back to it.
    """

    def __init__(self) -> None:
        self.stage = 0

    def chat(self, messages, tools):
        last = messages[-1]
        observed = last.get("content", "") if last.get("role") == "tool" else ""

        if self.stage == 0:
            self.stage = 1
            return _call("write_file", {"path": "factorial.py", "content": BUGGY_SOURCE},
                         note="Implementing factorial (first attempt).")
        if self.stage == 1:
            self.stage = 2
            return _call("write_file", {"path": "test_factorial.py", "content": TEST_SOURCE},
                         note="Adding a test.")
        if self.stage == 2:
            self.stage = 3
            return _call("run_shell", {"command": "python -m pytest -q"},
                         note="Running the tests.")
        if self.stage == 3:
            # React to the test result that was just fed back to us.
            if "failed" in observed or "assert" in observed.lower():
                self.stage = 4
                return _call(
                    "edit_file",
                    {"path": "factorial.py", "old_string": "range(1, n)", "new_string": "range(1, n + 1)"},
                    note="Test failed -> off-by-one in the loop bound. Fixing range(1, n) to range(1, n + 1).",
                )
            self.stage = 5
            return _call("finish", {"summary": "Tests passed on first try."})
        if self.stage == 4:
            self.stage = 5
            return _call("run_shell", {"command": "python -m pytest -q"},
                         note="Re-running the tests after the fix.")
        return _call("finish", {"summary": "Fixed the off-by-one bug; pytest is now green."})


def _call(name, arguments, note=""):
    return LLMResponse(content=note, tool_calls=[ToolCall(id=f"call-{name}", name=name, arguments=arguments)])


def main() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        config = Config(api_key="offline", workspace=workspace)
        agent = Agent(config=config, llm=ScriptedPlanner(), on_event=_print_event)
        result = agent.run("Implement factorial(n) with a test, and make the test pass.")

    print("\n=== RESULT ===")
    print("completed:", result.completed)
    print("summary:  ", result.summary)
    print("steps:    ", result.steps)


def _print_event(kind: str, payload: dict) -> None:
    if kind == "assistant" and payload.get("content"):
        print(f"\n🤔 {payload['content']}")
    elif kind == "tool_call":
        print(f"-> {payload['name']}({', '.join(payload['arguments'])})")
    elif kind == "observation":
        for line in payload["output"].splitlines():
            if line.strip():
                print(f"   {line}")


if __name__ == "__main__":
    main()
