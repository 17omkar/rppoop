"""The Minidev agent loop.

The agent runs a classic plan -> act -> observe loop:

1. The task and system prompt seed the conversation.
2. The model responds, optionally requesting one or more tool calls.
3. Minidev executes each tool and feeds the observation back.
4. The loop repeats until the model calls ``finish`` or ``max_steps`` is hit.

Because tool failures (a failing test, a missing file, a bad edit) are returned
to the model as observations rather than raised, the agent can read the error
and self-correct -- this is what lets it debug its own work.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from minidev.config import Config
from minidev.llm import LLMClient, LLMResponse, OpenAIClient
from minidev.tools import Toolbox, ToolError

SYSTEM_PROMPT = """\
You are Minidev, an autonomous software engineer. You complete coding tasks end
to end: you plan, write code, run it, read errors, debug, run tests, and deploy.

Operating rules:
- Work in small, verifiable steps. Prefer running commands and tests to confirm
  your work instead of assuming it is correct.
- Before editing, read the relevant files so your edits are accurate.
- When a command or test fails, read the output carefully and fix the root cause.
- Keep changes minimal and focused on the task.
- When (and only when) the task is fully complete and verified, call the
  `finish` tool with a concise summary. Do not call `finish` prematurely.

You have tools to list directories, read/write/edit files, and run shell
commands. Everything is confined to the workspace directory.
"""


@dataclass
class AgentResult:
    """Outcome of an agent run."""

    completed: bool
    summary: str | None
    steps: int
    messages: list[dict[str, Any]] = field(default_factory=list)


StepCallback = Callable[[str, dict[str, Any]], None]


class Agent:
    """Drives an :class:`LLMClient` through the plan/act/observe loop."""

    def __init__(
        self,
        config: Config | None = None,
        llm: LLMClient | None = None,
        toolbox: Toolbox | None = None,
        on_event: StepCallback | None = None,
    ) -> None:
        self.config = config or Config()
        self.toolbox = toolbox or Toolbox(self.config)
        self.llm = llm or OpenAIClient(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            model=self.config.model,
            temperature=self.config.temperature,
            timeout=self.config.request_timeout,
        )
        self.on_event = on_event
        self.messages: list[dict[str, Any]] = []

    # -- events -----------------------------------------------------------
    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)

    # -- main loop --------------------------------------------------------
    def run(self, task: str) -> AgentResult:
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        self._emit("task", {"task": task})

        steps = 0
        for steps in range(1, self.config.max_steps + 1):
            response = self.llm.chat(self.messages, self.toolbox.specs())
            self._append_assistant(response)

            if response.content:
                self._emit("assistant", {"content": response.content})

            if not response.tool_calls:
                # No tool calls and not finished: nudge the model to either act
                # or finish, but treat a plain text answer as a soft completion
                # if it has already produced output.
                self._emit("stop", {"reason": "no_tool_calls"})
                return AgentResult(
                    completed=self.toolbox.finished,
                    summary=self.toolbox.result or response.content,
                    steps=steps,
                    messages=self.messages,
                )

            for call in response.tool_calls:
                self._emit("tool_call", {"name": call.name, "arguments": call.arguments})
                if "__error__" in call.arguments:
                    observation = (
                        f"ERROR: could not parse arguments for {call.name}: "
                        f"{call.arguments['__error__']}. Please retry with valid JSON."
                    )
                else:
                    try:
                        observation = self.toolbox.call(call.name, call.arguments)
                    except ToolError as exc:
                        observation = f"ERROR: {exc}"
                observation = self._truncate(observation)
                self._emit("observation", {"name": call.name, "output": observation})
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": observation,
                    }
                )

            if self.toolbox.finished:
                self._emit("finish", {"summary": self.toolbox.result})
                return AgentResult(
                    completed=True,
                    summary=self.toolbox.result,
                    steps=steps,
                    messages=self.messages,
                )

        self._emit("stop", {"reason": "max_steps"})
        return AgentResult(
            completed=False,
            summary=self.toolbox.result,
            steps=steps,
            messages=self.messages,
        )

    # -- helpers ----------------------------------------------------------
    def _append_assistant(self, response: LLMResponse) -> None:
        message: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
        if response.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in response.tool_calls
            ]
        self.messages.append(message)

    def _truncate(self, text: str) -> str:
        limit = self.config.max_observation_chars
        if len(text) <= limit:
            return text
        head = text[: limit - 200]
        tail = text[-200:]
        return f"{head}\n...[truncated {len(text) - limit} chars]...\n{tail}"
