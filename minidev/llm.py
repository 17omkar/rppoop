"""LLM client abstraction for Minidev.

The agent depends only on the small :class:`LLMClient` protocol, which makes it
trivial to swap providers or inject a fake client in tests. The default
implementation, :class:`OpenAIClient`, talks to any OpenAI-compatible
``/chat/completions`` endpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import requests


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """A normalized assistant response."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMClient(Protocol):
    """Minimal protocol the agent relies on."""

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        """Return the assistant's response given the conversation and tools."""
        ...


class LLMError(RuntimeError):
    """Raised when the LLM backend returns an error or malformed response."""


class OpenAIClient:
    """OpenAI-compatible Chat Completions client (uses ``requests``)."""

    def __init__(
        self,
        api_key: str | None,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:  # network / connection issues
            raise LLMError(f"request to LLM backend failed: {exc}") from exc

        if resp.status_code >= 400:
            raise LLMError(
                f"LLM backend returned {resp.status_code}: {resp.text[:500]}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError(f"LLM backend returned non-JSON body: {resp.text[:500]}") from exc

        return _parse_response(data)


def _parse_response(data: dict[str, Any]) -> LLMResponse:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected response shape: {json.dumps(data)[:500]}") from exc

    tool_calls: list[ToolCall] = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        raw_args = function.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            # Surface the malformed arguments so the agent can ask the model to
            # retry rather than crashing.
            parsed_args = {"__raw__": raw_args, "__error__": "invalid JSON arguments"}
        tool_calls.append(
            ToolCall(
                id=call.get("id", ""),
                name=function.get("name", ""),
                arguments=parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            )
        )

    return LLMResponse(
        content=message.get("content"),
        tool_calls=tool_calls,
        raw=data,
    )
