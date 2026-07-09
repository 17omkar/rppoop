"""Configuration for the Minidev agent.

Configuration is resolved from (in order of precedence): explicit constructor
arguments, environment variables, then sensible defaults. Minidev speaks the
OpenAI-compatible Chat Completions API, so it works with OpenAI, Azure OpenAI,
local servers (Ollama, vLLM, LM Studio), and other compatible providers just by
pointing ``base_url`` / ``api_key`` at them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


@dataclass
class Config:
    """Runtime configuration for an :class:`~minidev.agent.Agent`."""

    api_key: str | None = field(
        default_factory=lambda: _env("MINIDEV_API_KEY", "OPENAI_API_KEY")
    )
    base_url: str = field(
        default_factory=lambda: _env(
            "MINIDEV_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1"
        )
        or "https://api.openai.com/v1"
    )
    model: str = field(
        default_factory=lambda: _env("MINIDEV_MODEL", default="gpt-4o-mini")
        or "gpt-4o-mini"
    )
    temperature: float = 0.1
    max_steps: int = 30
    request_timeout: float = 120.0

    # The directory the agent is allowed to operate in. Shell commands and file
    # tools are resolved relative to (and confined to) this workspace.
    workspace: str = field(default_factory=os.getcwd)

    # Whether to require confirmation before running shell commands. When False
    # the agent is fully autonomous (the default for CI / headless use).
    require_approval: bool = False

    # Maximum number of characters of tool output fed back to the model, to keep
    # the context window bounded.
    max_observation_chars: int = 8000

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self.workspace = os.path.abspath(self.workspace)
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.max_observation_chars <= 0:
            raise ValueError("max_observation_chars must be positive")
