"""Minidev - a small autonomous coding agent.

Minidev drives a language model in a plan -> act -> observe loop, giving it a
set of tools (read/write/edit files, list directories, run shell commands) so it
can build, debug, test, and deploy software with minimal human intervention.
"""

from minidev.agent import Agent, AgentResult
from minidev.config import Config

__all__ = ["Agent", "AgentResult", "Config", "__version__"]

__version__ = "0.1.0"
