"""Tools available to the Minidev agent.

Each tool has a name, a JSON-schema description (so the model knows how to call
it), and a Python handler. All file and shell operations are confined to the
configured workspace directory to avoid the agent wandering across the machine.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from minidev.config import Config


class ToolError(Exception):
    """Raised when a tool cannot complete a request (fed back to the model)."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]

    def spec(self) -> dict[str, Any]:
        """OpenAI-style function/tool specification."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class Toolbox:
    """A registry of tools plus dispatch logic, bound to a :class:`Config`."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._tools: dict[str, Tool] = {}
        self.finished: bool = False
        self.result: str | None = None
        self._register_defaults()

    # -- registration -----------------------------------------------------
    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    # -- dispatch ---------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(
                f"unknown tool {name!r}; available tools: {', '.join(self.names())}"
            )
        try:
            return tool.handler(**arguments)
        except ToolError:
            raise
        except TypeError as exc:
            raise ToolError(f"invalid arguments for {name!r}: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - surface any failure to the model
            raise ToolError(f"tool {name!r} failed: {exc}") from exc

    # -- path safety ------------------------------------------------------
    def _resolve(self, path: str) -> str:
        """Resolve ``path`` inside the workspace, rejecting escapes."""
        candidate = os.path.abspath(os.path.join(self.config.workspace, path))
        workspace = self.config.workspace
        if candidate != workspace and not candidate.startswith(workspace + os.sep):
            raise ToolError(
                f"path {path!r} escapes the workspace ({workspace}); refused"
            )
        return candidate

    # -- default tools ----------------------------------------------------
    def _register_defaults(self) -> None:
        self.register(
            Tool(
                name="list_dir",
                description="List files and directories at a path within the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path relative to the workspace. Use '.' for the root.",
                        }
                    },
                    "required": ["path"],
                },
                handler=self._list_dir,
            )
        )
        self.register(
            Tool(
                name="read_file",
                description="Read the contents of a file within the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to the workspace."},
                        "start_line": {
                            "type": "integer",
                            "description": "Optional 1-based first line to read.",
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "Optional 1-based last line to read (inclusive).",
                        },
                    },
                    "required": ["path"],
                },
                handler=self._read_file,
            )
        )
        self.register(
            Tool(
                name="write_file",
                description="Create or overwrite a file with the given content. Creates parent directories.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to the workspace."},
                        "content": {"type": "string", "description": "Full file content to write."},
                    },
                    "required": ["path", "content"],
                },
                handler=self._write_file,
            )
        )
        self.register(
            Tool(
                name="edit_file",
                description=(
                    "Replace an exact substring in a file with new text. The old_string "
                    "must appear exactly once in the file."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to the workspace."},
                        "old_string": {"type": "string", "description": "Exact text to replace (must be unique)."},
                        "new_string": {"type": "string", "description": "Replacement text."},
                    },
                    "required": ["path", "old_string", "new_string"],
                },
                handler=self._edit_file,
            )
        )
        self.register(
            Tool(
                name="run_shell",
                description=(
                    "Run a shell command in the workspace and return its stdout, stderr and "
                    "exit code. Use this to install deps, run builds, run tests, and deploy."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "The shell command to execute."},
                        "timeout": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (default 300).",
                        },
                    },
                    "required": ["command"],
                },
                handler=self._run_shell,
            )
        )
        self.register(
            Tool(
                name="finish",
                description=(
                    "Call this when the task is complete. Provide a concise summary of what "
                    "was done and how it was verified."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Summary of the completed work."}
                    },
                    "required": ["summary"],
                },
                handler=self._finish,
            )
        )

    # -- handlers ---------------------------------------------------------
    def _list_dir(self, path: str = ".") -> str:
        target = self._resolve(path)
        if not os.path.exists(target):
            raise ToolError(f"path does not exist: {path}")
        if not os.path.isdir(target):
            raise ToolError(f"not a directory: {path}")
        entries = []
        for name in sorted(os.listdir(target)):
            full = os.path.join(target, name)
            suffix = "/" if os.path.isdir(full) else ""
            entries.append(f"{name}{suffix}")
        if not entries:
            return "(empty directory)"
        return "\n".join(entries)

    def _read_file(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> str:
        target = self._resolve(path)
        if not os.path.isfile(target):
            raise ToolError(f"file does not exist: {path}")
        with open(target, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        if start_line is not None or end_line is not None:
            start = (start_line or 1) - 1
            end = end_line if end_line is not None else len(lines)
            if start < 0:
                raise ToolError("start_line must be >= 1")
            lines = lines[start:end]
            offset = start + 1
        else:
            offset = 1
        numbered = [f"{i + offset:>6}\t{line.rstrip(chr(10))}" for i, line in enumerate(lines)]
        return "\n".join(numbered) if numbered else "(empty file)"

    def _write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return f"Wrote {len(content)} bytes ({line_count} lines) to {path}"

    def _edit_file(self, path: str, old_string: str, new_string: str) -> str:
        target = self._resolve(path)
        if not os.path.isfile(target):
            raise ToolError(f"file does not exist: {path}")
        with open(target, encoding="utf-8") as fh:
            content = fh.read()
        occurrences = content.count(old_string)
        if occurrences == 0:
            raise ToolError("old_string not found in file")
        if occurrences > 1:
            raise ToolError(
                f"old_string is not unique ({occurrences} occurrences); add more context"
            )
        content = content.replace(old_string, new_string, 1)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        return f"Edited {path} (1 replacement)"

    def _run_shell(self, command: str, timeout: int = 300) -> str:
        if self.config.require_approval:
            raise ToolError(
                "shell execution requires approval but require_approval is enabled; "
                "no interactive approval available"
            )
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.config.workspace,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"command timed out after {timeout}s: {command}") from None
        parts = [f"$ {command}", f"exit_code: {proc.returncode}"]
        if proc.stdout:
            parts.append(f"stdout:\n{proc.stdout}")
        if proc.stderr:
            parts.append(f"stderr:\n{proc.stderr}")
        return "\n".join(parts)

    def _finish(self, summary: str) -> str:
        self.finished = True
        self.result = summary
        return "Task marked complete."
