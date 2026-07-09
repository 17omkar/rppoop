"""Command-line interface for Minidev."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from minidev import __version__
from minidev.agent import Agent
from minidev.config import Config
from minidev.llm import LLMError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minidev",
        description="Minidev - a small autonomous coding agent.",
    )
    parser.add_argument("task", nargs="?", help="The task for the agent to complete.")
    parser.add_argument(
        "-w", "--workspace", default=None, help="Directory the agent operates in (default: cwd)."
    )
    parser.add_argument("-m", "--model", default=None, help="Model name to use.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Maximum plan/act/observe iterations."
    )
    parser.add_argument(
        "--temperature", type=float, default=None, help="Sampling temperature."
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Only print the final summary."
    )
    parser.add_argument("--version", action="version", version=f"minidev {__version__}")
    return parser


def _make_config(args: argparse.Namespace) -> Config:
    overrides: dict[str, Any] = {}
    if args.workspace is not None:
        overrides["workspace"] = args.workspace
    if args.model is not None:
        overrides["model"] = args.model
    if args.base_url is not None:
        overrides["base_url"] = args.base_url
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    return Config(**overrides)


def _make_printer(quiet: bool):
    def printer(kind: str, payload: dict[str, Any]) -> None:
        if quiet:
            return
        if kind == "task":
            print(f"\n\033[1m▶ Task:\033[0m {payload['task']}\n")
        elif kind == "assistant" and payload.get("content"):
            print(f"\033[36m🤔 {payload['content']}\033[0m")
        elif kind == "tool_call":
            args = payload.get("arguments", {})
            preview = ", ".join(f"{k}={_short(v)}" for k, v in args.items())
            print(f"\033[33m🔧 {payload['name']}(\033[0m{preview}\033[33m)\033[0m")
        elif kind == "observation":
            print(f"\033[90m{_short(payload['output'], 500)}\033[0m")
        elif kind == "finish":
            print(f"\n\033[32m✔ Done:\033[0m {payload.get('summary')}")
        elif kind == "stop":
            print(f"\n\033[31m⏹ Stopped ({payload.get('reason')})\033[0m")

    return printer


def _short(value: Any, limit: int = 120) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    task = args.task
    if not task:
        if sys.stdin.isatty():
            parser.error("no task provided (pass it as an argument or via stdin)")
        task = sys.stdin.read().strip()
    if not task:
        parser.error("empty task")

    config = _make_config(args)
    if not config.api_key:
        print(
            "error: no API key found. Set MINIDEV_API_KEY or OPENAI_API_KEY.",
            file=sys.stderr,
        )
        return 2

    agent = Agent(config=config, on_event=_make_printer(args.quiet))
    try:
        result = agent.run(task)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130

    if args.quiet:
        print(result.summary or "(no summary)")

    return 0 if result.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
