# Minidev

**Minidev** is a small, transparent, autonomous coding agent. Give it a task in
plain English and it will *plan, write code, run it, read the errors, debug,
test, and deploy* — driving a language model through a tool-using loop until the
job is done.

It's intentionally compact (a few hundred lines) so you can read every line,
understand exactly how an autonomous developer agent works, and extend it.

```
$ minidev "create a Python function that returns the nth Fibonacci number, with tests, and run them"
```

## How it works

Minidev runs a classic **plan → act → observe** loop:

```
        ┌─────────────────────────────────────────────┐
        │                                             │
   task ▼                                             │
  ┌───────────┐   tool calls   ┌───────────┐         │
  │    LLM    │ ─────────────▶ │  Toolbox  │         │
  │ (planner) │                │ (execute) │         │
  └───────────┘ ◀───────────── └───────────┘         │
        │        observations         │              │
        └────────────── repeat until `finish` ───────┘
```

1. The task + system prompt seed the conversation.
2. The model replies, optionally requesting tool calls.
3. Minidev executes each tool and feeds the result (including errors) back.
4. Repeat until the model calls `finish` or `max_steps` is reached.

Crucially, **tool failures are returned to the model as observations** rather
than crashing the run — so a failing test or a bad edit becomes something the
agent reads and fixes. That feedback loop is what lets it debug its own work.

### Tools

| Tool | Purpose |
|------|---------|
| `list_dir` | Explore the workspace |
| `read_file` | Read a file (optionally a line range) |
| `write_file` | Create / overwrite a file |
| `edit_file` | Replace an exact, unique substring |
| `run_shell` | Install deps, build, **run tests**, **deploy** |
| `finish` | Declare the task complete |

All file and shell operations are **confined to the workspace directory**, so
the agent can't wander across your machine.

## Install

```bash
git clone <your-fork-url> minidev && cd minidev
pip install -e ".[dev]"
```

## Configure

Minidev speaks the OpenAI-compatible Chat Completions API, so it works with
OpenAI, Azure OpenAI, and local servers (Ollama, vLLM, LM Studio, …).

```bash
export MINIDEV_API_KEY=sk-...           # or OPENAI_API_KEY
export MINIDEV_MODEL=gpt-4o-mini        # any tool-calling model
# Optional: point at a local / alternative backend
export MINIDEV_BASE_URL=http://localhost:11434/v1
```

| Variable | Default | Meaning |
|----------|---------|---------|
| `MINIDEV_API_KEY` / `OPENAI_API_KEY` | — | API key |
| `MINIDEV_BASE_URL` / `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Endpoint |
| `MINIDEV_MODEL` | `gpt-4o-mini` | Model name |

## Usage

```bash
# Run a task in the current directory
minidev "add a /health endpoint to app.py and verify it imports"

# Point it at a specific workspace, cap its steps
minidev -w ./myproject --max-steps 20 "fix the failing unit tests"

# Only print the final summary (good for scripts / CI)
minidev -q "bump the version to 1.2.0"
```

### As a library

```python
from minidev import Agent, Config

agent = Agent(Config(workspace="./myproject", model="gpt-4o"))
result = agent.run("write a CLI that reverses stdin, with tests, then run them")

print(result.completed, result.summary)
```

You can also inject your own `LLMClient` (any object with a
`chat(messages, tools) -> LLMResponse` method) — this is exactly how the test
suite runs the full agent loop without any network access.

## Demos (no API key required)

Both demos drive the *real* agent, tools, file edits, and `pytest` runs — only
the LLM is a deterministic scripted stand-in, so they cost nothing and need no
network:

```bash
python examples/offline_demo.py            # writes a module + tests, runs pytest
python examples/offline_selfdebug_demo.py  # writes buggy code, sees the failing
                                           # test, fixes the bug, re-runs to green
```

## Develop

```bash
pip install -e ".[dev]"
ruff check .        # lint
pytest              # run the test suite (no network required)
```

## Safety notes

- The agent runs shell commands autonomously. Run it against a repo you can
  recover (git), or in a container/VM, especially with capable models.
- Set `require_approval=True` in `Config` to hard-block shell execution in
  headless contexts.
- Everything is scoped to the `workspace` directory.

## License

MIT — see [LICENSE](LICENSE).
