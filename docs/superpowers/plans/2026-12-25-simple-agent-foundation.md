# Simple Agent Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish the educational repository and deliver a runnable first lesson using a local Qwen model and a LangChain weather tool agent.

**Architecture:** A single UV project provides shared dependencies. Each numbered lesson owns a standalone module and tutorial; lesson 01 builds a `ChatOllama` model, one deterministic tool, and a LangChain `create_agent` harness without external service requirements.

**Tech Stack:** Python 3.11+, UV, LangChain, langchain-ollama, Ollama, Qwen, Markdown.

**Spec:** `docs/superpowers/specs/2026-12-25-agents-step-by-step-design.md`

## Global Constraints

- Use one UV-managed project at the repository root.
- Use `NN-use-case` folder names and standalone Python modules runnable from the root.
- Use `qwen3:4b` as the documented default, with `OLLAMA_MODEL` and `--model` overrides.
- Keep LangSmith optional and do not require hosted model credentials.
- Use Python 3.11 or newer.
- Do not add a test framework or test scaffolding to this initial project.
- Do not create Git commits unless the user explicitly requests them.
- Do not use em dashes in generated content.

## Review Focus

- A city containing spaces should work when quoted; exercise `uv run python 01-simple-agent/simple_agent.py "New York"` in Task 3.
- `--model` should override `OLLAMA_MODEL`; inspect the parser default and exercise `--help` in Task 2, then run an explicit installed model in Task 3.
- An unavailable Ollama server should produce an actionable documented remedy; check the troubleshooting command `ollama serve` in Task 3.
- A model without tool-calling support should have a documented remedy; check the compatible-model guidance in Task 3.
- A successful run should contain a `get_weather` tool call and a final response; inspect the returned messages in Task 3 rather than checking only process exit status.

---

### Task 1: Shared project and contributor guidance

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `AGENTS.md`
- Create: `README.md`

**Interfaces:**
- Consumes: Python and UV installed on the learner's machine.
- Produces: shared LangChain dependencies and the root command convention used by every lesson.

- [ ] **Step 1: Create UV metadata**

Write `pyproject.toml` with this exact project configuration:

```toml
[project]
name = "agents-step-by-step"
version = "0.1.0"
description = "Learn to build AI agents one runnable example at a time."
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "langchain>=1.0,<2.0",
    "langchain-ollama>=1.0,<2.0",
]

[tool.uv]
package = false
```

Write `.gitignore` with:

```gitignore
.venv/
__pycache__/
*.py[cod]
.env
.env.*
!.env.example
```

- [ ] **Step 2: Write root documentation**

Create `AGENTS.md` with these exact conventions: progressive numbered lessons, standalone root-runnable modules, UV commands, local open-weight models, lesson README updates alongside code, no secrets, no unrelated dependencies, and verification through the real lesson command. Explain that hyphens make folder names non-importable, so lessons are scripts rather than packages.

Create `README.md` with the project title, audience and goals, LangChain/LangGraph/LangSmith/Langfuse learning direction, current lesson list, an indicative roadmap, prerequisites, UV and Ollama installation links, `uv sync`, `ollama pull qwen3:4b`, `ollama serve`, and `uv run python 01-simple-agent/simple_agent.py` commands. Include Windows PowerShell and macOS/Linux model override examples, optional LangSmith variables, the repository layout, and links to the official LangChain overview and Ollama integration documentation.

- [ ] **Step 3: Synchronize and verify the environment**

Run: `uv sync`

Expected: success, with `.venv/` and `uv.lock` generated.

Run: `uv run python -c "from langchain.agents import create_agent; from langchain_ollama import ChatOllama; print(create_agent.__name__, ChatOllama.__name__)"`

Expected: `create_agent ChatOllama`.

### Task 2: Minimal weather agent module

**Files:**
- Create: `01-simple-agent/simple_agent.py`

**Interfaces:**
- Consumes: `langchain.agents.create_agent` and `langchain_ollama.ChatOllama` from Task 1.
- Produces: `get_weather(city: str) -> str`, `create_weather_agent(model_name: str)`, and `main() -> None`.

- [ ] **Step 1: Run the direct behavior check before implementation**

Run: `uv run python -c "from importlib.util import spec_from_file_location; spec = spec_from_file_location('simple_agent', '01-simple-agent/simple_agent.py'); module = __import__('importlib.util').util.module_from_spec(spec); spec.loader.exec_module(module); assert module.get_weather('Paris') == 'It\'s always sunny in Paris!'"`

Expected: failure because `01-simple-agent/simple_agent.py` does not exist. This establishes the behavior check without adding test files.

- [ ] **Step 2: Implement the minimal module**

Write this exact implementation:

```python
import argparse
import os

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

DEFAULT_MODEL = "qwen3:4b"
SYSTEM_PROMPT = (
    "You are a helpful weather assistant. "
    "Always use the get_weather tool to answer weather questions."
)


def get_weather(city: str) -> str:
    """Get weather for a given city.

    Args:
        city: The city whose weather should be returned.
    """
    return f"It's always sunny in {city}!"


def create_weather_agent(model_name: str):
    model = ChatOllama(model=model_name, temperature=0)
    return create_agent(
        model=model,
        tools=[get_weather],
        system_prompt=SYSTEM_PROMPT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", nargs="?", default="San Francisco")
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", DEFAULT_MODEL),
        help="Ollama model tag (default: %(default)s)",
    )
    args = parser.parse_args()

    agent = create_weather_agent(args.model)
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"What's the weather in {args.city}?",
                }
            ]
        }
    )
    print(result["messages"][-1].content_blocks)


if __name__ == "__main__":
    main()
```

Add a module docstring at the top: `"""Run a minimal LangChain weather agent with a local Ollama model."""`.

- [ ] **Step 3: Verify deterministic behavior and CLI parsing**

Run the Step 1 command again.

Expected: success with no output.

Run: `uv run python -m py_compile 01-simple-agent/simple_agent.py`

Expected: success with no output.

Run: `uv run python 01-simple-agent/simple_agent.py --help`

Expected: help shows the optional `city`, `--model`, and default `qwen3:4b` unless the environment overrides it.

### Task 3: First tutorial and end-to-end verification

**Files:**
- Create: `01-simple-agent/README.md`
- Verify: `README.md`
- Verify: `01-simple-agent/simple_agent.py`

**Interfaces:**
- Consumes: all public functions and CLI arguments from Task 2.
- Produces: the learner-facing tutorial and proof that the documented command invokes the tool through a real local model.

- [ ] **Step 1: Write the tutorial with tutorialize-unifier**

Invoke `tutorialize-unifier` and use its tutorial structure for `01-simple-agent/README.md`. Include the learning objective, agent definition, model plus tools plus harness relationship, numbered execution flow, annotated walkthrough of every function, exact setup and run commands, representative output, an explanation of `content_blocks`, experiments that change the city and model, troubleshooting for Ollama and tool support, a recap, and links to official documentation. State that the weather is intentionally deterministic and no weather API is used.

Update the root README only if the final implementation differs from its Task 1 commands or layout.

- [ ] **Step 2: Verify a real tool-calling run and inspect all messages**

Run with the installed compatible Qwen model:

```bash
OLLAMA_MODEL=qwen3.8:27b-q4_K_M uv run python -c "from importlib.util import spec_from_file_location; spec = spec_from_file_location('simple_agent', '01-simple-agent/simple_agent.py'); module = __import__('importlib.util').util.module_from_spec(spec); spec.loader.exec_module(module); agent = module.create_weather_agent('qwen3.8:27b-q4_K_M'); result = agent.invoke({'messages': [{'role': 'user', 'content': 'What is the weather in San Francisco?'}]}); calls = [call for message in result['messages'] for call in getattr(message, 'tool_calls', [])]; assert any(call['name'] == 'get_weather' and call['args'].get('city') == 'San Francisco' for call in calls), result['messages']; assert result['messages'][-1].content; print(result['messages'][-1].content_blocks)"
```

Expected: success, a confirmed `get_weather` call for San Francisco, and final content blocks containing the sunny forecast.

- [ ] **Step 3: Exercise the documented CLI with a quoted city**

Run: `uv run python 01-simple-agent/simple_agent.py "New York" --model qwen3.8:27b-q4_K_M`

Expected: exit code zero and final content blocks reporting `It's always sunny in New York!` or an equivalent natural-language sentence using that tool result.

- [ ] **Step 4: Check documentation and workspace hygiene**

Read both READMEs and `AGENTS.md`; confirm all commands match the module and no em dashes or credentials are present. Confirm troubleshooting includes `ollama serve`, `ollama list`, `ollama pull qwen3:4b`, and selecting a tool-capable model. Inspect generated files and remove only disposable verification artifacts, retaining `uv.lock`, `.venv/`, and normal ignored Python caches.
