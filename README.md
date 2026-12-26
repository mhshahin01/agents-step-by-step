# Agents Step by Step

Learn to build AI agents from zero to hero through small, runnable Python examples. Each module adds one clear concept, explains how it works, and runs locally with open-weight models.

## Learning approach

- **Start simple:** understand models, tools, prompts, and the agent loop before adding infrastructure.
- **Build progressively:** each module keeps earlier ideas and adds one capability.
- **Stay local first:** Ollama and open-weight models power the core examples. Hosted services are optional.
- **Run everything:** every module has an exact command and a matching tutorial section.
- **Inspect behavior:** compare outputs, message history, structured data, and traces instead of guessing what happened.

The golden rule is to keep every example simple, clear, and easy to understand.

## Stack

- [LangChain](https://docs.langchain.com/oss/python/langchain/overview) for models, tools, agents, and memory
- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) for checkpoint memory and explicit workflows
- [Pydantic](https://docs.pydantic.dev/latest/) for validated structured responses
- [Ollama](https://ollama.com/) for local open-weight models such as Gemma and Qwen
- [UV](https://docs.astral.sh/uv/) for Python dependency and environment management
- [LangSmith](https://docs.langchain.com/langsmith/home) or [Langfuse](https://langfuse.com/docs) for optional tracing, evaluation, and debugging

## Learning plan

This README is the canonical roadmap and session checkpoint for the series. Lesson tutorials add detailed explanations and experiments.

### Current checkpoint

- **Completed:** `01-simple-agent`, modules `1-` through `10-`, and `02-agent-loop`, modules `1-` through `2-`.
- **Session status:** paused while the learner studies `01-simple-agent` and `02-agent-loop`.
- **Next coding task:** create `03-tracing` and its first module, `code/1-langsmith_tracing.py`, after the learner resumes the series.
- **Current model:** `gemma4:e4b` through Ollama.
- **Current direct dependencies:** `langchain`, `langchain-ollama`, `langgraph`, and `pydantic`.
- **Status convention:** modules appear here as completed only after their code, tutorial, links, and real local-model verification pass.

When resuming, continue with the next task rather than recreating completed modules.

### Completed: `01-simple-agent`

| Module | New capability | Run from the repository root |
| --- | --- | --- |
| [`1-simple_agent.py`](01-simple-agent/code/1-simple_agent.py) | One weather tool and the basic agent loop | `uv run python 01-simple-agent/code/1-simple_agent.py` |
| [`2-multiple_tools.py`](01-simple-agent/code/2-multiple_tools.py) | Selection between addition and translation tools | `uv run python 01-simple-agent/code/2-multiple_tools.py` |
| [`3-multiple_tools_with_model.py`](01-simple-agent/code/3-multiple_tools_with_model.py) | A translation tool that calls Gemma directly | `uv run python 01-simple-agent/code/3-multiple_tools_with_model.py` |
| [`4-user_input_tools.py`](01-simple-agent/code/4-user_input_tools.py) | Tool parameters supplied by the learner | `uv run python 01-simple-agent/code/4-user_input_tools.py` |
| [`5-structured_output.py`](01-simple-agent/code/5-structured_output.py) | A validated `WeatherReport` with Pydantic and `ToolStrategy` | `uv run python 01-simple-agent/code/5-structured_output.py` |
| [`6-stateless_chat.py`](01-simple-agent/code/6-stateless_chat.py) | Two independent model calls without memory | `uv run python 01-simple-agent/code/6-stateless_chat.py` |
| [`7-interactive_stateless_chat.py`](01-simple-agent/code/7-interactive_stateless_chat.py) | Interactive chat with an `exit` command, still without memory | `uv run python 01-simple-agent/code/7-interactive_stateless_chat.py` |
| [`8-conversation_memory.py`](01-simple-agent/code/8-conversation_memory.py) | Manual conversation history shared across turns | `uv run python 01-simple-agent/code/8-conversation_memory.py` |
| [`9-agent_state.py`](01-simple-agent/code/9-agent_state.py) | Extended `AgentState` with a custom field alongside built-in messages | `uv run python 01-simple-agent/code/9-agent_state.py` |
| [`10-langchain_memory.py`](01-simple-agent/code/10-langchain_memory.py) | Framework-managed memory with `InMemorySaver` and `thread_id` | `uv run python 01-simple-agent/code/10-langchain_memory.py` |

Start with the [simple-agent folder guide](01-simple-agent/simple-agent-readme.md). The full story, code walkthroughs, diagrams, before-and-after outputs, troubleshooting, and experiments are in the [simple-agent tutorial](01-simple-agent/tutorials/concept-simple-agent.md).

### Completed: `02-agent-loop`

| Module | New capability | Run from the repository root |
| --- | --- | --- |
| [`1-manual_agent_loop.py`](02-agent-loop/code/1-manual_agent_loop.py) | Implement model calls, tool inspection, Python execution, `ToolMessage` results, and loop termination manually | `uv run python 02-agent-loop/code/1-manual_agent_loop.py` |
| [`2-langchain_agent_loop.py`](02-agent-loop/code/2-langchain_agent_loop.py) | Run the same scenario with `create_agent` and compare the harness responsibilities | `uv run python 02-agent-loop/code/2-langchain_agent_loop.py` |

Start with the [agent-loop folder guide](02-agent-loop/agent-loop-readme.md). The side-by-side code and responsibility comparison is in the [agent-loop README](02-agent-loop/tutorials/README.md).

### Next folders

#### `03-tracing` (next)

**Goal:** make agent execution observable without changing core behavior.

1. `1-langsmith_tracing.py`: add optional LangSmith tracing to an existing agent using environment variables. Inspect model calls, tool calls, results, and latency.
2. `2-langfuse_tracing.py`: add Langfuse as an alternative tracing backend and compare the two views.

**Verification:** the core example runs without tracing credentials. When credentials are available, confirm the expected model and tool steps appear in a trace.

#### `04-langgraph-workflow`

**Goal:** make orchestration explicit after using `create_agent`.

1. `1-state_graph.py`: introduce `StateGraph`, state, nodes, and edges with a small weather workflow.
2. `2-memory_workflow.py`: connect explicit workflow state with the checkpoint-memory concepts from module 9.

**Verification:** run the graph and inspect state transitions, final state, and any tool calls.

#### `05-human-approval`

**Goal:** pause selected tool execution for learner confirmation.

1. `1-tool_approval.py`: show a pending action, ask for approval, and execute only after confirmation.
2. `2-approval_workflow.py`: implement the same control inside an explicit agent workflow.

**Verification:** test both accepted and rejected actions, including proof that rejected actions do not execute.

#### `06-retrieval-agent`

**Goal:** ground responses in local documents.

1. `1-local_document_retrieval.py`: load a small local document, retrieve relevant content, and answer with source support.
2. `2-grounded_agent.py`: integrate retrieval into an agent and inspect when retrieval is selected.

**Verification:** confirm the answer uses facts from the local document and includes an inspectable source reference.

#### `07-production-agents`

**Goal:** introduce production concerns one at a time.

1. `1-guardrails.py`: validate or block unsafe tool inputs and model behavior.
2. `2-evaluation.py`: create a small evaluation set and compare expected with actual results.
3. `3-deployment.py`: document packaging, configuration, persistence, monitoring, and deployment choices.

**Verification:** check guardrail outcomes, evaluation results, configuration separation, and operational runbooks.

The roadmap can evolve as the modules develop. Each folder adds complexity progressively instead of introducing several new concepts at once.

### Resume protocol for another agent

1. Read this checkpoint, [AGENTS.md](AGENTS.md), and the current [agent-loop README](02-agent-loop/tutorials/README.md).
2. Implement only the next uncompleted module. Preserve earlier files and any learner edits.
3. Keep code minimal and add clear explanatory comments. Use top-level scripts without `main()` or CLI machinery unless the lesson teaches those concepts.
4. Keep module filenames prefixed `N-` in story order. Create a lesson `README.md` for each new folder and explain how the example evolves.
5. Declare direct imports in `pyproject.toml` and run `uv sync` when dependencies change.
6. Compile changed modules, exercise deterministic functions, and run the documented commands with a real local model where applicable.
7. Update this plan and the current checkpoint only after verification passes. Include exact run commands and any unverified setup such as optional tracing credentials.

## Prerequisites

Install these tools:

- Python 3.11 or newer
- [UV](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/download)

The default model is `gemma4:e4b`, which supports tool calling. You need enough memory and compute for your chosen local model.

## Quick start

Run Python commands from the repository root unless a tutorial provides a lesson-folder alternative.

1. Create the shared virtual environment and install dependencies:

   ```bash
   uv sync
   ```

2. Pull the default model:

   ```bash
   ollama pull gemma4:e4b
   ```

3. Start Ollama if it is not already running:

   ```bash
   ollama serve
   ```

   Keep that terminal open. Desktop installations may already run Ollama as a background service.

4. In another terminal, run the first agent:

   ```bash
   uv run python 01-simple-agent/code/1-simple_agent.py
   ```

   The script runs from top to bottom and intentionally has no `main()` function or CLI arguments.

5. Try another city by replacing `San Francisco` in the user message inside `01-simple-agent/code/1-simple_agent.py`, then rerun the script.

The weather tool is deterministic, so the first lesson needs no weather API or API key.

## Choose another local model

Pull another tool-capable model:

```bash
ollama pull qwen3:8b
```

Then edit the relevant module and change the model tag:

```python
model=ChatOllama(model="qwen3:8b", temperature=0),
```

Run the module again. You can inspect installed tags with `ollama list`.

## Optional LangSmith tracing

Local execution does not require LangSmith. To inspect supported agent runs, create a LangSmith API key and set these variables before running a module.

Windows PowerShell:

```powershell
$env:LANGSMITH_TRACING = "true"
$env:LANGSMITH_API_KEY = "your-api-key"
$env:LANGSMITH_PROJECT = "agents-step-by-step"
```

macOS or Linux:

```bash
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="your-api-key"
export LANGSMITH_PROJECT="agents-step-by-step"
```

Do not commit your API key or `.env` file. Tracing and Langfuse will be covered in `03-tracing`.

## Repository layout

```text
agents-step-by-step/
├── 01-simple-agent/
│   ├── simple-agent-readme.md       # Folder purpose and module map
│   ├── code/
│   │   ├── 1-simple_agent.py
│   │   ├── 2-multiple_tools.py
│   │   ├── 3-multiple_tools_with_model.py
│   │   ├── 4-user_input_tools.py
│   │   ├── 5-structured_output.py
│   │   ├── 6-stateless_chat.py
│   │   ├── 7-interactive_stateless_chat.py
│   │   ├── 8-conversation_memory.py
│   │   ├── 9-agent_state.py
│   │   └── 10-langchain_memory.py
│   └── tutorials/
│       ├── concept-langchain-agentstate.md
│       ├── concept-langchain-inmemory-checkpoint.md
│       ├── interactive/
│       │   ├── agentstate/          # Related AgentState diagrams
│       │   ├── inmemory-checkpoint/ # Related checkpoint diagrams
│       │   └── simple-agent-diagram-1-agent-loop.html
│       └── concept-simple-agent.md  # Detailed lesson tutorial
├── 02-agent-loop/
│   ├── agent-loop-readme.md         # Folder purpose and module map
│   ├── code/
│   │   ├── 1-manual_agent_loop.py   # Manual model-tool-result loop
│   │   └── 2-langchain_agent_loop.py # Same loop with create_agent
│   └── tutorials/
│       ├── interactive/
│       │   └── agent-loop/          # Related execution and message diagrams
│       ├── concept-agent-loop.md    # Guided study package and decision log
│       └── README.md                # Side-by-side comparison
├── docs/                            # Design and implementation records
├── .gitignore                       # Ignored environments, caches, and local settings
├── AGENTS.md                        # Conventions for future modules and contributors
├── pyproject.toml                   # Shared UV project and dependencies
└── uv.lock                          # Reproducible dependency resolution
```

Folders named `03-tracing` and later are planned and will appear as they are implemented.

## Conventions for the next module

Read [AGENTS.md](AGENTS.md) before changing the project. Preserve the numbered folder and module order, add one main concept at a time, use UV, update the tutorials with code changes, and verify the exact learner commands.

## Official references

- [LangChain Python overview](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [UV documentation](https://docs.astral.sh/uv/)
- [Ollama documentation](https://docs.ollama.com/)
