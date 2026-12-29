# Agents Step by Step

Learn to build AI agents from zero to hero through small, runnable Python examples. Each module adds one clear concept, explains how it works, and runs locally with open-weight models.

[Open the interactive diagram gallery](https://mhshahin01.github.io/agents-step-by-step/) to explore all 17 diagrams on GitHub Pages.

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
- Optional [OpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai) and [Anthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic) integrations for comparing hosted model calls
- [UV](https://docs.astral.sh/uv/) for Python dependency and environment management
- [LangSmith](https://docs.langchain.com/langsmith/home) or [Langfuse](https://langfuse.com/docs) for optional tracing, evaluation, and debugging

## Learning plan

This README is the canonical roadmap and session checkpoint for the series. Lesson tutorials add detailed explanations and experiments.

### Current checkpoint

- **Completed:** `00-quick-intro`, modules `1-` through `3-`, `01-simple-agent`, modules `1-` through `10-`, `02-agent-loop`, modules `1-` through `2-`, `03-tracing`, modules `1-` through `2-`, and `04-langgraph-workflow`, modules `1-` through `3-`.
- **Session status:** the local `00-quick-intro` example, both local `03-tracing` examples, and all three local `04-langgraph-workflow` examples are verified. The LangGraph checks cover state updates, a real weather-tool loop, same-thread recall, and separate-thread state. A supplied hosted LangSmith run is documented with screenshots. Hosted model calls and hosted Langfuse traces await optional provider credentials.
- **Next coding task:** create `05-human-approval` and its first module, `code/1-tool_approval.py`.
- **Current model:** `gemma4:e4b` through Ollama.
- **Current direct dependencies:** `langchain`, `langchain-anthropic`, `langchain-ollama`, `langchain-openai`, `langgraph`, `langfuse`, `pydantic`, and `python-dotenv`.
- **Status convention:** modules appear here as completed only after their code, tutorial, links, and real local-model verification pass.

When resuming, continue with the next task rather than recreating completed modules.

### Completed: `00-quick-intro`

| Module | New capability | Run from the repository root |
| --- | --- | --- |
| [`1-initialize_model.py`](00-quick-intro/code/1-initialize_model.py) | Initialize and invoke a local Gemma chat model with `init_chat_model` or `ChatOllama` | `uv run python 00-quick-intro/code/1-initialize_model.py` |
| [`2-openai_model.py`](00-quick-intro/code/2-openai_model.py) | Make the same direct call with an optional hosted OpenAI model | `uv run python 00-quick-intro/code/2-openai_model.py` |
| [`3-anthropic_model.py`](00-quick-intro/code/3-anthropic_model.py) | Make the same direct call with an optional hosted Anthropic model | `uv run python 00-quick-intro/code/3-anthropic_model.py` |

Start with the [quick-intro folder guide](00-quick-intro/quick-intro-readme.md). The [agent-foundations tutorial](00-quick-intro/tutorials/concept-agent-foundations.md) explains models, prompts, messages, context, tools, agents, state, and memory, with two interactive diagrams. [Inside `init_chat_model`](00-quick-intro/tutorials/concept-init-chat-model.md) lets you switch models and providers in an interactive factory diagram. The local Ollama module was verified with a real model call. OpenAI and Anthropic calls require optional accounts and API keys.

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

### Completed: `03-tracing`

| Module | New capability | Run from the repository root |
| --- | --- | --- |
| [`1-langsmith_tracing.py`](03-tracing/code/1-langsmith_tracing.py) | Optional automatic LangSmith tracing through environment variables | `uv run python 03-tracing/code/1-langsmith_tracing.py` |
| [`2-langfuse_tracing.py`](03-tracing/code/2-langfuse_tracing.py) | Optional Langfuse callbacks with explicit activation and event flushing | `uv run python 03-tracing/code/2-langfuse_tracing.py` |

Start with the [tracing folder guide](03-tracing/tracing-readme.md). Setup, comparisons, troubleshooting, and the interactive observability diagram are in the [tracing tutorial](03-tracing/tutorials/concept-tracing.md). The [LangSmith deep dive](03-tracing/tutorials/concept-langsmith.md#read-a-real-langsmith-run) adds a real-run screenshot walkthrough alongside trace concepts, `.env` configuration, and Langfuse tradeoffs. Both modules were verified locally without credentials. Your own hosted traces require optional account setup.

### Completed: `04-langgraph-workflow`

| Module | New capability | Run from the repository root |
| --- | --- | --- |
| [`1-state_graph.py`](04-langgraph-workflow/code/1-state_graph.py) | Build a deterministic graph with typed state, nodes, fixed edges, and streamed state updates | `uv run python 04-langgraph-workflow/code/1-state_graph.py` |
| [`2-agent_workflow.py`](04-langgraph-workflow/code/2-agent_workflow.py) | Expose the assistant, conditional routing, tool execution, and returning model call | `uv run python 04-langgraph-workflow/code/2-agent_workflow.py` |
| [`3-memory_workflow.py`](04-langgraph-workflow/code/3-memory_workflow.py) | Restore checkpointed messages by thread ID and isolate separate conversations | `uv run python 04-langgraph-workflow/code/3-memory_workflow.py` |

Start with the [LangGraph workflow folder guide](04-langgraph-workflow/langgraph-workflow-readme.md). The [LangGraph workflow tutorial](04-langgraph-workflow/tutorials/concept-langgraph-workflow.md) explains state updates, explicit agent orchestration, checkpoint memory, experiments, and troubleshooting. Its two interactive diagrams cover the agent loop and thread-scoped memory. All three modules were verified locally, including real Gemma tool calls and same-thread memory restoration.

### Next folders

#### `05-human-approval` (next)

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

1. Read this checkpoint, `AGENTS.md`, and the relevant lesson folder guide and tutorial.
2. Implement only the next uncompleted module. Preserve earlier files and any learner edits.
3. Keep code minimal and add clear explanatory comments. Use top-level scripts without `main()` or CLI machinery unless the lesson teaches those concepts.
4. Keep module filenames prefixed `N-` in story order. Create a root `<use-case>-readme.md` guide for each new folder and explain how the example evolves.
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

4. In another terminal, run your first direct model call:

   ```bash
   uv run python 00-quick-intro/code/1-initialize_model.py
   ```

   The script runs from top to bottom and intentionally has no `main()` function or CLI arguments. It prints the initialized model classes and Gemma's response.

5. Continue to the first agent, which adds a deterministic weather tool:

   ```bash
   uv run python 01-simple-agent/code/1-simple_agent.py
   ```

6. Try another city by replacing `San Francisco` in the user message inside `01-simple-agent/code/1-simple_agent.py`, then rerun the script.

The local introduction needs no model API key. The optional OpenAI and Anthropic examples in `00-quick-intro` use hosted credentials and may incur charges. The weather tool needs no weather API or API key.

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

## Optional hosted tracing

Local execution does not require LangSmith or Langfuse credentials. To enable hosted tracing, copy the sample configuration and add your own keys to `.env`.

Windows PowerShell:

```powershell
Copy-Item .env-sample .env
```

macOS or Linux:

```bash
cp .env-sample .env
```

For LangSmith, edit `.env` with your own values:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-api-key
LANGSMITH_PROJECT=agents-step-by-step
```

Both tracing modules call `load_dotenv()` before reading their settings. Terminal environment variables override matching `.env` values. The sample keeps hosted tracing disabled by default.

Do not commit your API key or `.env` file. Configuration for both backends is covered in the [tracing lesson](03-tracing/tracing-readme.md).

## Repository layout

```text
agents-step-by-step/
├── 00-quick-intro/
│   ├── quick-intro-readme.md        # Folder purpose and module map
│   ├── code/
│   │   ├── 1-initialize_model.py    # Local Ollama model initialization and invocation
│   │   ├── 2-openai_model.py        # Optional hosted OpenAI model
│   │   └── 3-anthropic_model.py     # Optional hosted Anthropic model
│   └── tutorials/
│       ├── concept-agent-foundations.md
│       └── interactive/
│           └── agent-foundations/   # Request-path and building-block diagrams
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
├── 03-tracing/
│   ├── tracing-readme.md            # Folder purpose and module map
│   ├── code/
│   │   ├── 1-langsmith_tracing.py
│   │   └── 2-langfuse_tracing.py
│   └── tutorials/
│       ├── concept-tracing.md
│       ├── concept-langsmith.md     # LangSmith concepts and real-run walkthrough
│       ├── images/
│       │   └── langsmith/           # Trace overview, run tree, and message details
│       └── interactive/
│           ├── tracing/             # Observability path comparison
│           └── langsmith/           # Trace flow and backend-fit diagrams
├── 04-langgraph-workflow/
│   ├── langgraph-workflow-readme.md # Folder purpose and module map
│   ├── code/
│   │   ├── 1-state_graph.py         # Deterministic state and fixed edges
│   │   ├── 2-agent_workflow.py      # Explicit assistant and tool loop
│   │   └── 3-memory_workflow.py     # Thread-scoped checkpoint memory
│   └── tutorials/
│       ├── concept-langgraph-workflow.md
│       └── interactive/
│           └── langgraph-workflow/  # Agent-loop and memory diagrams
├── docs/                            # Design and implementation records
├── .env-sample                      # Safe model and tracing configuration placeholders
├── .gitignore                       # Ignored environments, caches, and local settings
├── AGENTS.md                        # Local contributor rules, ignored by Git
├── pyproject.toml                   # Shared UV project and dependencies
└── uv.lock                          # Reproducible dependency resolution
```

Folders named `05-human-approval` and later are planned and will appear as they are implemented.

## Conventions for the next module

Read `AGENTS.md` before changing the project. Preserve the numbered folder and module order, add one main concept at a time, use UV, update the tutorials with code changes, and verify the exact learner commands.

## Official references

- [LangChain Python overview](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain OpenAI integration](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [LangChain Anthropic integration](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
- [LangChain structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [UV documentation](https://docs.astral.sh/uv/)
- [Ollama documentation](https://docs.ollama.com/)
