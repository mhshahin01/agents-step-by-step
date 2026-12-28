# LangGraph Workflow Lesson Design

## Purpose

Create `04-langgraph-workflow` as a three-module lesson that makes agent orchestration explicit after learners have used LangChain's `create_agent` harness. The lesson progresses from a deterministic state graph to a model-and-tool agent loop, then adds checkpoint-backed conversation memory.

Success means a learner can explain state, nodes, edges, conditional routing, and checkpointing; run every module locally with Gemma through Ollama; and inspect the state or messages produced at each stage.

## Approved module sequence

1. `1-state_graph.py`: introduce graph fundamentals through a deterministic weather workflow.
2. `2-agent_workflow.py`: expose the model-tool-result loop with explicit nodes and conditional edges.
3. `3-memory_workflow.py`: preserve messages across invocations with an in-memory checkpointer and a thread ID.

The third module extends the second module's behavior. The first module stands alone so graph fundamentals remain readable without model variability.

## Lesson structure

```text
04-langgraph-workflow/
├── langgraph-workflow-readme.md
├── code/
│   ├── 1-state_graph.py
│   ├── 2-agent_workflow.py
│   └── 3-memory_workflow.py
└── tutorials/
    ├── concept-langgraph-workflow.md
    └── interactive/
        └── langgraph-workflow/
            ├── langgraph-workflow-diagram-1-agent-loop.html
            └── langgraph-workflow-diagram-2-memory.html
```

The folder guide provides the module map, recommended reading order, exact commands, and links to the tutorial and diagrams. The main tutorial explains the new concepts, code, execution flow, expected output, experiments, troubleshooting, recap, and official references. The first diagram steps through the explicit agent loop. The second shows how a checkpointer restores state for a thread.

Update the root `README.md` only after the modules and their verification pass. Move the current checkpoint to lesson 04, add the three completed modules, and leave `05-human-approval` as the next lesson.

## Technology choices

Use the existing `langgraph 1.3.6` installation and its `StateGraph`, `MessagesState`, `START`, `END`, `ToolNode`, `tools_condition`, and `InMemorySaver` APIs. Continue using `ChatOllama(model="gemma4:e4b", temperature=0)` for model-backed modules. No new dependency is required.

Keep each script top-level and small, with hard-coded learning inputs and UTF-8 terminal output. Reuse the deterministic `get_weather(city: str) -> str` tool and its fixed sunny-weather response.

## Module 1: State graph fundamentals

Define a `WeatherState` typed dictionary with `city`, `forecast`, and `answer` string fields. Use two nodes:

1. `fetch_forecast` reads `city` and returns an update containing the deterministic `forecast`.
2. `format_answer` reads `city` and `forecast`, then returns an update containing the final `answer`.

Connect the nodes with `START -> fetch_forecast -> format_answer -> END`. Compile the graph and stream it with an initial state containing San Francisco as the city and empty strings for the remaining fields. Use `stream_mode="values"` to print the state after each node so learners can see partial updates accumulate into the final state.

The teaching focus is the difference between the full state and the partial dictionary returned by each node. The deterministic example makes node order and state updates easy to verify.

## Module 2: Explicit agent workflow

Use `MessagesState` so LangGraph manages the message list with its built-in message reducer. Bind `get_weather` to `ChatOllama` and define two responsibilities:

1. An `assistant` node invokes the tool-capable model with `state["messages"]` and returns the model response in a message-list update.
2. A `ToolNode` executes requested tools and appends tool messages to the state.

Connect the graph as follows:

```text
START -> assistant -> tools_condition
                       |__ "tools" -> tools -> assistant
                       |__ END -> final state
```

Invoke the graph with `What's the weather in San Francisco?`. Print the message types and content in the final state. The expected sequence contains the user message, the model's `get_weather` request with `city="San Francisco"`, the tool result, and the model's final response.

The teaching focus is the responsibility that becomes visible at each step: the model node chooses an action, the conditional edge routes that action, the tool node executes it, and the returning edge gives the result back to the model.

## Module 3: Checkpoint-backed memory

Build the same assistant-and-tool graph with `InMemorySaver` passed to `compile` as the checkpointer. Use `config = {"configurable": {"thread_id": "learner-1"}}` for two invocations:

1. Ask for San Francisco's weather and let the explicit agent loop complete.
2. Ask `Which city did I ask about?` with the same thread ID.

Print the final response after each invocation and then print the message history. The second response should identify San Francisco using the restored message state.

The teaching focus is that the application supplies only the new message for the second invocation, while the checkpointer restores earlier messages for that thread. Explain that `InMemorySaver` keeps checkpoints for the current process and that a different thread ID selects a separate conversation.

## Data flow and state ownership

In module 1, each node reads the current typed state and returns only its changed fields. LangGraph merges those updates into the next state.

In modules 2 and 3, `MessagesState` owns the message history. The assistant and tool nodes return new messages, and the built-in reducer appends them. In module 3, the checkpointer saves and restores that state using the configured thread ID.

The model decides whether a tool call is needed. Graph edges determine where execution goes next. The deterministic Python tool supplies the weather text used in the final answer.

## Configuration and failure handling

Keep model and city configuration directly in the scripts, consistent with earlier foundational lessons. Document the expected setup failures and remedies:

- If Ollama is unavailable, start its desktop service or `ollama serve`.
- If the model tag is missing, run `ollama pull gemma4:e4b`.
- If the model answers without using the weather tool, inspect the system prompt, tool binding, and trace before changing the graph.
- If memory appears missing, confirm that both invocations use the same `thread_id` and the same compiled graph with its checkpointer.

Use the existing optional tracing lesson for deeper inspection. Core lesson 04 execution needs only local dependencies and Ollama.

## Verification

Run all verification from the repository root without adding a test framework:

1. Compile every module with `uv run python -m py_compile <path>`.
2. Exercise module 1 with direct Python assertions for node order, the forecast update, and the final answer.
3. Run `uv run python 04-langgraph-workflow/code/1-state_graph.py` and inspect the streamed state values.
4. Run `uv run python 04-langgraph-workflow/code/2-agent_workflow.py` with local Gemma and confirm the actual `get_weather` call, tool result, returning model call, and final response.
5. Run `uv run python 04-langgraph-workflow/code/3-memory_workflow.py` and confirm that the second invocation identifies San Francisco from the same thread.
6. Use direct assertions or an additional invocation to confirm that another thread ID starts with separate conversation state.
7. Check all local tutorial links and commands, view both interactive diagrams in a browser, and confirm that the folder guide and root roadmap match the implemented behavior.

Record any unavailable runtime verification precisely. Mark lesson 04 complete only after its real local-model runs pass.

## Assumptions

- The approved three-module sequence replaces the earlier two-module roadmap entry.
- Learners have completed the agent-loop and checkpoint-memory examples from lessons 01 and 02.
- Gemma `gemma4:e4b` remains the default tool-capable local model.
- `InMemorySaver` is sufficient for teaching thread-scoped checkpoint restoration in this lesson.
- Two related invocations provide a more reproducible memory demonstration than an interactive chat loop.
