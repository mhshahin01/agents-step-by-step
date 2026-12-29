# Concept: Explicit agent workflows with LangGraph

Learn how to build a stateful graph, expose an agent's model-and-tool loop, and restore conversation state with checkpoints. Every example runs locally, and the weather tool returns deterministic learning data.

> **About the diagrams:** These links open the hosted interactive versions on GitHub Pages.
>
> | Diagram | What you can do | Tutorial section |
> | --- | --- | --- |
> | [1. LangGraph agent loop](https://mhshahin01.github.io/agents-step-by-step/04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-1-agent-loop.html) | Step through the model decision, tool execution, returning edge, and final answer. | Part 3 |
> | [2. LangGraph checkpoint memory](https://mhshahin01.github.io/agents-step-by-step/04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-2-memory.html) | Compare same-thread restoration with separate-thread state. | Part 4 |

## Table of contents

1. [Learn LangGraph step by step](#part-1-learn-langgraph-step-by-step)
2. [Module 1: Deterministic state graph](#part-2-module-1-deterministic-state-graph)
3. [Module 2: Explicit agent workflow](#part-3-module-2-explicit-agent-workflow)
4. [Module 3: Checkpoint-backed memory](#part-4-module-3-checkpoint-backed-memory)
5. [Decision log](#part-5-decision-log)
6. [Experiments and failure cases](#part-6-experiments-and-failure-cases)
7. [Concepts glossary](#part-7-concepts-glossary)
8. [Recap and knowledge check](#part-8-recap-and-knowledge-check)

## Part 1: Learn LangGraph step by step

### One-line definition

**LangGraph** is a framework for running stateful workflows as graphs of nodes connected by fixed or conditional edges.

### Everyday analogy

Think of an assembly line with a shared clipboard. LangChain supplies the model and tool interfaces used at a station. LangGraph defines the stations, clipboard, and signposts. Each station reads the clipboard, completes one job, and adds its result. Signposts between stations choose the next destination. A saved clipboard lets a later shift continue the same job.

The clipboard is the state, stations are nodes, signposts are edges, and the saved clipboard is a checkpoint.

### LangChain and LangGraph responsibilities

**LangChain** provides standard interfaces for models, tools, prompts, and messages, plus higher-level agents such as `create_agent`. **LangGraph** controls explicit execution through state, nodes, edges, and checkpoints. LangGraph can also orchestrate plain Python functions without LangChain.

In [`02-agent-loop/code/2-langchain_agent_loop.py`](../../02-agent-loop/code/2-langchain_agent_loop.py), `create_agent` supplies the model-tool-result loop. This lesson keeps LangChain's model and tool integration but uses LangGraph to make the orchestration visible.

| Responsibility | LangChain | LangGraph in this lesson |
| --- | --- | --- |
| Model access | `ChatOllama` provides a standard chat-model interface | The `assistant` node decides when to invoke the model |
| Tool integration | `@tool` describes the weather function, and `bind_tools` supplies its schema to the model | `ToolNode` executes the requested tool |
| Agent loop | `create_agent` supplies a ready-made loop | The `assistant` node, `tools` node, and returning edge expose the loop |
| Message state | Message classes represent model interactions | `MessagesState` accumulates those messages |
| Routing | The model response can contain a structured tool request | `tools_condition` selects the tool or end path |
| Memory | Higher-level agents can accept a checkpointer | Graph compilation and `thread_id` make state restoration explicit |

### Core ideas

1. **State** is the data available during execution.
2. **Nodes** are functions or runnable objects that read state and return updates.
3. **Edges** connect nodes and control execution order.
4. **Conditional edges** choose the next path from the current state.
5. **Reducers** define how updates merge into state. `MessagesState` includes a message reducer.
6. **Checkpoints** save state so later invocations can restore it.
7. **Thread IDs** identify separate checkpointed conversations.

### When to use LangChain, LangGraph, or plain Python

| Situation | Best fit | Reason |
| --- | --- | --- |
| A prompt, model call, and output parser form a simple sequence | LangChain | Standard components handle the sequence without graph setup |
| LangChain's standard agent loop already meets the goal | LangChain with `create_agent` | The ready-made loop needs less orchestration code |
| You need to inspect or control each orchestration step | LangGraph | Nodes and edges make responsibilities visible |
| Execution branches or loops from model output or application data | LangGraph | Conditional edges and returning edges represent those paths |
| A workflow needs resumable or thread-scoped state | LangGraph | Checkpointers integrate with graph execution |
| Multiple nodes or agents share structured state | LangGraph | A state schema and reducers coordinate their updates |
| Ordinary functions follow a fixed sequence with no branching, looping, pausing, or resuming | Plain Python | Direct function calls are smaller and clearer |

### Common mistakes

- Returning a replacement state when a node should return only its changed fields.
- Connecting the tool node to `END` instead of returning its result to the assistant.
- Binding tools to `ToolNode` without binding them to the model.
- Passing a new `thread_id` when a conversation should resume.
- Expecting `InMemorySaver` to survive a process restart.
- Treating a successful process exit as proof that the model actually called the tool.

### How LangGraph shows up in interviews

**Question:** What is the difference between LangChain and LangGraph?

**Answer:** LangChain provides model and tool building blocks, while LangGraph controls stateful execution with explicit branches, loops, and checkpoints.

**Question:** What is the difference between a node and an edge?

**Answer:** A node performs work and returns a state update, while an edge determines where execution goes next.

**Question:** How does an agent loop end in LangGraph?

**Answer:** A conditional edge inspects the latest model response and routes to `END` when no further action is required.

**Question:** How does checkpoint memory select a conversation?

**Answer:** The invocation supplies a configurable thread ID, and the checkpointer restores the state associated with that thread.

## Part 2: Module 1: Deterministic state graph

Open [`1-state_graph.py`](../code/1-state_graph.py). This module uses Python functions only, so model variability cannot hide the state transitions.

### Define the state

```python
class WeatherState(TypedDict):
    city: str
    forecast: str
    answer: str
```

The graph starts with all three fields. The initial `forecast` and `answer` values are empty strings.

### Return partial updates from nodes

```python
def fetch_forecast(state: WeatherState) -> dict[str, str]:
    return {"forecast": get_weather(state["city"])}


def format_answer(state: WeatherState) -> dict[str, str]:
    answer = f"Weather for {state['city']}: {state['forecast']}"
    return {"answer": answer}
```

`fetch_forecast` changes only `forecast`. `format_answer` reads the updated forecast and changes only `answer`. LangGraph merges each returned dictionary into the current state.

### Connect fixed edges

```python
workflow = StateGraph(WeatherState)
workflow.add_node("fetch_forecast", fetch_forecast)
workflow.add_node("format_answer", format_answer)
workflow.add_edge(START, "fetch_forecast")
workflow.add_edge("fetch_forecast", "format_answer")
workflow.add_edge("format_answer", END)
graph = workflow.compile()
```

```mermaid
flowchart LR
    S([START]) --> F[fetch_forecast]
    F --> R[format_answer]
    R --> E([END])
```

This path is fixed. Every invocation visits the two nodes in the same order.

### Stream the state values

```python
initial_state = {"city": "San Francisco", "forecast": "", "answer": ""}
states = list(graph.stream(initial_state, stream_mode="values"))
for state in states:
    print(state)
```

With LangGraph 1.3.6, `stream_mode="values"` emits the initial state followed by the state after each node.

### Run module 1

From the repository root:

```bash
uv run python 04-langgraph-workflow/code/1-state_graph.py
```

Verified output:

```text
{'city': 'San Francisco', 'forecast': '', 'answer': ''}
{'city': 'San Francisco', 'forecast': "It's always sunny in San Francisco!", 'answer': ''}
{'city': 'San Francisco', 'forecast': "It's always sunny in San Francisco!", 'answer': "Weather for San Francisco: It's always sunny in San Francisco!"}
```

The city survives both updates. The forecast appears after node 1, and the answer appears after node 2.

## Part 3: Module 2: Explicit agent workflow

> **Interactive version:** [Diagram 1: LangGraph agent loop](https://mhshahin01.github.io/agents-step-by-step/04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-1-agent-loop.html). Start with the model decision, then follow the tool result back to the assistant.

Open [`2-agent_workflow.py`](../code/2-agent_workflow.py). This module uses local Gemma to choose and execute the same weather tool through visible graph responsibilities.

### Use message state

```python
workflow = StateGraph(MessagesState)
```

`MessagesState` provides a `messages` field and a reducer that accumulates messages. Nodes return new messages in a list instead of manually replacing the complete history.

### Bind the tool and define the assistant node

```python
model = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools([get_weather])


def assistant(state: MessagesState) -> dict[str, list[BaseMessage]]:
    response = model.invoke(state["messages"])
    return {"messages": [response]}
```

`bind_tools` tells the model which tool schema it may request. The assistant node adds the model response to state. That response can contain a tool request or a final answer.

### Add the tool node and conditional route

```python
workflow.add_node("assistant", assistant)
workflow.add_node("tools", ToolNode([get_weather]))
workflow.add_edge(START, "assistant")
workflow.add_conditional_edges("assistant", tools_condition)
workflow.add_edge("tools", "assistant")
graph = workflow.compile()
```

`ToolNode` executes the requested Python function. `tools_condition` inspects the latest assistant message:

- A tool request routes to `tools`.
- A response without a tool request routes to `END`.

```mermaid
flowchart LR
    S([START]) --> A[assistant]
    A --> C{tools_condition}
    C -->|tool request| T[tools]
    T --> A
    C -->|final response| E([END])
```

The `tools -> assistant` edge is essential. It gives the model the tool result so it can produce the final response.

### Run module 2

Make sure Ollama is running, then execute:

```bash
uv run python 04-langgraph-workflow/code/2-agent_workflow.py
```

The verified run produced this sequence. Tool-call IDs are unique for each run, and response wording can vary.

```text
SystemMessage: You are a helpful weather assistant. Always use get_weather for weather questions.
HumanMessage: What's the weather in San Francisco?
AIMessage:
Tool calls: [{'name': 'get_weather', 'args': {'city': 'San Francisco'}, ...}]
ToolMessage: It's always sunny in San Francisco!
AIMessage: It's always sunny in San Francisco!
```

The blank first `AIMessage` content is expected in this run because that message carries a structured tool request. The final `AIMessage` contains the natural-language answer.

## Part 4: Module 3: Checkpoint-backed memory

> **Interactive version:** [Diagram 2: LangGraph checkpoint memory](https://mhshahin01.github.io/agents-step-by-step/04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-2-memory.html). Compare the restored `learner-1` state with the separate `learner-2` state.

Open [`3-memory_workflow.py`](../code/3-memory_workflow.py). The graph keeps the same assistant, conditional route, tool node, and returning edge.

### Compile with a checkpointer

```python
checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)
config = {"configurable": {"thread_id": "learner-1"}}
```

The checkpointer saves graph state. The configurable `thread_id` selects the conversation to save or restore. `InMemorySaver` keeps this data for the current Python process.

### Reuse one thread across invocations

```python
first_result = graph.invoke(
    {
        "messages": [
            SystemMessage(content="You are a helpful weather assistant. Always use get_weather for weather questions."),
            HumanMessage(content="What's the weather in San Francisco?"),
        ]
    },
    config,
)

second_result = graph.invoke(
    {"messages": [HumanMessage(content="Which city did I ask about?")]},
    config,
)
```

The second invocation supplies only the new user message. The checkpointer restores the earlier system message, weather question, tool request, tool result, and final answer before the assistant runs again.

### Compare a separate thread

```python
fresh_result = graph.invoke(
    {
        "messages": [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Which city did I ask about?"),
        ]
    },
    {"configurable": {"thread_id": "learner-2"}},
)
```

`learner-2` has separate state. Its history contains only this invocation's system message, user question, and direct AI response.

### Run module 3

```bash
uv run python 04-langgraph-workflow/code/3-memory_workflow.py
```

The verified run included:

```text
First answer: It's always sunny in San Francisco!
Remembered answer: You asked about San Francisco.
Separate thread answer: I don't have any record of a city you asked about in this conversation. Could you please tell me which city you are referring to?
```

The script also prints the restored message history. Inspect it to confirm that the second invocation contains both user turns and the earlier weather-tool exchange.

## Part 5: Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | Deterministic graph first | Begin with typed weather state and two Python nodes. | A model-backed first example would make state transitions harder to isolate. | Learners can verify every state value. |
| AD-02 | Partial node updates | Return only fields changed by each node. | Returning full state would hide the merge responsibility and discard fields in other graph designs. | Reducers and state ownership become visible. |
| AD-03 | Stream values | Print initial state and state after each node. | Printing only the final answer would hide intermediate updates. | The console demonstrates graph execution directly. |
| AD-04 | Message state for agents | Use `MessagesState` for model-backed graphs. | A custom message list would require manual history handling. | The built-in reducer accumulates messages. |
| AD-05 | Explicit assistant node | Invoke the tool-bound model inside one named node. | An implicit agent harness would hide the responsibility being taught. | Learners can inspect model input and output at one boundary. |
| AD-06 | Prebuilt tool routing | Use `ToolNode` and `tools_condition`. | Custom tool execution and routing would add unrelated boilerplate. | The example stays small while the graph path remains explicit. |
| AD-07 | Return tool results | Connect `tools` back to `assistant`. | Ending after the tool would leave the model without a chance to use the result. | The graph can produce a final natural-language answer. |
| AD-08 | In-memory checkpoints | Compile the memory graph with `InMemorySaver`. | A database-backed checkpointer would add setup unrelated to the memory concept. | State restoration works locally for the current process. |
| AD-09 | Two related invocations | Ask a weather question, then ask which city was requested. | An interactive chat loop would make verification less reproducible. | Same-thread recall can be asserted directly. |
| AD-10 | Fresh-thread comparison | Invoke the same question with `learner-2`. | Same-thread success alone would not demonstrate isolation. | Learners see both restoration and separation. |
| AD-11 | Existing local stack | Reuse Gemma, Ollama, UV, and installed LangGraph. | A hosted model or new dependency would obscure the orchestration lesson. | Core execution remains local and reproducible. |
| AD-12 | Behavior assertions | Inspect tool calls, message IDs, final messages, and fresh-thread length. | Exit status alone would miss routing and memory mistakes. | Verification covers the actual learning outcomes. |

### Decisions needing learner sign-off

| ID | Question for the learner |
| --- | --- |
| AD-08 | Does the learning scenario need process-local memory, or a later persistent checkpointer? |
| AD-11 | Is `gemma4:e4b` installed and suitable for local tool calling on this machine? |

### The three to name out loud in an interview

1. **AD-02 and AD-04:** Nodes return updates, and reducers determine how those updates become the next state.
2. **AD-06 and AD-07:** Conditional routing selects the tool or end path, while the returning edge closes the agent loop.
3. **AD-08 and AD-10:** Checkpoints restore state by thread ID, and separate threads isolate conversations.

## Part 6: Experiments and failure cases

### Experiments

1. Change `San Francisco` to `New York` in module 1 and assert the new city in both node updates.
2. Add a `normalize_city` node before `fetch_forecast` and update the fixed edges to include it.
3. Ask module 2 a non-weather question such as `What is 2 + 2?`. Inspect how `tools_condition` can route directly to `END`.
4. Change the city in the first invocation of module 3 and verify that the second answer recalls the new city.
5. Reuse `learner-2` for another question and inspect how its separate history grows.
6. Enable the optional LangSmith setup from lesson 03 and compare the graph nodes with the hosted run tree.

### Troubleshooting

| Symptom | What to check | Remedy |
| --- | --- | --- |
| Ollama connection error | Whether the local service is running | Start the desktop service or run `ollama serve` |
| `model 'gemma4:e4b' not found` | Installed model tags | Run `ollama list`, then `ollama pull gemma4:e4b` |
| LangGraph import fails | Shared environment installation | Run `uv sync` from the repository root |
| Model answers without calling `get_weather` | Tool binding, system prompt, and tool schema | Verify `bind_tools([get_weather])`, keep the weather instruction, and use a tool-capable local model |
| Tool executes but no final model answer appears | Edge leaving `tools` | Connect `tools` back to `assistant` |
| State field disappears | Node return value | Return a partial update with the changed fields instead of replacing unrelated state |
| Second invocation forgets the city | Invocation configuration | Use the same compiled graph, checkpointer, and `thread_id` |
| Two conversations share messages | Thread selection | Give each conversation a distinct `thread_id` |
| Memory disappears after restarting Python | Checkpointer lifetime | Use `InMemorySaver` for the current process, and choose a persistent checkpointer for a later production workflow |

## Part 7: Concepts glossary

| # | Concept | Simple explanation | Where it appears |
| --- | --- | --- | --- |
| 1 | State | Data available to the graph during execution | Every module |
| 2 | Node | A unit of work that reads state and returns an update | Forecast, assistant, and tool nodes |
| 3 | Edge | A connection that controls execution order | Fixed graph paths |
| 4 | Conditional edge | A route selected from current state | `tools_condition` |
| 5 | `START` | The graph's entry point | Every graph |
| 6 | `END` | The graph's terminal point | Every graph |
| 7 | Reducer | Logic that merges updates into state | `MessagesState` message handling |
| 8 | `MessagesState` | A predefined state schema with message accumulation | Modules 2 and 3 |
| 9 | `ToolNode` | A prebuilt node that executes model-requested tools | Modules 2 and 3 |
| 10 | Tool binding | Supplying tool schemas to the model | `bind_tools` |
| 11 | Checkpointer | Storage used to save and restore graph state | Module 3 |
| 12 | `InMemorySaver` | A checkpointer that keeps data for the current process | Module 3 |
| 13 | Thread ID | The configurable key for one checkpointed conversation | `learner-1` and `learner-2` |
| 14 | Streaming | Emitting execution values as the graph runs | Module 1 state output |
| 15 | Invocation | One call to the compiled graph | `graph.invoke` |

## Part 8: Recap and knowledge check

You built one deterministic graph and one explicit agent graph, then added thread-scoped memory. Nodes perform work, edges control execution, reducers merge updates, and checkpoints restore state.

You should be able to answer:

1. What does a node return to the graph?
2. Why does the tool node connect back to the assistant?
3. Which two paths can `tools_condition` select in these examples?
4. What does `MessagesState` provide for the agent graphs?
5. Why can the second memory invocation supply only a new user message?
6. Why does `learner-2` have a separate history?

Next, `05-human-approval` will add a pause for learner confirmation before selected tool execution.

## Official references

- [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview)
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
