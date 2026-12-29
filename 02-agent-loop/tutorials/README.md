# 02: Understand the agent loop

In `01-simple-agent`, LangChain executed tools and managed messages for you. This folder runs the same weather scenario twice so you can see what happens under the hood and what the framework handles.

> **Study package:** Start with the [agent-loop tutorial](concept-agent-loop.md), then use its [execution diagram](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-1-execution.html) and [message-history diagram](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-2-messages.html) to follow each transition interactively.

## Learning goals

- Understand that a model requests a tool call, but Python executes the function.
- Implement a small agent loop manually.
- Add tool results to the message history with matching IDs.
- Compare the manual loop with LangChain `create_agent`.

> **Interactive diagram:** [Follow the agent loop](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/simple-agent-diagram-1-agent-loop.html) from the first lesson and compare each step with the code below.

## The mental model

An agent repeats these steps until the model has no more tool requests:

1. Send the conversation to the model.
2. Inspect the model's response for tool calls.
3. Execute requested Python functions.
4. Append a `ToolMessage` for each result.
5. Send the updated conversation back to the model.
6. Stop when the model returns a final answer.

The model chooses tools. It does not execute Python.

## Module 1: Build the loop manually

Open [`1-manual_agent_loop.py`](../code/1-manual_agent_loop.py).

### Bind the tool and create messages

```python
model = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools([get_weather])

messages = [
    SystemMessage("You are a helpful weather assistant. Use get_weather for weather questions."),
    HumanMessage("What's the weather in San Francisco?"),
]
```

`bind_tools` describes `get_weather` to the model. It does not create an agent. The two message objects start the conversation.

### Call the model and inspect its response

```python
response = model.invoke(messages)
messages.append(response)

if not response.tool_calls:
    break
```

Each iteration adds the model's response to the history. A response with tool calls needs another iteration. A response without tool calls ends the loop.

### Execute the function and preserve its result

```python
for call in response.tool_calls:
    if call["name"] == "get_weather":
        result = get_weather(**call["args"])
        messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
```

This code performs three jobs that LangChain previously handled:

1. It reads the function name and arguments selected by the model.
2. It executes the Python function with those arguments.
3. It creates a `ToolMessage` containing the result.

`tool_call_id` connects the result to the exact request. This matters when a model requests more than one tool call.

### Stop at the final answer

```python
print("3. Model responded:", response.text)
```

On the next iteration, the model sees the tool result and produces a final response with no tool calls. That exits the loop.

## Run the manual loop

From the repository root:

```bash
uv run python 02-agent-loop/code/1-manual_agent_loop.py
```

From `02-agent-loop` in Windows PowerShell:

```powershell
uv run .\code\1-manual_agent_loop.py
```

From `02-agent-loop` on macOS or Linux:

```bash
uv run code/1-manual_agent_loop.py
```

A real run produced this sequence:

```text
1. Model requested a tool: {'name': 'get_weather', 'args': {'city': 'San Francisco'}, ...}
2. Python returned: It's always sunny in San Francisco!
3. Model responded: It's always sunny in San Francisco!

Message history:
SystemMessage: You are a helpful weather assistant. Use get_weather for weather questions.
HumanMessage: What's the weather in San Francisco?
AIMessage:
ToolMessage: It's always sunny in San Francisco!
AIMessage: It's always sunny in San Francisco!
```

The empty `AIMessage` content is expected here: that message carries the tool call rather than natural-language text.

## Module 2: Let LangChain run the loop

Open [`2-langchain_agent_loop.py`](../code/2-langchain_agent_loop.py). It uses the same model, tool, system prompt, and user question.

```python
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Use get_weather for weather questions.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)
```

The harness supplies the model-tool-result loop. The module only prints the resulting messages.

From the repository root:

```bash
uv run python 02-agent-loop/code/2-langchain_agent_loop.py
```

From `02-agent-loop` in Windows PowerShell:

```powershell
uv run .\code\2-langchain_agent_loop.py
```

From `02-agent-loop` on macOS or Linux:

```bash
uv run code/2-langchain_agent_loop.py
```

The message sequence contains the same important steps:

```text
HumanMessage: What's the weather in San Francisco?
AIMessage:
ToolMessage: It's always sunny in San Francisco!
AIMessage: It's always sunny in San Francisco!
```

The system prompt is part of the agent configuration, so it does not need to appear in the returned user-message list.

## Compare the responsibilities

| Responsibility | Manual loop | `create_agent` |
| --- | --- | --- |
| Describe tools to the model | `bind_tools([get_weather])` | `tools=[get_weather]` |
| Invoke the model | You call `model.invoke(messages)` | The harness calls it |
| Inspect `tool_calls` | You inspect the response | The harness inspects it |
| Execute Python | You call `get_weather(...)` | The harness calls it |
| Create tool results | You create `ToolMessage` objects | The harness creates them |
| Match request and result | You preserve `tool_call_id` | The harness preserves it |
| Stop the loop | You check for no tool calls | The harness checks |
| Final state | You maintain `messages` | The harness returns it |

The important lesson is that LangChain provides an agent harness around the model. The model still selects tools, and Python still executes them.

## Experiments

1. Change the city in both modules and compare the message histories.
2. Print `response.tool_calls` immediately after every manual model invocation.
3. Remove the `ToolMessage` append and observe why the next model call lacks the tool result.
4. Add a second tool to the manual example and write the function-selection logic for it.
5. Compare how much code each approach needs for these experiments.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `model ... not found` | Run `ollama list`, then `ollama pull gemma4:e4b` |
| Connection error | Start Ollama with `ollama serve` or start its desktop service |
| The model answers without a tool | Keep the provided system prompt and use a tool-capable model |
| `dict object has no attribute content` | Use message objects such as `SystemMessage` and `HumanMessage`, then access `.content` on every message |
| Tool result cannot be matched to a request | Preserve the original `call["id"]` as `tool_call_id` |

## Recap

You built the agent loop manually, then used LangChain to perform the same coordination. You can now explain the model → tool call → Python execution → tool result → final response sequence.

Next, `03-tracing` will show how to inspect these steps with observability tools.

## Official references

- [LangChain Python overview](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [LangChain short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
