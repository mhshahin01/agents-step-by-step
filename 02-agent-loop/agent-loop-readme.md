# Agent loop: folder guide and module map

Learn what an agent harness does by implementing the model-tool-result loop yourself, then running the same weather scenario with LangChain `create_agent`.

## Start here

1. Read the [side-by-side lesson tutorial](tutorials/README.md).
2. Run the manual module and inspect every message.
3. Run the LangChain module and compare the same responsibilities.
4. Use the [concept guide](tutorials/concept-agent-loop.md) and interactive diagrams for a deeper walkthrough.

Complete the [simple-agent folder](../01-simple-agent/simple-agent-readme.md) first if tools, messages, or `create_agent` are new to you.

## Module map

| Module | What you learn | Tutorial section | Run from the repository root |
| --- | --- | --- | --- |
| [1. Manual agent loop](code/1-manual_agent_loop.py) | Bind tools, inspect calls, execute Python, correlate `ToolMessage` results, and stop the loop | [Build the loop manually](tutorials/README.md#module-1-build-the-loop-manually) | `uv run python 02-agent-loop/code/1-manual_agent_loop.py` |
| [2. LangChain agent loop](code/2-langchain_agent_loop.py) | Let `create_agent` coordinate the same model, tool, messages, and stopping condition | [Let LangChain run the loop](tutorials/README.md#module-2-let-langchain-run-the-loop) | `uv run python 02-agent-loop/code/2-langchain_agent_loop.py` |

## Interactive study

- [Follow the execution](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-1-execution.html): step through the harness, model, tool, and message history.
- [Follow the messages](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-2-messages.html): watch a tool request and its correlated result enter the conversation.
- [Agent-loop concept guide](tutorials/concept-agent-loop.md): review the decision log, failure cases, glossary, and interview questions.

## What you should be able to explain

The model selects a tool and supplies arguments. Python executes the function. The harness appends the result with the matching request ID and calls the model again. No remaining tool calls means the agent can return its final answer.

The [root learning plan](../README.md#learning-plan) shows the planned tracing, workflow, approval, retrieval, and production lessons.
