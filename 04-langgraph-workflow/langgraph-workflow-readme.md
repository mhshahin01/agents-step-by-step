# LangGraph workflow: folder guide and module map

Learn how to make agent orchestration explicit with LangGraph. The lesson starts with a deterministic state graph, builds a model-and-tool loop, then adds checkpoint-backed memory.

## Start here

1. Review the implicit agent loop in [`02-agent-loop`](../02-agent-loop/agent-loop-readme.md) and the optional execution views in [`03-tracing`](../03-tracing/tracing-readme.md).
2. Read the [LangGraph workflow tutorial](tutorials/concept-langgraph-workflow.md) through the deterministic state-graph section.
3. Run `1-state_graph.py` and inspect the initial state and both node updates.
4. Continue through the explicit agent workflow and run `2-agent_workflow.py` with local Gemma.
5. Finish with checkpoint memory and run `3-memory_workflow.py` to compare two thread IDs.

## Interactive diagrams

- [Step through the LangGraph agent loop](https://mhshahin01.github.io/agents-step-by-step/04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-1-agent-loop.html).
- [Explore checkpoint memory by thread ID](https://mhshahin01.github.io/agents-step-by-step/04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-2-memory.html).

## Module map

| Module | What you learn | Tutorial section | Run from the repository root |
| --- | --- | --- | --- |
| [1. State graph](code/1-state_graph.py) | Define typed state, nodes, fixed edges, and partial state updates | [Deterministic state graph](tutorials/concept-langgraph-workflow.md#part-2-module-1-deterministic-state-graph) | `uv run python 04-langgraph-workflow/code/1-state_graph.py` |
| [2. Agent workflow](code/2-agent_workflow.py) | Expose the model, conditional routing, tool execution, and returning edge | [Explicit agent workflow](tutorials/concept-langgraph-workflow.md#part-3-module-2-explicit-agent-workflow) | `uv run python 04-langgraph-workflow/code/2-agent_workflow.py` |
| [3. Memory workflow](code/3-memory_workflow.py) | Restore message state with a checkpointer and separate conversations by thread ID | [Checkpoint-backed memory](tutorials/concept-langgraph-workflow.md#part-4-module-3-checkpoint-backed-memory) | `uv run python 04-langgraph-workflow/code/3-memory_workflow.py` |

## What you should be able to explain

Nodes perform work and return state updates. Edges control where execution goes next. A conditional edge chooses a path from the current state. A checkpointer saves state, and a thread ID selects which conversation to restore.

`InMemorySaver` keeps checkpoints for the current process. It is useful for learning and tests, while later production work can use a persistent checkpointer.

## Next folder

Continue to the planned `05-human-approval` lesson to pause selected tool execution for learner confirmation. The [root learning plan](../README.md#learning-plan) tracks current progress.
