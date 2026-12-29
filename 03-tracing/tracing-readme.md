# Tracing: folder guide and module map

Learn how to observe an agent's model calls, tool calls, results, and latency with LangSmith and Langfuse. Both modules run locally without tracing credentials, and hosted tracing is explicitly optional.

## Start here

1. Read the [tracing tutorial](tutorials/concept-tracing.md).
2. Run both modules with tracing disabled and inspect the normal agent result.
3. Copy [`.env-sample`](../.env-sample) to `.env` and add your own credentials if you want hosted tracing.
4. Follow the tutorial's hosted setup only if you have an account and want to send learning data to that service.
5. Use the [interactive observability diagram](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/tracing/tracing-diagram-1-observability.html) to compare local execution with the two tracing paths.

## Module map

| Module | What you learn | Tutorial section | Run from the repository root |
| --- | --- | --- | --- |
| [1. LangSmith tracing](code/1-langsmith_tracing.py) | Enable automatic LangChain tracing with environment variables | [LangSmith tracing](tutorials/concept-tracing.md#part-2-langsmith-tracing) | `uv run python 03-tracing/code/1-langsmith_tracing.py` |
| [2. Langfuse tracing](code/2-langfuse_tracing.py) | Add an explicit Langfuse callback and flush a short-lived script | [Langfuse tracing](tutorials/concept-tracing.md#part-3-langfuse-tracing) | `uv run python 03-tracing/code/2-langfuse_tracing.py` |

## Deep-dive tutorial

Use the [LangSmith concept guide](tutorials/concept-langsmith.md) to learn what LangSmith is, why tracing matters, how to configure it, and how its tradeoffs compare with Langfuse. Its [real-run screenshot walkthrough](tutorials/concept-langsmith.md#read-a-real-langsmith-run) explains the model and tool logs, message history, token counts, and latency. Two interactive diagrams cover trace execution and backend fit by use case.

## What you should be able to explain

Tracing records what happened during execution. It does not change the model, tool, or agent loop. The local run works with tracing disabled, while enabling hosted tracing sends execution data to the selected service.

## Next folder

Continue to the planned `04-langgraph-workflow` lesson to make agent orchestration explicit with state, nodes, and edges. The [root learning plan](../README.md#learning-plan) tracks current progress.
