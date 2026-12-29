# Simple agent: folder guide and module map

Build confidence with the core agent concepts through ten small Python modules. Start with one tool, then add choices, user input, structured output, conversation state, and checkpoint memory.

## Start here

1. Follow the [complete simple-agent tutorial](tutorials/concept-simple-agent.md) in story order.
2. Use the module map below to find each runnable example and its explanation.
3. Run modules from the repository root with the commands shown in the map.
4. Inspect the printed messages and state, then try the experiments in the tutorial.

For installation, Ollama, and the shared model setup, see the [root prerequisites](../README.md#prerequisites) and [quick start](../README.md#quick-start). If you are new to model initialization, prompts, context, or memory, begin with the [quick-intro folder guide](../00-quick-intro/quick-intro-readme.md).

## Module map

| Module | What you learn | Tutorial section | Run from the repository root |
| --- | --- | --- | --- |
| [1. Simple agent](code/1-simple_agent.py) | One weather tool and the basic agent loop | [Learn it step by step](tutorials/concept-simple-agent.md#part-1-learn-it-step-by-step) | `uv run python 01-simple-agent/code/1-simple_agent.py` |
| [2. Multiple tools](code/2-multiple_tools.py) | Select and use more than one deterministic tool | [Multiple tools](tutorials/concept-simple-agent.md#part-8-multiple-tools) | `uv run python 01-simple-agent/code/2-multiple_tools.py` |
| [3. Model-powered tools](code/3-multiple_tools_with_model.py) | Use Gemma inside translation while keeping addition and weather tools | [Model-powered translation](tutorials/concept-simple-agent.md#part-9-model-powered-translation) | `uv run python 01-simple-agent/code/3-multiple_tools_with_model.py` |
| [4. User-input tools](code/4-user_input_tools.py) | Supply tool parameters through user input | [Learner-controlled inputs](tutorials/concept-simple-agent.md#part-10-learner-controlled-inputs) | `uv run python 01-simple-agent/code/4-user_input_tools.py` |
| [5. Structured output](code/5-structured_output.py) | Return validated Pydantic data with `ToolStrategy` | [Return structured data](tutorials/concept-simple-agent.md#part-11-return-structured-data) | `uv run python 01-simple-agent/code/5-structured_output.py` |
| [6. Stateless chat](code/6-stateless_chat.py) | See why separate model calls do not remember earlier turns | [Chat without memory](tutorials/concept-simple-agent.md#part-12-chat-without-memory) | `uv run python 01-simple-agent/code/6-stateless_chat.py` |
| [7. Interactive stateless chat](code/7-interactive_stateless_chat.py) | Add an interactive chat loop and `exit`, without memory | [Interactive stateless chat](tutorials/concept-simple-agent.md#part-13-interactive-stateless-chat) | `uv run python 01-simple-agent/code/7-interactive_stateless_chat.py` |
| [8. Conversation memory](code/8-conversation_memory.py) | Preserve conversation history manually in a list | [Conversation memory](tutorials/concept-simple-agent.md#part-14-conversation-memory) | `uv run python 01-simple-agent/code/8-conversation_memory.py` |
| [9. AgentState](code/9-agent_state.py) | Extend agent state with a custom field beside `messages` | [AgentState](tutorials/concept-simple-agent.md#part-15-agentstate) | `uv run python 01-simple-agent/code/9-agent_state.py` |
| [10. LangChain memory](code/10-langchain_memory.py) | Restore state across calls with `InMemorySaver` and `thread_id` | [LangChain checkpoint memory](tutorials/concept-simple-agent.md#part-16-langchain-checkpoint-memory) | `uv run python 01-simple-agent/code/10-langchain_memory.py` |

## Deep-dive tutorials and diagrams

- [AgentState concepts](tutorials/concept-langchain-agentstate.md): state fields, middleware, tools, reducers, and checkpoints.
- [InMemorySaver concepts](tutorials/concept-langchain-inmemory-checkpoint.md): checkpoints, threads, recovery, and process memory limits.
- [Simple-agent interactive loop](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/simple-agent-diagram-1-agent-loop.html): follow the first agent's execution.
- [AgentState diagrams](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-1-one-request.html) and [checkpoint diagrams](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-1-checkpoints.html): explore the later memory concepts visually.

## Next folder

Continue to the [agent-loop folder guide](../02-agent-loop/agent-loop-readme.md) to implement the model-tool-result loop manually and compare it with `create_agent`.
