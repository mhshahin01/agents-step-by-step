# Quick intro: folder guide and module map

Run a language model before building an agent. This folder introduces the smallest useful LangChain program, then shows how the same initialization pattern works with Ollama, OpenAI, and Anthropic.

## Start here

1. Read the [agent-foundations tutorial](tutorials/concept-agent-foundations.md) to understand models, prompts, messages, context, tools, agents, state, and memory.
2. Run the local Ollama module and inspect the returned response.
3. Read [Inside `init_chat_model`](tutorials/concept-init-chat-model.md). Switch Gemma tags in the factory diagram, then switch providers and watch which Python class changes.
4. Compare the optional OpenAI and Anthropic modules. Add a hosted key only for a provider you want to use.
5. Try the agent-foundations diagrams below, then continue to `01-simple-agent` when you can explain why these three modules are direct model calls.

For installation and the shared Ollama setup, see the [root prerequisites](../README.md#prerequisites) and [quick start](../README.md#quick-start).

## Module map

| Module | What you learn | Tutorial section | Run from the repository root |
| --- | --- | --- | --- |
| [1. Initialize a local model](code/1-initialize_model.py) | Create a Gemma chat model with `init_chat_model` or `ChatOllama`, then invoke it directly | [Local Ollama model](tutorials/concept-agent-foundations.md#local-ollama-model) | `uv run python 00-quick-intro/code/1-initialize_model.py` |
| [2. Initialize an OpenAI model](code/2-openai_model.py) | Change the provider and model identifier, load `OPENAI_API_KEY`, and make a hosted call | [OpenAI hosted model](tutorials/concept-agent-foundations.md#openai-hosted-model) | `uv run python 00-quick-intro/code/2-openai_model.py` |
| [3. Initialize an Anthropic model](code/3-anthropic_model.py) | Use the same factory with Anthropic, load `ANTHROPIC_API_KEY`, and make a hosted call | [Anthropic hosted model](tutorials/concept-agent-foundations.md#anthropic-hosted-model) | `uv run python 00-quick-intro/code/3-anthropic_model.py` |

The hosted examples may incur provider charges. They need network access and your own API key. Copy [`.env-sample`](../.env-sample) to `.env` or set the key in your terminal. Never commit `.env`.

## Interactive diagrams

- [Trace the model factory](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/init-chat-model/concept-init-chat-model-diagram-1-factory.html) to follow a model identifier through parsing, provider lookup, construction, and invocation offline.
- [Follow a direct model call](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/agent-foundations/concept-agent-foundations-diagram-1-request-path.html): switch providers, step through invocation, and inspect what each component does.
- [Build from model to agent](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/agent-foundations/concept-agent-foundations-diagram-2-building-blocks.html): compare a model, a model with context, an agent, and an agent with memory.

## What you should be able to explain

A model generates a response from the context supplied for the current call. An agent adds a harness, tools, and a loop. Memory retains state for later calls. These examples demonstrate only the direct model call.

## Next folder

Continue to the [simple-agent folder guide](../01-simple-agent/simple-agent-readme.md) to give a local model its first Python tool.
