# Agents Step by Step Design

## Purpose

Build an educational repository that takes learners from their first agent to more capable agent systems through small, runnable Python examples. Each lesson should explain one main concept, show the complete execution path, and give learners a local setup they can reproduce with open-weight models.

Success means a learner can install the project, start Ollama, run the first weather agent, see it call the provided tool, and understand every source file involved.

## Repository approach

Use one UV-managed Python project at the repository root. Keep each use case in a numbered folder named `NN-use-case`, with a standalone Python module and a README tutorial. A shared dependency environment avoids repeated installation while keeping lesson code independent.

Root files:

- `AGENTS.md`: repository conventions and implementation guidance for future contributors and coding agents.
- `README.md`: learning goals, stack, repository layout, local installation, commands, roadmap, and observability direction.
- `pyproject.toml` and `uv.lock`: shared Python metadata and reproducible dependencies.
- `.gitignore`: local environments, Python caches, and local settings.

Lesson files:

- `01-simple-agent/1-simple_agent.py`: the first runnable example.
- `01-simple-agent/README.md`: a beginner tutorial covering concepts, annotated execution, setup, expected behavior, exercises, and troubleshooting.

Later lesson folders may introduce additional modules when the concept requires them. Numbering communicates the recommended learning order, not a hard dependency between modules.

## Technology choices

- LangChain `create_agent` supplies the agent harness and tool-calling loop.
- `langchain-ollama` and `ChatOllama` connect to local open-weight models through Ollama.
- Gemma 4 is the default model family because it supports local tool calling. The default tag is `gemma4:e4b`, and learners can change the tag directly in the module.
- UV manages the shared environment and command execution.
- LangSmith tracing is optional and activated through environment variables. Later lessons can cover LangGraph orchestration and Langfuse tracing directly.

The example will not require hosted model credentials. LangSmith is optional and separate from basic local execution.

## First lesson architecture

`1-simple_agent.py` contains three small pieces:

1. `get_weather(city)` is a deterministic teaching tool. Its docstring describes the tool so the model can select and call it. It returns a fixed sunny forecast instead of calling an external weather service.
2. A top-level `create_agent` call constructs `ChatOllama` with zero temperature and passes the model, tool, and system prompt to the agent harness.
3. A top-level `agent.invoke` call supplies one hard-coded user message, then prints the final message's `content_blocks`. The example runs with `uv run python 01-simple-agent/1-simple_agent.py`.

The runtime flow is:

1. The learner submits a weather question.
2. The system prompt tells the model to use the weather tool for weather requests.
3. The model selects `get_weather` and supplies the city.
4. The LangChain agent harness executes the Python function.
5. The model receives the tool result and writes the final response.
6. The program prints the final structured content blocks.

## Configuration and failure handling

The city and model tag are hard-coded to keep the first example minimal. Learners edit the source to experiment with a different city or compatible model.

The first lesson avoids a custom exception framework. Its README explains the two expected setup failures: Ollama is not running, or the selected model is missing or does not support tools. Commands for checking the server, listing models, and pulling the default model are included.

## Tutorial conventions

Each lesson README should contain:

- The learning objective and prerequisite knowledge.
- The new concept and why it matters.
- A file map and execution diagram or numbered flow.
- A code walkthrough linked to the runnable module.
- Exact local commands and example output.
- Guided experiments and a short recap.
- Troubleshooting relevant to that lesson.
- References to official documentation.

The first tutorial will use the `tutorialize-unifier` structure and tone. Later lessons should state what changed from the previous lesson rather than repeating every foundational explanation.

## Project guidance conventions

`AGENTS.md` will instruct contributors to preserve progressive complexity, keep examples runnable from the repository root, prefer open-weight local models, use UV commands, update lesson documentation with code changes, and avoid real credentials or unnecessary external services. It will also define naming, dependency, documentation, and verification expectations.

## Verification

For the first lesson:

1. Synchronize dependencies with `uv sync` and generate `uv.lock`.
2. Compile the module with Python's compiler.
3. Run the agent through the documented script command with an installed Gemma 4 model.
4. Confirm the agent invokes `get_weather` and returns a final response containing the tool's forecast.
5. Review both READMEs and `AGENTS.md` for accurate commands and consistent conventions.

No test framework is introduced in this initial project. Verification uses the runnable example and direct Python commands until a later lesson establishes a testing convention.

## Future learning path

The root README will present an indicative sequence: simple tool agent, multiple tools and structured outputs, state and memory, explicit LangGraph workflows, human approval, retrieval, observability and evaluation with LangSmith or Langfuse, and deployment concerns. Only the first lesson is implemented now.

## Assumptions

- Learners use Python 3.11 or newer and can install Ollama.
- Ollama is the default local model runtime, while compatible model tags remain configurable.
- One shared UV environment is preferable to isolated environments for every lesson.
- Markdown tutorials and standalone modules are preferable to notebooks for this series.
- Optional tracing must never be required to run the core examples.
