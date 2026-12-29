# 01: Your first agent, one step at a time

Start with one small question: how can a local model use a Python function? You will build the answer one step at a time, keeping every version small enough to read and run.

> **Interactive diagram:** [Follow the agent loop](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/simple-agent-diagram-1-agent-loop.html). Step through the messages and select each component. The link opens the hosted version on GitHub Pages.

## The story in ten steps

1. **Meet the agent:** [`1-simple_agent.py`](../code/1-simple_agent.py) answers a weather question with one tool.
2. **Give it choices:** [`2-multiple_tools.py`](../code/2-multiple_tools.py) adds arithmetic and deterministic translation, so the agent must choose the right tool.
3. **Make a tool smarter:** [`3-multiple_tools_with_model.py`](../code/3-multiple_tools_with_model.py) replaces the translation dictionary with a direct Gemma call and brings back the weather tool.
4. **Take control:** [`4-user_input_tools.py`](../code/4-user_input_tools.py) lets you provide every value instead of editing a hard-coded request.
5. **Shape the answer:** [`5-structured_output.py`](../code/5-structured_output.py) turns the weather answer into validated Python data.
6. **See why memory matters:** [`6-stateless_chat.py`](../code/6-stateless_chat.py) shows what happens when each model call starts without earlier context.
7. **Chat in a loop:** [`7-interactive_stateless_chat.py`](../code/7-interactive_stateless_chat.py) lets you ask questions and exit, while each turn still has no memory.
8. **Remember the conversation:** [`8-conversation_memory.py`](../code/8-conversation_memory.py) preserves user and assistant messages between turns.
9. **Inspect agent state:** [`9-agent_state.py`](../code/9-agent_state.py) extends `AgentState` with one custom field and returns it beside the conversation.
10. **Let LangChain remember:** [`10-langchain_memory.py`](../code/10-langchain_memory.py) preserves agent state across calls with a checkpoint.

Follow the modules in that order. Each one keeps the previous idea and adds one new capability.

## Table of contents

1. [Learn it step by step](#part-1-learn-it-step-by-step)
2. [Concepts behind the example](#part-2-concepts-behind-the-example)
3. [Decision log](#part-3-decision-log)
4. [How the code works](#part-4-how-the-code-works)
5. [Run and inspect the agent](#part-5-run-and-inspect-the-agent)
6. [Experiments and failure cases](#part-6-experiments-and-failure-cases)
7. [Recap and knowledge check](#part-7-recap-and-knowledge-check)
8. [Multiple tools](#part-8-multiple-tools)
9. [Model-powered translation](#part-9-model-powered-translation)
10. [Learner-controlled inputs](#part-10-learner-controlled-inputs)
11. [Return structured data](#part-11-return-structured-data)
12. [Chat without memory](#part-12-chat-without-memory)
13. [Interactive stateless chat](#part-13-interactive-stateless-chat)
14. [Conversation memory](#part-14-conversation-memory)
15. [AgentState](#part-15-agentstate)
16. [LangChain checkpoint memory](#part-16-langchain-checkpoint-memory)

## What you need

- Python 3.11 or newer
- [UV](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/download)
- Enough memory and compute for your chosen model

No Python agent experience is required. Basic function and command-line knowledge is enough.

## Part 1: Learn it step by step

### One-line definition

An **agent** uses a language model to decide what action to take, runs that action through a harness, and uses the result to continue or finish.

### Everyday analogy

Think of a helpful receptionist. The receptionist can answer general questions directly, but can also look up information in a filing system. In this lesson:

- The local model is the receptionist.
- `get_weather` is the filing system.
- LangChain's agent harness carries requests and results between them.
- The system prompt is the receptionist's job instruction.

### How it works

1. You ask, `What's the weather in San Francisco?`.
2. The harness gives the model your question, the system prompt, and a description of `get_weather`.
3. The model chooses the tool and supplies `San Francisco` as its argument.
4. The harness runs the Python function.
5. The function returns `It's always sunny in San Francisco!`.
6. The harness adds that tool result to the conversation.
7. The model uses the result to write the final response.

The model selects the tool. The harness executes it. This separation is the central idea of the lesson.

### Worked example

```text
User message
    |
    v
LangChain agent harness ----> ChatOllama
    ^                            |
    |                            | tool call: get_weather("San Francisco")
    |                            v
    |                      Structured tool request
    |
    +----> get_weather("San Francisco")
               |
               v
           "It's always sunny in San Francisco!"
               |
               v
           Final model response
```

[Open the interactive version](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/simple-agent-diagram-1-agent-loop.html) to follow one step at a time.

### When this pattern fits

| Situation | Fit | Reason |
| --- | --- | --- |
| A model needs a small, well-defined function | Good | Tool calling connects language to an action |
| You want to learn the agent loop | Good | One tool keeps every step visible |
| You need a fixed sequence with no model decisions | Poor | A normal Python function or chain is simpler |
| You need several tools, persistence, and branching | Too small | Later LangGraph lessons cover that complexity |

### Common mistakes

- **Assuming the model runs Python:** the agent harness executes the function in your process.
- **Writing an unclear tool docstring:** the model uses the tool name, signature, and docstring to understand the tool.
- **Selecting a model without tool support:** choose a compatible Ollama model tag.
- **Expecting live weather:** this tool returns fixed text so you can focus on the loop.
- **Adding memory or retrieval immediately:** understand this minimal loop first.

### Questions you should be able to answer

**What is the difference between a chat model and an agent?**

A chat model generates a response, while an agent can use a model in a loop to select tools and incorporate their results.

**Why does the tool need a docstring?**

LangChain exposes the docstring and function signature to the model as tool metadata.

**Where does the Python function execute?**

The LangChain harness executes it locally in the Python process, not inside the model.

## Part 2: Concepts behind the example

### 1. Large language model

**What:** A model that predicts useful text and structured outputs from its input.

**Why it matters here:** The model interprets the weather question and chooses `get_weather` instead of inventing a forecast.

### 2. Open-weight model

**What:** A model whose weights can be downloaded and run on your own infrastructure.

**Why it matters here:** Gemma 4 runs through Ollama, so the lesson needs no hosted model key.

### 3. Ollama

**What:** A local runtime that downloads and serves models through a local API.

**Why it matters here:** `ChatOllama` sends model requests to this runtime.

### 4. Tool

**What:** A function or other callable interface that an agent can select and execute.

**Why it matters here:** `get_weather` gives the model a deterministic capability outside its learned knowledge.

### 5. Tool calling

**What:** A structured model output that names a tool and supplies arguments.

**Why it matters here:** The tool call carries the city from natural language into a typed Python argument.

### 6. Agent harness

**What:** The code around a model that manages prompts, tools, messages, and repeated model calls.

**Why it matters here:** `create_agent` supplies the loop without requiring you to write it manually.

### 7. System prompt

**What:** Instructions that set the model's role and behavioral expectations.

**Why it matters here:** It tells the assistant to use the weather tool for weather questions.

### 8. Message state

**What:** The ordered conversation passed into and returned from the agent.

**Why it matters here:** User, model, tool, and final messages make the execution path inspectable.

### 9. Content blocks

**What:** A structured representation of message content, such as text or reasoning blocks.

**Why it matters here:** `content_blocks` preserves block types instead of flattening everything into one string.

### 10. LangGraph

**What:** LangChain's lower-level framework for stateful agent and workflow orchestration.

**Why it matters here:** It powers `create_agent` underneath. Later lessons will use its controls directly.

## Part 3: Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | Local runtime | Use Ollama for model serving | Keeps execution local and avoids a hosted model dependency | Learners must install and run Ollama |
| AD-02 | Default model | Default to `gemma4:e4b` | A Gemma 4 tool-capable model matches the open-model goal | A different tag may be needed for available hardware |
| AD-03 | Agent harness | Use LangChain `create_agent` | Avoids a hand-written loop and provides a foundation for later middleware | The harness hides some lower-level LangGraph detail |
| AD-04 | Deterministic tool | Return a fixed sunny forecast | Removes network variability and weather API credentials | The output is educational, not live weather |
| AD-05 | Explicit tool schema | Use a city type hint and clear tool docstring | Gives the model clear tool metadata | The example demonstrates schema design with one argument |
| AD-06 | Predictable decoding | Set model temperature to zero | Reduces variation between tutorial runs | Model output can still differ by model and runtime version |
| AD-07 | Tool-use instruction | Require tool use in the system prompt | Makes the intended first behavior explicit | A broader assistant would need a less restrictive prompt |
| AD-08 | Message input | Invoke with a list containing one user message | Matches the standard agent state interface | Later lessons can extend the same state |
| AD-09 | Structured output | Print the final message's `content_blocks` | Preserves structured content returned by current LangChain models | Output is a Python list, not only plain text |
| AD-10 | Shared environment | Use one root UV project | Avoids repeating dependency setup in every lesson | Lessons share dependency versions |
| AD-11 | Direct execution | Run the agent at module level without a CLI or factory | Keeps the first example focused on the agent loop | Learners edit the source to change the city or model |
| AD-12 | Optional tracing | Leave LangSmith disabled unless configured | Basic learning stays local and credential-free | Tracing setup is explored separately |

### Decisions needing learner sign-off

| ID | Question to answer |
| --- | --- |
| AD-01, AD-02 | Does the selected model fit your machine and support tool calling? |
| AD-12 | Do you want to send traces to an optional observability service? |

### The three ideas to explain out loud

1. The model selects a tool, and the harness executes it.
2. The tool result returns to the model before the final response.
3. Local open-weight models can use the same LangChain agent interface as hosted models.

## Part 4: How the code works

### File map

| File | Responsibility |
| --- | --- |
| [`1-simple_agent.py`](../code/1-simple_agent.py) | Tool, model, agent construction, and invocation |
| [`concept-simple-agent.md`](concept-simple-agent.md) | Concepts, walkthrough, commands, and exercises |
| [`interactive/simple-agent-diagram-1-agent-loop.html`](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/simple-agent-diagram-1-agent-loop.html) | Interactive agent-loop diagram |
| [`../pyproject.toml`](../../pyproject.toml) | Shared LangChain and Ollama dependencies |

### The picture

```mermaid
flowchart LR
    U[Learner] -->|Question| H[LangChain create_agent]
    H -->|Prompt and tools| M[ChatOllama]
    M -->|Tool call| H
    H -->|city argument| T[get_weather]
    T -->|Forecast| H
    H -->|Tool message| M
    M -->|Final response| H
    H -->|content_blocks| U

    classDef infra fill:#E1F5EE,stroke:#0F6E56,color:#085041;
    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489;
    class H infra;
    class M,T app;
```

### Component walkthrough

| Plain name | Code | What it does | Decision |
| --- | --- | --- | --- |
| Weather function | `get_weather(city: str) -> str` | Returns a fixed forecast for the supplied city | AD-04, AD-05 |
| Agent | `create_agent(...)` | Combines the local model, tool, and system prompt | AD-01, AD-02, AD-03, AD-06, AD-07 |
| Invocation | `agent.invoke(...)` | Supplies the user message and returns the final state | AD-08, AD-09, AD-11 |

### 1. Define the tool

```python
# Tools are normal Python functions. The docstring tells the model what this tool does.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"
```

LangChain can turn a normal Python function into a tool. The function name, type hint, and docstring describe its purpose and input. The deterministic return value makes every successful tool call easy to recognize.

### 2. Create the local model and agent

```python
# The agent combines a local model, a list of tools, and instructions for using them.
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Always use get_weather for weather questions.",
)
```

`ChatOllama` connects LangChain to the local Gemma model. The `tools` list contains the functions the model may select, and the inline system prompt tells it to use the weather tool.

### 3. Invoke the agent

```python
# The model can request a tool call. LangChain runs it and returns its result to the model.
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

# The last message contains the final answer as structured content blocks.
print(result["messages"][-1].content_blocks)
```

The input dictionary contains the initial message state. After the agent finishes, `result["messages"]` contains the conversation produced during the run. The last message is the final model response.

### 4. Why is there no `main()`?

The previous simplification removed `main()` intentionally. Python executes this script from top to bottom: it imports the libraries, defines the tool, creates the agent, invokes it, and prints the result.

```python
# This script runs from top to bottom, so it needs no main() function.
```

A `main()` function and an `if __name__ == "__main__"` guard can help larger programs. In this small lesson, they would add structure without adding a new agent concept.

## Part 5: Run and inspect the agent

Run the main commands from the repository root. A lesson-folder alternative is included below.

### 1. Install dependencies

```bash
uv sync
```

UV creates `.venv` and installs the versions recorded in `uv.lock`.

### 2. Prepare the model runtime

```bash
ollama pull gemma4:e4b
```

Start Ollama if it is not already running:

```bash
ollama serve
```

Keep that process running. Desktop Ollama installations often start the service automatically.

### 3. Run the default question

```bash
uv run python 01-simple-agent/code/1-simple_agent.py
```

A representative final output is:

```text
[{'type': 'text', 'text': "It's always sunny in San Francisco!"}]
```

The exact wording and content-block fields can vary by model and LangChain version. Look for the tool's sunny forecast in the final response.

If your terminal is already in `01-simple-agent`, UV finds the root project automatically. Run the same module with the command for your shell.

Windows PowerShell:

```powershell
uv run .\code\1-simple_agent.py
```

macOS or Linux:

```bash
uv run code/1-simple_agent.py
```

### 4. Inspect the whole conversation

For a closer look, temporarily replace the final `print` in `1-simple_agent.py` with:

```python
for message in result["messages"]:
    print(type(message).__name__, message.content)
    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)
```

Run the module again. You should see an AI message containing a `get_weather` call, a tool message containing the forecast, and a final AI message. Restore the original print after this experiment.

### 5. Select another model

Pull another tool-capable tag, such as the smaller Gemma 4 E2B variant:

```bash
ollama pull gemma4:e2b
```

Then change the model tag directly in `1-simple_agent.py`:

```python
model=ChatOllama(model="gemma4:e2b", temperature=0),
```

Run the script again with the same command. The model tag lives in the source to keep this first example small.

## Part 6: Experiments and failure cases

### Guided experiments

1. **Change the city:** replace `San Francisco` with `New York` in the user message, rerun the script, and confirm that the tool argument changes.
2. **Change the forecast:** edit the tool's return string, rerun the agent, and observe how the final response changes.
3. **Relax the prompt:** remove the mandatory tool-use sentence, then compare behavior. Restore it before continuing.
4. **Compare models:** repeat the same question with two tool-capable Ollama tags and compare the message traces.
5. **Enable optional tracing:** follow the LangSmith variables in the [root README](../../README.md#optional-hosted-tracing), then inspect the model and tool steps in a trace.

### Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| Connection refused or Ollama connection error | The Ollama API is not running | Start `ollama serve`, or start the Ollama desktop service |
| `model ... not found` | The tag is not downloaded | Run `ollama list`, then `ollama pull gemma4:e4b` or pull your selected tag |
| The model answers without using the tool | The model may not support tool calling, or its behavior varies | Select a tool-capable Gemma 4 tag, keep the provided system prompt, and inspect `message.tool_calls` |
| `uv` is not recognized | UV is missing or its location is not on `PATH` | Install UV and open a new terminal |
| Python version is unsupported | The interpreter is older than 3.11 | Install Python 3.11 or newer, then run `uv sync` again |
| The forecast is always sunny | This is intentional | Continue with the deterministic example before connecting a real weather API |

## Part 7: Recap and knowledge check

### One-sentence recap

You built an agent by giving a local model one typed Python tool and letting LangChain coordinate the model, tool call, tool result, and final response.

### Key code lines

```python
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Always use get_weather for weather questions.",
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)
answer_blocks = result["messages"][-1].content_blocks
```

### Check your understanding

1. What three pieces does `create_agent` receive in this lesson?
2. Which component executes `get_weather`?
3. How does the forecast get back into the conversation?
4. Why is `result["messages"][-1]` the final response?
5. What does `content_blocks` preserve that a plain string might not?

### Next step

Try the [multiple-tools module](#part-8-multiple-tools) next, then continue to the next numbered lesson when it is available.

## Part 8: Multiple tools

The first module gave the agent one tool. [`2-multiple_tools.py`](../code/2-multiple_tools.py) gives one agent two tools and asks it to use both in the same run.

### Define two tools

`add` accepts two integers and returns their sum:

```python
def add(num1: int, num2: int) -> int:
    """Add two integers."""
    return num1 + num2
```

`translate` uses a small offline dictionary. Normalizing the text with `.lower()` makes the keys consistent, and `.get()` handles unsupported translations:

```python
def translate(content: str, from_lang: str, to_lang: str) -> str:
    """Translate content between two languages."""
    translations = {
        ("hello", "english", "french"): "bonjour",
        ("hello", "english", "spanish"): "hola",
        ("good morning", "english", "french"): "bonjour",
        ("good morning", "english", "spanish"): "buenos días",
    }
    key = (content.lower(), from_lang.lower(), to_lang.lower())
    return translations.get(key, "Translation not available.")
```

The dictionary covers four combinations:

| Content | Source | Target | Result |
| --- | --- | --- | --- |
| `hello` | English | French | `bonjour` |
| `hello` | English | Spanish | `hola` |
| `good morning` | English | French | `bonjour` |
| `good morning` | English | Spanish | `buenos días` |

### Give both tools to one agent

```python
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[add, translate],
    system_prompt="You are a helpful assistant. Use the appropriate tool for each part of the request.",
)
```

The model uses each tool's name, docstring, and function signature to decide which tool fits each part of the request. LangChain executes the selected functions and returns their results to the model.

### Run the multiple-tools agent

From the repository root:

```bash
uv run python 01-simple-agent/code/2-multiple_tools.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\2-multiple_tools.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/2-multiple_tools.py
```

The script has no `main()` or CLI arguments. It asks the agent to add `7` and `5`, then translate `good morning` from English to Spanish. Inspect the message history for these two tool calls:

1. `add(num1=7, num2=5)` returns `12`.
2. `translate(content="good morning", from_lang="English", to_lang="Spanish")` returns `buenos días`.

The final response should include both results. Its wording can vary by model.

### Experiments

1. Change the two numbers in the user message and inspect the new `add` call.
2. Change `Spanish` to `French` and compare the translation.
3. Ask for `hello` instead of `good morning`.
4. Try an unsupported phrase and observe the `"Translation not available."` tool result.
5. Change the user message to need only one tool. The agent should select only that tool.

Continue to [model-powered translation](#part-9-model-powered-translation) to replace the dictionary with a direct Gemma call.

## Part 9: Model-powered translation

[`3-multiple_tools_with_model.py`](../code/3-multiple_tools_with_model.py) keeps `add`, replaces the translation dictionary with a model call, and adds the same `get_weather` tool used in the first module.

### Share one model

```python
model = ChatOllama(model="gemma4:e4b", temperature=0)
```

The same `model` object is passed to `create_agent` and used inside `translate`. The agent uses it to choose tools, while the translation tool uses it to generate text.

### Call the model inside a tool

```python
def translate(content: str, from_lang: str, to_lang: str) -> str:
    """Translate content between two languages."""
    response = model.invoke(
        f"Translate {content!r} from {from_lang} to {to_lang}. Return only the translation."
    )
    return response.text.strip()
```

This is a direct chat-model call, not another agent. It returns only the translated text to the agent. Unlike the dictionary version, translation can handle new phrases and languages, but its output can vary and requires an extra model call.

### Use three tools in one request

```python
agent = create_agent(
    model=model,
    tools=[add, translate, get_weather],
    system_prompt="You are a helpful assistant. Use the appropriate tool for each part of the request.",
)
```

The script asks the agent to add `7` and `5`, translate `good morning` from English to Italian, and report the weather in Paris. Inspect the message history for:

1. `add(num1=7, num2=5)` returning `12`.
2. `translate(...)` returning a translation such as `Buongiorno`.
3. `get_weather(city="Paris")` returning `"It's always sunny in Paris!"`.

### Run the model-powered tools

From the repository root:

```bash
uv run python 01-simple-agent/code/3-multiple_tools_with_model.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\3-multiple_tools_with_model.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/3-multiple_tools_with_model.py
```

This script also runs from top to bottom with no `main()` or CLI arguments. The final response should include all three results, but the translation and wording can vary.

### Experiments

1. Translate a phrase that was missing from the previous module's dictionary.
2. Change the target language and compare the result.
3. Change the city and inspect the `get_weather` call.
4. Compare `response.text` with `response.content_blocks` inside `translate` to see the different response views.

Next, [let the learner control the inputs](#part-10-learner-controlled-inputs) instead of editing the request in the source.

## Part 10: Learner-controlled inputs

The agent can already choose tools and use a model inside a tool. One thing is still fixed: the request. [`4-user_input_tools.py`](../code/4-user_input_tools.py) puts you in control of that request.

### Ask for the tool parameters

```python
num1 = int(input("First integer: "))
num2 = int(input("Second integer: "))
content = input("Text to translate: ")
from_lang = input("Source language: ")
to_lang = input("Target language: ")
city = input("City: ")
```

Python's `input()` reads text from the terminal. Wrapping the first two values with `int()` converts them to integers for `add`. Enter whole numbers for those prompts. Other values raise `ValueError`, so run the script again and enter valid integers.

### Build the request from your answers

```python
user_request = (
    f"Add {num1} and {num2}, translate {content!r} from {from_lang} to {to_lang}, "
    f"and tell me the weather in {city}."
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": user_request}]}
)
```

The tools and agent are the same as in the previous module. Only the source of the request has changed. There is still no `main()` or argument parser.

### Run it and answer the prompts

From the repository root:

```bash
uv run python 01-simple-agent/code/4-user_input_tools.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\4-user_input_tools.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/4-user_input_tools.py
```

Try this example:

```text
First integer: 7
Second integer: 5
Text to translate: good morning
Source language: English
Target language: Italian
City: Paris
```

The message history should contain:

1. `add(num1=7, num2=5)` returning `12`.
2. `translate(...)` returning a translation such as `Buongiorno`.
3. `get_weather(city="Paris")` returning `"It's always sunny in Paris!"`.

The final response should combine all three results. The translation and wording can vary.

### Your turn

Run the module again with different numbers, another phrase, a new target language, and a different city. You can now explore the agent's behavior without editing any code.

You can now control the inputs. Next, [shape the answer into structured data](#part-11-return-structured-data).

## Part 11: Return structured data

Every previous module returned natural language. That works for people, but Python code often needs predictable fields. [`5-structured_output.py`](../code/5-structured_output.py) returns a validated `WeatherReport` instead of free-form content blocks.

### Pydantic: what, why, and how

**What:** Pydantic is a Python library for validating and converting data. `BaseModel` gives you a class whose fields are checked when the class is created. `Field` adds information such as a description or a constraint to each field.

**Why:** Model output, user input, and API data can be incomplete or have the wrong type. Pydantic catches those problems at the boundary before other components use the data.

**How:** Create an instance of the model with keyword arguments:

```python
report = WeatherReport(city="San Francisco", condition="sunny")

print(report.city)
# San Francisco

print(report.model_dump())
# {'city': 'San Francisco', 'condition': 'sunny'}

print(report.model_dump_json())
# {"city":"San Francisco","condition":"sunny"}
```

The first method reads a field directly. `model_dump()` produces a Python dictionary. `model_dump_json()` produces a JSON string for APIs or storage.

Invalid data raises `ValidationError`. For example, this report is missing `condition`:

```python
from pydantic import ValidationError

try:
    WeatherReport(city="Paris")
except ValidationError:
    print("condition is required")
```

In this module, `ToolStrategy` asks the model for the fields, and Pydantic checks them before returning the `WeatherReport` object.

### Define the response shape

```python
from pydantic import BaseModel, Field


class WeatherReport(BaseModel):
    """A structured weather report."""

    city: str = Field(description="The city in the weather report")
    condition: str = Field(description="The weather condition in the city")
```

This schema says that every report needs a `city` and a `condition`. The root `pyproject.toml` declares Pydantic directly because this module imports it. Run `uv sync` if you have not synchronized recently.

### Ask for a structured response

```python
from langchain.agents.structured_output import ToolStrategy

agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="Use get_weather for weather information, then return a WeatherReport with city and condition.",
    response_format=ToolStrategy(WeatherReport),
)
```

`ToolStrategy` is LangChain's tool-based way to produce structured output. It presents `WeatherReport` to the model as an output tool. The model supplies `city` and `condition` as arguments, and LangChain validates them before placing the resulting `WeatherReport` object in `result["structured_response"]`.

This output tool has a different job from `get_weather`:

- `get_weather` performs an action and returns weather information.
- `ToolStrategy(WeatherReport)` controls the shape of the agent's final answer. It does not fetch weather data.

The prompt makes the two steps explicit: get the weather, then return the report. This keeps the local model from stopping after a plain-language weather answer.

### Compare before and after

```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

weather_message = next(
    message
    for message in result["messages"]
    if getattr(message, "name", None) == "get_weather"
)
print("Before: raw text from get_weather")
print(weather_message.content)

print("\nAfter: validated WeatherReport")
print(result["structured_response"].model_dump())
```

The `next(...)` expression finds the tool message produced by `get_weather`. The two print sections make the transformation easy to see:

```text
Before: raw text from get_weather
It's always sunny in San Francisco!

After: validated WeatherReport
{'city': 'San Francisco', 'condition': 'sunny'}
```

Focus on the change: the information is the same, but the after version gives your code named fields. `structured_response` is a validated `WeatherReport` object, and `model_dump()` converts it to a dictionary.

### Why the schema matters

A schema is a contract between the agent and the rest of your application. It says which fields exist and what types they must have. This gives you:

- **Predictable names:** your code can use `report.city` instead of searching through a sentence.
- **Validation:** Pydantic checks that the model supplied the required fields with compatible types.
- **No string parsing:** downstream code receives Python data instead of fragile text-splitting logic.

### How other components use it

```python
report = result["structured_response"]

if report.condition == "sunny":
    print(f"Outdoor event approved for {report.city}")

payload = report.model_dump()
```

A workflow can use `report.condition` to choose its next action. A notification component can use `report.city` in its message. An API or storage component can use `payload`, which is a dictionary containing the same validated fields.

The schema is the shared agreement that lets those components use the agent's result without understanding the model's wording.

### Run the structured-output agent

From the repository root:

```bash
uv run python 01-simple-agent/code/5-structured_output.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\5-structured_output.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/5-structured_output.py
```

### Experiments

1. Change the city in the user message and inspect the new report.
2. Print `result["structured_response"].city` instead of the whole dictionary.
3. Add a `summary` field to `WeatherReport` and inspect how the model populates it.
4. Compare `structured_response` with the final message's `content_blocks`.

Next, [discover why conversation memory matters](#part-12-chat-without-memory) by starting without it.

## Part 12: Chat without memory

The earlier examples gave the agent tools and structured responses. [`6-stateless_chat.py`](../code/6-stateless_chat.py) removes those extras and returns to one direct question: what does a model know when you call it twice?

### Make two independent calls

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="gemma4:e4b", temperature=0)

first_response = model.invoke("My favorite city is Paris. Acknowledge this briefly.")
print("Turn 1: share a fact")
print(first_response.text)

second_response = model.invoke("What is my favorite city? Answer honestly if you do not know.")
print("\nTurn 2: ask without the earlier context")
print(second_response.text)
```

There is no agent, tool, or shared message history here. Each `model.invoke(...)` receives only the string written in that call. The second call never receives `first_response` or the earlier user message.

This is **stateless** behavior: each request starts without knowledge supplied by earlier requests.

### Compare the two turns

A real run produced:

```text
Turn 1: share a fact
Paris is a beautiful choice!

Turn 2: ask without the earlier context
I do not know what your favorite city is. I do not have access to your personal information or preferences.
```

The first answer does not change what the second call knows. To continue the conversation, we must provide the earlier context ourselves.

### Run the stateless chat

From the repository root:

```bash
uv run python 01-simple-agent/code/6-stateless_chat.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\6-stateless_chat.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/6-stateless_chat.py
```

### Experiments

1. Replace Paris with another city and compare the two answers.
2. Print `first_response.content_blocks` to inspect the model's structured message content.
3. Notice that deleting `first_response` entirely does not change what the second call receives.

Next, [make the stateless chat interactive](#part-13-interactive-stateless-chat) while keeping each turn independent.

## Part 13: Interactive stateless chat

Two fixed calls showed the stateless limitation. [`7-interactive_stateless_chat.py`](../code/7-interactive_stateless_chat.py) lets you experience it yourself by chatting in a loop.

### Read input until the learner exits

```python
print("Chat with Gemma. Type 'exit' to stop.")

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        print("Goodbye!")
        break

    response = model.invoke(user_input)
    print("Assistant:", response.text)
```

The `while True` loop keeps the program running. Typing `exit` stops it with `break`. Calling `.strip().lower()` also accepts variations such as ` EXIT `.

There is still no message history. Every `model.invoke(user_input)` receives only the text entered during that iteration. The model can respond to the current question, but it cannot use earlier turns as context.

The script also sets `sys.stdout.reconfigure(encoding="utf-8")` so Windows terminals can print any Unicode characters in model responses.

### Try the conversation

From the repository root:

```bash
uv run python 01-simple-agent/code/7-interactive_stateless_chat.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\7-interactive_stateless_chat.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/7-interactive_stateless_chat.py
```

Try the following sequence. Model wording will vary:

```text
Chat with Gemma. Type 'exit' to stop.
You: My favorite city is Paris.
Assistant: Paris is a beautiful choice!
You: What is my favorite city? Answer honestly if you do not know.
Assistant: I do not know what your favorite city is.
You: exit
Goodbye!
```

The program stays interactive, but each model call is still stateless.

Next, [add conversation memory](#part-14-conversation-memory) so the model can use earlier turns.

## Part 14: Conversation memory

The interactive loop still forgot earlier messages. [`8-conversation_memory.py`](../code/8-conversation_memory.py) changes that with one shared list.

### Preserve every turn

Start with an empty list before the loop:

```python
messages = []
```

For each turn, add the user's message before calling the model. Then preserve the assistant's response:

```python
messages.append(("user", user_input))
response = model.invoke(messages)

messages.append(response)
print("Assistant:", response.text)
```

These steps have different jobs:

1. `messages.append(("user", user_input))` records the new user message.
2. `model.invoke(messages)` sends the complete conversation, not only the current input.
3. `messages.append(response)` records the assistant's `AIMessage` for the next call.

After two chat turns, the list contains four messages: user, assistant, user, assistant.

### Compare with the stateless version

Use the same favorite-city sequence. Model wording will vary:

```text
You: My favorite city is Paris.
Assistant: Paris is a beautiful choice!
You: What is my favorite city?
Assistant: Based on what you told me earlier, your favorite city is Paris!
You: exit
Goodbye!
```

The second response can use the fact from the first turn because the full history was supplied. This is the visible difference from module 7.

### Run the chat with memory

From the repository root:

```bash
uv run python 01-simple-agent/code/8-conversation_memory.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\8-conversation_memory.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/8-conversation_memory.py
```

This memory lasts only while the current Python process is running. Starting the script again creates a new empty list. Saving conversations across runs requires persistent storage, which comes later.

Next, [inspect the agent's state](#part-15-agentstate) before asking LangChain to preserve it.

## Part 15: AgentState

The manual list showed that conversation history is data. [`9-agent_state.py`](../code/9-agent_state.py) shows where LangChain keeps that data: an `AgentState` dictionary shared during an agent run.

### Extend the built-in state

```python
from langchain.agents import AgentState

class LearnerState(AgentState):
    favorite_city: str
```

`AgentState` already defines the `messages` field. `LearnerState` adds one custom field named `favorite_city`. The class describes the state shape; it does not save anything by itself.

### Give the schema to the agent

```python
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[],
    system_prompt="You are a helpful assistant.",
    state_schema=LearnerState,
)
```

`state_schema` tells the agent to accept and return the extended state.

### Supply state and inspect the result

```python
result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "My favorite city is Paris. Give it a short greeting."}
        ],
        "favorite_city": "Paris",
    }
)

print("Favorite city from state:", result["favorite_city"])
print("Messages in state:", len(result["messages"]))
print("Assistant:", result["messages"][-1].text)
```

The returned dictionary contains both parts:

| State field | Value after this run |
| --- | --- |
| `favorite_city` | `Paris` |
| `messages` | The user's message and the assistant's response |

The custom field is available to agent code. It is not automatically added to the model's prompt, so this example also mentions Paris in the user message.

### State and checkpoints have different jobs

| Concept | Job |
| --- | --- |
| `AgentState` | Holds messages and custom fields during a run |
| Checkpointer | Saves state so a later invocation can restore it |
| `thread_id` | Identifies which saved conversation to restore |

This module uses state without a checkpointer. The next module adds the checkpoint that turns state into conversation memory across invocations.

### Run the AgentState example

From the repository root:

```bash
uv run python 01-simple-agent/code/9-agent_state.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\9-agent_state.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/9-agent_state.py
```

A real run produced this output, with the assistant wording shortened here:

```text
Favorite city from state: Paris
Messages in state: 2
Assistant: Bonjour, Paris!
```

For the deeper guide and three interactive diagrams, open [LangChain AgentState: what, why, how and when](concept-langchain-agentstate.md).

Next, [preserve that state with LangChain checkpoint memory](#part-16-langchain-checkpoint-memory).

## Part 16: LangChain checkpoint memory

`AgentState` holds the data. [`10-langchain_memory.py`](../code/10-langchain_memory.py) adds a LangChain checkpointer to preserve it between invocations.

### Give the agent memory

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[],
    system_prompt="You are a helpful assistant.",
    checkpointer=checkpointer,
)
```

`InMemorySaver` stores agent state in the current Python process. It comes from LangGraph, which powers LangChain agents, so the root `pyproject.toml` now declares `langgraph` directly.

### Identify the conversation thread

```python
config = {"configurable": {"thread_id": "learner-1"}}
```

A thread is one conversation. The ID lets LangChain find the saved state for this conversation and keep it separate from other threads.

### Send only the new message

```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": user_input}]},
    config,
)
response = result["messages"][-1]
print("Assistant:", response.text)
```

Each invocation sends only the latest user input. The checkpointer restores earlier state, then saves the new user and assistant messages. There is no `messages.append(...)` in this module.

| Module 8: manual memory | Module 10: LangChain memory |
| --- | --- |
| You create and append to a list | LangChain manages agent state |
| You pass the full list every time | You pass only the new input |
| The list identifies the conversation | `thread_id` identifies the conversation |

After two turns, the checkpoint contains four messages, just like the manual version. The second response can again identify Paris.

### Run checkpoint memory

From the repository root:

```bash
uv run python 01-simple-agent/code/10-langchain_memory.py
```

From `01-simple-agent` in Windows PowerShell:

```powershell
uv run .\code\10-langchain_memory.py
```

From `01-simple-agent` on macOS or Linux:

```bash
uv run code/10-langchain_memory.py
```

`InMemorySaver` keeps memory only for the current process. It does not save conversations after the program exits. A database-backed checkpointer is needed for persistence across runs.

For the deeper guide and three interactive diagrams, open [InMemorySaver: what, why, how and when](concept-langchain-inmemory-checkpoint.md).

Next, we will start `03-tracing` to inspect model calls, tool calls, and agent execution with observability tools.

## Official references

- [LangChain Python overview and `create_agent` example](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [Gemma 4 on Ollama](https://ollama.com/library/gemma4)
- [UV project documentation](https://docs.astral.sh/uv/guides/projects/)
- [Ollama documentation](https://docs.ollama.com/)
