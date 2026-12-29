# Concept: The agent loop

Learn the agent loop by building it manually, then letting LangChain perform the same coordination.

> **Study beside the code:** [Manual loop](../code/1-manual_agent_loop.py) and [LangChain loop](../code/2-langchain_agent_loop.py).
>
> **Interactive diagrams:** These links open the hosted interactive versions on GitHub Pages.
>
> | Diagram | What you can do | Tutorial sections |
> | --- | --- | --- |
> | [1. Follow the execution](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-1-execution.html) | Step through the model, harness, tool, and history. Switch between the manual and LangChain versions. | Parts 1, 2, and 5 |
> | [2. Follow the messages](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-2-messages.html) | Watch the conversation grow and see which data each message carries. | Parts 2 and 5 |

## Table of contents

1. [Learn it step by step](#part-1-learn-it-step-by-step)
2. [Read the two implementations](#part-2-read-the-two-implementations)
3. [Decision log](#part-3-decision-log)
4. [How it is implemented](#part-4-how-it-is-implemented)
5. [Walkthroughs](#part-5-walkthroughs)
6. [Scenarios and failure cases](#part-6-scenarios-and-failure-cases)
7. [Concepts glossary](#part-7-concepts-glossary)
8. [Interview cheat sheet](#part-8-interview-cheat-sheet)

## Part 1: Learn it step by step

### One-line definition

An **agent loop** repeatedly lets a model choose its next action, executes requested tools in code, and returns the results to the model until it produces a final answer.

### Everyday analogy

Think of a chef and a kitchen assistant:

- The chef decides which ingredient is needed.
- The assistant fetches that ingredient.
- The chef looks at what arrived and continues cooking.

The chef is the model. The assistant is your Python code. The ingredient is the tool result. The chef decides, but the assistant performs the action.

### How it works

1. Start with instructions, a user question, and a list of available tools.
2. Send the conversation to the model.
3. Inspect the model response.
4. If it contains tool calls, run the named Python functions with the supplied arguments.
5. Append each result as a `ToolMessage` with the same ID as its request.
6. Send the expanded conversation back to the model.
7. Stop when the model returns no tool calls. Its response is the final answer.

> **Interactive version:** [Diagram 1: Follow the execution](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-1-execution.html)

### The complete loop at a glance

```mermaid
flowchart TD
    REQ([User request]) --> AGENT

    subgraph AGENT["Agent = Model + Harness"]
        CTX["Prepare input:<br/>prompt, messages, tool schemas"]
        MODEL["Model (LLM)<br/>only outputs a message"]
        CHECK{"Tool calls<br/>in reply?"}
        GUARD{"Approved?<br/>(optional check)"}
        EXEC["Run the tool function"]
        OBS["Append observation<br/>to messages"]
    end

    CTX -->|invoke| MODEL
    MODEL -->|reply| CHECK
    CHECK -->|"yes: name + arguments"| GUARD
    CHECK -->|no| RES([Final result])
    GUARD -->|yes| EXEC
    GUARD -->|"no: reason"| OBS
    EXEC -->|output or error| OBS
    OBS -->|loop again| CTX

    classDef model fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef harness fill:#e0f2fe,stroke:#0284c7,color:#082f49
    classDef io fill:#dcfce7,stroke:#16a34a,color:#052e16
    class MODEL model
    class CTX,CHECK,GUARD,EXEC,OBS harness
    class REQ,RES io
```

The `GUARD` approval check is optional. It becomes relevant in the later human-approval lesson. In the current modules, a requested tool goes directly to `EXEC`.

### Worked example

The user asks: `What's the weather in San Francisco?`

| Step | Actor | Data produced |
| --- | --- | --- |
| 1 | Model | A request for `get_weather(city="San Francisco")` |
| 2 | Python | `It's always sunny in San Francisco!` |
| 3 | Message history | A `ToolMessage` linking that text to the request ID |
| 4 | Model | A final natural-language answer using the weather result |

The important boundary is easy to miss: the first model response is a **request**, not the weather itself. The weather text appears only after Python runs the function.

### When to use each approach

| Situation | Manual loop | `create_agent` |
| --- | --- | --- |
| Learning the mechanism | Best choice, every step is visible | Hides the coordination you want to study |
| Demonstrating message correlation | You explicitly create every `ToolMessage` | The framework creates it for you |
| Building a normal application | More code to maintain and test | Best choice for standard agent behavior |
| Adding custom orchestration | Full control, full responsibility | Use the framework's extension points or an explicit graph |
| Comparing behavior | Useful as a reference implementation | Useful as the production-style counterpart |

### Common mistakes

- Assuming the model executes the Python function.
- Discarding the model's tool-call message before the next invocation.
- Returning tool text without the matching `tool_call_id`.
- Treating a tool request as the final answer.
- Writing a loop with no termination condition.
- Saying that `bind_tools()` creates an agent. It only makes tool definitions available to the model.
- Assuming a different model guarantees identical tool behavior.

### How this shows up in interviews

**Question:** What happens after a model returns a tool call?

**Answer:** The agent harness validates and dispatches the call to application code, appends the result with the request ID, and invokes the model again with that expanded history.

**Question:** Does the large language model run the tool?

**Answer:** No. It selects a tool and proposes arguments. Python or another runtime executes the function.

**Question:** Why use LangChain if you can write the loop yourself?

**Answer:** The model reasoning is separate from the orchestration. LangChain supplies reusable orchestration, message handling, and integrations, while the application still owns the tools and their effects.

## Part 2: Read the two implementations

### Module 1: Make every responsibility visible

Open [`1-manual_agent_loop.py`](../code/1-manual_agent_loop.py).

#### 1. Define and bind the tool

```python
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

model = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools([get_weather])
```

The function is ordinary Python. `bind_tools()` gives the model its name, description, and argument schema. See [AD-02](#part-3-decision-log) and [AD-04](#part-3-decision-log).

#### 2. Create the initial history

```python
messages = [
    SystemMessage("You are a helpful weather assistant. Use get_weather for weather questions."),
    HumanMessage("What's the weather in San Francisco?"),
]
```

The system message guides behavior. The human message carries the task. Both are real message objects, so later printing can consistently use `.content`.

#### 3. Invoke and inspect

```python
response = model.invoke(messages)
messages.append(response)

if not response.tool_calls:
    break
```

The response is appended before dispatch because it is part of the conversation. No tool calls means the model has finished.

#### 4. Execute and correlate

```python
for call in response.tool_calls:
    if call["name"] == "get_weather":
        result = get_weather(**call["args"])
        messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
```

Python selects the function, unpacks the arguments, executes it, and stores the result. The ID connects the result to the exact request.

#### 5. Repeat

The `while True` loop returns to `model.invoke(messages)`. This time the model can see the weather result, so it can answer without another tool call.

> **Interactive version:** [Diagram 2: Follow the messages](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-2-messages.html)

### Module 2: Move the same responsibilities into LangChain

Open [`2-langchain_agent_loop.py`](../code/2-langchain_agent_loop.py).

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

`create_agent` supplies the loop around the same model and tool. The returned `result["messages"]` contains the human request, the model's tool request, the tool result, and the final model answer.

### Responsibility comparison

| Responsibility | Manual module | LangChain module |
| --- | --- | --- |
| Describe tools | `bind_tools([get_weather])` | `tools=[get_weather]` |
| Invoke the model | `model.invoke(messages)` | Agent harness |
| Inspect `tool_calls` | Your `if` statement | Agent harness |
| Execute Python | `get_weather(**call["args"])` | Agent harness |
| Create and correlate results | Your `ToolMessage(...)` | Agent harness |
| Decide when to stop | Your `break` | Agent harness |
| Maintain message state | Your `messages` list | Returned agent state |

The framework changes **who coordinates**, not **what the model and Python function do**.

## Part 3: Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | One shared scenario | Both modules use the same weather question and expected tool behavior. | Different scenarios would hide whether coordination caused a difference. | Output differences are easier to attribute to the harness. |
| AD-02 | Deterministic weather tool | Return fixed sunny text without an external API. | A live service would add credentials, network failures, and changing data. | Learners can focus on the loop, but this is not real weather forecasting. |
| AD-03 | Local tool-capable model | Use `gemma4:e4b` through Ollama with temperature zero. | A local open-weight model keeps the lesson accessible and reduces random variation. | The learner must install Ollama and pull the model. |
| AD-04 | Manual tool binding | Use `bind_tools()` in module 1 without creating an agent. | `create_agent` would hide the mechanism being taught. | The module must implement dispatch and termination itself. |
| AD-05 | Explicit message objects | Use `SystemMessage`, `HumanMessage`, and `ToolMessage` in the manual history. | Typed messages make roles and content handling consistent. | The code imports more classes than a dictionary-only example. |
| AD-06 | Preserve model responses | Append every `AIMessage` before processing its calls. | Omitting it breaks the conversational sequence expected by the model. | History grows across iterations and must be inspected carefully. |
| AD-07 | Correlate request and result | Copy `call["id"]` into `ToolMessage.tool_call_id`. | Reusing the ID is necessary when responses contain multiple calls. | The manual code must preserve IDs exactly. |
| AD-08 | Python owns execution | Call `get_weather` in application code after inspecting the request. | The model produces structured intent, not execution. | Application code is responsible for validation and side effects in larger systems. |
| AD-09 | Stop without tool calls | Exit the loop when `response.tool_calls` is empty. | A fixed iteration count would not represent the model's actual stopping condition. | Real applications may also need iteration and time limits. |
| AD-10 | Framework comparison | Reimplement the same flow with `create_agent`. | Showing only the manual loop would leave its relationship to earlier lessons unclear. | Learners can separate core concepts from framework convenience. |
| AD-11 | Top-level scripts | Run both examples directly without `main()` or argument parsing. | Extra program structure would distract from the loop. | Inputs are changed in source rather than passed on a command line. |
| AD-12 | Inspectable history | Print every final message and its type. | Printing only the final answer would hide the lesson's most important evidence. | Output is longer, but each transition can be checked. |

### Decisions needing project sign-off

| ID | Question for the learner or project owner |
| --- | --- |
| AD-03 | Is the selected local model available and capable of reliable tool calling on your machine? |
| AD-10 | After learning the manual mechanism, should future examples use the framework unless explicit orchestration is the lesson? |

### The three to name out loud in an interview

1. **AD-08:** The model selects a tool, but application code executes it.
2. **AD-07:** The tool result returns to the model with the exact request ID.
3. **AD-10:** LangChain supplies the agent harness; it does not replace the model or the Python tool.

## Part 4: How it is implemented

### The picture in plain language

| Plain name | Code or service | Layer | What it does | Decision |
| --- | --- | --- | --- | --- |
| Teacher's script | `1-manual_agent_loop.py` | Application | Exposes each loop responsibility | AD-04 |
| Framework script | `2-langchain_agent_loop.py` | Application | Delegates coordination to `create_agent` | AD-10 |
| Rule setter | `SystemMessage` or `system_prompt` | Application | Tells the model when to use the tool | AD-05 |
| Conversation notebook | `messages` or agent state | Application | Carries requests, responses, and results | AD-06 |
| Decision maker | `ChatOllama` with Gemma | Model runtime | Produces text or structured tool calls | AD-03 |
| Worker | `get_weather` | Application | Executes Python and returns deterministic text | AD-02 |
| Receipt | `ToolMessage` | Application | Connects a result to its request ID | AD-07 |
| Local engine | Ollama | Infrastructure | Serves the model on the learner's machine | AD-03 |

```mermaid
flowchart LR
    U[Learner question] --> H[Agent harness]
    H --> M[ChatOllama and Gemma]
    M -->|Tool request| H
    H -->|Function and arguments| T[Python weather tool]
    T -->|Result text| H
    H -->|ToolMessage with request ID| M
    M -->|Final answer| H
    H --> S[Message history]

    classDef infra fill:#E1F5EE,stroke:#0F6E56,color:#085041;
    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489;
    class M infra;
    class H,T,S,U app;
```

### Run the implementation

Install the shared dependencies and model once from the repository root:

```bash
uv sync
ollama pull gemma4:e4b
```

Start Ollama with `ollama serve` if its desktop service is not already running. Keep that process running in its own terminal.

Run the manual module from the repository root:

```bash
uv run python 02-agent-loop/code/1-manual_agent_loop.py
```

Run the LangChain module:

```bash
uv run python 02-agent-loop/code/2-langchain_agent_loop.py
```

From `02-agent-loop` in Windows PowerShell:

```powershell
uv run .\code\1-manual_agent_loop.py
uv run .\code\2-langchain_agent_loop.py
```

The manual run should show a tool request, Python's weather result, a final answer, and the full history. The LangChain run should show the equivalent message sequence. Model wording can vary.

### Who does what

| Concern | Your application | LangChain harness | Ollama and model |
| --- | --- | --- | --- |
| Tool behavior | Defines `get_weather` | Calls the registered tool | No direct access to the function |
| Tool selection | Provides tool definitions and prompt | Passes definitions and reads calls | Chooses a name and arguments |
| Model invocation | Manual module calls directly | Invokes as needed | Generates the response |
| Result correlation | Manual module preserves the ID | Preserves the ID | Reads the resulting history |
| Loop termination | Manual module checks calls | Checks calls | Returns text or more calls |
| Execution environment | Owns Python side effects | Coordinates calls | Serves model inference locally |

## Part 5: Walkthroughs

### Manual loop sequence

```mermaid
sequenceDiagram
    participant U as User
    participant L as Manual loop
    participant M as Model
    participant T as Python tool

    U->>L: Weather question
    L->>M: System, human, and tool definitions
    M-->>L: AIMessage with get_weather call and ID
    L->>L: Append AIMessage
    L->>T: get_weather(city="San Francisco")
    T-->>L: Sunny weather text
    L->>L: Append ToolMessage with same ID
    L->>M: Expanded message history
    M-->>L: AIMessage with final answer
    L-->>U: Print answer and history
```

| Step | Message added | Data in hand |
| --- | --- | --- |
| 0 | `SystemMessage` | Instruction to use the weather tool |
| 0 | `HumanMessage` | The city and the user's question |
| 1 | `AIMessage` | Tool name, arguments, and request ID |
| 2 | `ToolMessage` | Weather text and the same request ID |
| 3 | `AIMessage` | Final answer, with no pending tool call |

The first `AIMessage` can have empty visible text because its important payload is in `.tool_calls`.

### LangChain sequence

The external sequence is the same. The difference is that `create_agent` owns the manual loop's append, inspect, dispatch, correlate, and repeat operations. The application supplies the model, prompt, tool, and user message, then reads the returned history.

> **Interactive versions:** [Execution stepper](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-1-execution.html) and [message stepper](https://mhshahin01.github.io/agents-step-by-step/02-agent-loop/tutorials/interactive/agent-loop/agent-loop-diagram-2-messages.html)

## Part 6: Scenarios and failure cases

| Scenario or symptom | What goes wrong | What to do | Prevention |
| --- | --- | --- | --- |
| Model returns a final answer immediately | It does not select the tool | Keep the system prompt and check model tool support | Use a known tool-capable local model |
| `model 'gemma4:e4b' not found` | The tag is unavailable locally | Run `ollama list`, then `ollama pull gemma4:e4b` | Pull and verify the model before the lesson |
| Connection refused | Ollama is not running or uses another address | Start `ollama serve` or its desktop service | Check the local service before running Python |
| Next model call lacks weather data | The `ToolMessage` was not appended | Append it before repeating the loop | Inspect the complete history after each iteration |
| Tool result cannot be matched | The request ID was changed or omitted | Copy `call["id"]` exactly | Keep correlation as a separate explicit line |
| `dict object has no attribute content` | The code mixes dictionaries and message objects | Use message objects consistently or handle both shapes | Follow the manual module's typed-message pattern |
| Unknown tool name | Dispatch has no matching branch | Reject or report the call clearly | Validate names before executing anything |
| Multiple tool calls appear | Results can be associated with the wrong requests | Create one correctly correlated `ToolMessage` per call | Never rely on result order alone |
| Model requests endless calls | The loop has no natural stopping point | Stop and inspect the prompt and tool outputs | Add a maximum iteration limit in larger applications |
| City or answer wording differs | Model output is probabilistic | Check the tool request and result rather than exact phrasing | Use temperature zero and deterministic tools for comparisons |

### Safe experiments

1. Print `response.tool_calls` after every model invocation.
2. Change the city in both modules and compare the arguments and result.
3. Temporarily remove the `ToolMessage` append and predict the missing information before running.
4. Add a second tool and write explicit dispatch for it in the manual module.
5. Add a maximum iteration counter after understanding the normal stop condition.

## Part 7: Concepts glossary

| # | Concept | What | Why it matters here |
| --- | --- | --- | --- |
| 1 | Agent | A model plus tools and a control loop that can perform multi-step tasks. | The loop, not the model alone, completes the tool-using workflow. |
| 2 | Agent harness | Code that coordinates model calls, tools, state, and stopping. | `create_agent` supplies what module 1 writes manually. |
| 3 | Large language model | A model that generates text and structured outputs from context. | Gemma chooses whether to request the weather tool. |
| 4 | Tool | A callable function exposed to the model through a name, description, and schema. | `get_weather` gives the agent a capability beyond text generation. |
| 5 | Tool binding | Attaching tool definitions to a model interface. | `bind_tools` lets the model request functions without adding a loop. |
| 6 | Tool call | A structured request containing a function name, arguments, and ID. | The manual loop inspects this request before execution. |
| 7 | Tool schema | A description of accepted argument names and types. | It tells the model that `get_weather` needs a `city` string. |
| 8 | Dispatch | Selecting and invoking code for a requested tool. | The `if call["name"] == "get_weather"` branch performs dispatch. |
| 9 | `SystemMessage` | Instructions that guide model behavior. | It encourages tool use for weather questions. |
| 10 | `HumanMessage` | A user turn in the conversation. | It carries the San Francisco question. |
| 11 | `AIMessage` | A model response, possibly containing tool calls. | The loop appends it before executing the requested function. |
| 12 | `ToolMessage` | A tool result associated with a specific request ID. | It returns Python's output to the model in the correct context. |
| 13 | `tool_call_id` | The correlation identifier shared by a request and result. | It prevents ambiguity when multiple calls occur. |
| 14 | Message history | The ordered conversation state supplied to later model calls. | The second invocation can use the weather result because history contains it. |
| 15 | Termination condition | The rule that ends a loop. | No requested tools means the model has produced the final response. |
| 16 | Determinism | Producing the same output for the same input. | The fixed weather function keeps the lesson repeatable. |
| 17 | Temperature | A setting that controls sampling randomness. | Zero reduces variation, though model wording can still differ. |
| 18 | Orchestration | Coordinating components and state across multiple steps. | The manual loop makes orchestration visible; LangChain packages it. |

## Part 8: Interview cheat sheet

### One-sentence answer

An agent loop sends context to a model, executes any requested tools in application code, appends correlated results, and repeats until the model returns a final answer.

### Key one-liners

- **Model:** decides what to do next.
- **Tool call:** structured intent, not execution.
- **Python:** performs the actual function call.
- **`ToolMessage`:** returns the result with the matching request ID.
- **History:** gives the next model call access to earlier steps.
- **Stop condition:** no more tool calls.
- **LangChain:** supplies reusable coordination around those same steps.

### Five standout points

1. Explain the boundary between model reasoning and code execution.
2. Draw the message sequence before discussing framework APIs.
3. Mention request-ID correlation, especially for parallel or multiple calls.
4. Distinguish `bind_tools` from a complete agent harness.
5. State that production loops also need limits, validation, error handling, and observability.

### Likely follow-up questions

| Question | Short answer |
| --- | --- |
| Can one model response contain several tool calls? | Yes. Execute or schedule each one and return a separately correlated result. |
| Is an empty `AIMessage.content` always an error? | No. Check `.tool_calls`; the structured request may be the important payload. |
| Is temperature zero a guarantee of identical output? | No. It reduces randomness, but implementations and model versions can still affect output. |
| Does the manual list provide long-term memory? | No. It is in-process state for this run. Persistence requires separate storage or a checkpointer. |
| What would you add for production? | Input validation, bounded iterations, error handling, safe side-effect controls, tracing, and evaluations. |

### Final study check

Without looking at the code, explain these five items in order:

`HumanMessage → AIMessage(tool call) → Python result → ToolMessage(same ID) → AIMessage(final answer)`

If you can explain who creates each item and why the next step needs it, you understand the lesson.

## Official references

- [LangChain Python overview](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [LangChain messages](https://docs.langchain.com/oss/python/langchain/messages)
- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- [Ollama documentation](https://docs.ollama.com/)
