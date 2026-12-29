# Concept: LangSmith tracing and how it compares with Langfuse

Learn what LangSmith is, why tracing matters, how to enable it with `.env`, and when LangSmith or Langfuse is the better fit.

> **About the diagrams:** These links open the hosted interactive versions on GitHub Pages.
>
> | Diagram | What you can do | Tutorial sections |
> | --- | --- | --- |
> | [1. Follow a LangSmith trace](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/langsmith/concept-langsmith-diagram-1-trace-flow.html) | Step through configuration, model execution, the weather tool, and trace inspection. | Parts 1, 2, and 5 |
> | [2. Compare backend fit](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/langsmith/concept-langsmith-diagram-2-backend-fit.html) | Explore LangChain-native, self-hosting, multi-framework, and simple-tracing priorities. | Part 4 |

## Table of contents

1. [Learn LangSmith step by step](#part-1-learn-langsmith-step-by-step)
2. [How LangSmith is implemented](#part-2-how-langsmith-is-implemented)
3. [Decision log](#part-3-decision-log)
4. [LangSmith versus Langfuse](#part-4-langsmith-versus-langfuse)
5. [Walkthrough](#part-5-walkthrough)
6. [Scenarios and failure cases](#part-6-scenarios-and-failure-cases)
7. [Concepts glossary](#part-7-concepts-glossary)
8. [Interview cheat sheet](#part-8-interview-cheat-sheet)

## Part 1: Learn LangSmith step by step

### One-line definition

**LangSmith** is LangChain's platform for observing, evaluating, debugging, and improving applications built with language models.

### Everyday analogy

Think of a flight recorder and a flight-operations dashboard. The recorder preserves what happened during a flight. The dashboard helps the crew inspect events, compare flights, and find problems. LangSmith does this for agent runs.

### How tracing works

1. Your application loads configuration from `.env` or terminal environment variables.
2. The application calls `agent.invoke`, and LangChain detects `LANGSMITH_TRACING=true` at invocation startup.
3. LangChain starts the run trace and emits events during model calls, tool execution, and run completion.
4. The LangSmith integration delivers those events to the selected project. Delivery can be asynchronous.
5. You inspect the saved run's steps, inputs, outputs, errors, and latency. The model and tool do not start their own traces.

The agent's logic stays the same. Observability sits around the execution path.

> **Interactive version:** [Diagram 1: Follow a LangSmith trace](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/langsmith/concept-langsmith-diagram-1-trace-flow.html)

### Worked example

The course module asks, `What's the weather in San Francisco?`

| Step | Execution data |
| --- | --- |
| User input | The weather question |
| Model output | `get_weather(city="San Francisco")` |
| Tool output | `It's always sunny in San Francisco!` |
| Final model output | A natural-language response using that result |
| LangSmith run | Related steps with their inputs, outputs, and timing |

The final response alone cannot show whether the model called the tool correctly. The trace exposes that execution path.

### When LangSmith fits

| Situation | Fit | Reason |
| --- | --- | --- |
| LangChain or LangGraph application | Strong | Native integration needs little application code |
| Quick tracing during development | Strong | Environment variables enable it |
| You want tracing, evaluations, and prompt workflows in one LangChain-focused platform | Strong | The platform covers more than debugging |
| Your organization requires an enterprise self-hosted LangChain platform | Possible | LangSmith self-hosting is available as an Enterprise option |
| You need an open-source core that you can self-host with Docker | Consider Langfuse | Langfuse provides that path directly |
| You only need a local print statement | Unnecessary | Add tracing when you need structured execution evidence |

### Common mistakes

- Expecting tracing to change the model's answer or fix tool selection automatically.
- Setting `LANGSMITH_TRACING=true` but forgetting `LANGSMITH_API_KEY`.
- Looking in the wrong LangSmith project.
- Committing `.env` or placing real keys in `.env-sample`.
- Assuming a short console response proves that a trace arrived in LangSmith.
- Choosing a backend only by popularity instead of integration, hosting, governance, and team fit.

### How LangSmith shows up in interviews

**Question:** What is the difference between logging and tracing?

**Answer:** Logging records individual messages, while tracing connects related operations into one timed execution path.

**Question:** How do you trace a LangChain agent with LangSmith?

**Answer:** Set `LANGSMITH_TRACING=true`, provide the API key and project, then invoke the LangChain agent normally.

**Question:** LangSmith or Langfuse?

**Answer:** LangSmith is a natural LangChain-native choice, while Langfuse is often attractive for open-source self-hosting and framework flexibility. Evaluate both against data-governance and operational needs.

## Part 2: How LangSmith is implemented

### The picture in plain language

| Plain name | Code or service | Layer | What it does | Decision |
| --- | --- | --- | --- | --- |
| Local configuration | `.env` and `load_dotenv()` | Application | Supplies the switch, key, and project without hardcoding secrets | AD-03 |
| Agent worker | `create_agent` | Application | Runs the same weather scenario | AD-01 |
| Decision maker | `ChatOllama` with Gemma | Model runtime | Produces the tool request and final response | AD-06 |
| Weather worker | `get_weather` | Application | Returns deterministic learning data | AD-06 |
| Native reporter | LangChain's LangSmith integration | Application integration | Sends events when tracing is enabled | AD-04 |
| Flight dashboard | LangSmith | Observability platform | Stores and presents runs for inspection | AD-04 |
| Alternative dashboard | Langfuse | Observability platform | Receives events through an explicit callback | AD-05 |

```mermaid
flowchart LR
    E[.env configuration] --> A[LangChain agent]
    Q[User question] --> A
    A --> M[Local Gemma]
    A --> T[Weather tool]
    M --> F[Final response]
    T --> F
    A -. when enabled .-> L[LangSmith project]

    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef infra fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class A,M,T,F,E,Q app
    class L infra
```

### Configuration

The repository includes [`.env-sample`](../../.env-sample). Copy it to `.env` from the repository root:

```powershell
Copy-Item .env-sample .env
```

Add your own LangSmith values:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-real-api-key
LANGSMITH_PROJECT=agents-step-by-step
```

The module calls `load_dotenv()` before reading those values. Terminal environment variables override matching `.env` values. `.env` is ignored by Git; `.env-sample` contains placeholders and is intended for sharing.

### Application code

Open [`1-langsmith_tracing.py`](../code/1-langsmith_tracing.py):

```python
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LANGSMITH_PROJECT", "agents-step-by-step")
tracing_enabled = os.getenv("LANGSMITH_TRACING", "").lower() == "true"

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)
```

No custom callback is needed. LangChain reads the environment and enables its native LangSmith integration. The application triggers the run with `agent.invoke`, then LangChain emits trace events during execution. The model and weather function only perform their normal roles.

### Run locally

```bash
uv sync
ollama pull gemma4:e4b
uv run python 03-tracing/code/1-langsmith_tracing.py
```

Start Ollama first if its service is not running. With `LANGSMITH_TRACING=false`, no LangSmith key is required:

```text
[{'type': 'text', 'text': "It's always sunny in San Francisco!"}]
LangSmith tracing: disabled
LangSmith project: agents-step-by-step
```

The local execution and weather-tool call were verified. A hosted LangSmith trace requires your valid API key. [Part 5](#read-a-real-langsmith-run) includes a real hosted run supplied for this lesson.

### Inspect a hosted run

1. Set `LANGSMITH_TRACING=true` and your real key in `.env`.
2. Run the module and confirm that the console says `enabled`.
3. Open the `agents-step-by-step` LangSmith project and find the latest run.
4. Follow the [screenshot walkthrough](#read-a-real-langsmith-run) to inspect the model requests, tool arguments, tool output, final response, token counts, and latency.

## Part 3: Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | Observe the same agent | Keep the existing weather agent loop unchanged. | Changing application behavior would confound the observability lesson. | Tracing can be compared across runs and backends. |
| AD-02 | Optional tracing | Keep hosted tracing disabled by default. | Automatic always-on tracing could send data unexpectedly and require credentials. | Local execution works without an account. |
| AD-03 | Dotenv configuration | Load `.env` and share a safe `.env-sample`. | Hardcoded keys are unsafe, and repeated terminal setup is harder to reproduce. | Learners must create their own local `.env`. |
| AD-04 | Native LangSmith integration | Use LangChain's environment-driven tracing. | A custom tracing wrapper would duplicate built-in behavior. | The module has little integration-specific code. |
| AD-05 | Explicit Langfuse alternative | Use `CallbackHandler` in the Langfuse module. | Reusing LangSmith's configuration style would hide the real API difference. | Langfuse needs its own package, switch, keys, and host. |
| AD-06 | Deterministic local scenario | Use Gemma and fixed weather text. | A live model provider or weather API would add unrelated credentials and variation. | The example is repeatable but does not forecast real weather. |
| AD-07 | Flush short Langfuse runs | Use `get_client().flush()` when Langfuse is enabled. | Background events can otherwise be lost when a short script exits. | The comparison includes one explicit lifecycle step. |
| AD-08 | Prefer native fit for LangChain | Recommend LangSmith for LangChain-centered teams by default. | Its native integration is the most direct path in this stack. | This is a fit recommendation, not a claim that Langfuse cannot trace LangChain. |
| AD-09 | Prefer open self-hosting fit | Recommend evaluating Langfuse first for open-source Docker self-hosting. | LangSmith self-hosting is an Enterprise option with its own platform requirements. | Hosting choice affects licensing, operations, and upgrades. |
| AD-10 | Evaluate operations together | Compare cloud, self-hosting, evaluation, and team workflows. | Looking only at the callback API ignores the main long-term costs. | Platform selection needs operational review. |
| AD-11 | Honest verification boundary | Verify local tool behavior separately from hosted trace delivery. | Local execution and hosted delivery need different evidence. | The guide distinguishes the verified local run from the supplied hosted capture, and learners confirm delivery in their own accounts. |
| AD-12 | Data governance before enabling | Treat prompts, responses, and tool data as trace content. | Tracing can export sensitive application data. | Hosted tracing requires an explicit data-handling decision. |

### Decisions needing project sign-off

| ID | Question for leadership or the learner |
| --- | --- |
| AD-12 | May this run's prompts, tool arguments, and responses leave the local machine? |
| AD-09 | Who will operate, back up, secure, and upgrade a self-hosted observability platform? |
| AD-08, AD-10 | Does the team benefit more from LangChain-native integration or open-source hosting flexibility? |

### The three to name out loud in an interview

1. **AD-04:** LangSmith can trace a LangChain agent through environment configuration without changing the agent loop.
2. **AD-08 and AD-09:** LangSmith is a strong native fit, while Langfuse is a strong open-source self-hosting and framework-flexibility fit.
3. **AD-12:** Tracing changes where execution data goes, so governance is part of the integration decision.

## Part 4: LangSmith versus Langfuse

### Capability and tradeoff comparison

| Concern | LangSmith | Langfuse | Practical tradeoff |
| --- | --- | --- | --- |
| LangChain integration | Native, environment-driven | Explicit `CallbackHandler` | LangSmith needs less integration code; Langfuse makes the hook visible |
| LangGraph fit | Deep platform alignment | LangChain callback integration also supports LangGraph | LangSmith is the natural default for LangChain-centered teams |
| Open-source self-hosting | Self-hosted platform is an Enterprise option | Open-source self-hosting with Docker and other deployment options | Langfuse is often easier to evaluate for open-source infrastructure control |
| Managed cloud | Available | Available | Both can avoid operating the observability backend |
| Other frameworks | LangChain-native strength, with other integration options | Integrations across several frameworks and SDKs | Langfuse is attractive when LangChain is only one part of the stack |
| Evaluation workflows | Integrated with the LangSmith platform | Integrated with the Langfuse platform | Compare the workflows your team will actually use |
| Configuration in this course | One tracing switch, API key, and project | One tracing switch, public key, secret key, and host | Langfuse has more visible configuration and lifecycle code |
| Short-script delivery | Managed by the integration | Explicit `get_client().flush()` in the course | The Langfuse example needs a flush to deliver pending events reliably |
| Operational responsibility | Managed cloud or enterprise self-hosting options | Managed cloud or user-operated open-source infrastructure | Self-hosting either platform creates maintenance responsibilities |
| Data governance | Trace content goes to the selected deployment | Trace content goes to the selected deployment | Hosting choice and trace-content policy matter more than brand preference |

### Which one fits which use case

| Use case | Good first choice | Why | What to check before deciding |
| --- | --- | --- | --- |
| LangChain or LangGraph learning project | **LangSmith** | Fast native setup and aligned run views | Whether hosted trace data is acceptable |
| Team already using LangSmith evaluations or prompt workflows | **LangSmith** | Keeps related workflows in one platform | Existing licensing and team practices |
| Open-source Docker self-hosting is a primary requirement | **Langfuse** | Direct open-source deployment path | Backup, upgrades, scaling, and security capacity |
| Several agent frameworks need one observability tool | **Evaluate Langfuse first** | Broad integration options reduce framework coupling | Confirm each framework's required features |
| Existing Langfuse infrastructure | **Langfuse** | Reuses current operations and dashboards | Migration is unnecessary without a new requirement |
| Enterprise LangChain platform with self-hosting | **Evaluate LangSmith** | Self-hosted LangSmith supports observability and related platform features | Enterprise licensing and Kubernetes operations |
| Simple weather-agent trace | **Either** | Both can show model and tool steps | Pick the platform already available to the learner or team |

> **Interactive version:** [Diagram 2: Compare backend fit](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/langsmith/concept-langsmith-diagram-2-backend-fit.html)

### Recommended decision process

1. Start with the current stack and existing platform.
2. Decide whether trace data may use a managed cloud.
3. If self-hosting is required, compare licensing and operating capacity.
4. Prototype one representative run with model, tool, and error steps.
5. Compare the trace views and evaluation workflow before standardizing.

## Part 5: Walkthrough

```mermaid
sequenceDiagram
    participant U as Application and learner
    participant A as LangChain agent
    participant M as Local Gemma
    participant T as Weather tool
    participant L as LangSmith

    U->>A: agent.invoke(weather question)
    A-->>L: Run-start event, when enabled
    A->>M: First call: prompt and tool schema
    M-->>A: get_weather request
    A-->>L: Model-call events
    A->>T: city="San Francisco"
    T-->>A: Sunny weather text
    A-->>L: Tool-execution events
    A->>M: Second call: updated messages
    M-->>A: Final response
    A-->>L: Final model and run-output events
    A-->>U: Final response
    U->>L: Inspect saved run after event delivery
```

The application triggers the run. LangChain emits events at invocation startup and during later steps. LangSmith receives them and does not control the agent. This sequence shows conceptual capture points, not a guaranteed span count or synchronous network-delivery timing.

> **Interactive version:** [Diagram 1: Follow a LangSmith trace](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/langsmith/concept-langsmith-diagram-1-trace-flow.html). Use the enabled and disabled modes, then watch the event history remain at the inspection step.

### Read a real LangSmith run

These screenshots capture a successful run of [`1-langsmith_tracing.py`](../code/1-langsmith_tracing.py) in the `agents-step-by-step` project. LangSmith organizes the captured events as nested runs. Indentation shows parent-child relationships, and the top-to-bottom order shows the execution path.

The overview shows three useful areas: the trace list on the left, the run tree in the middle, and the selected run's details on the right. Select the image to open it at full size.

[![LangSmith overview with the trace list, nested run tree, and root run details](images/langsmith/langsmith-trace-overview.png)](images/langsmith/langsmith-trace-overview.png)

#### 1. Read the run tree

![LangSmith run tree showing the root LangGraph run, two model calls, and the weather tool](images/langsmith/langsmith-run-tree.png)

| Visible row | What it represents | Evidence in this run |
| --- | --- | --- |
| `LangGraph`, `7.20s` | The root run created for `agent.invoke` | The green indicator marks success, and `7.20s` is the end-to-end latency |
| First `model`, `1.17s` | The agent's first model node | The agent asks the model whether it should respond directly or request a tool |
| First `ChatOllama`, `gemma4:e4b`, `259` | The underlying local model call | The model selected `get_weather`; the badge reports 259 tokens for this model run |
| `tools`, `0.00s` | The agent's tool-execution node | This parent groups the selected tool operation |
| `get_weather`, `0.00s` | The deterministic Python function | It received `city="San Francisco"` and returned the sunny-weather text |
| Second `model`, `0.49s` | The agent's second model node | The agent sends the tool result back to the model |
| Second `ChatOllama`, `gemma4:e4b`, `194` | The underlying local model call | The model produced the final response; the badge reports 194 tokens |

The root latency covers the entire invocation, including agent orchestration as well as model and tool execution. The rounded child durations therefore need not add up to the root duration. A displayed `0.00s` is rounded to two decimal places, so the fast tool can still take a small amount of time.

The `259` and `194` token badges are usage values reported by the model integration. Select a `ChatOllama` row to inspect its messages and any available token breakdown.

#### 2. Read the root input and output

![LangSmith root run details showing the original input and the complete output message history](images/langsmith/langsmith-run-details.png)

| Detail | How to read it |
| --- | --- |
| **Input: User** | This is the original question passed to `agent.invoke`. |
| **Output: User** | The output contains the complete final message state, so the original user message appears again. This is the same turn being preserved. |
| **Output: AI with `get_weather`** | The first model response contains a structured tool request with `city` set to `San Francisco`. The agent executes this request before producing the final answer. |
| **Output: `get_weather`** | This tool message contains `It's always sunny in San Francisco!`. Its tool-call ID connects the result to the request. |
| **Output: final AI** | The second model response gives the final natural-language answer using the tool result. |
| **Feedback** | This area holds human or evaluation feedback. No feedback has been added in the capture. |
| **Attributes** | Expand this area for metadata associated with the selected run. |

The message sequence is the key debugging evidence. It proves which tool the model requested, which arguments it supplied, what the tool returned, and what the model did with that result.

#### 3. Repeat the inspection on your run

1. Select the root `LangGraph` row and compare its **Input** and **Output** with the screenshots.
2. Select the first `ChatOllama` row. Inspect the prompt, available tool definitions, and structured tool request.
3. Select `get_weather`. Confirm the input arguments and returned text.
4. Select the second `ChatOllama` row. Confirm that its input includes the tool result and its output is the final answer.
5. Compare root latency, model latency, and token usage across runs. Use several runs before drawing performance conclusions.

| Stage | Data in hand | Where it can be inspected |
| --- | --- | --- |
| Configuration | Switch, key, and project | Local `.env`, without exposing the key |
| User request | Weather question | Agent input and hosted trace when enabled |
| Tool request | Function name, city, and request ID | Model output in the trace |
| Tool result | Sunny weather text | Tool output in the trace |
| Final response | Natural-language answer | Console and trace |
| Review | Step relationship and timing | LangSmith run view |

## Part 6: Scenarios and failure cases

| Scenario | What goes wrong | What to do | Prevention |
| --- | --- | --- | --- |
| Console says `disabled` | The switch is missing or not exactly `true` | Set `LANGSMITH_TRACING=true` in `.env` or the terminal | Keep the sample switch off until configuration is complete |
| Authentication fails | API key is missing, invalid, or unavailable to the process | Check `.env` location and account access | Run `load_dotenv()` before reading configuration |
| Trace appears in another project | `LANGSMITH_PROJECT` differs from the project being viewed | Check the printed project name | Set one project explicitly for the lesson |
| Model is unavailable | Ollama does not have the requested tag | Run `ollama pull gemma4:e4b` | Confirm `ollama list` before running |
| Agent cannot reach Ollama | The local service is stopped | Start `ollama serve` or the desktop service | Check local model execution before hosted tracing |
| Langfuse import fails | The dependency is not installed | Run `uv sync` | Keep `uv.lock` current |
| Langfuse events do not arrive | Wrong keys or host, or the process exited before delivery | Check configuration and keep the enabled-path flush | Use `get_client().flush()` in short scripts |
| Sensitive data appears in a trace | Hosted tracing captured application content | Disable tracing and follow the platform's data-deletion process | Use learning data and review governance before enabling |
| Self-hosting becomes difficult | The team underestimated databases, backups, upgrades, and security | Reassess managed hosting or operational capacity | Include operations in the initial platform comparison |

## Part 7: Concepts glossary

| # | Concept | Simple explanation | Where it shows up |
| --- | --- | --- | --- |
| 1 | LangSmith | LangChain's observability and application-improvement platform | Hosted run inspection |
| 2 | Langfuse | An observability platform with cloud and open-source self-hosting options | Alternative backend |
| 3 | Observability | Understanding a system from its execution data | Lesson goal |
| 4 | Trace | One connected record of an end-to-end run | Weather-agent run |
| 5 | Span | One timed operation within a trace | Model or tool step |
| 6 | Latency | Time spent on an operation | Run-performance analysis |
| 7 | Callback | A function or handler notified during execution | Langfuse integration |
| 8 | Native integration | Built-in support supplied by the application framework | LangChain and LangSmith |
| 9 | Environment variable | Configuration supplied by the process environment | Tracing switch and project |
| 10 | Dotenv | A file format and loader for local environment configuration | `.env` and `load_dotenv()` |
| 11 | Credential | A key used to authenticate to a service | LangSmith and Langfuse setup |
| 12 | Backend | The service receiving and displaying traces | LangSmith or Langfuse |
| 13 | Managed cloud | A deployment operated by the platform provider | LangSmith Cloud or Langfuse Cloud |
| 14 | Self-hosting | Running the observability platform in your own infrastructure | Deployment tradeoff |
| 15 | Open source | Source-available software that can be inspected, modified, and deployed under its license | Langfuse self-hosting path |
| 16 | Evaluation | Measuring application quality with structured tests and scores | Platform comparison |
| 17 | Data governance | Rules for where data goes and who can access it | Enabling hosted traces |
| 18 | Flushing | Sending buffered events before a process exits | Short Langfuse scripts |

## Part 8: Interview cheat sheet

### One-sentence answer

LangSmith gives LangChain applications native tracing and evaluation workflows, while Langfuse offers an explicit integration and a strong open-source self-hosting path, so the best choice depends on stack, governance, and operations.

### Key one-liners

- **What:** LangSmith records and helps analyze model-application execution.
- **Why:** The final response alone cannot explain tool selection, arguments, failures, or latency.
- **How:** Set the tracing switch, key, and project, then invoke LangChain normally.
- **Configuration:** `.env` holds real local secrets; `.env-sample` holds safe placeholders.
- **LangSmith fit:** LangChain-native development and integrated platform workflows.
- **Langfuse fit:** Open-source self-hosting, framework flexibility, or existing Langfuse operations.
- **Shared tradeoff:** Both platforms require careful handling of trace content and operational choices.

### Five standout points

1. Separate observability from agent behavior.
2. Name the exact LangChain environment-driven integration.
3. Compare integration convenience with hosting and governance needs.
4. Acknowledge that LangSmith and Langfuse both support managed and self-hosted deployment paths, with different licensing and operations.
5. Distinguish local verification from hosted trace verification.

### Likely follow-up questions

| Question | Short answer |
| --- | --- |
| Does LangSmith run the agent? | No. The application runs the agent; LangSmith records and analyzes its execution. |
| Can Langfuse trace LangChain? | Yes. Its `CallbackHandler` integrates with LangChain callbacks. |
| Can LangSmith be self-hosted? | Yes, as an Enterprise deployment option with platform requirements. |
| Why keep tracing disabled by default? | It avoids unexpected data transfer and lets local examples run without accounts. |
| Why use `.env-sample`? | It documents configuration without sharing real credentials. |
| Which backend is always better? | Neither. Fit depends on integration, hosting, governance, operations, and existing team workflows. |

## Official references

- [LangChain observability](https://docs.langchain.com/oss/python/langchain/observability)
- [Trace LangChain agents with LangSmith](https://docs.langchain.com/langsmith/trace-with-langchain)
- [Self-hosted LangSmith](https://docs.langchain.com/langsmith/self-hosted)
- [LangSmith platform setup](https://docs.langchain.com/langsmith/platform-setup)
- [Langfuse LangChain integration](https://langfuse.com/integrations/frameworks/langchain)
- [Self-hosted Langfuse](https://langfuse.com/docs/deployment/self-host)
