# Concept: Agent tracing with LangSmith and Langfuse

Learn how to inspect an agent's execution without changing its behavior. Both examples use the same local model, weather tool, prompt, and question so the tracing backend is the only meaningful difference.

> **Interactive diagram:** [Compare local execution, LangSmith, and Langfuse](https://mhshahin01.github.io/agents-step-by-step/03-tracing/tutorials/interactive/tracing/tracing-diagram-1-observability.html). The link opens the hosted version on GitHub Pages.
>
> **LangSmith deep dive:** Continue with [LangSmith tracing and how it compares with Langfuse](concept-langsmith.md) for a dedicated concept guide, tradeoff analysis, and use-case fit explorer.

## Table of contents

1. [Learn tracing step by step](#part-1-learn-tracing-step-by-step)
2. [LangSmith tracing](#part-2-langsmith-tracing)
3. [Langfuse tracing](#part-3-langfuse-tracing)
4. [Compare the approaches](#part-4-compare-the-approaches)
5. [Decision log](#part-5-decision-log)
6. [Experiments and failure cases](#part-6-experiments-and-failure-cases)
7. [Concepts glossary](#part-7-concepts-glossary)
8. [Recap and knowledge check](#part-8-recap-and-knowledge-check)

## Part 1: Learn tracing step by step

### One-line definition

**Tracing** records the inputs, outputs, timing, and relationships of the steps in an agent run so you can inspect what happened.

### Everyday analogy

Think of a parcel delivery tracker. The destination and package remain the same, but the tracker shows each stop, timestamp, and handoff. Agent tracing does this for model calls, tools, and final responses.

### The execution being observed

Both modules use the familiar agent loop:

1. The user asks about San Francisco's weather.
2. The model requests `get_weather(city="San Francisco")`.
3. Python executes the function.
4. The agent appends the weather result.
5. The model returns the final response.

Tracing observes those steps. It does not execute the tool or make model decisions for the agent.

```mermaid
flowchart LR
    Q[User question] --> A[Agent run]
    A --> M[Model call]
    M --> T[Weather tool]
    T --> F[Final response]
    A -. optional trace .-> O[LangSmith or Langfuse]

    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef infra fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class A,M,T,F app
    class O infra
```

### Local first, hosted on request

With tracing disabled:

- The agent runs through local Ollama.
- No LangSmith or Langfuse credentials are needed.
- The weather result is printed as usual.

With tracing enabled:

- Execution data is sent to the selected hosted service.
- Prompts, model responses, tool arguments, and tool results may appear in that service.
- Use only learning data in these examples and keep credentials out of source control.

### Configure with `.env`

Both modules load the repository's `.env` file before reading tracing settings:

```python
from dotenv import load_dotenv

load_dotenv()
```

Start with the tracked [`.env-sample`](../../.env-sample) file. Copy it to `.env` from the repository root.

Windows PowerShell:

```powershell
Copy-Item .env-sample .env
```

macOS or Linux:

```bash
cp .env-sample .env
```

Edit `.env` to add your own keys and change the selected tracing switch to `true`. The sample keeps both switches `false`, so copying it without credentials does not enable hosted tracing.

`.env` is ignored by Git and stays on your machine. `.env-sample` is intended for the repository and contains placeholders only. `load_dotenv()` does not override values already set in the terminal, so terminal configuration takes precedence.

### When to use tracing

| Situation | Benefit |
| --- | --- |
| The agent selects the wrong tool | Inspect the model request and available tool metadata |
| A tool receives bad arguments | Inspect the exact structured arguments |
| The final answer is surprising | Read the tool result and message sequence |
| A run feels slow | Compare model and tool latency |
| A failure happens intermittently | Compare successful and failed traces |

## Part 2: LangSmith tracing

Open [`1-langsmith_tracing.py`](../code/1-langsmith_tracing.py).

### Load configuration and read the switch

```python
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LANGSMITH_PROJECT", "agents-step-by-step")
tracing_enabled = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
```

`load_dotenv()` makes the local configuration available to LangChain's native LangSmith integration. `setdefault` supplies a project name unless you already chose one. `LANGSMITH_TRACING` controls whether LangChain sends traces automatically. The printed status is read from the same variable.

### Keep the agent unchanged

```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)
```

There is no LangSmith callback in the code. LangChain's built-in integration reads the environment and traces the run when enabled.

### Run locally without credentials

From the repository root:

```bash
uv sync
uv run python 03-tracing/code/1-langsmith_tracing.py
```

From `03-tracing` in Windows PowerShell:

```powershell
uv run .\code\1-langsmith_tracing.py
```

From `03-tracing` on macOS or Linux:

```bash
uv run code/1-langsmith_tracing.py
```

Expected output with tracing disabled:

```text
[{'type': 'text', 'text': "It's always sunny in San Francisco!"}]
LangSmith tracing: disabled
LangSmith project: agents-step-by-step
```

The verified local run also requested `get_weather` with `San Francisco` before producing this response.

### Enable LangSmith tracing

Create a LangSmith API key, then add your own values to `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-api-key
LANGSMITH_PROJECT=agents-step-by-step
```

Run `uv run python 03-tracing/code/1-langsmith_tracing.py` from the repository root. You can also set the values directly in the terminal, which overrides matching `.env` values.

Windows PowerShell:

```powershell
$env:LANGSMITH_TRACING = "true"
$env:LANGSMITH_API_KEY = "your-api-key"
$env:LANGSMITH_PROJECT = "agents-step-by-step"
uv run .\code\1-langsmith_tracing.py
```

macOS or Linux:

```bash
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="your-api-key"
export LANGSMITH_PROJECT="agents-step-by-step"
uv run code/1-langsmith_tracing.py
```

Open the selected LangSmith project and inspect the run tree. Look for the agent, model invocation, weather tool, tool result, and final response. Compare their inputs, outputs, and latency.

For a real captured run, follow [Read a real LangSmith run](concept-langsmith.md#read-a-real-langsmith-run). The screenshot walkthrough explains every visible model and tool row, the token counts, the timings, and the complete message history.

Disable tracing in that terminal when finished:

```powershell
$env:LANGSMITH_TRACING = "false"
```

```bash
export LANGSMITH_TRACING="false"
```

The credential-free local path and tool call were verified. The [LangSmith screenshot walkthrough](concept-langsmith.md#read-a-real-langsmith-run) documents a hosted run supplied for this lesson.

## Part 3: Langfuse tracing

Open [`2-langfuse_tracing.py`](../code/2-langfuse_tracing.py).

### Create a callback only when requested

```python
from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()
tracing_enabled = os.getenv("LANGFUSE_TRACING", "").lower() == "true"
callbacks = [CallbackHandler()] if tracing_enabled else []
```

The explicit switch prevents accidental hosted tracing. With the switch off, the callback list is empty and no Langfuse client is created by this code.

### Pass the callback to the agent

```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
    config={"callbacks": callbacks},
)
```

LangChain sends execution events to `CallbackHandler` when it is present. The model and weather tool are identical to the LangSmith module.

### Flush a short-lived script

```python
if tracing_enabled:
    get_client().flush()
```

Langfuse batches events in the background. `get_client().flush()` sends pending events before a short script exits. It runs only when tracing is enabled.

### Run locally without credentials

From the repository root:

```bash
uv run python 03-tracing/code/2-langfuse_tracing.py
```

From `03-tracing` in Windows PowerShell:

```powershell
uv run .\code\2-langfuse_tracing.py
```

From `03-tracing` on macOS or Linux:

```bash
uv run code/2-langfuse_tracing.py
```

Expected output with tracing disabled:

```text
[{'type': 'text', 'text': "It's always sunny in San Francisco!"}]
Langfuse tracing: disabled
Langfuse host: https://cloud.langfuse.com
```

The verified local run used an empty callback list and still executed `get_weather` correctly.

### Enable Langfuse tracing

Create a Langfuse project and API keys, then add your own values to `.env`:

```dotenv
LANGFUSE_TRACING=true
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Run `uv run python 03-tracing/code/2-langfuse_tracing.py` from the repository root. You can also set the values directly in the terminal, which overrides matching `.env` values.

Windows PowerShell:

```powershell
$env:LANGFUSE_TRACING = "true"
$env:LANGFUSE_PUBLIC_KEY = "your-public-key"
$env:LANGFUSE_SECRET_KEY = "your-secret-key"
$env:LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
uv run .\code\2-langfuse_tracing.py
```

macOS or Linux:

```bash
export LANGFUSE_TRACING="true"
export LANGFUSE_PUBLIC_KEY="your-public-key"
export LANGFUSE_SECRET_KEY="your-secret-key"
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"
uv run code/2-langfuse_tracing.py
```

Use the host for your Langfuse region or self-hosted installation. Open the Langfuse trace view and inspect the agent run, model generation, weather tool span, inputs, outputs, and timing.

Disable tracing when finished:

```powershell
$env:LANGFUSE_TRACING = "false"
```

```bash
export LANGFUSE_TRACING="false"
```

Hosted Langfuse traces have not been verified in this environment because credentials were not supplied. The credential-free local path, empty callbacks, and tool call were verified.

## Part 4: Compare the approaches

| Concern | LangSmith module | Langfuse module |
| --- | --- | --- |
| Integration | LangChain automatic tracing | `CallbackHandler` from `langfuse.langchain` |
| Enable switch | `LANGSMITH_TRACING=true` | `LANGFUSE_TRACING=true` |
| Credentials | `LANGSMITH_API_KEY` | Public and secret Langfuse keys |
| Project or host | `LANGSMITH_PROJECT` | `LANGFUSE_BASE_URL` |
| Agent invocation | Normal `agent.invoke(...)` | Adds `config={"callbacks": callbacks}` |
| Short-script completion | Managed by LangChain and LangSmith integration | Explicit `get_client().flush()` when enabled |
| Local run without credentials | Yes | Yes |
| Agent and tool behavior | Same weather scenario | Same weather scenario |

Choose LangSmith when you want LangChain's native environment-driven workflow. Choose Langfuse when you want its callback integration, project hosting options, or self-hosting path. The lesson does not require choosing one permanently.

## Part 5: Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | Shared weather scenario | Reuse the same model, tool, prompt, and city in both modules. | Different scenarios would make trace comparison harder. | Learners can focus on backend differences. |
| AD-02 | Local model | Use `gemma4:e4b` through Ollama. | Keeps core execution local and consistent with earlier lessons. | Ollama and the model must be installed. |
| AD-03 | Deterministic tool | Return fixed sunny weather text. | Avoids external weather credentials and changing data. | The trace is illustrative, not a live forecast. |
| AD-04 | Disabled by default | Run without hosted tracing unless explicitly enabled. | Prevents accidental data transfer and credential requirements. | The console shows `disabled` in a normal local run. |
| AD-05 | Environment-driven LangSmith | Use LangChain's built-in tracing support. | Avoids custom callback code for the native integration. | Behavior depends on environment configuration. |
| AD-06 | Explicit Langfuse callback | Add `CallbackHandler` through invocation config. | Makes the Langfuse integration point visible. | The module imports Langfuse directly and needs its package. |
| AD-07 | Separate Langfuse switch | Require `LANGFUSE_TRACING=true` in addition to credentials. | Keys alone should not trigger data transfer. | Learners must set three to four variables for hosted tracing. |
| AD-08 | Flush pending Langfuse events | Call `get_client().flush()` after enabled runs. | Short scripts can exit before background events are sent. | The flush is intentionally omitted when tracing is off. |
| AD-09 | Separate backend modules | Give LangSmith and Langfuse one file each. | One integration per file keeps each example minimal. | The small weather scenario is repeated. |
| AD-10 | Honest verification boundary | Verify local behavior and document hosted setup separately. | Local execution and hosted delivery need different evidence. | A supplied LangSmith capture supports the walkthrough, and learners verify delivery in their own accounts. |
| AD-11 | Dotenv configuration | Load `.env` in both modules and provide a tracked `.env-sample`. | Learners need a repeatable configuration file without committing credentials. | Safe placeholders are shared, while each learner's `.env` stays local. |

### Decisions needing learner sign-off

| ID | Question to answer |
| --- | --- |
| AD-04, AD-07 | Do you want this run's prompts, tool data, and responses sent to a hosted observability service? |
| AD-06 | Do you want to use Langfuse Cloud or a self-hosted Langfuse installation? |

### The three ideas to explain out loud

1. Tracing observes an agent run; it does not change the agent loop.
2. Both modules work locally with tracing disabled.
3. Enabling hosted tracing also chooses where execution data will be stored and reviewed.

## Part 6: Experiments and failure cases

### Experiments

1. Change the city in both modules and compare the tool arguments and final messages.
2. Run each module with tracing disabled and confirm identical tool behavior.
3. With a hosted account, enable one backend and identify the model and weather-tool steps in its trace.
4. Compare model latency with tool latency. The deterministic tool should usually be much faster, but measured values depend on your machine.
5. Intentionally use an unavailable model tag with tracing enabled, then inspect how the backend records the error.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| `model 'gemma4:e4b' not found` | Run `ollama list`, then `ollama pull gemma4:e4b` |
| Ollama connection error | Start `ollama serve` or the desktop service |
| `No module named 'langfuse'` | Run `uv sync` from the repository root |
| Console says tracing is disabled | Set the backend's tracing variable to the exact string `true` in the same terminal |
| LangSmith authentication error | Check `LANGSMITH_API_KEY` and account access |
| Langfuse authentication error | Check both keys and `LANGFUSE_BASE_URL` |
| No hosted trace appears | Check the project or host, then inspect the terminal for authentication or network errors |
| Langfuse events are missing after a short run | Keep the enabled-path `get_client().flush()` call |
| Unexpected hosted data | Disable tracing and remove credentials from the terminal session; use only non-sensitive learning inputs |

## Part 7: Concepts glossary

| # | Concept | Simple explanation | Where it appears |
| --- | --- | --- | --- |
| 1 | Observability | Understanding a system from the data it produces | The lesson's goal |
| 2 | Trace | One end-to-end record of an agent run | LangSmith or Langfuse run view |
| 3 | Span | One timed operation inside a trace | Model or weather-tool execution |
| 4 | Input | Data entering a step | User question or tool arguments |
| 5 | Output | Data produced by a step | Tool result or final response |
| 6 | Latency | Time taken by an operation | Model and tool timing views |
| 7 | Callback | A hook notified during framework execution | Langfuse `CallbackHandler` |
| 8 | Environment variable | Configuration supplied by the terminal environment | Tracing switches, keys, project, and host |
| 9 | Backend | The service that receives and displays traces | LangSmith or Langfuse |
| 10 | Flush | Sending buffered events before a program exits | Enabled Langfuse module path |
| 11 | Credential | A secret or key used to access a service | LangSmith and Langfuse setup |
| 12 | Local execution | Running the agent and model on your machine | Both credential-free examples |

## Part 8: Recap and knowledge check

You ran one weather agent through two observability integrations. LangSmith uses LangChain's environment-driven tracing. Langfuse uses an explicit callback and a final flush for short scripts. Both modules preserve local, credential-free execution by default.

You should be able to answer:

1. What information can a trace show that a final response cannot?
2. Why does the Langfuse module pass an empty callback list when tracing is off?
3. Why does a short Langfuse script flush pending events?
4. What data might be sent to a hosted backend when tracing is enabled?
5. Which verification was completed locally, and which requires hosted credentials?

Next, `04-langgraph-workflow` will make the agent's orchestration explicit with state, nodes, and edges.

## Official references

- [LangChain observability](https://docs.langchain.com/oss/python/langchain/observability)
- [Trace LangChain agents with LangSmith](https://docs.langchain.com/langsmith/trace-with-langchain)
- [Langfuse LangChain integration](https://langfuse.com/integrations/frameworks/langchain)
- [Langfuse tracing quick start](https://langfuse.com/docs/observability/get-started)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
