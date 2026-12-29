# Concept: Agent foundations, from a model call to an agent

Learn what models, large language models, chat models, prompts, messages, context, tools, agents, state, and memory mean. Run the smallest local example, then compare the same LangChain pattern with OpenAI and Anthropic.

> **About the diagrams:** These links open the hosted interactive versions on GitHub Pages.
>
> | Diagram | What you can do | Tutorial sections |
> | --- | --- | --- |
> | [1. Follow a direct model call](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/agent-foundations/concept-agent-foundations-diagram-1-request-path.html) | Switch providers and step through initialization, invocation, generation, and the returned message. | Parts 1, 2, and 5 |
> | [2. Build from model to agent](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/agent-foundations/concept-agent-foundations-diagram-2-building-blocks.html) | Compare a model, a model with context, an agent, and an agent with memory. | Parts 1, 4, and 5 |

## Table of contents

1. [Learn the foundations step by step](#part-1-learn-the-foundations-step-by-step)
2. [How the code works](#part-2-how-the-code-works)
3. [Decision log](#part-3-decision-log)
4. [Choose the right level and provider](#part-4-choose-the-right-level-and-provider)
5. [Walkthroughs](#part-5-walkthroughs)
6. [Scenarios and failure cases](#part-6-scenarios-and-failure-cases)
7. [Concepts glossary](#part-7-concepts-glossary)
8. [Interview cheat sheet](#part-8-interview-cheat-sheet)

## Part 1: Learn the foundations step by step

### One-line definition

A **language model** generates a response from supplied input, while an **agent** combines a model with instructions, tools, state, and a harness that can repeat model calls and actions until it finishes.

### Everyday analogy

Think of a knowledgeable person working at a desk:

- The **model** is the person generating an answer.
- The **prompt** is the question and instruction placed in front of them.
- The **context** is all the notes currently on the desk.
- A **tool** is a calculator, telephone, or filing system they can ask to use.
- The **agent harness** is an assistant who carries requests, runs tools, returns results, and decides whether another round is needed.
- **State** is the current worksheet.
- **Memory** is a notebook retained for a later conversation.

The person can answer without using the calculator. Likewise, a model call is not automatically an agent.

### How a direct model call works

1. The application selects a provider and model identifier.
2. LangChain initializes a chat-model object.
3. `model.invoke("Why do parrots talk?")` supplies the user input.
4. LangChain translates the common interface into the provider's request.
5. The model reads input tokens and generates output tokens.
6. LangChain returns an `AIMessage` containing content and, when supplied by the provider, metadata such as token usage.
7. The application prints `response.content` and exits.

No tool executes. No agent loop runs. No conversation state is saved for another invocation.

```mermaid
flowchart LR
    A[Application] -->|initialize| L[LangChain chat model]
    A -->|invoke with question| L
    L -->|provider request| R[Model runtime]
    R -->|generated message| L
    L -->|AIMessage| A
    A -->|print content| U[Learner]

    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef infra fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef io fill:#EAF3DE,stroke:#3B6D11,color:#27500A
    class A,L app
    class R infra
    class U io
```

> **Interactive version:** [Diagram 1: Follow a direct model call](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/agent-foundations/concept-agent-foundations-diagram-1-request-path.html)

### Worked example

All three modules ask the same question: `Why do parrots talk?`

| Module | Provider | Runtime | Credential | Result |
| --- | --- | --- | --- | --- |
| `1-initialize_model.py` | Ollama | Local Ollama service | None | Gemma generates a response on your computer |
| `2-openai_model.py` | OpenAI | Hosted OpenAI API | `OPENAI_API_KEY` | The selected OpenAI model generates a response |
| `3-anthropic_model.py` | Anthropic | Hosted Anthropic API | `ANTHROPIC_API_KEY` | Claude generates a response |

The wording and length of answers can vary between models and runs. The learning goal is the execution path, not an exact paragraph.

### Model, context, agent, and memory

These ideas build on one another:

1. **Model only:** the current question goes in and an answer comes out.
2. **Model with context:** instructions, documents, or earlier messages are included in this invocation.
3. **Agent:** a harness gives the model tool schemas, executes requested tools, appends observations, and calls the model again when needed.
4. **Agent with memory:** state is restored for later turns or invocations, usually with a thread or session identifier.

Context is supplied for a call. Memory is retained state that can become context in a later call. They are related, but they are not synonyms.

> **Interactive version:** [Diagram 2: Build from model to agent](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/agent-foundations/concept-agent-foundations-diagram-2-building-blocks.html)

### When to use each level

| Situation | Appropriate level | Why |
| --- | --- | --- |
| Explain, rewrite, summarize, or classify supplied text | Model only | One generation can complete the task |
| Answer using a document supplied in the prompt | Model with context | The model needs relevant information, not an action loop |
| Choose and run a weather function or calculator | Agent | The harness must execute a model-selected tool |
| Remember a user's name in the next invocation | Stateful workflow or agent with memory | Earlier state must be restored and supplied again |
| Run a fixed sequence of known steps | Explicit workflow | A predetermined graph can be simpler than model-directed routing |

### Common mistakes

- Calling every program that uses an LLM an agent.
- Expecting the model itself to execute Python or access a private system.
- Assuming a model remembers an earlier `invoke` call automatically.
- Confusing training knowledge with conversation memory.
- Assuming the context window is unlimited.
- Treating a fluent answer as verified truth.
- Hardcoding API keys or committing `.env`.
- Switching providers without checking model capabilities, availability, cost, and data requirements.

### How these foundations show up in interviews

**Question:** What is the difference between an LLM and an agent?

**Answer:** An LLM generates a message, while an agent adds a harness, instructions, state, and often tools so the model's choices can drive actions and further model calls.

**Question:** Is prompt history the same as memory?

**Answer:** Prompt history is context when it is supplied to the current call; memory is the stored state and mechanism that makes earlier information available later.

**Question:** Does a model call a tool directly?

**Answer:** The model emits a structured tool request, and the application harness validates and executes the actual function before returning the result to the model.

**Question:** Why use LangChain's common model interface?

**Answer:** It keeps initialization and invocation consistent across providers while still allowing provider-specific options when needed.

## Part 2: How the code works

### The picture in plain language

| Plain name | Code or service | Layer | What it does | Decision |
| --- | --- | --- | --- | --- |
| Model factory | `init_chat_model` | Application | Selects the integration from the provider and model identifier | AD-03, AD-05 |
| Local model class | `ChatOllama` | Application integration | Connects directly to the Ollama runtime | AD-02, AD-03 |
| Local engine | Ollama with `gemma4:e4b` | Model runtime | Runs inference on your computer | AD-02 |
| Hosted engine | OpenAI or Anthropic API | Model runtime | Runs inference on provider infrastructure | AD-07, AD-13 |
| Question | `model.invoke(...)` | Application | Starts one direct model invocation | AD-01 |
| Returned message | `AIMessage` | Application data | Carries response content and available metadata | AD-12 |
| Output | `sys.stdout` and `print` | Application | Displays Unicode model output in Windows terminals | AD-08 |

### Local Ollama model

Open [`1-initialize_model.py`](../code/1-initialize_model.py). It demonstrates two equivalent initialization styles:

```python
MODEL_NAME = "gemma4:e4b"

model = init_chat_model(f"ollama:{MODEL_NAME}", validate_model_on_init=True)
model_from_class = ChatOllama(model=MODEL_NAME, validate_model_on_init=True)
```

The generic factory uses `<provider>:<model>`. Only the first colon separates the provider from the model identifier, so `ollama:gemma4:e4b` means provider `ollama` and model `gemma4:e4b`.

`validate_model_on_init=True` checks that the local model can be reached during initialization. It helps surface an unavailable Ollama service or missing model early.

The direct class is useful when you want provider-specific options in plain sight. The factory is useful when you want one recognizable pattern across providers. This lesson shows both, then uses one object for the call:

```python
response = model.invoke("Why do parrots talk?")
print(response.content)
```

Run from the repository root:

```bash
uv sync
ollama pull gemma4:e4b
uv run python 00-quick-intro/code/1-initialize_model.py
```

Start Ollama first if it is not already running. The script prints both initialized class names and then Gemma's response. The exact response wording is not fixed.

### OpenAI hosted model

Open [`2-openai_model.py`](../code/2-openai_model.py). This module uses the same factory with an OpenAI identifier:

```python
model = init_chat_model("openai:gpt-6.1-sol")
response = model.invoke("Why do parrots talk?")
```

Copy the sample configuration and add your own key:

```powershell
Copy-Item .env-sample .env
```

Then edit `.env`:

```dotenv
OPENAI_API_KEY=your-real-openai-key
```

Run the module:

```bash
uv run python 00-quick-intro/code/2-openai_model.py
```

The module stops with setup guidance when `OPENAI_API_KEY` is empty. `load_dotenv()` reads `.env` without overriding matching terminal environment variables. Hosted calls require network access and may incur charges.

### Anthropic hosted model

Open [`3-anthropic_model.py`](../code/3-anthropic_model.py). The factory pattern stays consistent:

```python
model = init_chat_model("anthropic:claude-sonnet-4-6")
response = model.invoke("Why do parrots talk?")
```

Add your own key to `.env`:

```dotenv
ANTHROPIC_API_KEY=your-real-anthropic-key
```

Run the module:

```bash
uv run python 00-quick-intro/code/3-anthropic_model.py
```

The module stops with setup guidance when `ANTHROPIC_API_KEY` is empty. The same local configuration and hosted-charge considerations apply.

### Why the response is a message

LangChain chat models return an `AIMessage`, not merely an unlabelled string. The message can carry:

- `content`: the generated text or structured content blocks.
- `response_metadata`: provider-specific response information when available.
- `usage_metadata`: input, output, and total token information when available.
- `tool_calls`: structured action requests when a tool-capable agent or model is given tools.

These introductory modules print only `content`. Later lessons inspect tool calls and content blocks.

### Who does what

| Concern | Application code | LangChain | Provider or runtime |
| --- | --- | --- | --- |
| Select model | Supplies provider and model identifier | Creates the integration object | Exposes the requested model |
| Prepare request | Supplies the prompt | Converts common messages to provider format | Accepts the request |
| Generate response | Calls `invoke` | Passes the request and normalizes the result | Runs model inference |
| Execute Python | Defines and runs functions when a later lesson adds tools | Coordinates tool calling in an agent harness | Only requests a tool through structured output |
| Store memory | Chooses storage and a thread or session | Provides state and checkpoint primitives | Does not retain this course's conversation automatically |
| Protect credentials | Uses environment variables and ignores `.env` | Reads provider configuration | Authenticates the request |

## Part 3: Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | Direct call before agent | Start with one standalone model invocation | A model-only baseline is smaller than introducing tools and a loop immediately | Learners can identify exactly what an agent adds later |
| AD-02 | Local model by default | Use Ollama and `gemma4:e4b` for the required example | Local inference avoids hosted credentials; hosted-only defaults would add cost and data-sharing setup | Learners need Ollama, a pulled model, and sufficient compute |
| AD-03 | Show factory and class | Demonstrate `init_chat_model` and `ChatOllama` | Both forms appear in official material; showing only one would make the other unfamiliar | The first module prints two objects but invokes only one |
| AD-04 | Reuse one question | Ask all providers why parrots talk | A shared input makes interface and response comparison easier; unrelated prompts would add noise | The lesson does not benchmark quality with one anecdotal answer |
| AD-05 | Explicit provider prefix | Use identifiers such as `ollama:gemma4:e4b` | The prefix removes provider ambiguity; a local tag alone does not reliably identify its integration | Readers must distinguish the separator colon from the model-tag colon |
| AD-06 | Validate local initialization | Enable `validate_model_on_init` for Ollama | Failing early is clearer than waiting for the first invocation; skipping validation would delay setup errors | Initialization requires the local service to be available |
| AD-07 | Hosted providers are optional | Keep OpenAI and Anthropic in separate modules | Readers can compare providers without replacing the local-first path or requiring both accounts | Hosted execution remains unverified until learners supply their own keys |
| AD-08 | UTF-8 console output | Reconfigure standard output in each module | Windows `cp1252` cannot print every model-generated character; ignoring it caused a real parrot-emoji failure | The scripts can print emoji and other Unicode text reliably |
| AD-09 | Separate context and memory | Define context as current input and memory as retained state | Treating them as synonyms hides the storage and restoration mechanism | Later memory lessons can focus on state and checkpoints |
| AD-10 | Defer tool execution | Keep tools out of all three modules | Adding tools here would obscure the direct invocation boundary | `01-simple-agent` introduces the first tool and `02-agent-loop` exposes the loop |
| AD-11 | Defer memory implementation | Explain memory without adding a checkpointer | Storage here would add a second main concept; model-only calls would remain unclear | `01-simple-agent` introduces manual and framework-managed memory |
| AD-12 | Return structured messages | Print `AIMessage.content` and explain message metadata | Treating the result as only a string would hide tool calls and usage data | Learners can inspect richer responses in later modules |
| AD-13 | Compare providers by fit | Evaluate capability, availability, privacy, operations, and cost | Provider popularity alone does not establish application fit | Model identifiers and provider offerings may change over time |
| AD-14 | Environment-based secrets | Load optional hosted keys from terminal settings or `.env` | Hardcoded keys would be unsafe and difficult to rotate | Learners must keep `.env` local and `.env-sample` free of real values |

### Decisions needing business sign-off

| ID | Question for leadership or the project owner |
| --- | --- |
| AD-02 | Is local inference required for privacy, cost control, or offline use, and are suitable machines available? |
| AD-07 | May learning prompts and application data leave the machine for a hosted model provider? |
| AD-13 | Which provider capabilities, service terms, spending limits, and operational controls are acceptable? |
| AD-14 | Which secret manager and credential-rotation process should a production application use? |

### The three to name out loud in the interview

1. **AD-01:** establish the direct model-call baseline before adding agency.
2. **AD-09:** distinguish current context from retained memory.
3. **AD-13:** choose a provider by application constraints rather than brand recognition.

## Part 4: Choose the right level and provider

### Capability tradeoffs

| Level | Adds | Benefit | Cost or risk |
| --- | --- | --- | --- |
| Model | Inference | Simple generation through one call | No external action or retained conversation |
| Model with context | Instructions and relevant information | Better-grounded current response | Context assembly and window limits |
| Agent | Tools, harness, and loop | Model-selected actions and iterative problem solving | More failure modes, latency, and control requirements |
| Agent with memory | State storage and restoration | Continuity across turns or invocations | Storage lifecycle, identity, privacy, and cleanup concerns |

### Provider tradeoffs

| Provider path | Strengths | Considerations | Good fit |
| --- | --- | --- | --- |
| Ollama with open-weight models | Local execution, no model API key, easy provider experimentation | Local compute, model management, variable tool-calling quality | Learning, offline work, privacy-sensitive prototypes |
| OpenAI | Hosted models, managed scaling, broad LangChain integration | API key, network, usage charges, external data processing | Hosted applications that select an available OpenAI model for their needs |
| Anthropic | Hosted Claude models, managed scaling, broad LangChain integration | API key, network, usage charges, external data processing | Hosted applications that select an available Claude model for their needs |

The modules use `gpt-6.1-sol` and `claude-sonnet-4-6` because they appear in the official LangChain model initialization examples. Model availability and account access can change. Consult the provider documentation before choosing a production model.

A common interface reduces code churn, but it does not make models identical. Tool calling, structured output, reasoning controls, multimodal inputs, token limits, latency, and response style can differ.

## Part 5: Walkthroughs

### Direct invocation

```mermaid
sequenceDiagram
    participant App as Application
    participant LC as LangChain
    participant Runtime as Model runtime
    App->>LC: init_chat_model(provider and model)
    LC-->>App: Chat-model object
    App->>LC: model.invoke(question)
    LC->>Runtime: Provider-formatted request
    Runtime->>Runtime: Generate output tokens
    Runtime-->>LC: Provider response
    LC-->>App: AIMessage
    App->>App: Print response.content
```

| Step | Data in hand | Who acts |
| --- | --- | --- |
| Initialize | Provider and model identifier | Application and LangChain |
| Invoke | `Why do parrots talk?` | Application |
| Generate | Tokenized question and model configuration | Ollama, OpenAI, or Anthropic |
| Return | `AIMessage` with generated content | LangChain |
| Print | Response content | Application |

### What changes in an agent

```mermaid
sequenceDiagram
    participant App as Agent harness
    participant Model as Chat model
    participant Tool as Python tool
    App->>Model: Messages, instructions, and tool schemas
    Model-->>App: Tool name and arguments
    App->>Tool: Execute requested function
    Tool-->>App: Observation or error
    App->>Model: Messages plus tool result
    Model-->>App: Final response or another tool request
```

| Step | State in hand | Difference from a direct call |
| --- | --- | --- |
| Prepare | Messages and tool schemas | The model can see available actions |
| Decide | Structured tool request | The model selects an action instead of only writing an answer |
| Execute | Tool arguments and result | The harness runs actual Python |
| Continue | Conversation plus observation | Another model call can use the result |
| Finish | Final `AIMessage` | The harness stops when no further action is needed |

The course implements this transition in [the first agent](../../01-simple-agent/code/1-simple_agent.py) and explains the manual loop in [the agent-loop lesson](../../02-agent-loop/tutorials/concept-agent-loop.md).

### What changes with memory

A second direct `model.invoke` does not automatically receive the first call's messages. To continue a conversation, the application or framework must:

1. Store the relevant state.
2. Associate it with a conversation, thread, or session.
3. Restore it for the next invocation.
4. Include the required parts in the next model context.
5. Manage size, retention, and deletion.

See [manual conversation memory](../../01-simple-agent/code/8-conversation_memory.py) and [checkpoint memory](../../01-simple-agent/code/10-langchain_memory.py) for the runnable progression.

## Part 6: Scenarios and failure cases

| Symptom or scenario | What goes wrong | What to do | Prevention |
| --- | --- | --- | --- |
| Ollama connection error | The local runtime is unavailable | Start Ollama, then rerun the local command | Confirm the service before invoking |
| Ollama model not found | `gemma4:e4b` has not been pulled | Run `ollama pull gemma4:e4b` | Check `ollama list` during setup |
| `Set OPENAI_API_KEY` error | The OpenAI module has no usable key | Add your own key to `.env` or the terminal | Follow the hosted setup and keep `.env` local |
| `Set ANTHROPIC_API_KEY` error | The Anthropic module has no usable key | Add your own key to `.env` or the terminal | Follow the hosted setup and keep `.env` local |
| Hosted authentication or permission error | The key is invalid or lacks model access | Check the provider account and model availability | Use valid credentials and an accessible model |
| Hosted model-not-found error | The identifier changed or is unavailable to the account | Select a currently documented and accessible model | Treat model identifiers as configuration that may evolve |
| Unexpected hosted usage | A hosted call incurs charges | Check provider usage and spending controls | Run locally first and set account limits where available |
| Unicode print error on Windows | The terminal encoding cannot represent a generated character | Use the supplied scripts, which configure UTF-8 output | Preserve `sys.stdout.reconfigure(encoding="utf-8")` |
| Second call forgets the first | Direct model calls have no automatic shared conversation state | Supply earlier messages or add a memory mechanism | Design state restoration explicitly |
| Context becomes too large | Supplied tokens exceed the model's context window | Shorten, retrieve, summarize, or otherwise manage context | Monitor token usage and set a context budget |
| Confident but incorrect answer | Generation can produce unsupported claims | Verify important facts and supply reliable sources | Add grounding and evaluation appropriate to the use case |
| `.env` appears ready to commit | Real credentials may be exposed | Keep it ignored and remove secrets from shared material | Commit only placeholder values in `.env-sample` |

## Part 7: Concepts glossary

| # | Concept | Simple explanation | Where it shows up |
| --- | --- | --- | --- |
| 1 | Model | Learned parameters and code that transform input into predictions | All three modules |
| 2 | Large language model (LLM) | A model trained on large text datasets to understand and generate language | Gemma, OpenAI, and Claude examples |
| 3 | Chat model | A language-model interface that accepts and returns conversational messages | `init_chat_model` and `ChatOllama` |
| 4 | Provider | The organization or integration through which a model is accessed | `ollama`, `openai`, and `anthropic` prefixes |
| 5 | Runtime | The software and infrastructure that execute inference | Local Ollama or a hosted API |
| 6 | Model identifier | The provider-specific name selecting a model | `gemma4:e4b`, `gpt-6.1-sol`, `claude-sonnet-4-6` |
| 7 | Inference | One model execution that produces output from input | `model.invoke(...)` |
| 8 | Prompt | Instructions and information supplied to a model | The parrot question |
| 9 | Message | A role-labelled conversational item such as system, user, assistant, or tool | Input messages and `AIMessage` output |
| 10 | Token | A unit of text processed by a model | Context limits and usage metadata |
| 11 | Context | All information available to the model for the current invocation | The question, plus instructions or history when supplied |
| 12 | Context window | The token capacity available for a model invocation | Long conversations and documents |
| 13 | Response | The generated assistant message and available metadata | `response.content` |
| 14 | Tool | A callable capability described to the model so it can request an action | Introduced in `01-simple-agent` |
| 15 | Agent | A model-driven system that can choose actions and use their results to continue | Introduced in `01-simple-agent` |
| 16 | Harness | Application or framework code that prepares input, executes tools, updates state, and controls looping | Examined manually in `02-agent-loop` |
| 17 | State | Structured data representing the current execution | Messages and custom fields in later lessons |
| 18 | Memory | Retained state that can be restored and supplied to later invocations | Conversation and checkpoint modules |
| 19 | Checkpoint | A saved snapshot of state associated with an execution thread | `InMemorySaver` in `01-simple-agent` |
| 20 | Framework | Reusable software that standardizes integrations and orchestration | LangChain throughout the course, LangGraph later |

## Part 8: Interview cheat sheet

### One-sentence answer

A model generates messages, an agent surrounds that model with a harness and tools so it can act, context is what the current call can see, and memory is retained state supplied again later.

### Key one-liners

- Start with a direct model call when no action selection is needed.
- The model emits a tool request; the harness executes the tool.
- Context belongs to the current invocation, while memory requires storage and restoration.
- LangChain provides a common interface, but provider capabilities still differ.
- Local inference avoids model API credentials, while hosted inference adds network, account, cost, and data-governance considerations.
- An `AIMessage` can contain much more than visible text.

### Five standout points

1. Explain the smallest execution path before discussing complex agent architectures.
2. Name the exact component that performs each responsibility.
3. Separate model generation, tool execution, orchestration, and persistence.
4. Treat provider selection as a requirements decision.
5. Design credential handling, context limits, and output verification from the beginning.

### Likely follow-up questions

**When would you avoid an agent?** When a direct call or deterministic workflow already solves the task with less complexity.

**Does increasing context create permanent memory?** No. It improves what the current call can see, but later calls still need that information supplied again.

**Can two providers share application code?** Common interfaces help, but model-specific behavior and capabilities still need testing.

**What would you inspect after the response text?** Tool calls, token usage, response metadata, errors, traces, and whether the answer is supported by reliable inputs.

### Knowledge check

1. Why is `model.invoke(...)` in this folder not an agent loop?
2. What does the first colon in `ollama:gemma4:e4b` separate?
3. What is the difference between a provider and a runtime?
4. Why does an `AIMessage` provide more value than an unlabelled string?
5. What must happen before earlier conversation state becomes available to a later call?
6. Which responsibilities does an agent harness add?
7. Why can changing a model identifier still require application testing?

Check your answers against Parts 1, 2, and 5. Explore [how `init_chat_model` chooses a Python class](concept-init-chat-model.md) before building [your first agent](../../01-simple-agent/tutorials/concept-simple-agent.md).

## Official references

- [LangChain models](https://docs.langchain.com/oss/python/langchain/models)
- [LangChain Ollama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [LangChain OpenAI integration](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [LangChain Anthropic integration](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
- [Ollama documentation](https://docs.ollama.com/)
- [OpenAI Platform models](https://platform.openai.com/docs/models)
- [Anthropic models overview](https://docs.anthropic.com/en/docs/about-claude/models/overview)
