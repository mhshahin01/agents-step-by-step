# Inside `init_chat_model`

**The provider selects a Python class. The model name tells that class which model to request.** In the [first script](../code/1-initialize_model.py), LangChain turns `"ollama:gemma4:e4b"` into a `ChatOllama` client configured for `"gemma4:e4b"`.

[Agent foundations](concept-agent-foundations.md) followed a question from your program to an answer. Here we pause *before* the question. By the end, you should be able to predict the class, constructor arguments, and point of failure for each of the three [quick-intro modules](../quick-intro-readme.md#module-map).

> **[Open the interactive factory](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/init-chat-model/concept-init-chat-model-diagram-1-factory.html)** in a browser. First select `gemma4:e2b`, then OpenAI. Watch the highlighted branch and the equivalent Python constructor. The hosted diagram runs entirely in your browser and sends no application requests.

## Reading order

1. [Read the identifier](#read-the-identifier)
2. [Follow the factory](#follow-the-factory)
3. [How BaseChatModel works](#how-basechatmodel-works)
4. [Compare two constructions and one invocation](#compare-two-constructions-and-one-invocation)
5. [Run the experiments](#run-the-experiments)
6. [Find the failure](#find-the-failure)
7. [Choose an approach](#choose-an-approach)
8. [Check your understanding](#check-your-understanding)

## Read the identifier

Think of a print shop. You pick the printer brand to select a driver, then give the driver the exact printer name. Two printers can use the same driver. Sending the document is a separate action.

In [lines 10 to 15](../code/1-initialize_model.py#L10), Python builds a string before LangChain sees it.

```python
from langchain.chat_models import init_chat_model

MODEL_NAME = "gemma4:e4b"
model = init_chat_model(f"ollama:{MODEL_NAME}", validate_model_on_init=True)
```

| What Python passes | Who uses it | What it means |
| --- | --- | --- |
| `ollama` | LangChain | Select the Ollama integration. |
| `gemma4:e4b` | Ollama | Request the `e4b` tag of Gemma 4. The second colon stays in the name. |
| `validate_model_on_init=True` | `ChatOllama` | Ask the local Ollama service to list models during construction and check for this name. |

Here is an equivalent spelling when the provider and the model name already live in separate variables.

```python
model = init_chat_model(
    model="gemma4:e4b",
    model_provider="ollama",
    validate_model_on_init=True,
)
```

Use one spelling at a time. If you pass `model_provider="ollama"` explicitly, LangChain treats the entire `model` argument as the model name. Including `ollama:` there as well would send the wrong name to Ollama.

## Follow the factory

> **[Step through the factory](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/init-chat-model/concept-init-chat-model-diagram-1-factory.html)**. Pause at the provider lookup and switch between the two Gemma tags.

These examples supply a fixed model up front. The following steps describe the [locked](../../uv.lock) LangChain 1.7.1 implementation. Private helper names may change between releases.

1. **Parse.** `init_chat_model` delegates to `_init_chat_model_helper`. Its `_parse_model` recognizes a registered prefix before the first colon and preserves the remainder. For this input it returns `("gemma4:e4b", "ollama")` in **model, provider** order. Without an explicit provider, LangChain can infer some names. Use the prefix for Gemma.
2. **Look up the creator.** `_get_chat_model_creator("ollama")` consults `_BUILTIN_PROVIDERS` on a cache miss. Each entry identifies a Python module, a class name, and a function for constructing the client.
3. **Resolve the class.** LangChain imports the selected module and looks up the class by name with `getattr`. It binds that class to the construction function. The resulting callable is cached by provider for reuse in this Python process.
4. **Construct.** LangChain calls the creator with `model="gemma4:e4b"` and the remaining keyword arguments. Here that runs `ChatOllama`'s constructor, including the requested availability check. The result is a new client each time.
5. **Invoke later.** Your script decides when to send a prompt. The client formats the request for its provider and returns an `AIMessage` after successful generation.

The diagram shows the three possible routes for the same application call. Only the selected branch runs. The full model name travels as an argument along that branch.

```mermaid
flowchart TD
    A["init_chat_model(identifier, **options)"] --> B{"Provider prefix"}
    B -->|ollama| C["langchain_ollama.ChatOllama"]
    B -->|openai| D["langchain_openai.ChatOpenAI"]
    B -->|anthropic| E["langchain_anthropic.ChatAnthropic"]
    C --> F["New client with the selected model name"]
    D --> F
    E --> F
    F --> G["Your code calls model.invoke(prompt)"]
    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef integration fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class A,B,F,G app
    class C,D,E integration
```

### What changes when you switch?

| Factory input | Class selected | Value passed as `model` | Setup in this lesson |
| --- | --- | --- | --- |
| [`ollama:gemma4:e4b`](../code/1-initialize_model.py) | `ChatOllama` | `gemma4:e4b` | Local validation enabled |
| `ollama:gemma4:e2b` | `ChatOllama` | `gemma4:e2b` | Different local tag |
| [`openai:gpt-6.1-sol`](../code/2-openai_model.py) | `ChatOpenAI` | `gpt-6.1-sol` | `OPENAI_API_KEY` |
| [`anthropic:claude-sonnet-4-6`](../code/3-anthropic_model.py) | `ChatAnthropic` | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |

**Changing the tag** keeps the provider lookup key. **Changing the provider** selects a different integration. Neither operation edits an earlier client. Assigning `model = init_chat_model(...)` again simply binds the Python name `model` to the new object.

The hosted identifiers above come from the example files. Resolving a class locally cannot establish whether your account can use a model. The hosted scripts load and check their keys before calling the factory. They omit the Ollama validation option. Running them sends the prompt to the respective provider and may incur charges.

## How BaseChatModel works

Why can all three scripts call `model.invoke(...)` even though the factory returns different classes? **`BaseChatModel` is LangChain's abstract base class for chat clients.** It defines a common interface and supplies working code for operations such as `invoke`. In Java terms, think of an abstract class with a few methods left for subclasses to fill in.

The factory chooses **which object to create**. The base class defines **how your application can use it**. The arrows point from each subclass to its parent in the versions locked by this project.

```mermaid
classDiagram
    class BaseChatModel {
        <<abstract>>
        +invoke(input) AIMessage
        +ainvoke(input) AIMessage
        +stream(input)
        +batch(inputs)
    }
    BaseChatModel <|-- ChatOllama
    BaseChatModel <|-- BaseChatOpenAI
    BaseChatOpenAI <|-- ChatOpenAI
    BaseChatModel <|-- ChatAnthropic
```

### Write the question once

Imagine extracting the question from [module 1](../code/1-initialize_model.py#L26) into a function. With the existing `model` variable, you could replace the last two lines with this code.

```python
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage

def ask(client: BaseChatModel, question: str) -> AIMessage:
    return client.invoke(question)

response = ask(model, "Why do parrots talk?")
print(response.content)
```

The type hint tells readers and type checkers what `ask` expects. The object passed in is still a `ChatOllama`. You could pass an initialized `ChatOpenAI` or `ChatAnthropic` to the same function. That is **polymorphism**. Python prevents you from instantiating `BaseChatModel` directly because it has abstract members.

### Follow one invocation

1. **Shared input handling.** `BaseChatModel.invoke` accepts a string, a sequence of messages, or a prompt value. LangChain turns the parrot question into a human message for the chat model.
2. **Provider-specific generation.** On the usual synchronous path, LangChain calls `self._generate(...)`. Python resolves that method on the actual client. For `ChatOllama`, the Ollama integration formats the request, talks to Ollama, and packages the result as a `ChatResult`.
3. **Shared return type.** `invoke` extracts the generated `AIMessage`. Your code reads `response.content`. The message can also hold metadata or tool requests.

This is the **Template Method** idea. The base class provides the shared sequence and delegates a step to a subclass. A concrete chat integration must supply `_generate` and the `_llm_type` property, which identifies the integration type. Application code calls the public `invoke` method.

| If your application needs to... | Use | What you receive |
| --- | --- | --- |
| Ask one question | `client.invoke(question)` | One `AIMessage` |
| Wait asynchronously | `await client.ainvoke(question)` | One `AIMessage` |
| Display a reply as it arrives | `client.stream(question)` | Message chunks, possibly a single chunk |
| Ask independent questions | `client.batch([q1, q2])` | One reply per input, in input order |

A common interface does not guarantee identical capabilities. For example, check the integration and the selected model for tool support before using `bind_tools`.

### Inspect which class owns each method

Run this PowerShell block from the repository root. It inspects Python classes without creating clients, reading provider keys, or sending prompts.

```powershell
@'
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

for cls in (ChatOllama, ChatOpenAI, ChatAnthropic):
    assert issubclass(cls, BaseChatModel)
    print(cls.__name__, cls.invoke.__qualname__, cls._generate.__qualname__)
'@ | uv run python -
```

The middle column identifies the shared method. The last column shows where each integration implements generation in this project's versions.

```text
ChatOllama BaseChatModel.invoke ChatOllama._generate
ChatOpenAI BaseChatModel.invoke BaseChatOpenAI._generate
ChatAnthropic BaseChatModel.invoke ChatAnthropic._generate
```

## Compare two constructions and one invocation

The first script creates a second client directly so you can compare the results.

```python
from langchain_ollama import ChatOllama

model_from_class = ChatOllama(model=MODEL_NAME, validate_model_on_init=True)
```

Both objects inherit `invoke` from `BaseChatModel`. Only the first receives the question in [lines 26 and 27](../code/1-initialize_model.py#L26).

```python
response = model.invoke("Why do parrots talk?")
print(response.content)
```

Count the operations on the successful local path. The two validation checks can contact Ollama before either object generates text. Only one call requests an answer.

```mermaid
sequenceDiagram
    participant S as Script
    participant F as Factory
    participant C as ChatOllama
    participant O as Local Ollama
    S->>F: init_chat_model(...)
    F->>C: Construct first client
    C->>O: List models for validation
    O-->>C: Available names
    C-->>F: First client
    F-->>S: model
    S->>C: Construct second client directly
    C->>O: List models for validation
    O-->>C: Available names
    C-->>S: model_from_class
    S->>C: model.invoke(question)
    C->>O: Request generation with gemma4:e4b
    O-->>C: Generated response
    C-->>S: AIMessage
```

## Run the experiments

### 1. Verify the original example

Complete the [local setup](../../README.md#quick-start). Run these commands from the repository root in PowerShell.

```powershell
ollama list
uv run python 00-quick-intro/code/1-initialize_model.py
```

Expect these first two lines followed by a blank line and a variable answer about parrots.

```text
init_chat_model -> ChatOllama (gemma4:e4b)
Model class     -> ChatOllama (gemma4:e4b)
```

The printout establishes matching class names and model names. To check whether two variables point to the same object, use Python's `is` operator.

### 2. Switch models without downloading another one

Predict the three printed lines before running this PowerShell block. This exercise only constructs clients with validation disabled. It needs the installed packages and makes no inference requests.

```powershell
@'
from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama

first = init_chat_model("ollama:gemma4:e4b", validate_model_on_init=False)
second = init_chat_model("ollama:gemma4:e2b", validate_model_on_init=False)
direct = ChatOllama(model="gemma4:e4b", validate_model_on_init=False)

assert type(first) is type(second) is type(direct) is ChatOllama
assert first is not second and first is not direct
assert first.model == direct.model == "gemma4:e4b"
assert second.model == "gemma4:e2b"
for client in (first, second, direct):
    print(type(client).__name__, client.model)
'@ | uv run python -
```

```text
ChatOllama gemma4:e4b
ChatOllama gemma4:e2b
ChatOllama gemma4:e4b
```

The first object still holds its original tag after the second is created. Passing this experiment says nothing about which weights are installed.

### 3. Inspect the installed source

In your editor, follow `init_chat_model` to its definition, or print the relevant parts with Python. These are private implementation details for reading only. Use the public factory in application code.

```powershell
@'
from inspect import getsource
from langchain.chat_models import base

for name in ("ollama", "openai", "anthropic"):
    print(name, base._BUILTIN_PROVIDERS[name][:2])
for helper in (base._init_chat_model_helper, base._parse_model, base._get_chat_model_creator):
    print(getsource(helper))
'@ | uv run python -
```

Find the cache decorator on `_get_chat_model_creator`. Then find `creator_func(model=model, **kwargs)` in the helper. Which runs for every new client, even when the lookup hits the cache?

## Find the failure

Use the [interactive factory](https://mhshahin01.github.io/agents-step-by-step/00-quick-intro/tutorials/interactive/init-chat-model/concept-init-chat-model-diagram-1-factory.html) to compare the missing-model scenario with validation on and off.

| Symptom | Where execution stopped | What to try |
| --- | --- | --- |
| Cannot infer the provider for `gemma4:e4b` | Parsing | Supply `ollama:gemma4:e4b` or pass the provider separately. |
| Missing integration package | Import | Run `uv sync` from the repository root and use `uv run`. |
| Cannot connect to Ollama | Validation or invocation | Start Ollama and check `ollama list`. |
| Tag missing locally | Construction with validation on, or invocation with it off | Match the installed tag exactly or run `ollama pull gemma4:e4b` for the original script. |
| Missing hosted key | Hosted script before initialization | Use the [folder guide](../quick-intro-readme.md#module-map) or stay with the offline diagram. |
| Hosted model rejected after construction | Provider request | Verify the exact identifier and account access with the provider. Switching a prefix does not translate model names. |

## Choose an approach

| If you need to... | Choose | Tradeoff |
| --- | --- | --- |
| Compare integrations in a shared script | `init_chat_model` with a fixed identifier | Common calling code, with provider-specific setup and options still yours to verify |
| Discover Ollama-specific arguments in your editor | `ChatOllama(...)` | Clear constructor hints, with a direct dependency on that class |
| Delay the choice until a later call | LangChain's [configurable models](https://reference.langchain.com/python/langchain/chat_models/base/init_chat_model) | Another configuration step and a different return path from this lesson |

### Related concepts

| Concept | What it means | Why it matters here |
| --- | --- | --- |
| Factory function | A function chooses how to construct an object. | A Java analogy is a static factory backed by a registry. The classic Factory Method pattern delegates creation to subclasses. This example uses a module-level function. |
| Registry | A mapping from names to implementation details. | The provider key identifies the module and class. |
| Polymorphism | Different objects support the same operation. | `model.invoke(...)` works across the three clients. Provider capabilities and response details can differ. |
| Keyword arguments | Named options passed to a function. | `**kwargs` forwards settings such as Ollama validation to the selected integration. |

### Decision log

| ID | Name | Description | Why | Consequences |
| --- | --- | --- | --- | --- |
| AD-01 | Fixed model | Supply the identifier at initialization. | Deferred configuration adds a later selection step. | The concrete type is visible immediately. |
| AD-02 | Explicit prefix | Name the provider. | Inference can fail for local names. | Readers can predict the branch. |
| AD-03 | Tag | Keep the full model suffix. | Splitting every colon loses the tag. | Ollama receives the requested variant. |
| AD-04 | Registry | Use LangChain's provider mapping. | Handwritten branches duplicate its work. | The integration must be installed. |
| AD-05 | Creator reuse | Inspect caching separately from construction. | Reusing a function differs from sharing a client. | Each call can receive fresh options. |
| AD-06 | Direct comparison | Construct a second client explicitly. | Class names alone hide the equivalent constructor. | The teaching script validates twice. |
| AD-07 | Local check | Validate in module 1. | A missing tag is easier to diagnose early. | Ollama must be reachable at startup. |
| AD-08 | Offline experiment | Disable validation for the type comparison. | Downloading another model adds no evidence about class selection. | Availability remains untested. |
| AD-09 | Hosted setup | Keep keys and checks in hosted scripts. | Local settings do not transfer automatically. | A hosted script can stop before the factory. |
| AD-10 | One prompt | Invoke only the first object. | A second generated answer would vary. | Compare constructors separately from generation. |

**Decisions needing business sign-off.** None for this offline exercise. Before using real customer data with a hosted provider (AD-09), establish which provider and spending limits the application owner approves.

**Three decisions to explain aloud.** Explain how the prefix chooses a class (AD-02), what the cache holds (AD-05), and why construction can contact Ollama (AD-07).

## Check your understanding

| Interview question | Short answer |
| --- | --- |
| Can you change the model without changing the Python class? | Yes. Both Gemma tags select `ChatOllama`. |
| Why can the same function call three different providers? | All three clients inherit `BaseChatModel.invoke` and supply their own generation logic. |
| Why does the factory build another object on a cache hit? | It reuses the creator and calls it again with the current arguments. |
| Does initialization guarantee the prompt will succeed? | No. A local model list check cannot guarantee successful inference. |
| Which line starts generation? | `model.invoke("Why do parrots talk?")` requests it. |

**Recap.** Read the prefix to predict the integration, preserve the suffix to identify the model, and count calls to `invoke` to find the generation requests in these scripts. Next, [give a model its first Python tool](../../01-simple-agent/simple-agent-readme.md).

## Official references

- [BaseChatModel methods and subclass requirements](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel)
- [LangChain factory signature and configurable models](https://reference.langchain.com/python/langchain/chat_models/base/init_chat_model)
- [LangChain model invocation and messages](https://docs.langchain.com/oss/python/langchain/models)
- [ChatOllama constructor options](https://reference.langchain.com/python/langchain-ollama/langchain_ollama/chat_models/ChatOllama)
- [Ollama Gemma 4 tags](https://ollama.com/library/gemma4/tags)
