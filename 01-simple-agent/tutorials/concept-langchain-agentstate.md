# LangChain AgentState: what, why, how and when

A beginner-friendly tutorial on agent state in LangChain, with small examples you can run.

> **About the diagrams**
>
> | File | What you can do | Tutorial sections |
> |---|---|---|
> | [Diagram 1: One request, step by step](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-1-one-request.html) | Step through a refund request and watch state fill up | [Part 1](#part-1-what-is-agentstate), [Part 2](#part-2-why-does-it-exist), [Part 5](#part-5-walkthrough-a-refund-request) |
> | [Diagram 2: What survives the next call](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-2-saving-state.html) | Send messages with and without a checkpointer | [Part 3, step 5](#step-5-keep-state-between-calls) |
> | [Diagram 3: Where should this value live?](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-3-where-data-lives.html) | Pick a value and see the right place for it | [Part 4](#part-4-when-should-you-use-it) |
>
> These links open the hosted interactive versions on GitHub Pages.

All code was run with Python 3.13, `langchain` 1.7.1 and `langgraph` 1.3.6. The model was replaced by a scripted stand-in (see the [appendix](#appendix-run-the-examples-without-an-api-key)), so the outputs are real but the model's choices are fixed. A live model may word things differently.

## Table of contents

- [Part 1: What is AgentState?](#part-1-what-is-agentstate)
- [Part 2: Why does it exist?](#part-2-why-does-it-exist)
- [Part 3: How do you use it?](#part-3-how-do-you-use-it)
- [Part 4: When should you use it?](#part-4-when-should-you-use-it)
- [Part 5: Walkthrough: a refund request](#part-5-walkthrough-a-refund-request)
- [Part 6: Design decisions](#part-6-design-decisions)
- [Part 7: What goes wrong and how to fix it](#part-7-what-goes-wrong-and-how-to-fix-it)
- [Part 8: Concepts glossary](#part-8-concepts-glossary)
- [Part 9: Interview cheat sheet](#part-9-interview-cheat-sheet)
- [Appendix: Run the examples without an API key](#appendix-run-the-examples-without-an-api-key)
- [Sources](#sources)

---

## Part 1: What is AgentState?

**AgentState is the shared notebook of an agent: one dictionary that every step of the agent loop can read from and write to.**

An agent is a loop. The model asks for a tool, your code runs the tool, the result goes back to the model, and this repeats until the model gives a final answer. These steps are separate pieces of code. AgentState is where they leave notes for each other.

**An analogy: the patient chart.** In a hospital, the doctor, the nurse and the lab rarely stand in the same room. Each one reads the chart, does their work, and writes the result in it. The chart is the state. The staff are the steps.

```mermaid
flowchart TD
    Q([Your question]) --> S[("Agent state<br/>messages + your fields")]
    S -->|messages only| M["Model call"]
    M -->|tool request or answer| S
    S -->|any field| T["Tools"]
    T -->|result, field updates| S
    S -->|any field| W["Middleware"]
    W -->|field updates| S
    S --> R([Final state returned by invoke])
    classDef store fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    class S store
    class M,T,W app
```

> **Interactive version:** [Diagram 1](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-1-one-request.html)

What is inside:

| Field | Who defines it | What it holds |
|---|---|---|
| `messages` | Built in | The conversation: your question, tool requests, tool results, answers |
| `structured_response` | Built in, used only with `response_format` | The validated object the agent returns |
| Anything else | You | Whatever your steps need to share, such as `verified` or `call_count` |

Two facts clear up most of the confusion:

1. **The model does not see your custom fields.** It receives the messages, the system prompt and the tool descriptions. Only your code sees the rest.
2. **State is not storage.** It lives for one `invoke` call. A separate part, the *checkpointer*, saves copies of it ([step 5](#step-5-keep-state-between-calls)).

---

## Part 2: Why does it exist?

**Reason 1: the model remembers nothing.** Each model call starts from zero. For the second call to know your question and the tool result, something must hold them and send them again. That is the `messages` field. LangChain does this for you.

**Reason 2: some facts should not be left to the model.** Suppose a refund needs a verified customer. You could write "always verify first" in the prompt, but the model can ignore a prompt. If a tool stores `verified = True` in state and the refund tool checks it, your code enforces the rule.

**Reason 3: steps need a clean way to share data.** Without state you would use global variables. Those mix up data between users as soon as two requests run at the same time. Each run has its own state.

| Without state | With state |
|---|---|
| The second model call has forgotten the question | It gets the full conversation |
| Rules live in the prompt and can be skipped | Rules live in code and are checked |
| Global variables leak between users | Each run has its own copy |
| You cannot pause and resume | A saved state can be loaded later |

---

## Part 3: How do you use it?

Setup for all examples:

```python
from typing import Annotated, NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent, before_model, dynamic_prompt
from langchain.messages import RemoveMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

model = "openai:gpt-6.1-sol"  # any supported chat model
```

> **Local course example:** Run [`9-agent_state.py`](../code/9-agent_state.py) to see one custom field and the built-in messages in a real agent's returned state.

### Step 1: Watch the built-in state grow

You already use state, even if you never mention it. This prints the message types after each step:

```python
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(model, tools=[get_weather])

question = {"messages": [{"role": "user", "content": "What's the weather in Cairo?"}]}
for state in agent.stream(question, stream_mode="values"):
    print([message.type for message in state["messages"]])
```

```text
['human']
['human', 'ai']
['human', 'ai', 'tool']
['human', 'ai', 'tool', 'ai']
```

Each step adds to the notebook and nothing is lost. The first `ai` entry is the tool request. The last one is the answer.

### Step 2: Add your own field

Extend `AgentState`, then update the field from a hook. A *hook* is a function that runs at a fixed point in the loop, here before each model call.

```python
class CounterState(AgentState):
    call_count: NotRequired[int]


@before_model(state_schema=CounterState)
def count_calls(state, runtime):
    return {"call_count": state.get("call_count", 0) + 1}


agent = create_agent(model, tools=[get_weather], middleware=[count_calls])

result = agent.invoke(question)
print(result["call_count"])
```

```text
2
```

Three things to notice:

- **Return only what changed.** LangChain merges your small dictionary into the full state.
- **`NotRequired` with `.get(...)`** handles the first run, when the field does not exist yet.
- **Declaring a field does nothing by itself.** `call_count` grows only because the hook updates it.

You can declare the fields in two places. Use the hook's `state_schema`, as above, when one piece of middleware owns the field. Use `create_agent(..., state_schema=...)` when several tools share it, as in the next step.

### Step 3: Read and write state from tools

This is the most useful pattern. One tool writes a fact, another tool checks it.

```python
class SupportState(AgentState):
    verified: NotRequired[bool]


@tool
def verify_customer(code: str, runtime: ToolRuntime) -> Command:
    """Verify the customer with a one-time code."""
    ok = code == "4321"  # demo only: call your real verification service here
    return Command(
        update={
            "verified": ok,
            "messages": [
                ToolMessage(
                    "Verified." if ok else "Wrong code.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def issue_refund(order_id: str, runtime: ToolRuntime) -> str:
    """Refund an order."""
    if not runtime.state.get("verified"):
        return "Refused: verify the customer first."
    return f"Refunded {order_id}."


agent = create_agent(
    model,
    tools=[verify_customer, issue_refund],
    state_schema=SupportState,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Refund order A1. My code is 4321."}]}
)
print([m.content for m in result["messages"] if m.type == "tool"])
print(result["verified"])
```

```text
['Verified.', 'Refunded A1.']
True
```

- **To read:** add a `runtime: ToolRuntime` parameter and use `runtime.state`. The model never sees this parameter.
- **To write:** return a `Command` with an `update`. Include a `ToolMessage`, because every tool request needs an answer in the conversation.
- **To return only text:** return a string, as `issue_refund` does.

**Close the back door.** Anyone who calls `invoke` can also send `{"verified": True}` and skip the check. Mark such fields so they are ignored when they come from the caller:

```python
from langchain.agents.middleware.types import OmitFromInput


class SafeSupportState(AgentState):
    verified: NotRequired[Annotated[bool, OmitFromInput]]


agent = create_agent(
    model,
    tools=[verify_customer, issue_refund],
    state_schema=SafeSupportState,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Refund order A1."}], "verified": True}
)
print([m.content for m in result["messages"] if m.type == "tool"])
```

```text
['Refused: verify the customer first.']
```

### Step 4: Choose how updates combine

When a step writes to a field, what happens to the old value?

| Field | Default behavior |
|---|---|
| `messages` | New messages are **added** to the list |
| Your custom fields | The new value **replaces** the old one |

To make a custom field add instead of replace, give it a *reducer*: a function that combines the old and new values. `operator.add` joins two lists.

```python
import operator


class ResearchState(AgentState):
    sources: Annotated[list[str], operator.add]


@tool
def search(query: str, runtime: ToolRuntime) -> Command:
    """Search for information."""
    return Command(
        update={
            "sources": [f"{query}.com"],
            "messages": [
                ToolMessage(f"Results for {query}", tool_call_id=runtime.tool_call_id)
            ],
        }
    )


agent = create_agent(model, tools=[search], state_schema=ResearchState)

result = agent.invoke({"messages": [{"role": "user", "content": "Research a and b"}]})
print(result["sources"])
```

```text
['a.com', 'b.com']
```

What happens with the same two searches when `sources` is a plain `list[str]`:

| How the model asks | With the reducer | Without a reducer |
|---|---|---|
| One search after another | `['a.com', 'b.com']` | `['b.com']` (the first is lost) |
| Both in one reply | `['a.com', 'b.com']` | `InvalidUpdateError` |

### Step 5: Keep state between calls

State disappears when `invoke` returns. Add a checkpointer and a `thread_id` to continue later:

```python
agent = create_agent(
    model,
    tools=[],
    middleware=[count_calls],
    checkpointer=InMemorySaver(),
)


def send(thread_id):
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Hello"}]},
        {"configurable": {"thread_id": thread_id}},
    )
    print(thread_id, len(result["messages"]), result["call_count"])


send("chat-1")
send("chat-1")
send("chat-2")
```

```text
chat-1 2 1
chat-1 4 2
chat-2 2 1
```

The columns are thread, number of messages, and `call_count`. The second `chat-1` call continued from the saved copy, and the custom field was saved too. `chat-2` started fresh.

> **Interactive version:** [Diagram 2](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-2-saving-state.html)

| | Agent state | Checkpointer | Store |
|---|---|---|---|
| What it is | The notebook | A photocopier for the notebook | A filing cabinet shared by all chats |
| Lifetime | One call | One conversation (`thread_id`) | Across conversations |
| Do you need it? | Always there | To continue a chat, or to pause and resume | To remember a user in new chats |

`InMemorySaver` keeps its copies in RAM, so they are gone after a restart. In production, use a database-backed one such as `PostgresSaver`.

### Step 6: Show a field to the model when it needs it

Because the model does not see custom fields, put the value in the prompt yourself:

```python
class LanguageState(AgentState):
    language: NotRequired[str]


@dynamic_prompt
def answer_in_language(request):
    return f"Answer in {request.state.get('language', 'English')}."


agent = create_agent(
    model,
    tools=[],
    state_schema=LanguageState,
    middleware=[answer_in_language],
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Hi"}], "language": "Arabic"}
)
```

The model now receives the system prompt `Answer in Arabic.`

### Step 7: Keep the conversation from growing forever

`messages` only grows, and every model call sends all of it. Trim it before the model runs:

```python
@before_model
def keep_recent(state, runtime):
    messages = state["messages"]
    if len(messages) <= 4:
        return None  # no change
    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            messages[0],
            *messages[-3:],
        ]
    }
```

`RemoveMessage` is how you delete from a list that normally only grows. This simple version fits plain chats. If your agent uses tools, never keep a tool result without the request that caused it, because some model providers reject that. For long conversations, the built-in `SummarizationMiddleware` replaces old messages with a summary.

---

## Part 4: When should you use it?

Ask these questions in order:

```mermaid
flowchart TD
    A["A piece of data"] --> B{"Does another step<br/>need it?"}
    B -->|no| L["Plain Python variable"]
    B -->|yes| C{"Needed in other<br/>conversations?"}
    C -->|yes| ST["Store"]
    C -->|no| D{"Does it change<br/>during the run?"}
    D -->|"no, or it is a secret"| X["Context"]
    D -->|yes| E{"Is it part of<br/>the conversation?"}
    E -->|yes| M["messages"]
    E -->|no| F["Custom state field"]
    classDef st fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class M,F st
```

> **Interactive version:** [Diagram 3](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-3-where-data-lives.html)

| Data | Best place | Why |
|---|---|---|
| User question, tool results | `messages` | The model must read them |
| "Is the customer verified?" | Custom field | One tool sets it, another checks it |
| Number of model calls, retries, spend | Custom field | Changes on every loop |
| Sources collected so far | Custom field with a reducer | Several steps add to it |
| User ID, tenant, feature flags | Context | Known before the run, never changes |
| API keys, passwords | Context | State is written to the checkpointer's database |
| User's preferred language | Store | Must survive into new conversations |
| Loop counter inside one tool | Plain variable | Nobody else needs it |

**Context** is data your app passes in once per call. Declare it with `context_schema`, send it with `invoke(..., context=...)`, and read it in tools with `runtime.context`. It is not saved with the state.

**You can ignore custom state when** the agent only answers questions with simple tools. The built-in `messages` field is enough. Add a custom field the first time you want your code, not the model, to remember or enforce something.

---

## Part 5: Walkthrough: a refund request

This is what happens in the [step 3](#step-3-read-and-write-state-from-tools) example.

```mermaid
sequenceDiagram
    participant U as You
    participant M as Model
    participant S as Agent state
    participant T as Tools
    U->>S: "Refund order A1. My code is 4321."
    S->>M: messages
    M->>S: request verify_customer("4321")
    S->>T: run verify_customer
    T->>S: "Verified." and verified = True
    S->>M: messages
    M->>S: request issue_refund("A1")
    S->>T: run issue_refund
    T->>S: reads verified, writes "Refunded A1."
    S->>M: messages
    M->>S: final answer
    S->>U: final state
```

| Step | Who | Reads | Writes | `verified` afterwards |
|---|---|---|---|---|
| 1 | You | nothing | your message | not set |
| 2 | Model | messages | request for `verify_customer` | not set |
| 3 | Tools | the request | tool message and `verified` | `True` |
| 4 | Model | messages | request for `issue_refund` | `True` |
| 5 | Tools | the request and `verified` | tool message | `True` |
| 6 | Model | messages | final answer | `True` |

**What if the model asks for both tools in one reply?** The refund is refused the first time. Tools in the same step all start from the state as it was before that step, so the refund tool cannot see the new `verified` value yet. The model reads the refusal, asks again, and the second try works. The failure is on the safe side.

> **Interactive version:** [Diagram 1](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/agentstate/concept-langchain-agentstate-diagram-1-one-request.html), scenario "Both in one reply"

---

## Part 6: Design decisions

| ID | Name | Description | Why | Consequences |
|---|---|---|---|---|
| AD-01 | Conversation in `messages` | Keep only conversation in `messages` | The model reads all of it on every call | Control data needs its own field |
| AD-02 | Rules in code | Enforce rules with a state field that a tool checks, not with the prompt | A prompt can be ignored, a code check cannot | Each protected tool needs its own check |
| AD-03 | Declare every field | List every custom field in a state schema | Undeclared fields are dropped without an error | Schema changes go through code review |
| AD-04 | Reducers for shared lists | Give a reducer to any field that several steps add to | The default replaces the value, and parallel writes fail | Clearing such a list needs extra logic |
| AD-05 | Optional by default | Mark fields `NotRequired` and read with `.get` | The field is missing until something writes it | Each read needs a sensible default |
| AD-06 | Identity and secrets in context | Pass user IDs, keys and flags as context | They do not change, and state is saved to a database | The caller must send context on every call |
| AD-07 | Write with `Command` | Tools update state by returning `Command` plus a `ToolMessage` | Every tool request needs an answer in the conversation | Slightly more code than returning text |
| AD-08 | One thread per conversation | Give each conversation its own `thread_id`, and use a store for anything shared between conversations | Threads are separate by design | You need a clear rule for creating thread IDs |
| AD-09 | Database checkpointer in production | Use `PostgresSaver` or similar instead of `InMemorySaver` | RAM is lost on restart and not shared between servers | A database to run, back up and clean |
| AD-10 | Limit message growth | Trim or summarize long conversations | Every call resends the history, so cost and size keep growing | Old details can be lost |
| AD-11 | Keep state small | Store IDs and links, not whole files | State is copied to the checkpointer after each step | Tools must fetch the full data when needed |
| AD-12 | Protect trust fields | Mark fields like `verified` with `OmitFromInput` | Otherwise a caller can set them directly | Tests must set the field through a tool |

**Decisions needing business sign-off**

| ID | Question for leadership |
|---|---|
| AD-02 | Which actions need verification or human approval before they run? |
| AD-08 | What may we remember about a user across conversations, and how can they delete it? |
| AD-09 | How long do we keep saved conversations, and what personal data may they contain? |

**The three to name out loud in an interview:** AD-02 (rules in code, not in the prompt), AD-06 (identity and secrets stay out of state), and AD-04 (reducers for anything written by more than one step).

---

## Part 7: What goes wrong and how to fix it

| What you see | Why | Fix |
|---|---|---|
| Your field is missing from the result, with no error | It was never declared, so it was dropped | Add it to a state schema (AD-03) |
| `KeyError: 'call_count'` | The field has no value on the first run | `NotRequired` and `state.get(...)` (AD-05) |
| A list holds only the last item | The default is replace, not add | Add a reducer (AD-04) |
| `InvalidUpdateError: Can receive only one value per step` | Two tools wrote the same field in one step | Add a reducer (AD-04) |
| `ValueError: Expected to have a matching ToolMessage` | A tool returned `Command` without a `ToolMessage` | Include one with `runtime.tool_call_id` (AD-07) |
| A refund is refused right after verification | Both tools ran in the same step | Expected: the model can ask again ([Part 5](#part-5-walkthrough-a-refund-request)) |
| A refund succeeds without verification | The caller sent `verified: True` | `OmitFromInput` (AD-12) |
| `verified` is still `True` in a later call | The checkpointer saved it with the thread | Reset it when each call starts (code below) |
| A counter keeps growing across calls | Same reason | Reset it the same way |
| The agent forgets everything after a restart | `InMemorySaver` uses RAM | A database checkpointer (AD-09) |
| The model ignores your field | It cannot see it | Put the value in the prompt ([step 6](#step-6-show-a-field-to-the-model-when-it-needs-it)) |

Reset a field at the start of every call:

```python
@before_agent(state_schema=SafeSupportState)
def require_fresh_verification(state, runtime):
    return {"verified": False}


agent = create_agent(
    model,
    tools=[verify_customer, issue_refund],
    middleware=[require_fresh_verification],
    checkpointer=InMemorySaver(),
)
thread = {"configurable": {"thread_id": "chat-1"}}

for text in ["My code is 4321.", "Refund order A1."]:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, thread)
print([m.content for m in result["messages"] if m.type == "tool"])
```

```text
['Verified.', 'Refused: verify the customer first.']
```

`before_agent` runs once per call, while `before_model` runs before every model call. That is why the reset belongs in `before_agent`.

---

## Part 8: Concepts glossary

| # | Concept | Simple explanation | Where it shows up |
|---|---|---|---|
| 1 | Agent | A model plus the code that runs tools for it in a loop | [Part 1](#part-1-what-is-agentstate) |
| 2 | Harness | All the code around the model: loop, tools, prompt, middleware | [Part 1](#part-1-what-is-agentstate) |
| 3 | State | The shared data of one run | [Part 1](#part-1-what-is-agentstate) |
| 4 | State schema | The list of allowed fields and their types | [Step 2](#step-2-add-your-own-field) |
| 5 | `TypedDict` | A normal Python dictionary with declared keys. `AgentState` is one | [Step 2](#step-2-add-your-own-field) |
| 6 | Middleware | Code that plugs into the loop at fixed points | [Step 2](#step-2-add-your-own-field) |
| 7 | Hook | One such point, for example `before_model` | [Step 2](#step-2-add-your-own-field) |
| 8 | `ToolRuntime` | Gives a tool access to state and context, hidden from the model | [Step 3](#step-3-read-and-write-state-from-tools) |
| 9 | `Command` | The object a tool returns to update state | [Step 3](#step-3-read-and-write-state-from-tools) |
| 10 | `ToolMessage` | A tool's answer inside the conversation | [Step 3](#step-3-read-and-write-state-from-tools) |
| 11 | Reducer | The function that combines old and new values of a field | [Step 4](#step-4-choose-how-updates-combine) |
| 12 | Step | One round of work. Tools requested together run in the same step | [Part 5](#part-5-walkthrough-a-refund-request) |
| 13 | Checkpointer | Saves a copy of state after each step | [Step 5](#step-5-keep-state-between-calls) |
| 14 | Thread | One saved conversation, named by `thread_id` | [Step 5](#step-5-keep-state-between-calls) |
| 15 | Store | Long-term memory shared by all threads | [Step 5](#step-5-keep-state-between-calls) |
| 16 | Context | Fixed data passed in once per call | [Part 4](#part-4-when-should-you-use-it) |

---

## Part 9: Interview cheat sheet

**One-sentence answer:** *"AgentState is the typed, shared working memory of one agent run: the model, tools and middleware communicate through it, and a checkpointer can save it per thread."*

**Key one-liners**

- *"The model only sees messages. Custom fields are for my code."*
- *"State is the data, the checkpointer is the storage."*
- *"If the agent's work changes the value, it is state. If the caller supplies it, it is context."*
- *"Prompts suggest, state plus code enforces."*

**Likely follow-up questions**

| Question | Short answer |
|---|---|
| State or context for a user ID? | Context. It is fixed for the run and should not be saved with the conversation |
| Two tools update the same field at once. What happens? | An error by default. A reducer defines how to merge the values |
| How do you stop the model from skipping a check? | Store the result of the check in state and test it inside the protected tool |
| How do you resume after a crash? | A database checkpointer with a stable `thread_id` |
| How do you control cost in long chats? | Trim or summarize `messages` before the model call |
| Can the caller tamper with state? | Yes, unless the field is marked `OmitFromInput` |

---

## Appendix: Run the examples without an API key

Save this as `scripted_model.py`. It replays fixed replies instead of calling a real model:

```python
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedModel(BaseChatModel):
    replies: list[AIMessage]
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        reply = self.replies[self.index % len(self.replies)].model_copy(update={"id": None})
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


def call(name: str, args: dict, call_id: str) -> AIMessage:
    """A model reply that requests one tool."""
    request = {"name": name, "args": args, "id": call_id, "type": "tool_call"}
    return AIMessage("", tool_calls=[request])
```

For example, use this as `model` in the first example of step 3:

```python
model = ScriptedModel(
    replies=[
        call("verify_customer", {"code": "4321"}, "1"),
        call("issue_refund", {"order_id": "A1"}, "2"),
        AIMessage("Your refund for order A1 is done."),
    ]
)
```

---

## Sources

- [LangChain docs: Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain docs: Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [LangChain docs: Custom middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
- Behavior not covered in those pages (dropped fields, parallel writes, caller-set fields) was confirmed by running the code with the versions listed at the top.
