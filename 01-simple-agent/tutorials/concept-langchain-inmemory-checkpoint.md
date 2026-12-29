# InMemorySaver: what, why, how and when

A beginner-friendly tutorial on this one import, with small examples you can run:

```python
from langgraph.checkpoint.memory import InMemorySaver
```

> **About the diagrams**
>
> | File | What you can do | Tutorial sections |
> |---|---|---|
> | [Diagram 1: Checkpoints in one run](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-1-checkpoints.html) | Step through a normal run, a failure, an approval and a trip back in time | [Part 2](#part-2-why-does-it-exist), [Part 3](#part-3-how-do-you-use-it), [Part 5](#part-5-walkthrough-a-payment-that-fails-once) |
> | [Diagram 2: Who still remembers?](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-2-restart.html) | Compare savers after a restart and on a second server | [Part 4](#part-4-when-should-you-use-it) |
> | [Diagram 3: Two messages at once](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-3-two-at-once.html) | See how a message gets lost, and how to prevent it | [Part 7](#part-7-what-goes-wrong-and-how-to-fix-it) |
>
> These links open the hosted interactive versions on GitHub Pages.

All code was run with Python 3.13, `langchain` 1.7.1, `langgraph` 1.3.6 and `langgraph-checkpoint` 4.4.2. The model was replaced by a scripted stand-in (see the [appendix](#appendix-run-the-examples-without-an-api-key)), so the outputs are real but the model's choices are fixed.

## Table of contents

- [Part 1: What is InMemorySaver?](#part-1-what-is-inmemorysaver)
- [Part 2: Why does it exist?](#part-2-why-does-it-exist)
- [Part 3: How do you use it?](#part-3-how-do-you-use-it)
- [Part 4: When should you use it?](#part-4-when-should-you-use-it)
- [Part 5: Walkthrough: a payment that fails once](#part-5-walkthrough-a-payment-that-fails-once)
- [Part 6: Design decisions](#part-6-design-decisions)
- [Part 7: What goes wrong and how to fix it](#part-7-what-goes-wrong-and-how-to-fix-it)
- [Part 8: Concepts glossary](#part-8-concepts-glossary)
- [Part 9: Interview cheat sheet](#part-9-interview-cheat-sheet)
- [Appendix: Run the examples without an API key](#appendix-run-the-examples-without-an-api-key)
- [Sources](#sources)

---

## Part 1: What is InMemorySaver?

**InMemorySaver saves copies of an agent's state in the program's RAM, so the agent can continue a conversation, pause, or go back.**

*Agent state* is the agent's working memory during one call: the messages plus any fields you add. When the call ends, that memory is gone. A *checkpointer* is the part that saves it. `InMemorySaver` is the simplest checkpointer.

**An analogy: quick save in a video game.** The game saves your position after every level, and you can load any save. But these quick saves live only while the console is on. Switch it off and they are gone. Saving to a memory card is what a database checkpointer does.

**Reading the import line**

| Part | Meaning |
|---|---|
| `langgraph` | The engine under LangChain agents |
| `checkpoint` | The part that saves copies of state |
| `memory` | This version keeps them in RAM |
| `InMemorySaver` | The class you create. `MemorySaver` is an older name for the same class |

**What it stores**

```mermaid
flowchart LR
    A["Agent run"] -->|saves after each step| S
    subgraph S["InMemorySaver (RAM)"]
        direction TB
        subgraph T1["thread chat-1"]
            C0["checkpoint 0"] --> C1["checkpoint 1"] --> C2["checkpoint 2"]
        end
        subgraph T2["thread chat-2"]
            D0["checkpoint 0"]
        end
    end
    classDef app fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef store fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class A app
    class C0,C1,C2,D0 store
```

- A **thread** is one conversation. You name it with a `thread_id`.
- A **checkpoint** is one saved copy of the state, with a note about which step comes next.

---

## Part 2: Why does it exist?

There are two questions here.

**Why save state at all?** Four features need it:

| Feature | Without a checkpointer | With one |
|---|---|---|
| Continue a chat | Every call starts from zero | The agent remembers earlier messages |
| Pause for human approval | You cannot resume | The run waits, then continues |
| Recover from a failed step | Start again from the beginning | Continue from the last good step |
| Inspect or go back | Nothing to look at | Read or rerun any earlier step |

**Why keep it in RAM?** Because it needs nothing else. There is no database to install, no file to clean up and no password to manage. That makes it ideal for learning, demos and automated tests. The price is that everything is lost when the program stops.

> **Interactive version:** [Diagram 1](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-1-checkpoints.html)

---

## Part 3: How do you use it?

Setup for all examples:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

model = "openai:gpt-6.1-sol"  # any supported chat model


def ask(text):
    return {"messages": [{"role": "user", "content": text}]}


def thread(thread_id):
    return {"configurable": {"thread_id": thread_id}}
```

> **Local course example:** Run [`10-langchain_memory.py`](../code/10-langchain_memory.py) to continue a conversation with a local model and an in-memory checkpointer.

### Step 1: Continue a conversation

Create the saver, give it to the agent, and pass a `thread_id` on every call.

```python
checkpointer = InMemorySaver()
agent = create_agent(model, tools=[], checkpointer=checkpointer)

agent.invoke(ask("My name is Sam."), thread("chat-1"))
result = agent.invoke(ask("What is my name?"), thread("chat-1"))

for message in result["messages"]:
    print(message.type, "|", message.content)
```

```text
human | My name is Sam.
ai | Nice to meet you, Sam.
human | What is my name?
ai | Your name is Sam.
```

You sent only the new question. The saver loaded the earlier messages.

### Step 2: Keep conversations apart

A new `thread_id` is a new conversation, even with the same saver:

```python
result = agent.invoke(ask("What is my name?"), thread("chat-2"))
print(len(result["messages"]))
```

```text
2
```

Only the question and its answer are there. Nothing came over from `chat-1`.

### Step 3: Look inside

`get_state` returns the latest checkpoint. `get_state_history` returns all of them, newest first.

```python
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(model, tools=[get_weather], checkpointer=InMemorySaver())
agent.invoke(ask("Weather in Cairo?"), thread("chat-1"))

for checkpoint in reversed(list(agent.get_state_history(thread("chat-1")))):
    step = checkpoint.metadata["step"]
    count = len(checkpoint.values.get("messages", []))
    print(step, "| messages:", count, "| next:", checkpoint.next)
```

```text
-1 | messages: 0 | next: ('__start__',)
0 | messages: 1 | next: ('model',)
1 | messages: 2 | next: ('tools',)
2 | messages: 3 | next: ('model',)
3 | messages: 4 | next: ()
```

Read it like a diary: after step 1 there were two messages, and the tool was next. An empty `next` means the run is finished. Step `-1` is the empty start, before your question is added.

### Step 4: Continue after a failed step

This tool fails the first time, like a payment service that is briefly down:

```python
attempts = 0


@tool
def charge_card(order_id: str) -> str:
    """Charge the customer's card for an order."""
    global attempts
    attempts += 1
    if attempts == 1:
        raise ConnectionError("payment service is down")
    return f"Charged {order_id}."


agent = create_agent(model, tools=[charge_card], checkpointer=InMemorySaver())

try:
    agent.invoke(ask("Pay for order A1"), thread("chat-1"))
except ConnectionError as error:
    print("Failed:", error)

print("Next step:", agent.get_state(thread("chat-1")).next)

result = agent.invoke(None, thread("chat-1"))  # None means: continue
print(result["messages"][-1].content)
```

```text
Failed: payment service is down
Next step: ('tools',)
Your payment went through.
```

Passing `None` instead of a message tells the agent to continue. It did not call the model again for the step that had already succeeded. It did run the tool again, so tools that change something must be safe to repeat (AD-07).

### Step 5: Pause for human approval

The run stops before a risky tool and waits. You decide, then resume.

```python
@tool
def issue_refund(order_id: str) -> str:
    """Refund an order."""
    return f"Refunded {order_id}."


agent = create_agent(
    model,
    tools=[issue_refund],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
    checkpointer=InMemorySaver(),
)

result = agent.invoke(ask("Refund order A1"), thread("chat-1"))
request = result["__interrupt__"][0].value["action_requests"][0]
print("Waiting for approval:", request["name"], request["args"])

# later, after a person clicked "Approve"
decision = {"decisions": [{"type": "approve"}]}
result = agent.invoke(Command(resume=decision), thread("chat-1"))
print(result["messages"][-1].content)
```

```text
Waiting for approval: issue_refund {'order_id': 'A1'}
Your refund is done.
```

Nothing runs while the agent waits. The saver holds the paused state. With `InMemorySaver`, a restart during the wait loses it, so real approval flows need a database.

The approval check saves its own checkpoint after every model call. This run therefore has 7 history entries, while the same run without approval has 5. Diagram 1 leaves these extra entries out.

### Step 6: Go back to an earlier point

Every checkpoint has a `config`. Pass it to run again from that moment:

```python
agent = create_agent(model, tools=[], checkpointer=InMemorySaver())
result = agent.invoke(ask("Suggest a name for my cat"), thread("chat-1"))
print("First:", result["messages"][-1].content)

history = list(agent.get_state_history(thread("chat-1")))
before_model = next(c for c in history if c.next == ("model",))

result = agent.invoke(None, before_model.config)
print("Again:", result["messages"][-1].content)
print("Saved:", len(history), "then", len(list(agent.get_state_history(thread("chat-1")))))
```

```text
First: Milo
Again: Luna
Saved: 3 then 5
```

The old checkpoints stay. The new answer starts a new branch, and the thread continues from that branch.

### Step 7: Delete a conversation

```python
checkpointer = InMemorySaver()
agent = create_agent(model, tools=[], checkpointer=checkpointer)
agent.invoke(ask("Hello"), thread("chat-1"))

checkpointer.delete_thread("chat-1")
print(agent.get_state(thread("chat-1")).values)
```

```text
{}
```

### Step 8: Use it in tests

This is where `InMemorySaver` is the right tool, not only a placeholder. Each test gets a fresh, empty saver:

```python
def test_agent_remembers_within_a_thread():
    agent = create_agent(model, tools=[], checkpointer=InMemorySaver())

    agent.invoke(ask("My name is Sam."), thread("chat-1"))
    same = agent.invoke(ask("What is my name?"), thread("chat-1"))
    other = agent.invoke(ask("What is my name?"), thread("chat-2"))

    assert len(same["messages"]) == 4
    assert len(other["messages"]) == 2
```

### Step 9: Move to a database

The agent code does not change. Only the saver does.

For one machine, save to a file (`pip install langgraph-checkpoint-sqlite`):

```python
from langgraph.checkpoint.sqlite import SqliteSaver

with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
    agent = create_agent(model, tools=[], checkpointer=checkpointer)
    agent.invoke(ask("My name is Sam."), thread("chat-1"))
```

For production, use Postgres (`pip install langgraph-checkpoint-postgres "psycopg[binary]"`):

```python
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://user:password@host:5432/dbname"  # read this from a secret store

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()  # creates the tables, needed the first time
    agent = create_agent(model, tools=[], checkpointer=checkpointer)
    agent.invoke(ask("My name is Sam."), thread("chat-1"))
```

---

## Part 4: When should you use it?

```mermaid
flowchart TD
    A{"Do you need to continue,<br/>pause or go back?"} -->|no| N["No checkpointer"]
    A -->|yes| B{"Is it fine to lose<br/>everything on restart?"}
    B -->|"yes: learning, demo, test"| M["InMemorySaver"]
    B -->|no| C{"Only one machine,<br/>light use?"}
    C -->|yes| S["SqliteSaver"]
    C -->|no| P["PostgresSaver"]
    classDef pick fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class N,M,S,P pick
```

> **Interactive version:** [Diagram 2](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-2-restart.html)

| | No checkpointer | `InMemorySaver` | `SqliteSaver` | `PostgresSaver` |
|---|---|---|---|---|
| Where copies live | Nowhere | RAM of one program | A file on one machine | A shared database |
| Next message, same program | ❌ Forgets | ✅ Remembers | ✅ Remembers | ✅ Remembers |
| After a restart | ❌ Forgets | ❌ Forgets | ✅ Remembers | ✅ Remembers |
| On a second server | ❌ Forgets | ❌ Forgets | ❌ Forgets | ✅ Remembers |
| Setup | None | None | Small package | Package and a database |
| Async calls (`ainvoke`) | ✅ | ✅ Same class | ⚠️ Use `AsyncSqliteSaver` | ⚠️ Use `AsyncPostgresSaver` |
| Good for | One-shot questions | **Learning, demos, tests** | Local tools | **Production** |

The restart row was tested with two separate program runs for each saver. The second-server row follows from where the copies live.

**Use InMemorySaver when** you are learning, showing a demo, writing tests, or working in a notebook.

**Do not use it when** real users depend on the conversation, the program restarts or is redeployed, more than one server or worker process handles requests, or an approval may take longer than the program stays up.

**If you deploy on LangSmith,** you do not need to add any checkpointer. The platform provides one.

---

## Part 5: Walkthrough: a payment that fails once

This is what happens in [step 4](#step-4-continue-after-a-failed-step).

```mermaid
sequenceDiagram
    participant U as You
    participant A as Agent
    participant S as InMemorySaver
    participant P as Payment tool
    U->>A: Pay for order A1
    A->>S: save checkpoint 0
    A->>A: model asks for charge_card
    A->>S: save checkpoint 1, next is tools
    A->>P: charge A1
    P-->>A: error: service is down
    A-->>U: ConnectionError
    U->>A: invoke(None), same thread
    S->>A: load checkpoint 1
    A->>P: charge A1 again
    P->>A: Charged A1.
    A->>S: save checkpoint 2
    A->>A: model writes the answer
    A->>S: save checkpoint 3
    A->>U: Your payment went through.
```

| Moment | Messages saved | Next step | Model calls so far | Tool runs so far |
|---|---|---|---|---|
| Question received | 1 | model | 0 | 0 |
| Model asked for the tool | 2 | tools | 1 | 0 |
| Tool failed | 2 | tools | 1 | 1 |
| Continued, tool worked | 3 | model | 1 | 2 |
| Answer written | 4 | none | 2 | 2 |

The model was called twice in total, not three times. Without a checkpointer, `invoke(None)` raises an error, because there is nothing to continue from.

> **Interactive version:** [Diagram 1](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-1-checkpoints.html), scenario "A step fails"

---

## Part 6: Design decisions

| ID | Name | Description | Why | Consequences |
|---|---|---|---|---|
| AD-01 | RAM only for development | Use `InMemorySaver` for learning, demos and tests only | It loses everything on restart and is not shared between servers. Its own documentation says the same | A second saver is needed for production |
| AD-02 | One saver per program | Create the saver once at startup and share it | Every `InMemorySaver()` starts empty, so one per request remembers nothing | The saver must be reachable from your request code |
| AD-03 | One thread per conversation | Use a unique ID, such as a UUID, for each conversation | Guessable or reused IDs mix conversations | You must store which user owns which ID |
| AD-04 | Check the owner first | Verify that the user owns the `thread_id` before calling the agent | The saver does not check. Anyone with the ID gets the conversation | An extra lookup on each request |
| AD-05 | One request at a time per thread | Queue or lock requests that share a `thread_id` | Two at once lose a message | The second message waits a little |
| AD-06 | Choose the saver by configuration | Pick the saver at startup, keep the agent code the same | Tests stay fast, production stays safe | Run some tests against the real database too |
| AD-07 | Tools are safe to repeat | Give each payment or refund a unique key, so a second run does nothing | Continuing after a failure runs the unfinished tool again | The service behind the tool must support such keys |
| AD-08 | Set durability on purpose | Pass `durability="sync"`, `"async"` (the default) or `"exit"` to `invoke` | It trades speed against how much a crash can lose | `"exit"` cannot recover from a crash in the middle of a run |
| AD-09 | Delete old conversations | Call `delete_thread` on a schedule | Saved data grows quickly in long chats | You need a retention rule |
| AD-10 | Save simple, small values | Keep text, numbers, lists and IDs in state | Copies are converted to bytes. Locks, functions and connections cannot be saved | Open connections inside the tool instead |
| AD-11 | Approve risky actions | Pause before refunds, payments and deletions | The model can be wrong | A person must be available to answer |
| AD-12 | Long-term facts go to a store | Keep user preferences in a store, not in a thread | Threads do not share data | One more component |

**Decisions needing business sign-off**

| ID | Question for leadership |
|---|---|
| AD-04 | Who may open a saved conversation, for example support staff? |
| AD-09 | How long do we keep conversations, and how can a user have them deleted? |
| AD-11 | Which actions need a person's approval? |

**The three to name out loud in an interview:** AD-01 (RAM is for development only), AD-05 (one request at a time per thread), and AD-07 (tools must be safe to repeat).

---

## Part 7: What goes wrong and how to fix it

| What you see | Why | Fix |
|---|---|---|
| `ValueError: Checkpointer requires ... thread_id` | You added a checkpointer but no `thread_id` | Pass it in the config on every call |
| The agent forgets, although you pass a `thread_id` | There is no checkpointer. The ID is ignored without an error | Add `checkpointer=` to `create_agent` |
| It forgets between web requests | A new `InMemorySaver()` is created for each request | Create it once at startup (AD-02) |
| It forgets after a restart or deployment | RAM is empty again | Use a database saver (AD-01) |
| It remembers sometimes, with several workers | Each worker process has its own RAM | Use a shared database (AD-01) |
| A user's message disappears | Two requests ran at once on one thread | One at a time (AD-05, code below) |
| A customer is charged twice | The tool ran again after a failure | Make the tool safe to repeat (AD-07) |
| `RuntimeError: Cannot use Command(resume=...) without checkpointer` | A pause needs saved state | Add a checkpointer |
| `TypeError: Type is not msgpack serializable` | State holds something that cannot be saved, such as a function or a lock | Keep simple values in state (AD-10) |
| `NotImplementedError` from `SqliteSaver` | You used `ainvoke` with the sync saver | Use `AsyncSqliteSaver` |
| Memory use keeps growing | Every step saves another copy | Delete old threads (AD-09, numbers below) |

### Two messages at once

Two requests on the same thread both load the same copy. Each adds its own message and saves. The one that saves last wins, and the other message is gone. In our test this happened every time, with `InMemorySaver` and also with `PostgresSaver`, so changing the saver does not fix it.

> **Interactive version:** [Diagram 3](https://mhshahin01.github.io/agents-step-by-step/01-simple-agent/tutorials/interactive/inmemory-checkpoint/concept-langchain-inmemory-checkpoint-diagram-3-two-at-once.html)

In a single program, one lock per thread is enough:

```python
from collections import defaultdict
from threading import Lock

locks = defaultdict(Lock)


def safe_invoke(agent, text, thread_id):
    with locks[thread_id]:
        return agent.invoke(ask(text), thread(thread_id))
```

With several servers, use a queue or a database lock instead, because each server has its own locks.

### How fast saved data grows

Measured with one chat, about 450 characters per turn and no tools:

| Turns | Checkpoints | Saved data |
|---|---|---|
| 1 | 3 | about 2 KB |
| 10 | 30 | about 94 KB |
| 100 | 300 | about 8.6 MB |

Ten times more turns needed about ninety times more space, because each changed copy holds the whole message list again. With `durability="exit"`, which saves once per run, the 100 turns took about half the space (4.3 MB). Trimming or summarizing old messages helps more.

---

## Part 8: Concepts glossary

| # | Concept | Simple explanation | Where it shows up |
|---|---|---|---|
| 1 | State | The agent's working memory during one call | [Part 1](#part-1-what-is-inmemorysaver) |
| 2 | Checkpointer | The part that saves copies of state | [Part 1](#part-1-what-is-inmemorysaver) |
| 3 | Checkpoint | One saved copy, with a note about the next step | [Step 3](#step-3-look-inside) |
| 4 | Thread | One conversation, named by `thread_id` | [Step 2](#step-2-keep-conversations-apart) |
| 5 | Super-step | One round of the agent's work. A checkpoint is saved after each | [Step 3](#step-3-look-inside) |
| 6 | `get_state` | Reads the latest checkpoint | [Step 3](#step-3-look-inside) |
| 7 | `get_state_history` | Reads all checkpoints, newest first | [Step 3](#step-3-look-inside) |
| 8 | Resume | Continue from the last checkpoint with `invoke(None, ...)` | [Step 4](#step-4-continue-after-a-failed-step) |
| 9 | Interrupt | A planned pause that waits for a person | [Step 5](#step-5-pause-for-human-approval) |
| 10 | Time travel | Running again from an earlier checkpoint | [Step 6](#step-6-go-back-to-an-earlier-point) |
| 11 | Idempotent | Doing it twice has the same effect as doing it once | [Part 6](#part-6-design-decisions), AD-07 |
| 12 | Durability | How soon each copy is saved during a run | [Part 6](#part-6-design-decisions), AD-08 |
| 13 | Serialization | Turning Python values into bytes so they can be saved | [Part 6](#part-6-design-decisions), AD-10 |
| 14 | Race condition | Two actions at the same time spoil each other's result | [Part 7](#two-messages-at-once) |
| 15 | Store | Long-term memory shared by all threads | [Part 6](#part-6-design-decisions), AD-12 |

**State, checkpointer or store?** State is what the agent knows now. A checkpointer remembers one conversation. A store remembers across conversations.

---

## Part 9: Interview cheat sheet

**One-sentence answer:** *"InMemorySaver is LangGraph's RAM-based checkpointer: it saves the agent's state per thread after every step, which gives you memory, pause and resume in development, and you swap it for a database saver in production."*

**Key one-liners**

- *"The saver decides whether state survives. The thread_id decides whose state it is."*
- *"Same agent code, different saver."*
- *"Continuing after a failure repeats the unfinished step, so side effects must be idempotent."*
- *"A database saver fixes restarts, not race conditions."*

**Likely follow-up questions**

| Question | Short answer |
|---|---|
| Why not use it in production? | Data is lost on restart and each server has its own copy |
| What changes when you move to Postgres? | Only the saver object, plus creating its tables once |
| What exactly is in a checkpoint? | The state values, the next step, the step number, and a link to the previous checkpoint |
| How do you handle two messages at once? | One request at a time per thread, with a lock or a queue |
| Is the `thread_id` a security control? | No. Check ownership in your own code first |
| How do you stop storage from growing? | Delete old threads and keep the message list short |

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

For example, use this as `model` in step 4:

```python
model = ScriptedModel(
    replies=[
        call("charge_card", {"order_id": "A1"}, "1"),
        AIMessage("Your payment went through."),
    ]
)
```

---

## Sources

- [LangGraph docs: Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
- [LangGraph docs: Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph reference: InMemorySaver](https://reference.langchain.com/python/langgraph.checkpoint/memory/InMemorySaver)
- [LangChain docs: Agents](https://docs.langchain.com/oss/python/langchain/agents)
- The restart, lost-message, growth and error results were measured by running the code with the versions listed at the top.
