# LangGraph Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a three-module lesson that teaches explicit LangGraph state, agent orchestration, and checkpoint-backed memory through runnable local examples.

**Architecture:** A deterministic typed-state graph introduces nodes and edges. A `MessagesState` graph then exposes the assistant, conditional routing, and tool loop. The same agent graph gains an `InMemorySaver` and thread-scoped state restoration in the final module.

**Tech Stack:** Python 3.11+, UV, LangGraph 1.3.6, LangChain, langchain-ollama, Gemma `gemma4:e4b`, Markdown, standalone HTML.

**Spec:** `docs/superpowers/specs/2026-12-28-langgraph-workflow-design.md`

## Global Constraints

- Use the existing UV-managed root project and Python 3.11 or newer.
- Use the installed LangGraph 1.x APIs, with no new dependency.
- Use `ChatOllama(model="gemma4:e4b", temperature=0)` for model-backed modules.
- Keep scripts top-level, small, and runnable from the repository root.
- Use the canonical `04-langgraph-workflow/` layout from the specification.
- Use direct Python assertions and real model runs, with no test framework or test scaffolding.
- Keep hosted services and credentials optional and outside the core lesson.
- Use no em dash characters in generated content.
- Create Git commits only when the user explicitly requests them.

## Review Focus

- A model response without a tool request would bypass the weather tool; Task 2 asserts a real `get_weather` call and its San Francisco argument.
- A tool result detached from its request would break the agent loop; Task 2 asserts matching tool-call IDs and a final assistant response.
- Reusing messages across threads would mix conversations; Task 3 compares the checkpoint state for two thread IDs.
- A graph node replacing the full state would discard earlier fields; Task 1 asserts the accumulated state after both nodes.
- Missing Ollama setup or a model without tool support would block the lesson; Task 4 checks exact `ollama serve`, `ollama pull gemma4:e4b`, and tool-capable-model troubleshooting guidance.

---

### Task 1: Deterministic state graph

**Files:**
- Create: `04-langgraph-workflow/code/1-state_graph.py`

**Interfaces:**
- Consumes: `StateGraph`, `START`, and `END` from `langgraph.graph`.
- Produces: `WeatherState`, `get_weather(city: str) -> str`, `fetch_forecast(state: WeatherState) -> dict[str, str]`, `format_answer(state: WeatherState) -> dict[str, str]`, `graph`, and `states`.

- [ ] **Step 1: Run the behavior check before implementation**

```bash
uv run python - <<'PY'
import runpy
module = runpy.run_path('04-langgraph-workflow/code/1-state_graph.py')
states = module['states']
assert len(states) == 3, states
assert states[0]['forecast'] == ''
assert states[1]['forecast'] == "It's always sunny in San Francisco!"
assert states[2]['answer'] == 'Weather for San Francisco: It\'s always sunny in San Francisco!'
PY
```

Expected: failure with `FileNotFoundError`, because the module does not exist yet.

- [ ] **Step 2: Implement the module**

```python
# This script builds a deterministic graph so state updates are easy to inspect.
import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


sys.stdout.reconfigure(encoding="utf-8")


class WeatherState(TypedDict):
    city: str
    forecast: str
    answer: str


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


def fetch_forecast(state: WeatherState) -> dict[str, str]:
    return {"forecast": get_weather(state["city"])}


def format_answer(state: WeatherState) -> dict[str, str]:
    answer = f"Weather for {state['city']}: {state['forecast']}"
    return {"answer": answer}


workflow = StateGraph(WeatherState)
workflow.add_node("fetch_forecast", fetch_forecast)
workflow.add_node("format_answer", format_answer)
workflow.add_edge(START, "fetch_forecast")
workflow.add_edge("fetch_forecast", "format_answer")
workflow.add_edge("format_answer", END)
graph = workflow.compile()

initial_state = {"city": "San Francisco", "forecast": "", "answer": ""}
states = list(graph.stream(initial_state, stream_mode="values"))
for state in states:
    print(state)
```

- [ ] **Step 3: Verify deterministic state updates**

Run the Step 1 check again, then compile and execute the documented command:

```bash
uv run python -m py_compile 04-langgraph-workflow/code/1-state_graph.py
uv run python 04-langgraph-workflow/code/1-state_graph.py
```

Expected: the assertions pass, and the command prints three states. The first is the initial state, the second contains the forecast, and the third also contains `Weather for San Francisco: It's always sunny in San Francisco!` as the answer.

### Task 2: Explicit model and tool loop

**Files:**
- Create: `04-langgraph-workflow/code/2-agent_workflow.py`

**Interfaces:**
- Consumes: `MessagesState`, `ToolNode`, `tools_condition`, and local `ChatOllama`.
- Produces: `get_weather(city: str) -> str`, `assistant(state: MessagesState) -> dict[str, list[BaseMessage]]`, `graph`, and `result`.

- [ ] **Step 1: Run the real behavior check before implementation**

```bash
uv run python - <<'PY'
import runpy
from langchain_core.messages import AIMessage, ToolMessage
module = runpy.run_path('04-langgraph-workflow/code/2-agent_workflow.py')
messages = module['result']['messages']
calls = [call for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
call = next(call for call in calls if call['name'] == 'get_weather')
assert call['args'] == {'city': 'San Francisco'}, calls
tool_message = next(message for message in messages if isinstance(message, ToolMessage))
assert tool_message.tool_call_id == call['id']
assert tool_message.content == "It's always sunny in San Francisco!"
assert isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls
assert 'sunny' in messages[-1].content.lower() and 'San Francisco' in messages[-1].content
PY
```

Expected: failure with `FileNotFoundError`, because the module does not exist yet.

- [ ] **Step 2: Implement the module**

```python
# This script exposes the model, routing, and tool responsibilities as a graph.
import sys

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


sys.stdout.reconfigure(encoding="utf-8")


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


model = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools([get_weather])


def assistant(state: MessagesState) -> dict[str, list[BaseMessage]]:
    response = model.invoke(state["messages"])
    return {"messages": [response]}


workflow = StateGraph(MessagesState)
workflow.add_node("assistant", assistant)
workflow.add_node("tools", ToolNode([get_weather]))
workflow.add_edge(START, "assistant")
workflow.add_conditional_edges("assistant", tools_condition)
workflow.add_edge("tools", "assistant")
graph = workflow.compile()

result = graph.invoke(
    {
        "messages": [
            SystemMessage(
                content="You are a helpful weather assistant. Always use get_weather for weather questions."
            ),
            HumanMessage(content="What's the weather in San Francisco?"),
        ]
    }
)

for message in result["messages"]:
    print(f"{type(message).__name__}: {message.content}")
    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)
```

- [ ] **Step 3: Verify the actual agent loop**

Run the Step 1 check again, then compile and execute the documented command:

```bash
uv run python -m py_compile 04-langgraph-workflow/code/2-agent_workflow.py
uv run python 04-langgraph-workflow/code/2-agent_workflow.py
```

Expected: the assertions pass with real local Gemma calls. The output includes an AI tool request, the matching sunny tool result, and a final AI response using that result.

### Task 3: Thread-scoped checkpoint memory

**Files:**
- Create: `04-langgraph-workflow/code/3-memory_workflow.py`

**Interfaces:**
- Consumes: the same LangGraph and Ollama APIs as Task 2, plus `InMemorySaver`.
- Produces: `graph`, `config`, `first_result`, `second_result`, and `fresh_result`.

- [ ] **Step 1: Run the memory behavior check before implementation**

```bash
uv run python - <<'PY'
import runpy
module = runpy.run_path('04-langgraph-workflow/code/3-memory_workflow.py')
second_messages = module['second_result']['messages']
fresh_messages = module['fresh_result']['messages']
assert 'San Francisco' in second_messages[-1].content, second_messages[-1].content
assert len(fresh_messages) == 3, fresh_messages
assert not any(getattr(message, 'tool_calls', None) for message in fresh_messages[1:])
assert 'which city' in fresh_messages[1].content.lower()
PY
```

Expected: failure with `FileNotFoundError`, because the module does not exist yet.

- [ ] **Step 2: Implement the module**

```python
# This script adds thread-scoped checkpoints to the explicit agent graph.
import sys

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


sys.stdout.reconfigure(encoding="utf-8")


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


model = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools([get_weather])


def assistant(state: MessagesState) -> dict[str, list[BaseMessage]]:
    response = model.invoke(state["messages"])
    return {"messages": [response]}


workflow = StateGraph(MessagesState)
workflow.add_node("assistant", assistant)
workflow.add_node("tools", ToolNode([get_weather]))
workflow.add_edge(START, "assistant")
workflow.add_conditional_edges("assistant", tools_condition)
workflow.add_edge("tools", "assistant")
checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)
config = {"configurable": {"thread_id": "learner-1"}}

first_result = graph.invoke(
    {
        "messages": [
            SystemMessage(
                content="You are a helpful weather assistant. Always use get_weather for weather questions."
            ),
            HumanMessage(content="What's the weather in San Francisco?"),
        ]
    },
    config,
)
print("First answer:", first_result["messages"][-1].content)

second_result = graph.invoke(
    {"messages": [HumanMessage(content="Which city did I ask about?")]},
    config,
)
print("Remembered answer:", second_result["messages"][-1].content)
print("Remembered message history:")
for message in second_result["messages"]:
    print(f"{type(message).__name__}: {message.content}")
    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)

fresh_result = graph.invoke(
    {
        "messages": [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content="Which city did I ask about?"),
        ]
    },
    {"configurable": {"thread_id": "learner-2"}},
)
print("Separate thread answer:", fresh_result["messages"][-1].content)
```

- [ ] **Step 3: Verify memory and thread separation**

Run the Step 1 check again, then compile and execute the documented command:

```bash
uv run python -m py_compile 04-langgraph-workflow/code/3-memory_workflow.py
uv run python 04-langgraph-workflow/code/3-memory_workflow.py
```

Expected: the assertions pass. The same-thread response identifies San Francisco. The fresh thread contains only its system message, user question, and direct AI response, with no weather-tool call.

### Task 4: Folder guide and main tutorial

**Files:**
- Create: `04-langgraph-workflow/langgraph-workflow-readme.md`
- Create: `04-langgraph-workflow/tutorials/concept-langgraph-workflow.md`

**Interfaces:**
- Consumes: the three verified modules and their observed outputs from Tasks 1 through 3.
- Produces: exact learner commands, conceptual explanations, expected output, experiments, troubleshooting, recap, and official references.

- [ ] **Step 1: Write the folder guide**

Use `# LangGraph workflow: folder guide and module map`. Explain that lesson 04 makes orchestration explicit after `create_agent`. Provide this reading order: tracing recap, deterministic state graph, explicit agent workflow, checkpoint memory. Add a module table with these exact commands:

```bash
uv run python 04-langgraph-workflow/code/1-state_graph.py
uv run python 04-langgraph-workflow/code/2-agent_workflow.py
uv run python 04-langgraph-workflow/code/3-memory_workflow.py
```

Link each module to its matching tutorial section and link the main tutorial as `tutorials/concept-langgraph-workflow.md`. Add a recap stating that nodes perform work, edges control execution, and checkpoints restore thread-scoped state.

- [ ] **Step 2: Write the main tutorial with tutorialize-unifier**

Use concept mode and include:

1. Learning objectives and a comparison with the implicit loop in `02-agent-loop/code/2-langchain_agent_loop.py`.
2. One-line definitions and plain-language analogies for state, nodes, edges, conditional edges, reducers, checkpoints, and thread IDs.
3. A Mermaid diagram of `START -> fetch_forecast -> format_answer -> END`.
4. A Mermaid diagram of the assistant, `tools_condition`, tools, returning edge, and `END` path.
5. Full walkthroughs of the code from Tasks 1 through 3, with links using `../code/`.
6. The exact setup commands `uv sync`, `ollama pull gemma4:e4b`, and `ollama serve`.
7. The three root-level run commands from Step 1 and the verified outputs from Tasks 1 through 3.
8. An explanation that node return values are partial state updates, while `MessagesState` uses its message reducer to accumulate messages.
9. An explanation that `InMemorySaver` lasts for the current process and `thread_id` separates conversations.
10. Experiments for changing the city, adding a formatting node, inspecting a direct non-weather question, and using another thread ID.
11. Troubleshooting containing these exact remedies:

```bash
ollama serve
ollama list
ollama pull gemma4:e4b
uv sync
```

Include guidance for a model that skips the tool: verify `bind_tools`, inspect the system prompt and tool schema, and use a tool-capable local model. Include a memory troubleshooting row that checks the same compiled graph, checkpointer, and `thread_id`.

12. A recap, knowledge check, and links to the official LangGraph `StateGraph`, persistence, `ToolNode`, and LangChain Ollama documentation.

- [ ] **Step 3: Check tutorial accuracy**

Verify every referenced code path exists and every run command matches the implemented filenames. Confirm the tutorial contains the Ollama and tool-support remedies listed in Review Focus. Check both Markdown files for em dash characters.

### Task 5: Interactive execution and memory diagrams

**Files:**
- Create: `04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-1-agent-loop.html`
- Create: `04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-2-memory.html`
- Modify: `04-langgraph-workflow/tutorials/concept-langgraph-workflow.md`
- Modify: `04-langgraph-workflow/langgraph-workflow-readme.md`

**Interfaces:**
- Consumes: the verified graph flow and checkpoint behavior.
- Produces: two standalone, keyboard-accessible step-through diagrams with working tutorial back links.

- [ ] **Step 1: Build the agent-loop diagram**

Create a standalone HTML page titled `LangGraph agent loop`. Add a back link to `../../concept-langgraph-workflow.md`. Use a 680px-wide SVG with `role="img"`, a title, a description, and nodes labeled `User question`, `Assistant`, `Tool request?`, `get_weather`, and `Final answer`. Use these four steps:

```javascript
const steps = [
  ["Model decides", "The assistant receives the user question and chooses get_weather.", ["question", "assistant", "decision"]],
  ["Tool executes", "The tools edge routes the request to get_weather with San Francisco.", ["assistant", "decision", "tools"]],
  ["Result returns", "The tool message returns to the assistant through the explicit returning edge.", ["tools", "assistant"]],
  ["Model answers", "With no further tool request, tools_condition routes execution to END.", ["assistant", "decision", "final"]]
];
```

Add `Previous` and `Next` buttons, a step counter, an explanation paragraph, and a `render()` function that updates the text and adds an `active` class to the IDs named by the current step. Use CSS variables for light and dark color schemes, visible focus outlines, and dimmed inactive nodes. Include inline JavaScript only.

- [ ] **Step 2: Build the memory diagram**

Create a standalone HTML page titled `LangGraph checkpoint memory` with the same shell, controls, accessibility, and styling requirements. Use nodes labeled `First invocation`, `learner-1 checkpoint`, `Second invocation`, `Restored messages`, and `learner-2 checkpoint`. Use these four steps:

```javascript
const steps = [
  ["Save the first run", "The weather question, tool exchange, and answer are checkpointed under learner-1.", ["first", "saved"]],
  ["Supply a new message", "The second invocation supplies only Which city did I ask about?", ["second"]],
  ["Restore the thread", "The learner-1 checkpointer restores earlier messages before the assistant runs.", ["saved", "restored", "second"]],
  ["Separate another thread", "The learner-2 checkpoint starts with separate state for that conversation.", ["fresh"]]
];
```

Use matching SVG IDs `first`, `saved`, `second`, `restored`, and `fresh`. Make the explanation state that `InMemorySaver` lasts for the current process.

- [ ] **Step 3: Link both diagrams**

In the tutorial, add `interactive/langgraph-workflow/langgraph-workflow-diagram-1-agent-loop.html` beside the agent-loop walkthrough and `interactive/langgraph-workflow/langgraph-workflow-diagram-2-memory.html` beside the memory walkthrough. Add both links to the folder guide. Confirm each HTML back link resolves to `tutorials/concept-langgraph-workflow.md`.

- [ ] **Step 4: Verify browser behavior**

Use installed Chrome through Playwright without changing project dependencies:

```bash
uvx --from playwright python - <<'PY'
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path.cwd()
output = root / '_verification'
output.mkdir(exist_ok=True)
files = [
    root / '04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-1-agent-loop.html',
    root / '04-langgraph-workflow/tutorials/interactive/langgraph-workflow/langgraph-workflow-diagram-2-memory.html',
]
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel='chrome', headless=True)
    for file in files:
        for scheme in ('light', 'dark'):
            page = browser.new_page(color_scheme=scheme, viewport={'width': 900, 'height': 900})
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(file.as_uri())
            for _ in range(3):
                page.evaluate("document.getElementById('next').click()")
            assert '4 / 4' in page.locator('#counter').inner_text()
            for _ in range(3):
                page.evaluate("document.getElementById('previous').click()")
            assert '1 / 4' in page.locator('#counter').inner_text()
            assert not errors, errors
            page.screenshot(path=str(output / f'{file.stem}-{scheme}.png'), full_page=True)
            page.close()
    browser.close()
print('Created four browser verification screenshots in _verification/.')
PY
```

Inspect all four screenshots for clipped text, overlap, readable contrast, and correct active states. Remove `_verification/` after inspection. If Chrome automation is unavailable, record that browser verification was skipped and perform the available static HTML checks.

### Task 6: Root roadmap and final consistency checks

**Files:**
- Modify: `README.md`
- Verify: `04-langgraph-workflow/langgraph-workflow-readme.md`
- Verify: `04-langgraph-workflow/tutorials/concept-langgraph-workflow.md`

**Interfaces:**
- Consumes: all completed modules, tutorials, diagrams, and verification evidence.
- Produces: an accurate current checkpoint and repository map for the next learner or contributor.

- [ ] **Step 1: Update the root learning plan**

Add a `Completed: 04-langgraph-workflow` section with the three module links and exact root-level commands. Update the current checkpoint to list modules `1-` through `3-`, record the successful local graph and memory runs, and set the next coding task to `05-human-approval/code/1-tool_approval.py`. Remove lesson 04 from the `Next folders` section and keep lesson 05 first. Add lesson 04 to the repository layout with its guide, three code files, tutorial, and interactive diagram folder.

- [ ] **Step 2: Validate all lesson links**

```bash
uv run python - <<'PY'
import re
from pathlib import Path

root = Path.cwd()
files = [root / 'README.md', *root.joinpath('04-langgraph-workflow').rglob('*.md')]
pattern = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')
checked = 0
errors = []
for file in files:
    text = file.read_text(encoding='utf-8')
    if '\u2014' in text:
        errors.append(f'{file}: contains an em dash')
    for match in pattern.finditer(text):
        target = match.group(1).split()[0].strip('<>')
        if target.startswith(('http://', 'https://', 'mailto:')):
            continue
        path_part, _, anchor = target.partition('#')
        destination = file if not path_part else (file.parent / path_part).resolve()
        if not destination.exists():
            errors.append(f'{file}: missing {target}')
            continue
        checked += 1
        if anchor and destination.suffix == '.md':
            headings = []
            for line in destination.read_text(encoding='utf-8').splitlines():
                heading = re.match(r'^#{1,6}\s+(.+?)\s*$', line)
                if heading:
                    slug = re.sub(r'[^a-z0-9 _-]', '', heading.group(1).lower()).replace(' ', '-')
                    headings.append(slug)
            if anchor not in headings:
                errors.append(f'{file}: missing anchor {target}')
if errors:
    raise SystemExit('\n'.join(errors))
print(f'Validated {checked} local links across {len(files)} Markdown files.')
PY
```

Expected: all local links and anchors resolve, and no em dash is found.

- [ ] **Step 3: Inspect the final deliverable**

Run:

```bash
git diff --check
git status --short
```

Confirm the three Python commands and their real-model assertions passed in Tasks 1 through 3, the browser checks passed in Task 5, and the roadmap describes only verified behavior. Remove disposable verification artifacts created during this plan. Report any skipped hosted or browser check precisely.
