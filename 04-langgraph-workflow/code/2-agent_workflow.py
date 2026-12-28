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
