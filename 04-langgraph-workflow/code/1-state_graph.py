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
