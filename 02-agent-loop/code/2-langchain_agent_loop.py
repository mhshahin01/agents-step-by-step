# This script runs from top to bottom, so it needs no main() function.
# It uses create_agent to handle the same loop implemented manually in module 1.
import sys

from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")


# The tool and prompt match the manual example for a direct comparison.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# The harness calls the model, executes tools, and manages messages for us.
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Use get_weather for weather questions.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

print("Message history:")
for message in result["messages"]:
    print(f"{type(message).__name__}: {message.content}")
