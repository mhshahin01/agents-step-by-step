# This script runs from top to bottom, so it needs no main() function.
# It keeps tracing optional while preserving the same agent behavior.
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

# Load optional tracing settings from .env without overriding terminal values.
load_dotenv()

# LangChain reads this project name when LangSmith tracing is enabled.
os.environ.setdefault("LANGSMITH_PROJECT", "agents-step-by-step")
tracing_enabled = os.getenv("LANGSMITH_TRACING", "").lower() == "true"


# The tool remains deterministic so the trace is easy to compare between runs.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Use get_weather for weather questions.",
)

# With tracing off, this is a normal local run with no LangSmith credentials.
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

print(result["messages"][-1].content_blocks)
print("LangSmith tracing:", "enabled" if tracing_enabled else "disabled")
print("LangSmith project:", os.environ["LANGSMITH_PROJECT"])
