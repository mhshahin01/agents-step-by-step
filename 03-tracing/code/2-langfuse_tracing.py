# This script runs from top to bottom, so it needs no main() function.
# It adds a Langfuse callback only when tracing is explicitly enabled.
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langfuse import get_client
from langfuse.langchain import CallbackHandler


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

# Load optional tracing settings from .env without overriding terminal values.
load_dotenv()

# Tracing stays off by default, so no credentials or network service is needed.
tracing_enabled = os.getenv("LANGFUSE_TRACING", "").lower() == "true"
callbacks = [CallbackHandler()] if tracing_enabled else []


# The weather tool matches the LangSmith example for a direct comparison.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Use get_weather for weather questions.",
)

# The callback records model and tool steps only when it is present.
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]},
    config={"callbacks": callbacks},
)

# Short-lived scripts should flush pending events before exiting.
if tracing_enabled:
    get_client().flush()

print(result["messages"][-1].content_blocks)
print("Langfuse tracing:", "enabled" if tracing_enabled else "disabled")
print("Langfuse host:", os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))
