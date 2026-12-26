# This script runs from top to bottom, so it needs no main() function.
from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# Tools are normal Python functions. The docstring tells the model what this tool does.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# The agent combines a local model, a list of tools, and instructions for using them.
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="You are a helpful weather assistant. Always use get_weather for weather questions.",
)

# The model can request a tool call. LangChain runs it and returns its result to the model.
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

# The last message contains the final answer as structured content blocks.
print(result["messages"][-1].content_blocks)
