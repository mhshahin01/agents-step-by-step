# This script runs from top to bottom, so it needs no main() function.
# It shows how one agent can choose between two tools.
from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# Each tool is a normal Python function with a clear docstring.
def add(num1: int, num2: int) -> int:
    """Add two integers."""
    return num1 + num2


# A small offline dictionary makes translation results predictable.
def translate(content: str, from_lang: str, to_lang: str) -> str:
    """Translate content between two languages."""
    translations = {
        ("hello", "english", "french"): "bonjour",
        ("hello", "english", "spanish"): "hola",
        ("good morning", "english", "french"): "bonjour",
        ("good morning", "english", "spanish"): "buenos días",
    }
    key = (content.lower(), from_lang.lower(), to_lang.lower())
    return translations.get(key, "Translation not available.")


# Give the agent both tools so it can select the right one for each request.
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[add, translate],
    system_prompt="You are a helpful assistant. Use the appropriate tool for each part of the request.",
)

# This request needs both tools: first addition, then translation.
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Add 7 and 5, then translate 'good morning' from English to Spanish.",
            }
        ]
    }
)

# The final message summarizes the results produced by both tool calls.
print(result["messages"][-1].content_blocks)
