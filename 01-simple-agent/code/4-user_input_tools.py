# This script runs from top to bottom, so it needs no main() function.
# It lets the learner provide every value used by the three tools.
from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# Share one local model between the agent and the translation tool.
model = ChatOllama(model="gemma4:e4b", temperature=0)


# These tools are normal Python functions with clear inputs and outputs.
def add(num1: int, num2: int) -> int:
    """Add two integers."""
    return num1 + num2


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# This tool calls the model directly instead of using a fixed dictionary.
def translate(content: str, from_lang: str, to_lang: str) -> str:
    """Translate content between two languages."""
    response = model.invoke(
        f"Translate {content!r} from {from_lang} to {to_lang}. Return only the translation."
    )
    return response.text.strip()


# The agent can choose from arithmetic, translation, and weather tools.
agent = create_agent(
    model=model,
    tools=[add, translate, get_weather],
    system_prompt="You are a helpful assistant. Use the appropriate tool for each part of the request.",
)

# Ask the learner for every value needed by the three tools.
num1 = int(input("First integer: "))
num2 = int(input("Second integer: "))
content = input("Text to translate: ")
from_lang = input("Source language: ")
to_lang = input("Target language: ")
city = input("City: ")

# Combine those values into one natural-language request for the agent.
user_request = (
    f"Add {num1} and {num2}, translate {content!r} from {from_lang} to {to_lang}, "
    f"and tell me the weather in {city}."
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": user_request}]}
)

# The final message summarizes the results produced by all three tool calls.
print(result["messages"][-1].content_blocks)
