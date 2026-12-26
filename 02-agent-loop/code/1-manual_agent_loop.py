# This script runs from top to bottom, so it needs no main() function.
# It implements the agent loop manually so every step is visible.
import sys

from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")


# Tools are normal Python functions with clear docstrings.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# bind_tools tells the model about the function without giving it an agent harness.
model = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools([get_weather])

messages = [
    SystemMessage("You are a helpful weather assistant. Use get_weather for weather questions."),
    HumanMessage("What's the weather in San Francisco?"),
]

while True:
    # The model returns either a tool request or a final answer.
    response = model.invoke(messages)
    messages.append(response)

    if not response.tool_calls:
        break

    for call in response.tool_calls:
        if call["name"] == "get_weather":
            print("1. Model requested a tool:", call)

            # We execute the Python function ourselves and save its result.
            result = get_weather(**call["args"])
            print("2. Python returned:", result)
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

# The next model call receives the tool result and produces the final answer.
print("3. Model responded:", response.text)

print("\nMessage history:")
for message in messages:
    print(f"{type(message).__name__}: {message.content}")
