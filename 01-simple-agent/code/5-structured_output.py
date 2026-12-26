# This script runs from top to bottom, so it needs no main() function.
# It returns a typed weather report instead of free-form text.
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


# This schema tells the agent exactly which fields the response must contain.
class WeatherReport(BaseModel):
    """A structured weather report."""

    city: str = Field(description="The city in the weather report")
    condition: str = Field(description="The weather condition in the city")


# The tool still returns simple, predictable weather information.
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


# ToolStrategy asks the model to return our schema through a structured tool call.
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[get_weather],
    system_prompt="Use get_weather for weather information, then return a WeatherReport with city and condition.",
    response_format=ToolStrategy(WeatherReport),
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)

# Compare the tool's raw text with the validated data your code can use.
weather_message = next(
    message
    for message in result["messages"]
    if getattr(message, "name", None) == "get_weather"
)
print("Before: raw text from get_weather")
print(weather_message.content)

print("\nAfter: validated WeatherReport")
print(result["structured_response"].model_dump())
