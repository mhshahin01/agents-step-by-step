# This script runs from top to bottom, so it needs no main() function.
# It shows the dictionary of data that an agent carries during one run.
import sys

from langchain.agents import AgentState, create_agent
from langchain_ollama import ChatOllama


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")


# AgentState already contains messages. We add one custom field.
class LearnerState(AgentState):
    favorite_city: str


# state_schema tells the agent to use our extended state dictionary.
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[],
    system_prompt="You are a helpful assistant.",
    state_schema=LearnerState,
)

# The input contains both the user's message and our custom state field.
result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "My favorite city is Paris. Give it a short greeting."}
        ],
        "favorite_city": "Paris",
    }
)

# The returned state contains the custom field and the completed conversation.
print("Favorite city from state:", result["favorite_city"])
print("Messages in state:", len(result["messages"]))
print("Assistant:", result["messages"][-1].text)
