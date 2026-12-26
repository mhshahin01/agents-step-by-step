# This script runs from top to bottom, so it needs no main() function.
# It lets LangChain preserve conversation memory for the current process.
import sys

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

# The checkpointer stores agent state in memory for the current process.
checkpointer = InMemorySaver()
agent = create_agent(
    model=ChatOllama(model="gemma4:e4b", temperature=0),
    tools=[],
    system_prompt="You are a helpful assistant.",
    checkpointer=checkpointer,
)

# A thread ID keeps this conversation separate from other conversations.
config = {"configurable": {"thread_id": "learner-1"}}

print("Chat with Gemma. Type 'exit' to stop.")

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        print("Goodbye!")
        break

    # Send only the new message. LangChain restores earlier state for this thread.
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config,
    )
    response = result["messages"][-1]
    print("Assistant:", response.text)
