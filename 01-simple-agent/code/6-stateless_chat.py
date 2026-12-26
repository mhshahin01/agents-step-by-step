# This script runs from top to bottom, so it needs no main() function.
# It shows that separate model calls do not remember each other.
from langchain_ollama import ChatOllama


# Use the local model directly, without an agent or any tools.
model = ChatOllama(model="gemma4:e4b", temperature=0)

# Turn 1 gives the model a fact and asks it to acknowledge the fact.
first_response = model.invoke("My favorite city is Paris. Acknowledge this briefly.")
print("Turn 1: share a fact")
print(first_response.text)

# Turn 2 is a separate call. It receives no messages or responses from turn 1.
second_response = model.invoke("What is my favorite city? Answer honestly if you do not know.")
print("\nTurn 2: ask without the earlier context")
print(second_response.text)
