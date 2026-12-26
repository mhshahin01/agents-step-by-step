# This script runs from top to bottom, so it needs no main() function.
# It lets you chat interactively while preserving earlier messages.
import sys

from langchain_ollama import ChatOllama


# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

# Use the local model directly, without an agent or any tools.
model = ChatOllama(model="gemma4:e4b", temperature=0)

# This list is our conversation memory for the current program run.
messages = []

print("Chat with Gemma. Type 'exit' to stop.")

# Keep asking for input until the learner chooses to exit.
while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        print("Goodbye!")
        break

    # Add the user's message, then send the whole conversation to the model.
    messages.append(("user", user_input))
    response = model.invoke(messages)

    # Preserve the assistant's response so the next call can use it as context.
    messages.append(response)
    print("Assistant:", response.text)
