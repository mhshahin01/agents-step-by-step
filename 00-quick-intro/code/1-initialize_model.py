# Initialize a local chat model through LangChain, then call it directly.
import sys

from langchain.chat_models import init_chat_model
from langchain_ollama import ChatOllama

# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

MODEL_NAME = "gemma4:e4b"

# The format is "<provider>:<model>". Only the first colon separates them,
# so the colon inside the Ollama model tag remains part of the model name.
# Validation fails fast if Ollama is unavailable or the model is not pulled.
model = init_chat_model(f"ollama:{MODEL_NAME}", validate_model_on_init=True)

# The provider-specific class creates an equivalent local model object.
# Use either approach; both are shown here so you can recognize them in docs.
model_from_class = ChatOllama(model=MODEL_NAME, validate_model_on_init=True)

print("init_chat_model ->", type(model).__name__, f"({model.model})")
print("Model class     ->", type(model_from_class).__name__, f"({model_from_class.model})")
print()

# This is one direct model call. No tools, agent loop, or memory are involved.
response = model.invoke("Why do parrots talk?")
print(response.content)
