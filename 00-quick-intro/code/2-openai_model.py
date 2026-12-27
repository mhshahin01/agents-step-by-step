# This optional hosted example needs an OpenAI API key and may incur charges.
import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

# Terminal values take precedence over values loaded from a local .env file.
load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError(
        "Set OPENAI_API_KEY in your terminal or copy .env-sample to .env first."
    )

# The same factory used for Ollama can initialize an OpenAI chat model.
model = init_chat_model("openai:gpt-6.1-sol")

# The prompt crosses the network to OpenAI. This is still a direct model call.
response = model.invoke("Why do parrots talk?")
print(response.content)
