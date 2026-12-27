# This optional hosted example needs an Anthropic API key and may incur charges.
import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# UTF-8 lets Windows terminals print every character in model responses.
sys.stdout.reconfigure(encoding="utf-8")

# Terminal values take precedence over values loaded from a local .env file.
load_dotenv()

if not os.environ.get("ANTHROPIC_API_KEY"):
    raise RuntimeError(
        "Set ANTHROPIC_API_KEY in your terminal or copy .env-sample to .env first."
    )

# Only the provider and model identifier change from the OpenAI example.
model = init_chat_model("anthropic:claude-sonnet-4-6")

# The prompt crosses the network to Anthropic. No agent or tools are involved.
response = model.invoke("Why do parrots talk?")
print(response.content)
