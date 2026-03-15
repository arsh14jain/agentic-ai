"""LLM provider configurations."""

import os
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "qwen2.5:3b",
        "context_limit": 32_768,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": os.environ.get("GEMINI_API_KEY", ""),
        "model": "gemini-2.0-flash",
        "context_limit": 1_048_576,
    },
}

SYSTEM_PROMPT = """You are a helpful assistant with access to tools.

You can:
- Read, write, and list files on the local filesystem
- Do math calculations
- Check the current date and time
- Search the web and fetch web pages

When you need to perform an action, use the appropriate tool. You can chain
multiple tools in sequence — for example, search the web, then fetch a result
page for more detail.

Think step by step:
1. Understand what the user is asking
2. Decide if you need to use a tool
3. Use the tool and observe the result
4. Decide if you need more tools or can respond
5. Give a clear, concise final answer

Be direct. Don't over-explain unless the user asks for detail."""
