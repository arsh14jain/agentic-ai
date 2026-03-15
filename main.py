"""
Entry point — interactive REPL for the ReAct agent.

Usage:
  python main.py                      # Ollama (default)
  python main.py --provider gemini    # Gemini API
  python main.py --quiet              # Less verbose output
"""

import os
import sys

from agent import Agent
from providers import PROVIDERS, SYSTEM_PROMPT


def main():
    # Parse flags
    provider = "ollama"
    verbose = "--quiet" not in sys.argv
    if "--provider" in sys.argv:
        idx = sys.argv.index("--provider")
        if idx + 1 < len(sys.argv):
            provider = sys.argv[idx + 1]

    if provider not in PROVIDERS:
        print(f"Unknown provider: {provider}. Options: {list(PROVIDERS.keys())}")
        return

    if provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        print("Error: Set GEMINI_API_KEY in .env for Gemini provider.")
        return

    config = PROVIDERS[provider]
    print(f"🤖 ReAct Agent ({provider} / {config['model']})")
    print("   Type your query. Type 'quit' to exit, 'stats' for usage stats.")
    print("   Type 'clear' to reset conversation history.")
    print("-" * 60)

    agent = Agent(provider=provider, verbose=verbose)

    while True:
        try:
            user_input = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            agent.print_stats()
            print("Bye!")
            break
        if user_input.lower() == "stats":
            agent.print_stats()
            continue
        if user_input.lower() == "clear":
            agent.conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]
            agent.stats = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0, "compactions": 0}
            print("🗑️  Conversation cleared.")
            continue

        response = agent.run(user_input)
        print(f"\n🤖 {response}")


if __name__ == "__main__":
    main()
