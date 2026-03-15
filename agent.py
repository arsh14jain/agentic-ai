"""
The ReAct agent — the core loop.

Architecture:
  User query → LLM → Tool call? → Execute tool → Feed result back → Loop
                   → No tool call? → Return response to user
"""

import json

from openai import OpenAI

from tools import TOOL_SCHEMAS, TOOL_FUNCTIONS
from providers import PROVIDERS, SYSTEM_PROMPT
from utils import log, truncate, format_messages_for_log


class Agent:
    def __init__(self, provider: str = "ollama", verbose: bool = True):
        config = PROVIDERS[provider]
        self.client = OpenAI(base_url=config["base_url"], api_key=config["api_key"])
        self.model = config["model"]
        self.provider = provider
        self.verbose = verbose
        self.context_limit = config["context_limit"]
        self.last_prompt_tokens = 0
        self.conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.stats = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0, "compactions": 0}

    def _estimate_tokens(self) -> int:
        """Estimate token count from message content (rough: 1 token ≈ 4 chars)."""
        return sum(
            len(str(m.get("content", "") if isinstance(m, dict) else (m.content or "")))
            for m in self.conversation_history
        ) // 4

    def _compact_history(self):
        """
        Context compaction — the same idea behind Claude Code's auto-compaction.

        When context gets too full, we:
        1. Take all messages except the system prompt and the last few turns
        2. Ask the LLM to summarize them into a compact recap
        3. Replace those old messages with the summary
        4. Result: context drops dramatically, but the agent remembers key facts

        This is a tradeoff: you lose exact details but keep the important stuff.
        """
        keep_recent = 4
        if len(self.conversation_history) <= keep_recent + 2:
            return

        system_msg = self.conversation_history[0]
        old_messages = self.conversation_history[1:-keep_recent]
        recent_messages = self.conversation_history[-keep_recent:]

        # Build a text dump of old messages for summarization
        old_text_parts = []
        for msg in old_messages:
            role = msg["role"] if isinstance(msg, dict) else msg.role
            content = msg.get("content", "") if isinstance(msg, dict) else (msg.content or "")
            tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
            if tool_calls:
                names = [tc.function.name for tc in tool_calls]
                old_text_parts.append(f"[{role}] Called tools: {names}")
            elif content:
                old_text_parts.append(f"[{role}] {content[:500]}")
        old_text = "\n".join(old_text_parts)

        if self.verbose:
            log("COMPACTION", f"Summarizing {len(old_messages)} old messages...", "33")
            log("COMPACTION", f"Keeping {keep_recent} recent messages", "33")

        summary_response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Summarize this conversation history in 2-3 concise paragraphs. Preserve key facts, decisions, tool results, and any important information the user or assistant referenced. Be factual, not conversational."},
                {"role": "user", "content": old_text},
            ],
        )
        self.stats["llm_calls"] += 1

        summary = summary_response.choices[0].message.content or "(no summary)"

        if summary_response.usage:
            self.stats["total_tokens"] += (
                (summary_response.usage.prompt_tokens or 0) +
                (summary_response.usage.completion_tokens or 0)
            )

        # Rebuild history: system + summary + recent
        summary_msg = {
            "role": "user",
            "content": f"[CONTEXT SUMMARY — earlier conversation was compacted to save space]\n{summary}",
        }
        self.conversation_history = [system_msg, summary_msg] + recent_messages
        self.last_prompt_tokens = 0

        self.stats["compactions"] += 1

        if self.verbose:
            log("COMPACTION", f"Done! History: {len(old_messages) + 1 + keep_recent} msgs → {len(self.conversation_history)} msgs", "32")
            log("COMPACTION", f"Summary: {truncate(summary, 200)}", "32")

    def _execute_tool(self, tool_call) -> str:
        """Execute a tool and return the result as a JSON string."""
        name = tool_call.function.name
        args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}

        if self.verbose:
            log("TOOL CALL", f"{name}({json.dumps(args, default=str)})", "33")

        if name not in TOOL_FUNCTIONS:
            result = {"error": f"Unknown tool: {name}"}
        else:
            result = TOOL_FUNCTIONS[name](**args)

        result_str = json.dumps(result, default=str)
        if self.verbose:
            log("TOOL RESULT", truncate(result_str, 300), "32")

        return result_str

    def _log_context_health(self, used: int, pct: float, remaining: int):
        """Log the context usage bar."""
        bar_len = 20
        filled = int(bar_len * pct / 100)
        bar = "█" * filled + "░" * (bar_len - filled)

        if pct >= 80:
            color = "31"
            warning = " ⚠️  CONTEXT NEARLY FULL"
        elif pct >= 50:
            color = "33"
            warning = " — getting heavy"
        else:
            color = "32"
            warning = ""
        log("CONTEXT", f"[{bar}] {pct:.1f}% used ({used:,}/{self.context_limit:,} tokens, {remaining:,} remaining){warning}", color)

    def run(self, user_input: str, max_iterations: int = 10) -> str:
        """
        The core ReAct loop.

        1. Send user input + conversation history to the LLM
        2. If LLM returns tool calls → execute them → feed results back → loop
        3. If LLM returns text → return it to the user
        4. Safety: stop after max_iterations to prevent infinite loops
        """
        self.conversation_history.append({"role": "user", "content": user_input})

        for iteration in range(max_iterations):
            print(f"\n{'='*60}")
            print(f"  ITERATION {iteration + 1}")
            print(f"{'='*60}")

            # Context health check
            used = self.last_prompt_tokens if self.last_prompt_tokens > 0 else self._estimate_tokens()
            pct = (used / self.context_limit) * 100
            remaining = self.context_limit - used

            # Auto-compact at 70%
            if pct >= 70:
                if self.verbose:
                    log("COMPACTION", f"Context at {pct:.1f}% — triggering auto-compaction", "31")
                self._compact_history()
                used = self._estimate_tokens()
                pct = (used / self.context_limit) * 100
                remaining = self.context_limit - used

            # Log context state
            if self.verbose:
                log("CONTEXT", f"Sending {len(self.conversation_history)} messages to {self.model}:", "35")
                print(format_messages_for_log(self.conversation_history, SYSTEM_PROMPT))
                self._log_context_health(used, pct, remaining)

            # Call the LLM
            if self.verbose:
                log("LLM", f"Calling {self.model}...", "36")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.conversation_history,
                tools=TOOL_SCHEMAS,
            )
            self.stats["llm_calls"] += 1

            if response.usage:
                prompt_tokens = response.usage.prompt_tokens or 0
                completion_tokens = response.usage.completion_tokens or 0
                self.last_prompt_tokens = prompt_tokens
                self.stats["total_tokens"] += prompt_tokens + completion_tokens
                if self.verbose:
                    log("TOKENS", f"prompt={prompt_tokens}, completion={completion_tokens}, total_session={self.stats['total_tokens']}", "36")

            message = response.choices[0].message

            # Log what the LLM decided
            if self.verbose:
                if message.content:
                    log("LLM SAYS", truncate(message.content, 300), "36")
                if message.tool_calls:
                    names = [f"{tc.function.name}()" for tc in message.tool_calls]
                    log("LLM DECIDES", f"Use tools: {', '.join(names)}", "33")
                elif not message.tool_calls:
                    log("LLM DECIDES", "No tools needed — responding directly", "32")

            # Add assistant message to history
            self.conversation_history.append(message)

            if message.tool_calls:
                for tool_call in message.tool_calls:
                    self.stats["tool_calls"] += 1
                    result_str = self._execute_tool(tool_call)
                    self.conversation_history.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_str,
                    })
                    if self.verbose:
                        log("FED BACK", "Tool result added to context → looping back to LLM", "35")
            else:
                final_response = message.content or "(no response)"
                print(f"\n✅ Done in {iteration + 1} iteration(s)")
                return final_response

        return "⚠️ Reached maximum iterations without a final answer."

    def print_stats(self):
        """Print usage statistics for the current session."""
        pct = (self.last_prompt_tokens / self.context_limit) * 100 if self.last_prompt_tokens else 0
        print(f"\n📊 Session Stats:")
        print(f"   Provider:    {self.provider} ({self.model})")
        print(f"   LLM calls:   {self.stats['llm_calls']}")
        print(f"   Tool calls:  {self.stats['tool_calls']}")
        print(f"   Tokens:      {self.stats['total_tokens']} (total session)")
        print(f"   Context:     {self.last_prompt_tokens:,}/{self.context_limit:,} ({pct:.1f}% used)")
        print(f"   Messages:    {len(self.conversation_history)}")
        print(f"   Compactions: {self.stats['compactions']}")
