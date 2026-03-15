"""Logging and display utilities for the agent."""

import json


def log(label: str, content: str, color: str = "36"):
    """Print a colored, indented log line. 36=cyan, 33=yellow, 32=green, 35=magenta, 31=red."""
    prefix = f"\033[{color}m[{label}]\033[0m"
    indented = content.replace("\n", "\n" + " " * (len(label) + 3))
    print(f"  {prefix} {indented}")


def truncate(s: str, max_len: int = 500) -> str:
    return s[:max_len] + "..." if len(s) > max_len else s


def format_messages_for_log(messages: list, system_prompt: str) -> str:
    """Summarize the message list being sent to the LLM."""
    lines = []
    for msg in messages:
        role = msg["role"] if isinstance(msg, dict) else msg.role
        if role == "system":
            lines.append(f"  [system] ({len(system_prompt)} chars)")
        elif role == "user":
            content = msg["content"] if isinstance(msg, dict) else msg.content
            lines.append(f"  [user] {truncate(str(content), 100)}")
        elif role == "assistant":
            content = msg.get("content") if isinstance(msg, dict) else msg.content
            tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
            if tool_calls:
                names = [tc.function.name for tc in tool_calls]
                lines.append(f"  [assistant] tool_calls: {names}")
            else:
                lines.append(f"  [assistant] {truncate(str(content), 100)}")
        elif role == "tool":
            content = msg["content"] if isinstance(msg, dict) else msg.content
            tool_id = msg.get("tool_call_id", "?") if isinstance(msg, dict) else "?"
            lines.append(f"  [tool:{tool_id[:8]}] {truncate(str(content), 80)}")
    return "\n".join(lines)
