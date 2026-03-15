"""
Tool definitions for the ReAct agent.

Each tool has:
1. A Python function that does the work
2. A JSON schema (OpenAI format) that tells the LLM what the tool does
"""

import json
import math
import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------

# --- File System ---

def read_file(path: str) -> dict:
    """Read a file and return its contents."""
    try:
        content = Path(path).expanduser().read_text()
        return {"success": True, "content": content}
    except FileNotFoundError:
        return {"success": False, "error": f"File not found: {path}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def write_file(path: str, content: str) -> dict:
    """Write content to a file. Creates the file if it doesn't exist."""
    try:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return {"success": True, "message": f"Written to {path}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def list_directory(path: str) -> dict:
    """List files and directories at the given path."""
    try:
        p = Path(path).expanduser()
        entries = []
        for entry in sorted(p.iterdir()):
            entries.append({
                "name": entry.name,
                "type": "directory" if entry.is_dir() else "file",
                "size": entry.stat().st_size if entry.is_file() else None,
            })
        return {"success": True, "entries": entries}
    except FileNotFoundError:
        return {"success": False, "error": f"Directory not found: {path}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# --- Calculator ---

def calculate(expression: str) -> dict:
    """Evaluate a mathematical expression. Supports basic math and common functions."""
    safe_globals = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sum": sum, "pow": pow, "len": len,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "log10": math.log10,
        "pi": math.pi, "e": math.e, "ceil": math.ceil, "floor": math.floor,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, safe_globals)
        return {"success": True, "result": result}
    except Exception as e:
        return {"success": False, "error": f"Could not evaluate: {e}"}


def get_current_datetime() -> dict:
    """Get the current date and time."""
    now = datetime.datetime.now()
    return {
        "success": True,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "day_of_week": now.strftime("%A"),
        "iso": now.isoformat(),
    }


# --- Web ---

def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web using DuckDuckGo and return results."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return {
            "success": True,
            "results": [
                {"title": r["title"], "url": r["href"], "snippet": r["body"]}
                for r in results
            ],
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def fetch_url(url: str) -> dict:
    """Fetch a URL and return the main text content (HTML stripped)."""
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "ReActAgent/1.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)

        if len(text) > 5000:
            text = text[:5000] + "\n... [truncated]"

        return {"success": True, "content": text, "url": url}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

# JSON schemas for the LLM (OpenAI format)
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file at the given path. Use this to inspect files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The file path to read."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates the file and parent directories if they don't exist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The file path to write to."},
                    "content": {"type": "string", "description": "The content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List all files and directories at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The directory path to list."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt(), sin(), cos(), log(), pi, e, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The math expression to evaluate."}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date, time, and day of the week.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for information. Returns titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                    "max_results": {"type": "integer", "description": "Max results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch the content of a web page. Returns text with HTML stripped. Use after web_search to read a page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch."}
                },
                "required": ["url"],
            },
        },
    },
]

# Maps tool names to Python functions
TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "list_directory": list_directory,
    "calculate": calculate,
    "get_current_datetime": get_current_datetime,
    "web_search": web_search,
    "fetch_url": fetch_url,
}
