# ReAct Agent from Scratch

A simple ReAct (Reasoning + Acting) agent built with no frameworks — just raw API calls, tools, and a loop.

Built as a learning project to understand how agents actually work under the hood.

## How It Works

```
User query → LLM → Tool call? → Execute tool → Feed result back → Loop
                  → No tool call? → Return response to user
```

That's it. That's what every agent framework (LangChain, CrewAI, etc.) is doing under the hood.

## Tools

| Tool | What it does |
|------|-------------|
| `read_file` | Read file contents |
| `write_file` | Write/create files |
| `list_directory` | List directory entries |
| `calculate` | Evaluate math expressions |
| `get_current_datetime` | Current date/time |
| `web_search` | DuckDuckGo search |
| `fetch_url` | Fetch + extract text from a URL |

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install openai requests beautifulsoup4 ddgs python-dotenv
```

**For Ollama (default, free, local):**
```bash
brew install ollama
brew services start ollama
ollama pull qwen2.5:3b
python main.py
```

**For Gemini:**
```bash
# Add your key to .env
echo 'GEMINI_API_KEY=your-key-here' > .env
python main.py --provider gemini
```

## Usage

```bash
python main.py                      # Ollama (default)
python main.py --provider gemini    # Gemini API
python main.py --quiet              # Less verbose output
```

Commands inside the agent:
- `stats` — show session stats (tokens, calls, context usage)
- `clear` — reset conversation history
- `quit` — exit

## Sample Run

```
🤖 ReAct Agent (ollama / qwen2.5:3b)
   Type your query. Type 'quit' to exit, 'stats' for usage stats.
   Type 'clear' to reset conversation history.
------------------------------------------------------------

> Read agent.py and count how many functions are defined, then tell me the current time

============================================================
  ITERATION 1
============================================================
  [CONTEXT] Sending 2 messages to qwen2.5:3b:
    [system] (450 chars)
    [user] Read agent.py and count how many functions are defined, then tell me the current time
  [CONTEXT] [░░░░░░░░░░░░░░░░░░░░] 1.2% used (394/32,768 tokens, 32,374 remaining)
  [LLM] Calling qwen2.5:3b...
  [TOKENS] prompt=394, completion=32, total_session=426
  [LLM DECIDES] Use tools: read_file()
  [TOOL CALL] read_file({"path": "agent.py"})
  [TOOL RESULT] {"success": true, "content": "\"\"\"\\nA simple ReAct agent built from scratch.\\nNo frameworks..."}
  [FED BACK] Tool result added to context → looping back to LLM

============================================================
  ITERATION 2
============================================================
  [CONTEXT] Sending 4 messages to qwen2.5:3b:
    [system] (450 chars)
    [user] Read agent.py and count how many functions are defined, then tell me the current time
    [assistant] tool_calls: ['read_file']
    [tool:call_abc1] {"success": true, "content": "\"\"\"\\nA simple ReAct agent built from scra...
  [CONTEXT] [██░░░░░░░░░░░░░░░░░░] 12.8% used (4,196/32,768 tokens, 28,572 remaining)
  [LLM] Calling qwen2.5:3b...
  [TOKENS] prompt=4196, completion=24, total_session=4646
  [LLM DECIDES] Use tools: get_current_datetime()
  [TOOL CALL] get_current_datetime({})
  [TOOL RESULT] {"success": true, "date": "2026-03-15", "time": "22:14:03", "day_of_week": "Sunday"}
  [FED BACK] Tool result added to context → looping back to LLM

============================================================
  ITERATION 3
============================================================
  [CONTEXT] Sending 6 messages to qwen2.5:3b:
    [system] (450 chars)
    [user] Read agent.py and count how many functions are defined, then tell me the current time
    [assistant] tool_calls: ['read_file']
    [tool:call_abc1] {"success": true, "content": "\"\"\"\\nA simple ReAct agent built from scra...
    [assistant] tool_calls: ['get_current_datetime']
    [tool:call_def2] {"success": true, "date": "2026-03-15", "time": "22:14:03", "day_of_week"...
  [CONTEXT] [██░░░░░░░░░░░░░░░░░░] 13.2% used (4,326/32,768 tokens, 28,442 remaining)
  [LLM] Calling qwen2.5:3b...
  [TOKENS] prompt=4326, completion=87, total_session=9059
  [LLM DECIDES] No tools needed — responding directly

✅ Done in 3 iteration(s)

🤖 There are 7 functions defined in agent.py: read_file, write_file,
   list_directory, calculate, get_current_datetime, web_search, and fetch_url.
   The current time is 22:14:03 on Sunday, March 15, 2026.
```

## Context Compaction

When context usage hits 70%, the agent auto-compacts — summarizing older messages to free up space. Same idea behind Claude Code's auto-compaction.

```
[COMPACTION] Context at 72.3% — triggering auto-compaction
[COMPACTION] Summarizing 14 old messages...
[COMPACTION] Keeping 4 recent messages
[COMPACTION] Done! History: 19 msgs → 6 msgs
[COMPACTION] Summary: The user asked to list files in the home directory...
```

## Architecture

```
agentic-ai/
├── main.py          # Entry point — interactive REPL
├── agent.py         # Agent class — the ReAct loop + context compaction
├── tools.py         # Tool functions + JSON schemas (OpenAI format)
├── providers.py     # LLM provider configs + system prompt
├── utils.py         # Logging helpers (colored output, truncation)
├── .env             # API keys (not committed)
├── .gitignore
└── README.md
```

## Key Concepts

- **ReAct loop**: The agent reasons (thinks about what to do) and acts (calls tools) in a loop until it has a final answer.
- **Context is memory**: The LLM has no memory between calls. The conversation history IS the agent's brain — every tool result gets fed back in.
- **Context engineering**: Managing what the LLM sees at each step. Truncating tool results, compacting history, choosing what to keep and what to drop.
- **Tool use**: Tools are just functions + JSON schemas. The LLM decides which to call based on the schemas. You execute them and feed results back.
