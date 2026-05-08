# Groq Teaching Agents

This folder contains small teaching examples for a raw Groq agentic loop.

## Why this version uses local tools

Groq has two different tool stories:

- Built-in tools run on Groq's servers and hide the agent loop from students.
- Local tool calling returns a structured tool request and lets your code run the tool.

For teaching a core agent loop, local tool calling is the better fit because students can see:

1. The model choose a tool.
2. Your code execute the tool.
3. The tool result go back into the next model turn.
4. The loop stop when the model decides it is done.

## Scripts

- `groq_class1_agent.py`
  A minimal raw loop with local `list_files`, `read_file`, and `write_file` tools.
- `groq_class2_agent.py`
  A reusable runner with plan state, persistent structured memory, safer edit tools, search tools, retries, anti-loop guards, and an `ask_user` tool.
- `cli.py`
  An interactive terminal chat interface built on top of the Class 2 runner, styled with `rich`.

## What the scripts can do

- List workspace files
- Read text files
- Write text files
- Create small websites such as a todo app with `index.html`, `style.css`, and `script.js`

## Run it

Set your key in the shell first:

```powershell
$env:GROQ_API_KEY="your-key"
```

Run Class 1:

```powershell
python .\teaching\groq_class1_agent.py "Create a simple todo website in demo-todo/"
```

Run Class 2:

```powershell
python .\teaching\groq_class2_agent.py "Improve the todo website in teaching/demo-todo/ by adding task completion and a clearer layout."
```

Run the chat CLI:

```powershell
python .\teaching\cli.py
```

## What Class 2 adds

- Explicit plan state through an `update_plan` tool
- Persistent structured memory in `teaching/memory.json`
- Short-term session memory managed by the runtime
- An `ask_user` tool for clarification questions
- Safer edit tools: `replace_text` and `insert_after`
- Search tools: `search_files` and `find_paths`
- Optional Groq built-in browser search for current web information
- Optional high-reasoning planner pass before local tool execution
- Session token usage tracking and `/dashboard`
- Retry handling around model calls
- Duplicate-action detection to stop obvious loops
- Consecutive-error stop conditions
- Configurable max turns with `--max-turns`
- Session memory in the interactive CLI
- Structured final reports with changed files and verification notes

## CLI behavior

- You can enter any prompt at `You>`.
- The agent prints color-coded turn logs, plan logs, memory logs, tool calls, and tool results.
- If the model needs clarification, it can call `ask_user` and the CLI will pause for your answer.
- `/reset` clears session memory.
- `/memory` shows persistent memory.
- `/reset-memory` clears persistent memory.
- `/dashboard` shows model call count, token usage, cached tokens, and recent calls.
- `/dashboard reset` clears the current session dashboard.
- `/web on` enables Groq built-in `browser_search` mode for future prompts.
- `/web off` disables `browser_search` mode and returns to the local-tool loop.
- `/web status` shows whether browser search mode is enabled.
- `/plan on` enables the high-reasoning planner before execution.
- `/plan off` disables the planner pass.
- `/plan status` shows planner and executor reasoning settings.
- `/exit` or `/quit` closes the CLI.
- Final answers are always rendered as:
  - `What Changed`
  - `Files Touched`
  - `What Still Needs Verification`

## Doc choices behind this example

- Client setup follows Groq's OpenAI compatibility docs with `base_url="https://api.groq.com/openai/v1"`.
- Model is `openai/gpt-oss-20b`.
- The loop uses local function tools because Groq's local tool calling docs show the function-calling structure for application-managed tools.
- Groq built-in `browser_search` is optional and server-side. Use it when a prompt needs current web information, not for local file editing.
