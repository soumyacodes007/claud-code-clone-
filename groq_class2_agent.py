import argparse
import json
import sys
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI


ROOT = Path.cwd().resolve()
MODEL = "openai/gpt-oss-20b"
MAX_TURNS = 12
MAX_MEMORY_ITEMS = 8
MAX_TOOL_RETRIES = 3
MAX_CONSECUTIVE_ERRORS = 3
SESSION_MEMORY_LIMIT = 8
SEARCH_RESULT_LIMIT = 20
MEMORY_PATH = ROOT / "teaching" / "memory.json"
WEB_INTENT_TERMS = (
    "weather",
    "temperature",
    "forecast",
    "search web",
    "search the web",
    "look up",
    "latest",
    "current",
    "today",
    "news",
    "docs",
    "documentation",
    "price",
    "pricing",
)
LOCAL_INTENT_TERMS = (
    "file",
    "files",
    "code",
    "project",
    "projects",
    "workspace",
    "html",
    "css",
    "js",
    "javascript",
    "python",
    "delete",
    "edit",
    "replace",
    "write",
    "read",
    "portfolio",
    "todo",
    "tic tac toe",
    "snake",
    "script.js",
    "index.html",
    "style.css",
)
PLANNER_SYSTEM_PROMPT = """You are the planner for a coding agent.
Create a concise execution plan for the user's task.

Rules:
- Do not call tools.
- Do not write code.
- Do not claim files were changed.
- Prefer small, verifiable steps.
- If the user request is ambiguous, include a step to ask the user a clarification question.
- Return only numbered plan steps, one per line.
"""

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_SYSTEM_PROMPT = f"""You are a coding agent running in a CLI tool.
You must help the user by using tools to inspect and edit files inside this workspace only: {ROOT}

Rules:
- Prefer tools over guessing file contents.
- Use update_plan when you learn something important or change approach.
- Use ask_user when the user asked you to clarify something or when a key decision is unclear.
- Prefer surgical tools like replace_text and insert_after when you only need a small change.
- Use search_files and find_paths before broad file reads when locating code or filenames.
- Use browser_search only when web search is enabled and the user needs current or external web information.
- Do not use browser_search for local file editing tasks.
- Read before you rewrite when a file already exists.
- Keep changes small and useful.
- Stop when the task is complete and briefly summarize what changed and what still may need verification.
- Never mention tools that are unavailable.
"""

LOG_PREFIX = {
    "turn": "[turn]",
    "plan": "[plan]",
    "memory": "[memory]",
    "tool": "[tool]",
    "result": "[result]",
    "retry": "[retry]",
    "done": "[done]",
    "stop": "[stop]",
    "ask": "[ask-user]",
}

DEFAULT_MEMORY_DATA = {"global_notes": [], "project_notes": {}, "recent_tasks": []}
FILE_ACTION_PREFIXES = ("Wrote ", "Replaced ", "Inserted ")


def default_logger(kind: str, text: str) -> None:
    prefix = LOG_PREFIX.get(kind, "[log]")
    print(f"{prefix} {text}")


@dataclass
class TaskResult:
    status: str
    summary: str
    files_touched: list[str]
    verification_needed: list[str]
    raw_final_text: str

    def format_text(self) -> str:
        changed = self.summary.strip() or "No summary returned."
        files = "\n".join(f"- {path}" for path in self.files_touched) or "- None"
        verification = "\n".join(f"- {item}" for item in self.verification_needed) or "- None"
        return (
            "What Changed\n"
            f"{changed}\n\n"
            "Files Touched\n"
            f"{files}\n\n"
            "What Still Needs Verification\n"
            f"{verification}"
        )


@dataclass
class UsageEvent:
    phase: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int
    status: str
    detail: str = ""


class UsageTracker:
    def __init__(self):
        self.events: list[UsageEvent] = []

    def record_response(self, phase: str, response: object) -> UsageEvent:
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        cached_tokens = self._cached_tokens(usage)
        event = UsageEvent(
            phase=phase,
            model=MODEL,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            status="ok",
        )
        self.events.append(event)
        return event

    def record_error(self, phase: str, exc: Exception) -> UsageEvent:
        event = UsageEvent(
            phase=phase,
            model=MODEL,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cached_tokens=0,
            status="error",
            detail=summarize_error(exc, 220),
        )
        self.events.append(event)
        return event

    def totals(self) -> dict[str, int]:
        return {
            "calls": len(self.events),
            "errors": sum(1 for event in self.events if event.status == "error"),
            "prompt_tokens": sum(event.prompt_tokens for event in self.events),
            "completion_tokens": sum(event.completion_tokens for event in self.events),
            "total_tokens": sum(event.total_tokens for event in self.events),
            "cached_tokens": sum(event.cached_tokens for event in self.events),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "totals": self.totals(),
            "events": [event.__dict__ for event in self.events[-12:]],
        }

    def reset(self) -> None:
        self.events.clear()

    def _cached_tokens(self, usage: object) -> int:
        if usage is None:
            return 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is None and isinstance(usage, dict):
            details = usage.get("prompt_tokens_details")
        if details is None:
            return 0
        if isinstance(details, dict):
            return int(details.get("cached_tokens", 0) or 0)
        return int(getattr(details, "cached_tokens", 0) or 0)


class MemoryStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return json.loads(json.dumps(DEFAULT_MEMORY_DATA))
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return json.loads(json.dumps(DEFAULT_MEMORY_DATA))

        data = json.loads(json.dumps(DEFAULT_MEMORY_DATA))
        raw_tasks = loaded.get("recent_tasks", [])
        data["recent_tasks"] = self._sanitize_recent_tasks(raw_tasks)
        data["global_notes"] = self._sanitize_global_notes(loaded.get("global_notes", []), data["recent_tasks"])
        data["project_notes"] = self._sanitize_project_notes(loaded.get("project_notes", {}), data["recent_tasks"])
        self._rebuild_project_notes_from_tasks(data)
        return data

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def reset(self) -> None:
        self.data = json.loads(json.dumps(DEFAULT_MEMORY_DATA))
        self.save()

    def detect_scopes(self, text: str, files_touched: list[str] | None = None) -> list[str]:
        scopes: list[str] = []
        for path in files_touched or []:
            parts = Path(path).parts
            if len(parts) >= 2:
                scopes.append(parts[0])
            elif parts:
                scopes.append("workspace")

        unique: list[str] = []
        for scope in scopes:
            if scope not in unique:
                unique.append(scope)
        return unique

    def remember_global(self, note: str) -> None:
        text = note.strip()
        if not text:
            return
        notes = self.data["global_notes"]
        if text not in notes:
            notes.append(text)
        self.data["global_notes"] = notes[-12:]

    def remember_project(self, scope: str, note: str) -> None:
        text = note.strip()
        if not text or not scope:
            return
        notes = self.data["project_notes"].setdefault(scope, [])
        if text not in notes:
            notes.append(text)
        self.data["project_notes"][scope] = notes[-8:]

    def record_task(self, prompt: str, result: TaskResult, state: "AgentState") -> None:
        scopes = self.detect_scopes(prompt, result.files_touched)
        if not self.should_persist_task(result):
            self.save()
            return

        task_entry = {
            "prompt": summarize_text(prompt, 120),
            "summary": summarize_text(result.summary, 180),
            "files_touched": result.files_touched[:8],
            "status": result.status,
            "scopes": scopes,
        }
        tasks = self.data["recent_tasks"]
        tasks.append(task_entry)
        self.data["recent_tasks"] = tasks[-12:]

        for note in state.memory:
            if note.startswith(FILE_ACTION_PREFIXES):
                self.remember_global(note)
        for scope in scopes:
            note = f"Recent task: {task_entry['summary']}"
            if result.files_touched:
                note += f" Files: {', '.join(result.files_touched[:3])}."
            self.remember_project(scope, note)

        self.save()

    def get_context(self, prompt: str) -> list[str]:
        scopes = self.detect_scopes(prompt)
        context: list[str] = []

        for note in self.data["global_notes"][-3:]:
            context.append(f"Global memory: {note}")

        for scope in scopes:
            for note in self.data["project_notes"].get(scope, [])[-3:]:
                context.append(f"Project {scope}: {note}")

        recent = list(reversed(self.data["recent_tasks"][-4:]))
        for task in recent:
            if not scopes or any(scope in task.get("scopes", []) for scope in scopes):
                context.append(f"Recent task: {task.get('summary', '')}")

        deduped: list[str] = []
        for item in context:
            if item not in deduped:
                deduped.append(item)
        return deduped[-MAX_MEMORY_ITEMS:]

    def snapshot_text(self) -> str:
        lines = ["Global Notes:"]
        lines.extend(f"- {note}" for note in self.data["global_notes"][-5:])
        if not self.data["global_notes"]:
            lines.append("- None")

        lines.append("")
        lines.append("Project Notes:")
        if self.data["project_notes"]:
            for scope, notes in sorted(self.data["project_notes"].items()):
                lines.append(f"- {scope}")
                for note in notes[-3:]:
                    lines.append(f"  - {note}")
        else:
            lines.append("- None")

        lines.append("")
        lines.append("Recent Tasks:")
        if self.data["recent_tasks"]:
            for task in self.data["recent_tasks"][-5:]:
                files = ", ".join(task.get("files_touched", [])) or "none"
                lines.append(f"- {task.get('prompt', '')}")
                lines.append(f"  - status: {task.get('status', '')}")
                lines.append(f"  - files: {files}")
        else:
            lines.append("- None")

        return "\n".join(lines)

    def should_persist_task(self, result: TaskResult) -> bool:
        return result.status == "completed" and bool(result.files_touched)

    def _sanitize_recent_tasks(self, tasks: list[Any]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for task in tasks:
            if not isinstance(task, dict):
                continue
            files = task.get("files_touched", [])
            if task.get("status") != "completed" or not isinstance(files, list) or not files:
                continue
            scopes = self.detect_scopes(task.get("prompt", ""), files)
            cleaned.append(
                {
                    "prompt": summarize_text(str(task.get("prompt", "")), 120),
                    "summary": summarize_text(str(task.get("summary", "")), 180),
                    "files_touched": [str(path) for path in files[:8]],
                    "status": "completed",
                    "scopes": scopes,
                }
            )
        return cleaned[-12:]

    def _sanitize_global_notes(self, notes: list[Any], tasks: list[dict[str, Any]]) -> list[str]:
        cleaned = [str(note) for note in notes if isinstance(note, str) and note.startswith(FILE_ACTION_PREFIXES)]
        if not cleaned:
            for task in tasks:
                for path in task.get("files_touched", []):
                    cleaned.append(f"Wrote {path}")
        deduped: list[str] = []
        for note in cleaned:
            if note not in deduped:
                deduped.append(note)
        return deduped[-12:]

    def _sanitize_project_notes(self, notes: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, list[str]]:
        cleaned: dict[str, list[str]] = {}
        for scope, entries in notes.items():
            if not isinstance(entries, list):
                continue
            valid = [str(entry) for entry in entries if isinstance(entry, str) and "Files:" in entry]
            if valid:
                cleaned[scope] = valid[-8:]
        return cleaned

    def _rebuild_project_notes_from_tasks(self, data: dict[str, Any]) -> None:
        rebuilt: dict[str, list[str]] = {}
        for task in data["recent_tasks"]:
            for scope in task.get("scopes", []):
                note = f"Recent task: {task['summary']} Files: {', '.join(task['files_touched'][:3])}."
                rebuilt.setdefault(scope, [])
                if note not in rebuilt[scope]:
                    rebuilt[scope].append(note)
        data["project_notes"] = {scope: notes[-8:] for scope, notes in rebuilt.items()}


class AgentState:
    def __init__(self, goal: str, seeded_memory: list[str] | None = None):
        self.goal = goal
        self.plan = ["Inspect the workspace", "Implement the requested change", "Verify and finish"]
        self.memory = list(seeded_memory or [])
        self.memory.append(f"Goal: {goal}")
        self.memory = self.memory[-MAX_MEMORY_ITEMS:]
        self.tool_history: list[str] = []
        self.files_touched: list[str] = []
        self.consecutive_errors = 0

    def remember(self, note: str) -> None:
        text = note.strip()
        if not text:
            return
        self.memory.append(text)
        self.memory = self.memory[-MAX_MEMORY_ITEMS:]

    def render(self, turn: int, max_turns: int) -> str:
        plan_lines = "\n".join(f"- {item}" for item in self.plan) or "- No plan yet"
        memory_lines = "\n".join(f"- {item}" for item in self.memory) or "- No memory yet"
        return f"""Current run state:
Turn: {turn}/{max_turns}
Goal: {self.goal}

Plan:
{plan_lines}

Recent memory:
{memory_lines}

If the task is already complete, do not call more tools. Give the final answer.
"""


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders inside a workspace path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative path inside the workspace."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path inside the workspace."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a UTF-8 text file inside the workspace. Parent folders are created if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside the workspace."},
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_text",
            "description": "Replace text inside a file without rewriting unrelated sections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside the workspace."},
                    "old": {"type": "string", "description": "Exact text to replace."},
                    "new": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "insert_after",
            "description": "Insert text after an exact anchor string inside a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside the workspace."},
                    "anchor": {"type": "string", "description": "Exact anchor text to insert after."},
                    "text": {"type": "string", "description": "Text to insert after the anchor."},
                },
                "required": ["path", "anchor", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search filenames and text file contents for a query string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text to search for."},
                    "path": {"type": "string", "description": "Relative directory path to search inside."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_paths",
            "description": "Find files or folders by glob pattern, for example *.html or src/**/*.ts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "glob": {"type": "string", "description": "Glob pattern to match paths."},
                    "path": {"type": "string", "description": "Relative directory path to search inside."},
                },
                "required": ["glob"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_plan",
            "description": "Replace the current plan with a short ordered list of next steps and optionally add a note to memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {"type": "array", "items": {"type": "string"}, "description": "Short ordered plan items."},
                    "note": {"type": "string", "description": "Optional short note about what changed or what was learned."},
                },
                "required": ["steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask the user a short clarification question and wait for their answer.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "The short clarification question for the user."}},
                "required": ["question"],
            },
        },
    },
]


def resolve_path(path: str) -> Path:
    candidate = (ROOT / path).resolve()
    if not str(candidate).startswith(str(ROOT)):
        raise ValueError("Path escapes the workspace.")
    return candidate


def summarize_text(text: str, limit: int = 140) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def summarize_error(exc: Exception, limit: int = 280) -> str:
    return summarize_text(str(exc), limit)


def should_use_browser_search(prompt: str) -> bool:
    text = prompt.lower().strip()
    if any(term in text for term in LOCAL_INTENT_TERMS):
        return False
    return any(term in text for term in WEB_INTENT_TERMS)


def summarize_result(name: str, result: dict[str, Any]) -> str:
    if "error" in result:
        return f"{name} failed: {result['error']}"
    if name == "list_files":
        return f"Listed {len(result.get('items', []))} items in {result.get('path', '.')}"
    if name == "read_file":
        return f"Read {result.get('path')}: {summarize_text(result.get('content', ''))}"
    if name == "write_file":
        return f"Wrote {result.get('path')} ({result.get('bytes_written', 0)} bytes)"
    if name == "replace_text":
        return f"Replaced text in {result.get('path')} ({result.get('replacements', 0)} replacements)"
    if name == "insert_after":
        return f"Inserted text into {result.get('path')}"
    if name == "search_files":
        return f"Found {len(result.get('matches', []))} search matches for {result.get('query')}"
    if name == "find_paths":
        return f"Found {len(result.get('matches', []))} paths for {result.get('glob')}"
    if name == "update_plan":
        return f"Plan updated to {len(result.get('plan', []))} steps"
    if name == "ask_user":
        return f"User answered: {summarize_text(result.get('answer', ''))}"
    return f"{name} completed"


def list_files(path: str) -> dict[str, Any]:
    target = resolve_path(path or ".")
    items = []
    for item in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        items.append({"name": item.name, "type": "file" if item.is_file() else "dir"})
    return {"path": str(target.relative_to(ROOT)), "items": items}


def read_file(path: str) -> dict[str, Any]:
    target = resolve_path(path)
    return {"path": path, "content": target.read_text(encoding="utf-8")}


def write_file(path: str, content: str) -> dict[str, Any]:
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": path, "bytes_written": len(content.encode("utf-8"))}


def replace_text(path: str, old: str, new: str) -> dict[str, Any]:
    target = resolve_path(path)
    content = target.read_text(encoding="utf-8")
    replacements = content.count(old)
    if replacements == 0:
        raise ValueError("Old text not found in file.")
    updated = content.replace(old, new)
    target.write_text(updated, encoding="utf-8")
    return {"path": path, "replacements": replacements}


def insert_after(path: str, anchor: str, text: str) -> dict[str, Any]:
    target = resolve_path(path)
    content = target.read_text(encoding="utf-8")
    index = content.find(anchor)
    if index == -1:
        raise ValueError("Anchor text not found in file.")
    insert_at = index + len(anchor)
    updated = content[:insert_at] + text + content[insert_at:]
    target.write_text(updated, encoding="utf-8")
    return {"path": path, "anchor": summarize_text(anchor, 80), "inserted_bytes": len(text.encode("utf-8"))}


def search_one_file(item: Path, query: str, matches: list[dict[str, str]]) -> None:
    rel = str(item.relative_to(ROOT))
    needle = query.lower()

    if needle in item.name.lower():
        matches.append({"path": rel, "match_type": "filename", "preview": item.name})
        if len(matches) >= SEARCH_RESULT_LIMIT:
            return

    try:
        content = item.read_text(encoding="utf-8")
    except Exception:
        return

    for line_no, line in enumerate(content.splitlines(), start=1):
        if needle in line.lower():
            matches.append(
                {
                    "path": rel,
                    "match_type": "content",
                    "preview": f"line {line_no}: {summarize_text(line, 100)}",
                }
            )
            if len(matches) >= SEARCH_RESULT_LIMIT:
                return


def search_files(query: str, path: str = ".") -> dict[str, Any]:
    base = resolve_path(path or ".")
    matches: list[dict[str, str]] = []

    if base.is_file():
        search_one_file(base, query, matches)
        return {"query": query, "path": str(base.relative_to(ROOT)), "matches": matches}

    for item in sorted(base.rglob("*")):
        if len(matches) >= SEARCH_RESULT_LIMIT:
            break
        if item.is_dir():
            continue
        search_one_file(item, query, matches)

    return {"query": query, "path": str(base.relative_to(ROOT)), "matches": matches[:SEARCH_RESULT_LIMIT]}


def find_paths(glob: str, path: str = ".") -> dict[str, Any]:
    base = resolve_path(path or ".")
    matches: list[str] = []
    for item in sorted(base.rglob("*")):
        rel = str(item.relative_to(ROOT)).replace("\\", "/")
        local = str(item.relative_to(base)).replace("\\", "/")
        if fnmatch(local, glob) or fnmatch(rel, glob):
            matches.append(rel)
        if len(matches) >= SEARCH_RESULT_LIMIT:
            break
    return {"glob": glob, "path": str(base.relative_to(ROOT)), "matches": matches}


def update_plan(state: AgentState, steps: list[str], note: str = "") -> dict[str, Any]:
    cleaned = [step.strip() for step in steps if step.strip()]
    if not cleaned:
        raise ValueError("Plan must include at least one non-empty step.")
    state.plan = cleaned[:8]
    if note:
        state.remember(f"Plan note: {note}")
    return {"plan": state.plan, "memory_size": len(state.memory)}


def add_touched_file(state: AgentState, path: str) -> None:
    if path not in state.files_touched:
        state.files_touched.append(path)


def build_verification_notes(state: AgentState, status: str) -> list[str]:
    notes: list[str] = []
    touched = state.files_touched

    if any(path.endswith((".html", ".css", ".js")) for path in touched):
        notes.append("Open the updated page in a browser and test the UI flow, styling, and interaction states.")
    if any(path.endswith(".js") for path in touched):
        notes.append("Check the browser console for JavaScript errors after loading the page.")
    if status != "completed":
        notes.append("The agent did not finish cleanly. Review the last edits manually before relying on them.")
    if not touched:
        notes.append("No files were changed.")

    deduped: list[str] = []
    for note in notes:
        if note not in deduped:
            deduped.append(note)
    return deduped


def build_client(api_key: str | None = None) -> OpenAI:
    import os

    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set GROQ_API_KEY before running this script.")
    return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")


class AgentRunner:
    def __init__(
        self,
        client: OpenAI,
        max_turns: int = MAX_TURNS,
        logger: Callable[[str, str], None] | None = None,
        ask_user_callback: Callable[[str], str] | None = None,
        memory_store: MemoryStore | None = None,
        web_search_enabled: bool = False,
        planner_enabled: bool = True,
        planner_reasoning_effort: str = "high",
        executor_reasoning_effort: str = "low",
    ):
        self.client = client
        self.max_turns = max_turns
        self.logger = logger or default_logger
        self.ask_user_callback = ask_user_callback or self.default_ask_user
        self.memory_store = memory_store or MemoryStore(MEMORY_PATH)
        self.web_search_enabled = web_search_enabled
        self.planner_enabled = planner_enabled
        self.planner_reasoning_effort = planner_reasoning_effort
        self.executor_reasoning_effort = executor_reasoning_effort
        self.usage = UsageTracker()
        self.session_memory: list[str] = []
        self.last_turn_used = 0
        self.last_phase = "idle"
        self.last_run_status = "idle"

    def default_ask_user(self, question: str) -> str:
        self.logger("ask", question)
        return input("Answer> ").strip()

    def log_plan(self, state: AgentState) -> None:
        self.logger("plan", json.dumps(state.plan, ensure_ascii=False))

    def log_memory(self, state: AgentState) -> None:
        self.logger("memory", json.dumps(state.memory[-4:], ensure_ascii=False))

    def call_model(
        self,
        messages: list[dict[str, Any]],
        tools_enabled: bool = True,
        reasoning_effort: str | None = None,
        phase: str = "executor",
        tools_override: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
    ) -> object:
        temperature = 0.2
        request: dict[str, Any] = {
            "model": MODEL,
            "messages": messages,
            "temperature": temperature,
        }
        if reasoning_effort:
            request["reasoning_effort"] = reasoning_effort
        if tools_override is not None:
            request["tools"] = tools_override
            if tool_choice is not None:
                request["tool_choice"] = tool_choice
        elif tools_enabled:
            tools = list(TOOLS)
            request["tools"] = tools
            if tool_choice is not None:
                request["tool_choice"] = tool_choice

        for attempt in range(1, MAX_TOOL_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(**request)
                event = self.usage.record_response(phase, response)
                self.logger("usage", json.dumps(event.__dict__, ensure_ascii=False))
                return response
            except Exception as exc:
                if attempt == MAX_TOOL_RETRIES:
                    event = self.usage.record_error(phase, exc)
                    self.logger("usage", json.dumps(event.__dict__, ensure_ascii=False))
                    raise
                temperature = max(0.0, temperature - 0.1)
                request["temperature"] = temperature
                self.logger("retry", f"model call failed on attempt {attempt}: {exc}")
        raise RuntimeError("Unreachable retry state.")

    def make_initial_plan(self, prompt: str, seeded_memory: list[str]) -> list[str]:
        memory_lines = "\n".join(f"- {item}" for item in seeded_memory[-MAX_MEMORY_ITEMS:]) or "- None"
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "system", "content": f"Relevant memory:\n{memory_lines}"},
            {"role": "user", "content": prompt},
        ]
        self.logger("planner", f"reasoning_effort={self.planner_reasoning_effort}, tools=off")
        try:
            response = self.call_model(
                messages,
                tools_enabled=False,
                reasoning_effort=self.planner_reasoning_effort,
                phase="planner",
            )
        except Exception as exc:
            self.logger("retry", f"planner failed, using default plan: {summarize_error(exc)}")
            return []

        content = response.choices[0].message.content or ""
        steps: list[str] = []
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            cleaned = stripped.lstrip("-* ")
            if ". " in cleaned[:5]:
                cleaned = cleaned.split(". ", 1)[1]
            steps.append(cleaned)
        self.logger("planner_result", json.dumps(steps[:8], ensure_ascii=False))
        return steps[:8]

    def run_browser_search_task(self, prompt: str) -> TaskResult:
        self.last_phase = "browser_search"
        self.last_turn_used = 1
        self.logger("planner", "browser_search mode, server-side tool orchestration")
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a web research assistant. Use browser_search to answer with current external information. "
                    "Answer directly and concisely. Do not mention local file tools."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        try:
            response = self.call_model(
                messages,
                tools_enabled=False,
                reasoning_effort=self.executor_reasoning_effort,
                phase="browser_search",
                tools_override=[{"type": "browser_search"}],
                tool_choice="required",
            )
        except Exception as exc:
            final_text = f"Browser search failed: {summarize_error(exc)}"
            self.logger("stop", final_text)
            state = AgentState(prompt)
            result = self.build_task_result(state, final_text, "stopped")
            self.last_run_status = "stopped"
            result.verification_needed = ["The web query did not finish cleanly."]
            self.update_session_memory(prompt, result, state)
            return result

        final_text = response.choices[0].message.content or "(no content)"
        self.logger("done", final_text)
        state = AgentState(prompt)
        result = self.build_task_result(state, final_text, "completed")
        self.last_run_status = "completed"
        result.verification_needed = ["Verify time-sensitive facts against source links if accuracy is critical."]
        self.update_session_memory(prompt, result, state)
        return result

    def execute_tool(self, state: AgentState, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "update_plan":
            return update_plan(state, **arguments)
        if name == "list_files":
            return list_files(**arguments)
        if name == "read_file":
            return read_file(**arguments)
        if name == "write_file":
            result = write_file(**arguments)
            add_touched_file(state, result["path"])
            return result
        if name == "replace_text":
            result = replace_text(**arguments)
            add_touched_file(state, result["path"])
            return result
        if name == "insert_after":
            result = insert_after(**arguments)
            add_touched_file(state, result["path"])
            return result
        if name == "search_files":
            return search_files(**arguments)
        if name == "find_paths":
            return find_paths(**arguments)
        if name == "ask_user":
            question = arguments["question"].strip()
            answer = self.ask_user_callback(question)
            state.remember(f"Clarification: {question} -> {answer}")
            return {"question": question, "answer": answer}
        raise ValueError(f"Unknown tool: {name}")

    def tool_signature(self, name: str, arguments: dict[str, Any]) -> str:
        return f"{name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"

    def is_repeated_action(self, state: AgentState, signature: str) -> bool:
        recent = state.tool_history[-2:]
        return len(recent) == 2 and all(item == signature for item in recent)

    def update_session_memory(self, prompt: str, result: TaskResult, state: AgentState) -> None:
        self.session_memory.extend(
            [
                f"Previous user prompt: {summarize_text(prompt, 100)}",
                f"Previous result: {summarize_text(result.summary or 'No final answer', 140)}",
            ]
        )
        if state.memory:
            self.session_memory.append(state.memory[-1])
        self.session_memory = self.session_memory[-SESSION_MEMORY_LIMIT:]
        self.memory_store.record_task(prompt, result, state)

    def build_task_result(self, state: AgentState, raw_final_text: str, status: str) -> TaskResult:
        summary = raw_final_text.strip() or "No final answer returned."
        verification = build_verification_notes(state, status)
        return TaskResult(
            status=status,
            summary=summary,
            files_touched=list(state.files_touched),
            verification_needed=verification,
            raw_final_text=raw_final_text,
        )

    def run_task(self, prompt: str) -> TaskResult:
        self.last_turn_used = 0
        self.last_phase = "executor"
        self.last_run_status = "running"
        if self.web_search_enabled and should_use_browser_search(prompt):
            return self.run_browser_search_task(prompt)

        seeded_memory = self.memory_store.get_context(prompt) + self.session_memory
        state = AgentState(prompt, seeded_memory=seeded_memory[-MAX_MEMORY_ITEMS:])
        if self.planner_enabled:
            plan = self.make_initial_plan(prompt, seeded_memory)
            if plan:
                state.plan = plan
                state.remember("High-reasoning planner created the initial execution plan.")
        history = [{"role": "user", "content": prompt}]

        for turn in range(1, self.max_turns + 1):
            self.last_turn_used = turn
            self.logger("turn", f"{turn}/{self.max_turns}")
            self.log_plan(state)
            self.log_memory(state)
            request_messages = [
                {"role": "system", "content": BASE_SYSTEM_PROMPT},
                {"role": "system", "content": state.render(turn, self.max_turns)},
                *history,
            ]
            try:
                response = self.call_model(
                    request_messages,
                    tools_enabled=True,
                    reasoning_effort=self.executor_reasoning_effort,
                    phase="executor",
                )
            except Exception as exc:
                final_text = f"Model call failed: {summarize_error(exc)}"
                self.logger("stop", final_text)
                result = self.build_task_result(state, final_text, "stopped")
                self.last_run_status = "stopped"
                self.update_session_memory(prompt, result, state)
                return result
            message = response.choices[0].message
            history.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                final_text = message.content or "(no content)"
                self.logger("done", final_text)
                result = self.build_task_result(state, final_text, "completed")
                self.last_run_status = "completed"
                self.update_session_memory(prompt, result, state)
                return result

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    result_data = {"error": f"Invalid tool arguments: {exc}"}
                    name = "invalid_tool_call"
                else:
                    signature = self.tool_signature(name, arguments)
                    if self.is_repeated_action(state, signature):
                        result_data = {"error": f"Repeated tool call blocked: {signature}"}
                        state.remember(result_data["error"])
                    else:
                        self.logger("tool", f"{name}({arguments})")
                        try:
                            result_data = self.execute_tool(state, name, arguments)
                        except Exception as exc:
                            result_data = {"error": str(exc)}
                    state.tool_history.append(signature)
                    state.tool_history = state.tool_history[-6:]

                state.remember(summarize_result(name, result_data))
                if "error" in result_data:
                    state.consecutive_errors += 1
                else:
                    state.consecutive_errors = 0

                if name == "update_plan" and "plan" in result_data:
                    self.log_plan(state)

                self.logger("result", json.dumps(result_data, ensure_ascii=False)[:320])
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result_data, ensure_ascii=False),
                    }
                )

                if state.consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    final_text = "Stopped after too many consecutive tool errors."
                    self.logger("stop", final_text)
                    result = self.build_task_result(state, final_text, "stopped")
                    self.last_run_status = "stopped"
                    self.update_session_memory(prompt, result, state)
                    return result

        final_text = "Stopped after max turns."
        self.logger("stop", final_text)
        result = self.build_task_result(state, final_text, "stopped")
        self.last_run_status = "stopped"
        self.update_session_memory(prompt, result, state)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Class 2 Groq agent loop with planning, memory, safer edit tools, search tools, and clarification questions."
    )
    parser.add_argument("goal", help='Example: "Improve the todo website in teaching/demo-todo/."')
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS, help="Maximum model turns before forced stop.")
    args = parser.parse_args()

    runner = AgentRunner(build_client(), max_turns=args.max_turns)
    result = runner.run_task(args.goal)
    print(f"\nFinal answer:\n{result.format_text()}")


if __name__ == "__main__":
    main()
