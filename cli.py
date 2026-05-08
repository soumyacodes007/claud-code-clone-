import sys
import ast
import json

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from groq_class2_agent import AgentRunner, MODEL, ROOT, TaskResult, build_client


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


console = Console()


def shorten(text: str, limit: int = 110) -> str:
    clean = " ".join(str(text).split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def parse_json_list(text: str) -> list[str]:
    try:
        value = json.loads(text)
    except Exception:
        return [text]
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def parse_tool_call(text: str) -> tuple[str, dict]:
    name, _, rest = text.partition("(")
    try:
        args = ast.literal_eval(rest[:-1]) if rest.endswith(")") else {}
    except Exception:
        args = {}
    return name.strip(), args if isinstance(args, dict) else {}


def status_style(enabled: bool, on_style: str = "black on green", off_style: str = "black on red") -> str:
    return on_style if enabled else off_style


def format_cwd(limit: int = 52) -> str:
    path = str(ROOT)
    return path if len(path) <= limit else "..." + path[-(limit - 3) :]


def render_status_bar(runner: AgentRunner) -> None:
    table = Table.grid(expand=True)
    table.add_column(ratio=1)
    table.add_column(ratio=1)
    table.add_column(ratio=2)
    table.add_column(ratio=3)
    table.add_column(ratio=1)
    table.add_row(
        f"[bold]web[/bold] [{status_style(runner.web_search_enabled)}] {'on' if runner.web_search_enabled else 'off'} [/]",
        f"[bold]planner[/bold] [{status_style(runner.planner_enabled, 'black on blue', 'black on bright_black')}] {'on' if runner.planner_enabled else 'off'} [/]",
        f"[bold]model[/bold] {escape(MODEL)}",
        f"[bold]cwd[/bold] {escape(format_cwd())}",
        f"[bold]turns[/bold] {runner.last_turn_used}/{runner.max_turns}",
    )
    title = f"Status  [dim]{escape(runner.last_phase)} | {escape(runner.last_run_status)}[/dim]"
    console.print(Panel(table, title=title, border_style="cyan", padding=(0, 1)))


def render_list_panel(title: str, items: list[str], border: str, item_style: str) -> None:
    body = Text()
    if not items:
        body.append("None", style="dim")
    for index, item in enumerate(items, start=1):
        body.append(f"{index}. ", style=f"bold {border}")
        body.append(shorten(item, 120), style=item_style)
        if index < len(items):
            body.append("\n")
    console.print(Panel(body, title=title, border_style=border, padding=(0, 1)))


def render_tool(text: str) -> None:
    name, args = parse_tool_call(text)
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="right", style="bold yellow", width=14)
    table.add_column(style="white")
    table.add_row("tool:", name or "unknown")
    for key, value in args.items():
        table.add_row(f"{key}:", shorten(value, 120))
    console.print(Panel(table, title="Tool Call", border_style="yellow", padding=(0, 1)))


def render_result(text: str) -> None:
    try:
        data = json.loads(text)
    except Exception:
        console.print(Panel(escape(shorten(text, 220)), title="Result", border_style="dim", padding=(0, 1)))
        return

    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(justify="right", style="bold green", width=16)
    table.add_column(style="white")
    for key, value in data.items():
        if key == "content":
            preview = shorten(value, 180)
            size = len(str(value))
            table.add_row("content:", f"{size} chars | {preview}")
            continue
        if key in {"items", "matches"} and isinstance(value, list):
            table.add_row(f"{key}:", f"{len(value)} entries")
            continue
        table.add_row(f"{key}:", shorten(value, 140))
    console.print(Panel(table, title="Result", border_style="green", padding=(0, 1)))


def render_usage_event(text: str) -> None:
    try:
        data = json.loads(text)
    except Exception:
        console.print(Panel(escape(shorten(text, 220)), title="Usage", border_style="cyan", padding=(0, 1)))
        return

    status_style = "green" if data.get("status") == "ok" else "red"
    table = Table.grid(padding=(0, 1))
    table.add_column(justify="right", style="bold cyan", width=12)
    table.add_column(style="white")
    table.add_row("phase:", str(data.get("phase", "")))
    table.add_row("status:", f"[{status_style}]{escape(str(data.get('status', '')))}[/{status_style}]")
    table.add_row("prompt:", str(data.get("prompt_tokens", 0)))
    table.add_row("completion:", str(data.get("completion_tokens", 0)))
    table.add_row("total:", str(data.get("total_tokens", 0)))
    cached = int(data.get("cached_tokens", 0) or 0)
    if cached:
        table.add_row("cached:", str(cached))
    if data.get("detail"):
        table.add_row("detail:", escape(shorten(data["detail"], 140)))
    console.print(Panel(table, title="Usage", border_style="cyan", padding=(0, 1)))


def render_dashboard(runner: AgentRunner) -> None:
    snapshot = runner.usage.snapshot()
    totals = snapshot["totals"]

    table = Table(title="Token Dashboard", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Calls", str(totals["calls"]))
    table.add_row("Errors", str(totals["errors"]))
    table.add_row("Prompt tokens", str(totals["prompt_tokens"]))
    table.add_row("Completion tokens", str(totals["completion_tokens"]))
    table.add_row("Total tokens", str(totals["total_tokens"]))
    table.add_row("Cached tokens", str(totals["cached_tokens"]))
    console.print(table)

    events = snapshot["events"]
    if not events:
        console.print(Panel("No model calls recorded in this session.", title="Recent Calls", border_style="dim"))
        return

    recent = Table(title="Recent Calls", show_header=True, header_style="bold magenta")
    recent.add_column("#", justify="right")
    recent.add_column("Phase")
    recent.add_column("Status")
    recent.add_column("Prompt", justify="right")
    recent.add_column("Completion", justify="right")
    recent.add_column("Total", justify="right")
    recent.add_column("Cached", justify="right")
    for index, event in enumerate(events, start=1):
        recent.add_row(
            str(index),
            str(event.get("phase", "")),
            str(event.get("status", "")),
            str(event.get("prompt_tokens", 0)),
            str(event.get("completion_tokens", 0)),
            str(event.get("total_tokens", 0)),
            str(event.get("cached_tokens", 0)),
        )
    console.print(recent)


def rich_logger(kind: str, text: str) -> None:
    if kind == "planner":
        console.rule(f"[bold white on blue] Planner [/bold white on blue] [blue]{escape(text)}[/blue]", style="blue")
        return
    if kind == "planner_result":
        render_list_panel("High-Reasoning Plan", parse_json_list(text), "bright_blue", "bright_blue")
        return
    if kind == "turn":
        console.rule(f"[bold cyan]Turn {escape(text)}[/bold cyan]", style="cyan")
        return
    if kind == "plan":
        return
    if kind == "memory":
        return
    if kind == "tool":
        render_tool(text)
        return
    if kind == "result":
        render_result(text)
        return
    if kind == "usage":
        render_usage_event(text)
        return
    if kind == "done":
        return
    if kind == "stop":
        console.print(Panel(escape(text), title="Stopped", border_style="red", padding=(0, 1)))
        return
    if kind == "retry":
        console.print(Panel(escape(text), title="Retry", border_style="red", padding=(0, 1)))
        return
    if kind == "ask":
        console.print(Panel(escape(text), title="Question", border_style="orange3", padding=(0, 1)))
        return
    console.print(escape(text))


def ask_user(question: str) -> str:
    console.print(f"[bold orange3][ask-user][/bold orange3] {escape(question)}")
    answer = Prompt.ask("[bold green]Your answer[/bold green]")
    console.print(f"[bold green][you][/bold green] {escape(answer)}")
    return answer.strip()


def render_task_result(result: TaskResult) -> None:
    changed = escape(result.summary.strip() or "No summary returned.")
    files = "\n".join(f"- {escape(path)}" for path in result.files_touched) or "- None"
    verification = "\n".join(f"- {escape(item)}" for item in result.verification_needed) or "- None"
    body = (
        "[bold cyan]What Changed[/bold cyan]\n"
        f"{changed}\n\n"
        "[bold green]Files Touched[/bold green]\n"
        f"{files}\n\n"
        "[bold yellow]What Still Needs Verification[/bold yellow]\n"
        f"{verification}"
    )
    border = "green" if result.status == "completed" else "red"
    title = "Agent Result" if result.status == "completed" else "Agent Stopped"
    console.print(Panel.fit(body, title=title, border_style=border))


def render_memory_snapshot(runner: AgentRunner) -> None:
    console.print(
        Panel.fit(
            escape(runner.memory_store.snapshot_text()),
            title="Memory",
            border_style="magenta",
        )
    )


def main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Groq Teaching CLI[/bold cyan]\n"
            "[white]Type a prompt and press Enter.[/white]\n"
            "[dim]Commands: /exit, /quit, /reset, /memory, /reset-memory, /dashboard, /dashboard reset, /web on, /web off, /web status, /plan on, /plan off, /plan status[/dim]",
            border_style="cyan",
        )
    )

    runner = AgentRunner(build_client(), logger=rich_logger, ask_user_callback=ask_user)

    while True:
        render_status_bar(runner)
        try:
            prompt = Prompt.ask("\n[bold green]You[/bold green]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold red]Exiting.[/bold red]")
            return

        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            console.print("[bold red]Exiting.[/bold red]")
            return
        if prompt == "/reset":
            runner = AgentRunner(build_client(), logger=rich_logger, ask_user_callback=ask_user)
            console.print("[bold magenta]Session memory reset.[/bold magenta]")
            continue
        if prompt == "/memory":
            render_memory_snapshot(runner)
            continue
        if prompt == "/reset-memory":
            runner.memory_store.reset()
            runner = AgentRunner(build_client(), logger=rich_logger, ask_user_callback=ask_user)
            console.print("[bold magenta]Persistent memory reset.[/bold magenta]")
            continue
        if prompt == "/dashboard":
            render_dashboard(runner)
            continue
        if prompt == "/dashboard reset":
            runner.usage.reset()
            console.print(Panel("Token usage dashboard reset for this session.", title="Dashboard", border_style="cyan"))
            continue
        if prompt == "/web on":
            runner.web_search_enabled = True
            console.print(Panel("Groq built-in browser_search is available for web and current-info prompts.", title="Web Search", border_style="cyan"))
            continue
        if prompt == "/web off":
            runner.web_search_enabled = False
            console.print(Panel("Groq built-in browser_search is disabled.", title="Web Search", border_style="dim"))
            continue
        if prompt == "/web status":
            color = "cyan" if runner.web_search_enabled else "dim"
            detail = "Browser search is available for web and current-info prompts." if runner.web_search_enabled else "Browser search is disabled."
            console.print(Panel(detail, title="Web Search", border_style=color))
            continue
        if prompt == "/plan on":
            runner.planner_enabled = True
            console.print(Panel("High-reasoning planner is enabled before execution.", title="Plan Mode", border_style="blue"))
            continue
        if prompt == "/plan off":
            runner.planner_enabled = False
            console.print(Panel("High-reasoning planner is disabled.", title="Plan Mode", border_style="dim"))
            continue
        if prompt == "/plan status":
            status = "enabled" if runner.planner_enabled else "disabled"
            details = (
                f"Planner is {status}.\n"
                f"planner_reasoning_effort={runner.planner_reasoning_effort}\n"
                f"executor_reasoning_effort={runner.executor_reasoning_effort}"
            )
            console.print(Panel(details, title="Plan Mode", border_style="blue" if runner.planner_enabled else "dim"))
            continue

        result = runner.run_task(prompt)
        render_task_result(result)


if __name__ == "__main__":
    main()
