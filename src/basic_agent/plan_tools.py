from __future__ import annotations
from langchain_core.tools import tool


@tool
def write_todos(todos: list[str], done: list[int] | None = None) -> str:
    """Write or update your plan. Call it first, and again after each step.
    todos: the full list of steps. done: 0-based indices already finished."""
    done = done or []
    lines = [
        f"[{'x' if i in done else ' '}] {i}. {t}"
        for i, t in enumerate(todos)
    ]
    return "Current plan:\n" + "\n".join(lines)
