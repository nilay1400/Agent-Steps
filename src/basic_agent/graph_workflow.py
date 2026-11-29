from __future__ import annotations
import asyncio, os, sys
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

FRAMEWORKS = ["langgraph", "crewai", "autogen", "smolagents", "openai agents sdk"]
TASK = "Compare three open-source agent frameworks for a student project."


class State(TypedDict):
    task: str
    plan: str
    draft: str
    feedback: str
    ok: bool
    attempts: int


model = ChatOpenAI(
    model=os.environ["MODEL"],
    timeout=60, max_retries=0, max_tokens=512,
)


async def plan_step(state: State) -> dict:
    r = await model.ainvoke([
        ("system", "List 3-5 concrete steps to answer the task. One per line. No preamble."),
        ("user", state["task"]),
    ])
    return {"plan": r.content, "attempts": 0, "feedback": "", "ok": False}


async def execute_step(state: State) -> dict:
    prompt = state["task"]
    if state["plan"]:
        prompt += f"\n\nPlan:\n{state['plan']}"
    if state["feedback"]:
        prompt += f"\n\nPrevious attempt failed:\n{state['feedback']}\nFix these issues."
    r = await model.ainvoke([
        ("system", "Answer the task in 100 to 500 words. Name three frameworks explicitly."),
        ("user", prompt),
    ])
    return {"draft": r.content, "attempts": state["attempts"] + 1}


def check_step(state: State) -> dict:
    """Deterministic checker: the model cannot talk its way past this."""
    draft = state["draft"]
    words = len(draft.split())
    mentioned = sum(1 for fw in FRAMEWORKS if fw in draft.lower())
    reasons = []
    if words < 100:
        reasons.append(f"too short ({words} words)")
    if words > 500:
        reasons.append(f"too long ({words} words)")
    if mentioned < 3:
        reasons.append(f"named {mentioned} frameworks, need 3")
    ok = not reasons
    return {"ok": ok, "feedback": "Failed: " + "; ".join(reasons) if reasons else ""}


def route(state: State) -> str:
    if state["ok"] or state["attempts"] >= 3:
        return END
    return "execute"


g = StateGraph(State)
g.add_node("plan", plan_step)
g.add_node("execute", execute_step)
g.add_node("check", check_step)
g.add_edge(START, "plan")
g.add_edge("plan", "execute")
g.add_edge("execute", "check")
g.add_conditional_edges("check", route)
app = g.compile()


async def main() -> None:
    result = await app.ainvoke({
        "task": TASK, "plan": "", "draft": "", "feedback": "",
        "ok": False, "attempts": 0,
    })
    print(f"ok={result['ok']}  attempts={result['attempts']}")
    print("--- draft ---")
    print(result["draft"][:600])
    if result["feedback"]:
        print("--- feedback ---")
        print(result["feedback"])


if __name__ == "__main__":
    asyncio.run(main())
