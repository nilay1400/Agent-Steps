from __future__ import annotations
import argparse, asyncio, os, sys, time
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from basic_agent.pacing import Pacer, invoke_with_retry
from basic_agent.plan_tools import write_todos
from basic_agent.research import delegate_research, search_web
from basic_agent.lead_agent import LEAD_PROMPT

load_dotenv()

_USAGE = {"in": 0, "out": 0, "calls": 0}


def _track(messages) -> None:
    for m in messages:
        u = getattr(m, "usage_metadata", None)
        if u:
            _USAGE["in"] += u["input_tokens"]
            _USAGE["out"] += u["output_tokens"]
            _USAGE["calls"] += 1


def _make_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0, max_tokens=512,
    )


async def run_setup(setup: int, task: str) -> dict:
    _USAGE.update({"in": 0, "out": 0, "calls": 0})
    model = _make_model()
    pacer = Pacer()

    if setup == 1:
        agent = create_agent(
            model, tools=[search_web],
            system_prompt="Answer the task directly. Do not plan. Cite notes.",
        )
        limit = 8
    elif setup == 2:
        agent = create_agent(
            model, tools=[write_todos, search_web],
            system_prompt="Plan with write_todos. Research with search_web. Cite.",
        )
        limit = 12
    elif setup == 3:
        agent = create_agent(
            model, tools=[write_todos, delegate_research],
            system_prompt=LEAD_PROMPT,
        )
        limit = 20
    else:
        raise SystemExit("setup must be 1, 2, or 3")

    t0 = time.monotonic()
    await pacer.acquire()
    result = await invoke_with_retry(
        agent,
        {"messages": [("user", task)]},
        {"recursion_limit": limit},
    )
    elapsed = time.monotonic() - t0
    _track(result["messages"])
    return {
        "setup": setup,
        "answer": result["messages"][-1].content,
        "in": _USAGE["in"], "out": _USAGE["out"],
        "calls": _USAGE["calls"], "elapsed": elapsed,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--task", default=(
        "Compare three open-source agent frameworks for a student project."
    ))
    args = ap.parse_args()

    r = await run_setup(args.setup, args.task)
    print(f"--- setup {r['setup']} ---")
    print(f"in={r['in']:,}  out={r['out']:,}  calls={r['calls']}  "
          f"elapsed={r['elapsed']:.1f}s")
    print("--- answer ---")
    print(r["answer"][:800])


if __name__ == "__main__":
    asyncio.run(main())
