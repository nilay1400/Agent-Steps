from __future__ import annotations

import argparse
import asyncio
import os
import time

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from basic_agent.pacing import (
    invoke_with_retry, reset_pacer, reset_usage, track, _USAGE,
)
from basic_agent.plan_tools import write_todos
from basic_agent.research import delegate_research, search_web, final_text
from basic_agent.lead_agent import LEAD_PROMPT

load_dotenv()


def _make_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0,
        max_tokens=2048,
        temperature=0.3,
        extra_body={
            "reasoning_effort": "low",
            "include_reasoning": False,
        },
    )


async def run_setup(setup: int, task: str) -> dict:
    reset_pacer()
    reset_usage()
    model = _make_model()

    if setup == 1:
        agent = create_agent(
            model, tools=[search_web],
            system_prompt=(
                "Answer the task directly. Pick exactly three frameworks "
                "from: langgraph, crewai, autogen, smolagents, openai-agents-sdk. "
                "Call search_web once per framework. Produce a 100–300 word "
                "comparison table. Cite each framework's note filename. "
                "No planning, no extra tool calls."
            ),
        )
        limit = 12
    elif setup == 2:
        agent = create_agent(
            model, tools=[write_todos, search_web],
            system_prompt=(
                "First call write_todos with exactly 3 steps. Then for each of "
                "langgraph, crewai, autogen call search_web once. Compose a "
                "100–300 word comparison table citing filenames. "
                "Stop after 8 tool calls."
            ),
        )
        limit = 20
    elif setup == 3:
        agent = create_agent(
            model, tools=[write_todos, delegate_research],
            system_prompt=LEAD_PROMPT,
        )
        limit = 30
    else:
        raise SystemExit("setup must be 1, 2, or 3")

    t0 = time.monotonic()
    result = await invoke_with_retry(
        agent,
        {"messages": [("user", task)]},
        {"recursion_limit": limit},
    )
    elapsed = time.monotonic() - t0
    track(result["messages"])
    return {
        "setup": setup,
        "answer": final_text(result["messages"]),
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
