from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from basic_agent.pacing import (
    invoke_with_retry, reset_pacer, reset_usage, track, _USAGE,
)
from basic_agent.plan_tools import write_todos
from basic_agent.research import delegate_research, final_text

load_dotenv()

LEAD_PROMPT = """You coordinate a research task.
1. Your FIRST action MUST be write_todos with exactly 3 sub-questions.
2. EACH sub-question MUST name exactly ONE framework from this list:
   langgraph, crewai, autogen, smolagents, openai-agents-sdk.
   Example: "Summarize LangGraph in 3 bullets."
3. Send each sub-question to delegate_research, one per call.
4. Never answer a sub-question yourself — you have no search tool.
5. Compose the final answer from the helpers' summaries.
   Include a comparison table and cite each framework's note filename."""


async def main() -> None:
    text = " ".join(sys.argv[1:]).strip() or (
        "Compare three open-source agent frameworks for a student project."
    )
    reset_pacer()
    reset_usage()

    model = ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0,
        max_tokens=2048,
        extra_body={
            "reasoning_effort": "low",
            "include_reasoning": False,
        },
    )
    lead = create_agent(
        model,
        tools=[write_todos, delegate_research],
        system_prompt=LEAD_PROMPT,
    )

    result = await invoke_with_retry(
        lead,
        {"messages": [("user", text)]},
        {"recursion_limit": 30},
    )
    track(result["messages"])

    print("=== final answer ===")
    print(final_text(result["messages"]))
    print("\n=== usage ===")
    print(f"in={_USAGE['in']:,}  out={_USAGE['out']:,}  calls={_USAGE['calls']}")


if __name__ == "__main__":
    asyncio.run(main())
