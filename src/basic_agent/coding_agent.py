from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from basic_agent.pacing import invoke_with_retry
from basic_agent.coding_tools import make_coding_tools

load_dotenv()

SYSTEM = (
    "You fix bugs in a code repository. "
    "Read the code and the tests. Run the tests to see the failure. "
    "Fix the source, not the tests. Run the tests again before you say you are done."
)


async def main() -> None:
    ws = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures/mean-bug").resolve()
    model = ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0, max_tokens=512,
    )
    tools = make_coding_tools(ws)
    agent = create_agent(model, tools=tools, system_prompt=SYSTEM)

    r = await invoke_with_retry(
        agent,
        {"messages": [("user", "The tests fail. Fix the bug. Run the tests before you say you're done.")]},
        {"recursion_limit": 15},
    )
    for m in r["messages"]:
        print(m)


if __name__ == "__main__":
    asyncio.run(main())
