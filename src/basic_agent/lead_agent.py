from __future__ import annotations
import asyncio, os, sys
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from basic_agent.pacing import Pacer, invoke_with_retry
from basic_agent.plan_tools import write_todos
from basic_agent.research import delegate_research, _USAGE, _track

load_dotenv()

LEAD_PROMPT = """You coordinate a research task.
1. Call write_todos with 3 to 5 sub-questions.
2. Send each sub-question to delegate_research. Independent ones may go together.
3. Mark each one done with write_todos.
4. Never answer a sub-question yourself.
5. Write the final answer only from the helpers' summaries, and cite them."""


async def main() -> None:
    text = " ".join(sys.argv[1:]).strip() or (
        "Compare three open-source agent frameworks for a student project."
    )
    model = ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0, max_tokens=512,
    )
    lead = create_agent(
        model,
        tools=[write_todos, delegate_research],
        system_prompt=LEAD_PROMPT,
    )

    pacer = Pacer()
    await pacer.acquire()
    result = await invoke_with_retry(
        lead,
        {"messages": [("user", text)]},
        {"recursion_limit": 20},
    )
    _track(result["messages"])

    print("=== final answer ===")
    print(result["messages"][-1].content)
    print("\n=== usage ===")
    print(f"in={_USAGE['in']:,}  out={_USAGE['out']:,}  calls={_USAGE['calls']}")


if __name__ == "__main__":
    asyncio.run(main())
