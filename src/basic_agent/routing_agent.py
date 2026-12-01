from __future__ import annotations

import asyncio, os, sys
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

load_dotenv()


async def _build():
    model = ChatOpenAI(
        model=os.environ["MODEL"], timeout=60, max_retries=0, max_tokens=512,
    )
    client = MultiServerMCPClient({
        "basic": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "basic_agent.mcp_server"],
        }
    })
    tools = await client.get_tools()
    return create_agent(model, tools=tools)


routing_agent = asyncio.get_event_loop().run_until_complete(_build()) \
    if __name__ != "__main__" else None
