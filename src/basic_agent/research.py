from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from basic_agent.pacing import invoke_with_retry

load_dotenv()

# ---------------------------------------------------------------- corpus

NOTES = Path("research_notes")


# ---------------------------------------------------------------- usage

# Shared token accumulator. The lead's own messages and the sub-agent's
# messages are both tracked, but each exactly once: the lead sees the
# researcher's output as a ToolMessage (no usage_metadata), so there is
# no double counting.
_USAGE = {"in": 0, "out": 0, "calls": 0}


def _track(messages) -> None:
    """Add the token usage of one agent run to the shared accumulator."""
    for m in messages:
        u = getattr(m, "usage_metadata", None)
        if u:
            _USAGE["in"] += u["input_tokens"]
            _USAGE["out"] += u["output_tokens"]
            _USAGE["calls"] += 1


def reset_usage() -> None:
    """Zero the accumulator. Call at the start of each cost-comparison run."""
    _USAGE.update({"in": 0, "out": 0, "calls": 0})


# ---------------------------------------------------------------- tool

@tool
def search_web(query: str) -> str:
    """Search the class research notes. Query with a framework name
    (langgraph, crewai, autogen, smolagents, openai-agents-sdk)."""
    q = query.lower().strip()
    hits = []
    for path in NOTES.glob("*.md"):
        key = path.stem.lower().replace("-", " ")
        if key in q or path.stem in q:
            hits.append(path.read_text())
    if not hits:
        known = ", ".join(p.stem for p in NOTES.glob("*.md"))
        return f"No match for {query!r}. Known topics: {known}"
    return "\n\n".join(hits)


# ---------------------------------------------------------------- model

model = ChatOpenAI(
    model=os.environ["MODEL"],
    timeout=60,
    max_retries=0,
    max_tokens=512,
)

RESEARCHER_PROMPT = (
    "Research ONE question using search_web. "
    "Reply in at most 5 bullet points. Cite the source filename for each point. "
    "Do not answer beyond what the notes say."
)

researcher = create_agent(
    model, tools=[search_web], system_prompt=RESEARCHER_PROMPT,
)


# ---------------------------------------------------------------- delegate

@tool
async def delegate_research(question: str) -> str:
    """Give ONE focused research question to a helper. Returns a short summary.
    Use this instead of searching yourself. Ask one question per call."""
    r = await invoke_with_retry(
        researcher,
        {"messages": [("user", question)]},
        {"recursion_limit": 8},
    )
    _track(r["messages"])
    return r["messages"][-1].content
