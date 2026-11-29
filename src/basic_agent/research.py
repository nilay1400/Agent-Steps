from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from basic_agent.pacing import invoke_with_retry, track

load_dotenv()

NOTES = Path("research_notes")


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
        # Vague query ("compare agent frameworks") — return all notes.
        if any(w in q for w in
               ["agent", "framework", "compare", "open source", "tool", "three"]):
            return "\n\n".join(p.read_text() for p in sorted(NOTES.glob("*.md")))
        known = ", ".join(p.stem for p in sorted(NOTES.glob("*.md")))
        return f"No match for {query!r}. Known topics: {known}. "
    return "\n\n".join(hits)


# --- reasoning models: give them headroom, but keep reasoning short ---
model = ChatOpenAI(
    model=os.environ["MODEL"],
    timeout=60, max_retries=0,
    max_tokens=1024,                 # was 512; reasoning needs room
    temperature=0.3,
    extra_body={
        "reasoning_effort": "low",   # Groq gpt-oss: "low"|"medium"|"high"
        "include_reasoning": False,  # don't send reasoning in the response
    },
)

RESEARCHER_PROMPT = (
    "Research ONE question using search_web. "
    "Reply in at most 5 bullet points. Cite the source filename for each point. "
    "Do not answer beyond what the notes say. "
    "Make exactly one search_web call, then write the bullets."
)

researcher = create_agent(
    model, tools=[search_web], system_prompt=RESEARCHER_PROMPT,
)


@tool
async def delegate_research(question: str) -> str:
    """Give ONE focused research question to a helper. Returns a short summary.
    Use this instead of searching yourself. Ask one question per call."""
    r = await invoke_with_retry(
        researcher,
        {"messages": [("user", question)]},
        {"recursion_limit": 10},
    )
    track(r["messages"])
    return final_text(r["messages"])


def final_text(messages) -> str:
    for m in reversed(messages):
        c = getattr(m, "content", None)
        if isinstance(c, str) and c.strip():
            return c
        if isinstance(c, list):
            text = "".join(
                (p.get("text", "") if isinstance(p, dict) else "")
                for p in c
            )
            if text.strip():
                return text
    last = messages[-1] if messages else None
    return (f"(no answer; last message type={type(last).__name__} "
            f"content={getattr(last, 'content', None)!r})")
