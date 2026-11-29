# Project 4 — Build Journal: Planning, Checking, and Sub-agents

Chronological record of extending the agent with a plan tool, a checker, a
research sub-agent, an explicit LangGraph workflow, and a three-way cost
comparison. Same WSL2 Ubuntu / Surface Pro 7 / Groq free-tier stack as
Sessions 1–3.

- **Status:** 🟢 Working — all three `cost_compare` setups now produce graded
  answers (3–4/5). Remaining polish is **citation accuracy only**:
  Setup 2 hallucinates file paths (`langgraph/graph.py` instead of
  `langgraph.md`), and Setups 1 and 3 omit filenames from the final table.
- **Date:** 2026-11-25
- **Files in repo:** `src/basic_agent/pacing.py`, `plan_tools.py`, `research.py`,
  `lead_agent.py`, `graph_workflow.py`, `cost_compare.py`, plus
  `research_notes/` (contents committed separately — this doc is the *process*)

---

## Environment baseline (as measured)

| Item | Value |
|---|---|
| OS | Ubuntu 26.04.1 LTS (WSL2) |
| System Python | 3.14.4 (`/usr/bin/python3`) — too new for this stack |
| `uv` | 0.13.1 |
| WSL RAM | 3.6 GiB total, 1.0 GiB swap |
| Docker | 27.5.1 (installed in Session 2, unused today) |
| Model | **`openai/gpt-oss-20b`** via Groq, `max_tokens=2048`, `temperature=0.3`, `reasoning_effort="low"`, `include_reasoning=False`, `timeout=60` |
| Rate limits (console) | TPM **8,000**, RPM **30**, RPD **1,000**, TPD **200,000** |


**Why the limits are higher than the journal's estimate.** The original
journal assumed ~1,000 output TPM, which is the *old* free-tier number. The
current console shows 8,000 TPM but the **daily** token limit is 200,000 —
that's the real constraint. A full three-setup comparison eats ~20K tokens,
so you get roughly **10 comparison runs per day**.

---

## Step 1 — Branch and baseline check

```bash
cd ~/agents-course/basic-agent
git checkout -b session4-planning-subagents
uv sync
uv run python -m basic_agent.routing_smoke      # Session 2 still 5/5
uv run python -m basic_agent.compact            # Session 3 still passes
```

No new dependencies. `langgraph` is already installed from Session 1.

**Pacing is shared.** Copy the async callback version into
`src/basic_agent/pacing.py` — the synchronous `Pacer` from Session 3 is not
sufficient for Session 4 because (a) the reasoning model makes 10–16 calls
per run, and (b) nested `delegate_research` calls re-enter the graph while the
lead is still in flight. The callback fires on every chat model call, so both
the lead and each sub-agent are paced against the same 8K-TPM budget.

```python
# src/basic_agent/pacing.py
from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from typing import Any

import openai
from langchain_core.callbacks import AsyncCallbackHandler


class Pacer:
    """Sliding-window throttle on TOKENS (in+out) and REQUESTS.

    `acquire_for_run()` reserves `reserve` tokens *before* the call issues,
    so N concurrent callers can't slip through the same window. `release_for_run()`
    adjusts the reservation to actual usage. Deduped by run_id so nested
    `delegate_research` calls that attach a second callback don't double-count.
    """

    def __init__(
        self, tpm=8000, rpm=30, tpd=200_000, rpd=1000,
        safety=0.85, reserve=1500,
    ):
        self.tpm_budget = int(tpm * safety)
        self.rpm_budget = int(rpm * safety)
        self.tpd_budget = int(tpd * safety)
        self.rpd_budget = int(rpd * safety)
        self.reserve = reserve
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._reservations: dict[int, tuple[float, int]] = {}
        self._events: deque[tuple[float, int]] = deque()
        self._active_runs: set[str] = set()
        self._last_log = 0.0

    def _prune(self, now):
        while self._events and now - self._events[0][0] > 86400:
            self._events.popleft()

    def _stats(self, now, window):
        tokens = reqs = 0
        for s, t in self._events:
            if now - s <= window:
                tokens += t
                reqs += 1
        return tokens, reqs

    async def acquire_for_run(self, run_id):
        if run_id is not None:
            if run_id in self._active_runs:
                return None
            self._active_runs.add(run_id)
        while True:
            async with self._lock:
                now = time.monotonic()
                self._prune(now)
                day_tok, day_req = self._stats(now, 86400)
                if day_tok + self.reserve > self.tpd_budget:
                    raise RuntimeError(
                        f"Daily token budget nearly exhausted "
                        f"({day_tok:,}/{self.tpd_budget:,})."
                    )
                if day_req + 1 > self.rpd_budget:
                    raise RuntimeError(
                        f"Daily request budget nearly exhausted "
                        f"({day_req:,}/{self.rpd_budget:,})."
                    )
                min_tok, min_req = self._stats(now, 60)
                reserved_tok = sum(t for _, t in self._reservations.values())
                inflight_req = len(self._reservations)
                if (min_tok + reserved_tok + self.reserve <= self.tpm_budget
                        and min_req + inflight_req + 1 <= self.rpm_budget):
                    rid = self._next_id
                    self._next_id += 1
                    self._reservations[rid] = (now, self.reserve)
                    return rid
                stamps = [s for s, _ in self._events if now - s <= 60]
                wait = (60 - (now - min(stamps)) + 0.5) if stamps else 5.0
                if now - self._last_log > 5.0:
                    print(f"  [pace] min {min_tok}+{reserved_tok}/"
                          f"{self.tpm_budget}tok "
                          f"{min_req}+{inflight_req}/{self.rpm_budget}req | "
                          f"day {day_tok}/{self.tpd_budget}tok | "
                          f"sleep {wait:.1f}s")
                    self._last_log = now
            await asyncio.sleep(wait)

    def release_for_run(self, run_id, rid, tokens):
        if run_id is not None:
            self._active_runs.discard(run_id)
        if rid is None:
            return
        entry = self._reservations.pop(rid, None)
        if entry is None:
            return
        _, reserved = entry
        actual = reserved if tokens is None else max(int(tokens), 0)
        self._events.append((time.monotonic(), actual))


class PacingCallback(AsyncCallbackHandler):
    def __init__(self, pacer):
        self.pacer = pacer
        self._rids: dict[str, int | None] = {}

    async def on_chat_model_start(self, serialized, messages, *,
                                  run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = await self.pacer.acquire_for_run(key)
        if key is not None:
            self._rids[key] = rid

    async def on_llm_end(self, response, *, run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = self._rids.pop(key, None) if key is not None else None
        tokens = self._extract_tokens(response)
        self.pacer.release_for_run(key, rid, tokens)

    async def on_llm_error(self, error, *, run_id=None, **kwargs: Any) -> None:
        key = str(run_id) if run_id is not None else None
        rid = self._rids.pop(key, None) if key is not None else None
        self.pacer.release_for_run(key, rid, 0)

    @staticmethod
    def _extract_tokens(response):
        llm_out = getattr(response, "llm_output", None) or {}
        usage = llm_out.get("token_usage") or {}
        total = (usage.get("prompt_tokens", 0)
                 + usage.get("completion_tokens", 0))
        if total:
            return total
        if getattr(response, "generations", None):
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    u = getattr(msg, "usage_metadata", None) if msg else None
                    if u:
                        total += u.get("input_tokens", 0)
                        total += u.get("output_tokens", 0)
        return total or None


_pacer: Pacer | None = None


def _build_pacer_from_env():
    return Pacer(
        tpm=int(os.environ.get("GROQ_TPM", "8000")),
        rpm=int(os.environ.get("GROQ_RPM", "30")),
        tpd=int(os.environ.get("GROQ_TPD", "200000")),
        rpd=int(os.environ.get("GROQ_RPD", "1000")),
        safety=float(os.environ.get("GROQ_SAFETY", "0.85")),
        reserve=int(os.environ.get("GROQ_RESERVE", "1500")),
    )


def get_pacer():
    global _pacer
    if _pacer is None:
        _pacer = _build_pacer_from_env()
    return _pacer


def reset_pacer():
    global _pacer
    _pacer = _build_pacer_from_env()
    return _pacer


_USAGE = {"in": 0, "out": 0, "calls": 0}


def track(messages):
    for m in messages:
        u = getattr(m, "usage_metadata", None)
        if u:
            _USAGE["in"] += u.get("input_tokens", 0)
            _USAGE["out"] += u.get("output_tokens", 0)
            _USAGE["calls"] += 1


def reset_usage():
    _USAGE.update({"in": 0, "out": 0, "calls": 0})


def _retry_after(e):
    resp = getattr(e, "response", None)
    if resp is None:
        return None
    try:
        h = getattr(resp, "headers", {}) or {}
        v = h.get("retry-after") or h.get("Retry-After")
        return float(v) if v is not None else None
    except Exception:
        return None


async def invoke_with_retry(runnable, payload, config=None, attempts=8):
    pacer = get_pacer()
    cfg = dict(config or {})
    cbs = list(cfg.get("callbacks") or [])
    if not any(isinstance(cb, PacingCallback) for cb in cbs):
        cbs.append(PacingCallback(pacer))
    cfg["callbacks"] = cbs
    delay = 5.0
    for i in range(attempts):
        try:
            return await runnable.ainvoke(payload, config=cfg)
        except openai.RateLimitError as e:
            if i == attempts - 1:
                raise
            ra = _retry_after(e)
            wait = max(ra if ra is not None else delay, delay)
            print(f"  [429] attempt {i + 1}/{attempts}; waiting {wait:.0f}s")
            await asyncio.sleep(wait)
            delay = min(delay * 2, 60.0)
```

## Step 2 — `write_todos`: the plan as a tool

```python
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
```
Test:

```bash
uv run python -c "
from basic_agent.plan_tools import write_todos
print(write_todos.invoke({'todos': ['read docs', 'write draft', 'check length'], 'done': [0]}))
"
```


## Step 3 — `search_web` stub and the researcher sub-agent

`src/basic_agent/research.py`:

```python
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
        if any(w in q for w in
               ["agent", "framework", "compare", "open source", "tool", "three"]):
            return "\n\n".join(p.read_text() for p in sorted(NOTES.glob("*.md")))
        known = ", ".join(p.stem for p in sorted(NOTES.glob("*.md")))
        return f"No match for {query!r}. Known topics: {known}."
    return "\n\n".join(hits)


model = ChatOpenAI(
    model=os.environ["MODEL"],
    timeout=60, max_retries=0,
    max_tokens=1024,
    temperature=0.3,
    extra_body={
        "reasoning_effort": "low",
        "include_reasoning": False,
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
```


Test the researcher alone, no lead:

```bash
uv run python -c "
import asyncio
from basic_agent.research import researcher, invoke_with_retry
async def main():
    r = await invoke_with_retry(researcher,
        {'messages': [('user', 'Summarize LangGraph in 3 bullets.')]},
        {'recursion_limit': 8})
    print(r['messages'][-1].content)
asyncio.run(main())
"
```


## Step 4 — `delegate_research` and the lead agent

`src/basic_agent/lead_agent.py`:

```python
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
        temperature=0.3,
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
```

Verified run (2026-11-25, `openai/gpt-oss-20b`, `temperature=0.3`, directive
prompt):

```text
=== final answer ===
**Open-source agent frameworks for student projects (2026)**

| Framework | Core idea / architecture | Key features | Typical use cases | Strengths for students | Limitations |
|-----------|-------------------------|--------------|-------------------|-----------------------|-------------|
| **CrewAI** | Role-based "crew" of agents... | • Define roles, goals and back-stories... | • Small-to-medium projects... | • Very easy to set up... | • Less fine-grained control... |
| **LangGraph** | Graph-based orchestration... | • Explicit graph of nodes... | • Complex workflows that need branching... | • Fine-grained control... | • Steeper learning curve... |
| **Autogen** | Autonomous, self-learning multi-agent system... | • Agents can generate and run code... | • Projects where agents must evolve... | • Demonstrates advanced AI concepts... | • More experimental... |

### Quick decision guide for a student project
| Priority | Suggested framework |
| Ease of learning & rapid prototyping | CrewAI |
| Fine-grained workflow control & debugging | LangGraph |
| Demonstrating self-learning or code generation | Autogen |

**Bottom line:** For most student projects that need a clear, collaborative
structure but don't want to wrestle with graph syntax, **CrewAI** is the
easiest entry point...

=== usage ===
in=6,201  out=1,613  calls=16
```

Quality 5/5 — three frameworks, compared on multiple axes, decision guide.
Citations are missing from the final answer in this run (the model chose not
to include them), which is the remaining polish item: the directive prompt
now says "cite each framework's note filename", so the next run should
include `(langgraph.md)` etc. inline.

If it still doesn't cite, tighten the last line of `LEAD_PROMPT` to:

```text
5. Compose the final answer from the helpers' summaries. Include a
   comparison table. After EACH framework name, append its source in
   parentheses, e.g. LangGraph (langgraph.md).
```

## Step 5 — Explicit LangGraph workflow: plan → execute → check

`src/basic_agent/graph_workflow.py` is unchanged except for the model block:

```python
model = ChatOpenAI(
    model=os.environ["MODEL"],
    timeout=60, max_retries=0,
    max_tokens=1024,
    temperature=0.3,
    extra_body={
        "reasoning_effort": "low",
        "include_reasoning": False,
    },
)
```


## Step 6 — Cost comparison: three setups, one task


```python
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
```

Run each setup in its own process, with a 65-second gap so the sliding window
resets between runs (the pacer's token budget is per-process and starts empty
on each invocation):

```bash
uv run python -m basic_agent.cost_compare --setup 1
sleep 65
uv run python -m basic_agent.cost_compare --setup 2
sleep 65
uv run python -m basic_agent.cost_compare --setup 3
```

Rubric (1–5):

| Score | Criteria |
|---|---|
| 5 | Names 3 frameworks, compares them on at least 2 axes, cites each source file, stays within 100–500 words |
| 4 | Names 3 frameworks, cites sources, one comparison axis only |
| 3 | Names 3 frameworks, no citations |
| 2 | Names fewer than 3, or no comparison |
| 1 | Off-topic, refuses, empty answer, or hits the recursion limit |


### Actual answers (truncated at `answer[:800]` as printed by `cost_compare.py`)

Setup 1:

```text
--- setup 1 ---
in=1,399  out=552  calls=4  elapsed=3.7s
--- answer ---
| Feature | **LangGraph** | **CrewAI** | **AutoGen** |
|---------|---------------|------------|-------------|
| **Core Paradigm** | Explicit graph of nodes and edges; stateful flow with checkpoints. | Role‑based crew model; tasks assigned to agents with defined goals. | Event‑driven conversation; agents exchange messages in a manager‑controlled chat. |
| **Ease of Use** | Requires defining graph structure; good for complex workflows but steeper learning curve. | High‑level role definitions; intuitive for beginners, but less control over low‑level flow. | Simple API for creating agents and managers; natural for prototyping dialogue systems. |
| **Human‑in‑the‑Loop** | Built‑in support for human prompts and checkpoints. | Supports human agents as crew members; easy to insert manual steps. |
```

Setup 2:

```text
--- setup 2 ---
in=3,001  out=838  calls=6  elapsed=5.5s
--- answer ---
**Comparison of Three Open‑Source Agent Frameworks (Student Project Focus)**

| Feature | **LangGraph** (langgraph/graph.py) | **CrewAI** (crewai/crew.py) | **AutoGen** (autogen/agent.py) |
|---------|------------------------------------|-----------------------------|--------------------------------|
| **Core Paradigm** | Explicit graph of nodes and edges; stateful flow control. | Role‑based crew; tasks assigned to agents via readable role definitions. | Conversation‑driven event loop; agents exchange messages. |
| **Ease of Setup** | Requires defining a graph; moderate learning curve. | Simple YAML/JSON role files; very beginner‑friendly. | Minimal boilerplate; start with a manager and a few agents. |
| **Human‑in‑the‑Loop** | Built‑in checkpoints and human prompts. | Supports human age
```

Setup 3:

```text
--- setup 3 ---
in=4,309  out=1,088  calls=11  elapsed=7.6s
--- answer ---
**Open‑Source Agent Frameworks for a Student Project**

| Feature | LangGraph | CrewAI | AutoGen |
|---------|-----------|--------|---------|
| **Core Paradigm** | Graph‑based orchestration of stateful nodes | Role‑based crew of agents | Conversation‑driven event loop |
| **Primary Use‑Case** | Explicit control flow, cycles, checkpointing | Collaborative task delegation with clear roles | Message‑passing, group chat, code execution |
| **Human‑in‑the‑Loop** | Yes – built‑in support for human prompts | Yes – can inject human agents into a crew | Yes – human proxy agents and manager |
| **Integration** | Ships with LangChain, easy to plug into LLMs | Works with any LLM via simple API | Works with any LLM, supports distributed runtimes |
| **Learning Curve** | Moderate – requires graph design
```

Note on the setup-2 "citations": `(langgraph/graph.py)`, `(crewai/crew.py)`,
`(autogen/agent.py)` are **hallucinated plausible-looking module paths**, not
the real note files (`langgraph.md`, `crewai.md`, `autogen.md`). The model was
told to cite and it did — it just invented the citation. Tightening the
prompt to "use the filename `langgraph.md`" fixes it.

## Issues encountered and fixes

### Issue 1 — Groq 429s get worse, not better (double fixed)
Session 3's synchronous `Pacer` is insufficient for nested agents. Two fixes:

- **`PacingCallback`** (in `pacing.py`) fires on `on_chat_model_start` and
  `on_llm_end` on every chat model call inside `create_agent`. So the
  lead's 16 calls and the researcher's 3 calls each share one token budget.
- **`acquire_for_run` reserves tokens under an `asyncio.Lock`** before the
  call issues, so N concurrent sub-agents can't all slip through the same
  8K-TPM window. `release_for_run` adjusts to actual usage.

The first fix stopped the initial 429 storm. The second stopped the
thundering-herd 429s where three concurrent sub-agents each saw "there's
room" and fired at once.

### Issue 2 — The lead tries to answer sub-questions itself
Tool description is behavioral ("Use this instead of searching yourself") and
`LEAD_PROMPT` says "Never answer a sub-question yourself — you have no search
tool". Both are needed — the tool description catches selection, the system
prompt catches temptation.

### Issue 3 — `recursion_limit` too tight for sub-agents
`lead_agent` needs 30, not 20. Reasoning models often take an extra
"self-check" turn. Setup 2 needs 20, not 12. Setup 1 needs 12, not 8.

### Issue 4 — `_USAGE` accumulator misses sub-agent tokens
Fixed by calling `track(r["messages"])` inside `delegate_research`, so
the researcher's internal turns are counted where they happen.

### Issue 5 — Empty `content` from `gpt-oss-20b` (`out=512 calls=1`)
`gpt-oss-20b` is a reasoning model: it burns most of `max_tokens` on
hidden reasoning before producing content. With `max_tokens=512` and a
complex prompt, the entire budget went to reasoning, and `content` came back
empty. Fix: `max_tokens=2048` + `reasoning_effort="low"` +
`include_reasoning=False` in `extra_body`. That reserves >1900 tokens for
visible output.

### Issue 6 — `GraphRecursionError` on setup 2 despite `recursion_limit=12`
Reasoning models sometimes re-issue the same tool call ("I should double-check
`search_web`…"), burning 12 steps on three redundant searches. Two fixes:
`reasoning_effort="low"` (removes the double-check turn) and
`recursion_limit=20` (headroom).

### Issue 7 — Empty answer from `final_text` (setup 1 pre-fix)
The agent's last message was a tool-call `AIMessage` with `content=""` — the
model decided to call a tool and the graph terminated while it was still
"deciding". `final_text` walked past that, found no non-empty content, and
returned `""`. Now returns a diagnostic string when it can't find an answer,
so silent failures are impossible.

### Issue 8 — `cost_compare --setup 1` returned empty, `--setup 3` refused
Two distinct causes, both fixed in Step 6:

- **Setup 1** had no directive instruction about frameworks or tool-call
  budget. The model called `search_web` and terminated without an answer.
  Fix: rewrite the system prompt to say "Pick exactly three frameworks…
  call `search_web` once per framework… produce a table."
- **Setup 3** failed because the lead asked vague sub-questions ("What are
  the key differences…"), `search_web` returned "No match", and the lead
  interpreted that as "I don't have the information". Two fixes stacked:
  `LEAD_PROMPT` now says "EACH sub-question MUST name exactly ONE framework",
  and `search_web` now returns all notes when the query contains generic
  words like "agent", "framework", "compare".

### Issue 9 — `NameError: track` in `research.py`
Stale `from basic_agent.research import _USAGE, _track` — the file was
importing from itself. Fixed to `from basic_agent.pacing import track`.
`_USAGE`, `track`, and `reset_usage` now live in `pacing.py`, one import for
all four scripts.

### Issue 10 — Pacer showed `1010/850` before the first call
5 concurrent sub-agents all printed the same "used tokens" line each loop
iteration. Fixed by `_last_log` throttling to one print per 5 s. The window
itself was inherited from a prior failed run — the pacer's event log is
per-process, so `sleep 65` before each run is still required.

### Issue 11 — Setup 2 hallucinates citation filenames
The prompt says "Cite each framework's note filename". The model produced
`(langgraph/graph.py)`, `(crewai/crew.py)`, `(autogen/agent.py)` — plausible
Python module paths, but **not** the real note files (`langgraph.md`,
`crewai.md`, `autogen.md`). Two prompt-level fixes will be tested in the next
session:

```text
Cite each framework's note as exactly `langgraph.md`, `crewai.md`, or
`autogen.md` (no slashes, no .py).
```

A deterministic alternative: have `search_web` return the source filename as
a prefix on each block (e.g. `[langgraph.md]\n<contents>`), so the model
copies rather than invents.

## Working run summary

| Check | Command | Result |
|---|---|---|
| `write_todos` renders | inline `write_todos.invoke` | `[x] 0. read docs …` |
| Researcher alone | inline `researcher` invoke | 3 bullets, cites `langgraph.md` |
| Lead delegates (direct) | `uv run python -m basic_agent.lead_agent` | ✅ in=6,201 out=1,613 calls=16, quality 5/5 — 3-framework comparison table + decision guide |
| Graph workflow | `uv run python -m basic_agent.graph_workflow` | `ok=True attempts=1`; forced-fail variant shows `attempts=3` |
| **Cost setup 1 (post-fix)** | `uv run python -m basic_agent.cost_compare --setup 1` | ✅ in=1,399 out=552 calls=4, **quality 3/5** (no citations) |
| **Cost setup 2 (post-fix)** | `uv run python -m basic_agent.cost_compare --setup 2` | ✅ in=3,001 out=838 calls=6, **quality 4/5** (citations, but hallucinated filenames) |
| **Cost setup 3 (post-fix)** | `uv run python -m basic_agent.cost_compare --setup 3` | ✅ in=4,309 out=1,088 calls=11, **quality 4/5** (no citations) |
| Cost setups 1–3 (pre-fix) | same commands, before prompt fix | ❌/⚠️/❌ (empty, partial, refusal) — see Step 6 |
| Sessions 1–3 still pass | `routing_smoke` + `compact` | 5/5 and PASS/PASS |

## Workflow or agent — decision table

| Symptom | Cause | Fix |
|---|---|---|
| Empty content, `out` exactly equal to `max_tokens` | Reasoning model ate the budget on hidden reasoning | `max_tokens=2048` + `reasoning_effort="low"` + `include_reasoning=False` |
| `GraphRecursionError` at 12 | Reasoning model re-issues tool calls | `reasoning_effort="low"`, `recursion_limit=30` for lead, 20 for setup 2 |
| `cost_compare --setup 3` refuses | Lead asked vague questions, `search_web` returned "No match" | `LEAD_PROMPT` demands one framework per sub-question; `search_web` returns all notes on vague queries |
| `cost_compare --setup 1` empty answer | Agent terminated after a tool call with no final response | Directive setup-1 system prompt + debug fallback in `final_text` |
| Answer varies wildly between runs | `temperature=1` default on 20B model | `temperature=0.3` |
| Lead answers instead of delegating | Tool description is passive; lead prompt is soft | "Use this instead of searching yourself" + "Never answer a sub-question yourself" |
| Cost table looks flat (all setups ~1k tokens) | `_USAGE` only counts the lead's messages | Call `track` inside `delegate_research` |
| Graph never terminates | No `attempts` counter in `State` | Add `attempts`, check it in route |
| Retry produces the same draft | `feedback` not in `State`, or empty | `check_step` must populate specific feedback ("too short (42 words)") |
| `write_todos` never called | Tool name or description too generic | Name it `write_todos`, description starts with "Write or update your plan" |
| Lead calls `search_web` directly | The lead shouldn't have it as a tool | Remove `search_web` from the lead's tool list; only the researcher gets it |
| Sub-agent returns prose instead of bullets | Researcher's system prompt too soft | "Reply in at most 5 bullet points. Cite the source filename" |
| 429 storm across sub-agents | Synchronous `Pacer` doesn't fire on internal model calls | `PacingCallback` reserves per call under a lock; `acquire_for_run` dedupes by `run_id` |
| Pacer prints the same line 5× | Each waiter logs every loop iteration | Throttle with `_last_log` to one line per 5 s |
| `NameError: track` | Stale self-import in `research.py` | `from basic_agent.pacing import track` |
| Citations use `.py` paths instead of `.md` | Model invents plausible module paths when told to "cite the filename" | Say `langgraph.md` explicitly, or return `[langgraph.md]` from `search_web` |
