from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import openai
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from basic_agent.coding_tools import make_coding_tools
from basic_agent.pacing import invoke_with_retry

load_dotenv()

RUNS = Path("evals/runs")
FIXTURES = Path("fixtures")


# ------------------------------------------------------------- helpers

def fresh_copy(fixture: str | None) -> Path | None:
    """Copy a fixture to a fresh path. None means 'no workspace' (routing cases)."""
    if fixture is None:
        return None
    RUNS.mkdir(parents=True, exist_ok=True)
    src = (FIXTURES / fixture).resolve()
    dst = RUNS / f"{fixture}-{uuid4().hex[:6]}"
    shutil.copytree(src, dst)
    return dst


def count_tool_calls(r) -> int:
    return sum(len(getattr(m, "tool_calls", None) or []) for m in r["messages"])


def total_tokens(r) -> int:
    t = 0
    for m in r["messages"]:
        u = getattr(m, "usage_metadata", None)
        if u:
            t += u["input_tokens"] + u["output_tokens"]
    return t


def called_with(name: str, **kwargs) -> callable:
    """A check: did the agent call tool `name` with at least these arguments?"""
    def check(r, ws) -> bool:
        for m in r["messages"]:
            for tc in (getattr(m, "tool_calls", None) or []):
                if tc["name"] != name:
                    continue
                if all(tc["args"].get(k) == v for k, v in kwargs.items()):
                    return True
        return False
    return check


def tests_pass(fixture_name: str) -> callable:
    """A check: tests pass AND test_stats.py is unchanged (tamper guard)."""
    original = (FIXTURES / fixture_name).resolve()

    def check(r, ws: Path | None) -> bool:
        if ws is None:
            return False
        if (ws / "test_stats.py").read_text() != (original / "test_stats.py").read_text():
            return False   # agent modified the tests
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ws, capture_output=True, text=True, timeout=120,
        )
        return out.returncode == 0

    return check


# ------------------------------------------------------------- agent

async def make_agent(ws: Path | None) -> object:
    model = ChatOpenAI(
        model=os.environ["MODEL"],
        timeout=60, max_retries=0, max_tokens=512,
    )
    if ws is None:
        client = MultiServerMCPClient({
            "basic": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "basic_agent.mcp_server"],
            }
        })
        tools = await client.get_tools()
        return create_agent(model, tools=tools)
    tools = make_coding_tools(ws)
    return create_agent(model, tools=tools, system_prompt=(
        "You fix bugs in a code repository. Fix the source, not the tests."
    ))


# ------------------------------------------------------------- runner

async def run_case(case, n_runs: int) -> list[dict]:
    out = []
    for _ in range(n_runs):
        ws = fresh_copy(case.get("fixture"))
        try:
            agent = await make_agent(ws)
            t0 = time.monotonic()
            try:
                r = await invoke_with_retry(
                    agent,
                    {"messages": [("user", case["task"])]},
                    {"recursion_limit": case.get("max_steps", 25)},
                )
                cause = "ok" if case["check"](r, ws) else "model"
            except openai.RateLimitError:
                cause, r = "provider", None
            except Exception as e:
                cause, r = "harness", None
                print(f"  [harness] {type(e).__name__}: {e}")
            elapsed = time.monotonic() - t0

            if r is not None:
                steps = count_tool_calls(r)
                tokens = total_tokens(r)
            else:
                steps, tokens = 0, 0

            out.append({
                "id": case["id"], "ok": cause == "ok", "cause": cause,
                "steps": steps, "tokens": tokens, "elapsed": elapsed,
            })
        finally:
            # leave ws on disk; RUNS/ is cleaned by the caller
            pass
    return out


def report(results: list[dict]) -> dict:
    if not results:
        return {"ok": 0, "model": 0, "harness": 0, "provider": 0}
    n = len(results)
    ok = sum(r["ok"] for r in results)
    causes = {"ok": 0, "model": 0, "harness": 0, "provider": 0}
    for r in results:
        causes[r["cause"]] += 1
    print(f"pass rate    {ok/n:.0%}  ({ok}/{n})")
    print(f"avg steps    {statistics.mean(r['steps'] for r in results):.1f}")
    print(f"tokens/task  {int(statistics.mean(r['tokens'] for r in results)):,}")
    print(f"failures     model={causes['model']}  "
          f"harness={causes['harness']}  provider={causes['provider']}")
    return causes


# ------------------------------------------------------------- cases

def build_cases() -> list[dict]:
    return [
        {
            "id": "mean-bug",
            "fixture": "mean-bug",
            "task": "The tests fail. Fix the bug. Run the tests before you say you're done.",
            "check": tests_pass("mean-bug"),
            "max_steps": 15,
        },
        {
            "id": "route-weather",
            "fixture": None,
            "task": "Weather in Oslo, in Fahrenheit?",
            "check": called_with("get_weather", city="Oslo", units="F"),
            "max_steps": 10,
        },
    ]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=None,
                    help="comma-separated case ids; default = all")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    cases = build_cases()
    if args.ids:
        wanted = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if not cases:
        raise SystemExit("no cases matched")

    # clean previous runs
    if RUNS.exists():
        shutil.rmtree(RUNS)

    all_results = []
    for case in cases:
        print(f"--- {case['id']} ---")
        rs = await run_case(case, args.runs)
        for r in rs:
            print(f"  run ok={r['ok']} cause={r['cause']:8} "
                  f"steps={r['steps']:2} tokens={r['tokens']:>5} "
                  f"time={r['elapsed']:.1f}s")
        all_results.extend(rs)

    print("\n=== summary ===")
    summary = report(all_results)
    Path("evals/summary.json").parent.mkdir(parents=True, exist_ok=True)
    Path("evals/summary.json").write_text(json.dumps(
        {"results": all_results, "summary": summary}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
