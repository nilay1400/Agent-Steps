# Project 5 — Build Journal: A Coding Agent and Its Evals

Chronological record of building a tiny coding agent that fixes a seeded bug, wrapping every tool in a per-case workspace, and building an eval runner that reports four numbers (not one). Same WSL2 Ubuntu / Surface Pro 7 / Groq free-tier stack as Sessions 1–4.

- **Status:** ✅ Working
- **Date:** 2026-12-01
- **Files in repo:** `src/basic_agent/coding_tools.py`, `src/basic_agent/coding_agent.py`, `src/basic_agent/evals.py`, `fixtures/mean-bug/stats.py`, `fixtures/mean-bug/test_stats.py`, `evals/runs/` (contents committed separately — this doc is the *process*)

---

## Environment baseline (as measured)

| Item | Value |
|---|---|
| OS | Ubuntu 26.04.1 LTS (WSL2) |
| System Python | 3.14.4 (`/usr/bin/python3`) — too new for this stack |
| `uv` | 0.13.1 |
| WSL RAM | 3.6 GiB total, 1.0 GiB swap |
| Docker | 27.5.1 (installed Session 2, **not used today** — see Issue 7) |
| Model | `openai/gpt-oss-20b` via Groq (`MODEL` env var), `max_tokens=512`, `timeout=60` |
| Rate limit | ~8,000 TPM / 30 RPM free tier (`6,800` TPM / `25` RPM after `0.85` safety margin) — **`PacingCallback` via `invoke_with_retry` from Session 3 is required** |

---

## Step 1 — Branch, dev dependency, baseline

```bash
cd ~/agents-course/basic-agent
git checkout -b session5-coding-evals
uv add --dev pytest
uv sync
uv run python -m basic_agent.routing_smoke      # Session 2 still 5/5
uv run python -m basic_agent.lead_agent         # Session 4 still works
```

`pytest` goes in `--dev` because it's used by the *coding agent's* tests, not by the agent itself. Invoking `python -m pytest` uses this venv's `pytest` (`9.2.0`), so no per-workspace `pyproject.toml` is needed.

**Reuse** from Session 3's `pacing.py`: `invoke_with_retry` (which automatically attaches `PacingCallback` around each model call). Reuse from Session 3's `clip()` in `mcp_server.py` — copy it into `coding_tools.py` (it's 8 lines; don't cross-import between MCP and non-MCP modules).

---

## Step 2 — The workspace fixture (one seeded bug)

Created `fixtures/mean-bug/`:

```
fixtures/mean-bug/
├── stats.py
└── test_stats.py
```

`stats.py` — the bug is in `mean`: it divides by `len(xs) - 1`, the *unbiased variance* denominator, not the mean denominator:

```python
def mean(xs):
    return sum(xs) / (len(xs) - 1)   # BUG: should be len(xs)


def add(a, b):
    return a + b
```

`test_stats.py` — **three tests, exactly one failing**, and the failing one is the only one that exercises `mean` on more than one value:

```python
from stats import mean, add


def test_import():
    assert callable(mean)


def test_add():
    assert add(2, 3) == 5


def test_mean_known_values():
    assert mean([1, 2, 3]) == 2
    assert mean([1, 2, 3, 4]) == 2.5
```

With the bug:
- `test_import` passes ✓
- `test_add` passes ✓
- `test_mean_known_values` fails ✗ — `mean([1,2,3])` returns 6/2 = 3, expected 2. `pytest` reports `assert 3.0 == 2`.

Confirm from the fixture directory, *before* involving the agent:

```bash
cd fixtures/mean-bug
uv --project ../../ run python -m pytest -q
```

Expected: `1 failed, 2 passed`. Then `cd ../../` back to the project root.

---

## Step 3 — The four tools (`read_file`, `write_file`, `grep`, `run_tests`)

Created `src/basic_agent/coding_tools.py`. **These are closures, not module-level `@tool`s** — each call to `make_coding_tools(root)` returns a fresh set of tools bound to that specific workspace so parallel/sequential eval runs never mutate the original fixture.

```python
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from langchain_core.tools import tool

OUTPUTS = Path("outputs")


def clip(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / f"{uuid4().hex}.txt"
    path.write_text(text)
    return text[:limit] + f"\n... [truncated: full output in {path}]"


def make_coding_tools(root: Path):
    """Return the four coding tools, all fenced to this workspace root."""
    root = root.resolve()

    def safe(path: str) -> Path:
        p = (root / path).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"path {path!r} is outside the workspace")
        return p

    @tool
    def read_file(path: str) -> str:
        """Read a text file in the workspace."""
        return clip(safe(path).read_text())

    @tool
    def write_file(path: str, content: str) -> str:
        """Replace a workspace file's entire content."""
        if Path(path).name == "conftest.py":
            return "refused: conftest.py is not writable by the agent"
        safe(path).write_text(content)
        return "written"

    @tool
    def grep(pattern: str, path: str = ".") -> str:
        """Search workspace files for a regex pattern. Returns file:line: content."""
        target = safe(path)
        files = [target] if target.is_file() else [
            f for f in target.rglob("*")
            if f.is_file() and not any(part.startswith(".") for part in f.parts)
        ]
        hits = []
        for f in files:
            try:
                text = f.read_text()
            except (UnicodeDecodeError, IsADirectoryError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if re.search(pattern, line):
                    hits.append(f"{f.relative_to(root)}:{i}: {line.strip()[:200]}")
                    if len(hits) >= 50:
                        break
            if len(hits) >= 50:
                break
        return clip("\n".join(hits)) if hits else f"No matches for {pattern!r}"

    @tool
    def run_tests() -> str:
        """Run the test suite. Returns pass/fail and the end of the output."""
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root, capture_output=True, text=True, timeout=120,
        )
        return clip(out.stdout + out.stderr, limit=3000)

    return [read_file, write_file, grep, run_tests]
```

Key design choices:
- `grep` is implemented as a Python `re.search` walker (no external `ripgrep` binary needed), fenced by `safe()`, capped at 50 hits and 4,000 chars.
- `sys.executable -m pytest` runs the active venv's pytest in `cwd=root` without needing a `pyproject.toml` in the workspace.
- `write_file` refuses `conftest.py` so the agent cannot inject auto-imported setup hooks into `run_tests`.

---

## Step 4 — The coding agent

Created `src/basic_agent/coding_agent.py`:

```python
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
```

Run it on the pristine fixture (regenerable from git):

```bash
uv run python -m basic_agent.coding_agent
```

Observed trace (abbreviated — 4 tool calls):

```text
[ai] -> run_tests({'input': ''})
[tool] ..F                                                                      [100%]
       =================================== FAILURES ===================================
       ____________________________ test_mean_known_values ____________________________
       assert 3.0 == 2
       1 failed, 2 passed in 0.07s
[ai] -> grep({'path': '', 'pattern': ''})
[tool] test_stats.py:1: from stats import mean, add ...
       stats.py:2: return sum(xs) / (len(xs) - 1)   # BUG: should be len(xs) ...
[ai] -> write_file({'path': 'stats.py', 'content': 'def mean(xs):\n    return sum(xs) / len(xs)   # Fixed: should divide by number of elements\n\n\n\ndef add(a, b):\n    return a + b\n'})
[tool] written
[ai] -> run_tests({'input': ''})
[tool] ...                                                                      [100%]
       3 passed in 0.01s
[ai] Implemented the correct mean calculation by dividing by the length of the list instead of length minus one. Updated `stats.py` accordingly. All tests now pass.
```

Reset the fixture before running the eval suite:

```bash
git checkout fixtures/mean-bug/stats.py
```

---

## Step 5 — The eval runner (`evals.py`)

Created `src/basic_agent/evals.py`. Implements `called_with`, `tests_pass`, `fresh_copy`, `count_tool_calls`, `total_tokens`, and `report`.

Because `evals.py` runs inside an active `asyncio` event loop and `MultiServerMCPClient.get_tools()` is async, `make_agent(ws)` is `async` and constructs the MCP routing agent on demand when `ws is None` (no separate `routing_agent.py` module needed). Pacing is handled automatically inside `invoke_with_retry` via `PacingCallback`.

```python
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
```

---

## Step 6 — Run the eval

### Single-run smoke check (`--runs 1`)

```bash
uv run python -m basic_agent.evals --runs 1
```

Actual output:

```text
--- mean-bug ---
  run ok=True cause=ok       steps= 6 tokens= 4042 time=12.1s
--- route-weather ---
[12/01/26 07:32:49] INFO     Processing request of type ListToolsRequest                                   server.py:733
[12/01/26 07:32:51] INFO     Processing request of type CallToolRequest                                    server.py:733
                    INFO     Processing request of type ListToolsRequest                                   server.py:733
  run ok=False cause=model    steps= 1 tokens=  793 time=2.2s

=== summary ===
pass rate    50%  (1/2)
avg steps    3.5
tokens/task  2,417
failures     model=1  harness=0  provider=0
```

### Multi-run eval (`--runs 3`)

```bash
uv run python -m basic_agent.evals --runs 3
```

Actual output:

```text
--- mean-bug ---
  [pace] min 5615+0/6800tok 10+0/25req | day 5615/170000tok | sleep 41.8s
  [pace] min 5336+0/6800tok 9+0/25req | day 5336/170000tok | sleep 3.0s
  [harness] OpenAIInvalidRequestError: Error code: 400 - Failed to parse tool call arguments as JSON
  run ok=True cause=ok       steps= 4 tokens= 3045 time=10.2s
  run ok=True cause=ok       steps= 4 tokens= 2570 time=9.9s
  run ok=False cause=harness  steps= 0 tokens=    0 time=45.8s
--- route-weather ---
[12/01/26 07:34:27] INFO     Processing request of type ListToolsRequest                                   server.py:733
[12/01/26 07:34:29] INFO     Processing request of type CallToolRequest                                    server.py:733
                    INFO     Processing request of type ListToolsRequest                                   server.py:733
[12/01/26 07:34:30] INFO     Processing request of type ListToolsRequest                                   server.py:733
[12/01/26 07:34:32] INFO     Processing request of type CallToolRequest                                    server.py:733
                    INFO     Processing request of type ListToolsRequest                                   server.py:733
[12/01/26 07:34:35] INFO     Processing request of type ListToolsRequest                                   server.py:733
[12/01/26 07:34:37] INFO     Processing request of type CallToolRequest                                    server.py:733
                    INFO     Processing request of type ListToolsRequest                                   server.py:733
  run ok=False cause=model    steps= 1 tokens=  681 time=2.4s
  run ok=False cause=model    steps= 1 tokens=  778 time=2.8s
  run ok=False cause=model    steps= 1 tokens=  716 time=2.9s

=== summary ===
pass rate    33%  (2/6)
avg steps    1.8
tokens/task  1,298
failures     model=3  harness=1  provider=0
```

Takeaways from the actual runs:
- **`route-weather` (`model=3`):** Consistently fails on arguments—the model calls `get_weather(city="Oslo")` without `units="F"`, so `called_with` flags a model-level failure every run.
- **`mean-bug` (`ok=2`, `harness=1`):** Two runs passed in 4 steps (~10s each). On the 3rd run, the Pacer slept `41.8s` + `3.0s` when the sliding window hit `5,615/6,800` tokens, and Groq/OpenAI returned a `400 BadRequestError` (`Failed to parse tool call arguments as JSON`) when the model emitted malformed tool-call JSON (see Issue 5).

---

## Step 7 — Reading the traces, not just the score

Three-way failure classification in `cause`:

| `cause` | Trigger | What to do |
|---|---|---|
| `ok` | `check` returned True | Nothing |
| `model` | `check` returned False, no exception | Fix prompt, tool description, or model |
| `harness` | Exception inside `check` or the runner (or unparsed tool JSON) | Inspect the exception; decide if runner/retry or model JSON generation needs handling |
| `provider` | `RateLimitError` after retries | Slow down; adjust `GROQ_TPM` / `GROQ_SAFETY` |

`elapsed` alongside `[pace]` logs shows where time goes: ~10s is active LLM/tool execution, whereas a 45.8s run reflects a 44.8s sliding-window Pacer sleep before the API call.

For local trace inspection without LangSmith:

```bash
uv run python -m basic_agent.coding_agent 2>&1 | tee evals/trace.txt
```

---

## Issues encountered and fixes

### Issue 1 — `uv --project ../../ run pytest -q` failed with `No such file or directory`

Running `uv --project ../../ run pytest -q` from `fixtures/mean-bug` failed with `error: Failed to spawn: pytest (os error 2)` because `pytest` had not yet been synced into the root venv or exposed as a standalone console binary. Installing `--dev pytest` into the root project (`uv --project ../../ add --dev pytest && uv --project ../../ sync`) and invoking `uv --project ../../ run python -m pytest -q` resolved it.

### Issue 2 — `pytest` reported `no tests ran` due to hyphenated filename

Creating `test-stats.py` (with a hyphen `-`) caused `pytest` to collect 0 tests (`no tests ran in 0.02s`), because `pytest` discovery requires `test_*.py` or `*_test.py` (with an underscore `_`). Renaming `mv test-stats.py test_stats.py` fixed discovery and yielded `1 failed, 2 passed`.

### Issue 3 — `AttributeError: 'Pacer' object has no attribute 'acquire'`

Calling `pacer = Pacer()` and `await pacer.acquire()` / `pacer.record(...)` in `evals.py` failed because Session 3's `pacing.py` does not expose `acquire()` or `record()`. Instead, `invoke_with_retry()` automatically retrieves the singleton `get_pacer()` and attaches `PacingCallback`, which calls `acquire_for_run()` and `release_for_run()` around each chat model call. Removing manual `Pacer()` calls from `evals.py` fixed it immediately.

### Issue 4 — Async event loop conflict when building the MCP routing agent

Because `evals.py` executes inside `asyncio.run(main())`, building the MCP client tools synchronously at import time via `run_until_complete` conflicts with the running event loop. Making `make_agent(ws)` `async` and awaiting `MultiServerMCPClient(...).get_tools()` directly inside `make_agent` eliminated the separate `routing_agent.py` file and worked cleanly.

### Issue 5 — `OpenAIInvalidRequestError: 400 - Failed to parse tool call arguments as JSON`

During `--runs 3`, run 3 of `mean-bug` failed with `cause=harness` (`steps=0, tokens=0`) because Groq returned HTTP 400 when `openai/gpt-oss-20b` produced malformed JSON for a tool call. Because `evals.py` catches `openai.RateLimitError` as `provider` and all other exceptions as `harness`, a 400 tool-parsing error from the model/API lands in `harness` with `0` recorded tokens. (Optional improvement: catch `openai.BadRequestError` with `"Failed to parse tool call"` as `model` or retry once.)

### Issue 6 — Guarding against test tampering (`test_stats.py` and `conftest.py`)

An agent can pass `pytest` by emptying `test_stats.py` or writing an auto-imported `conftest.py` instead of fixing `stats.py`. Two guards prevent this:
1. `write_file` explicitly refuses writes to `conftest.py`.
2. `tests_pass` compares `ws/test_stats.py` byte-for-byte against `fixtures/mean-bug/test_stats.py` before running `pytest`.

### Issue 7 — `run_tests` executes workspace Python directly (no Docker sandbox)

`pytest` must import `stats.py` and `test_stats.py` from the workspace directory, so Session 2's network-isolated container isn't used here. For class fixtures in git, workspace isolation (`fresh_copy` into `evals/runs/`) + refusing `conftest.py` + byte-comparing `test_stats.py` is sufficient. For untrusted repositories, run the entire agent + test runner inside a bind-mounted container with `--network none`.

---

## Working run summary

| Check | Command | Result |
|---|---|---|
| Fixture seeded | `cd fixtures/mean-bug && uv --project ../../ run python -m pytest -q` | `1 failed, 2 passed` |
| Agent fixes bug | `uv run python -m basic_agent.coding_agent` | 4 tool calls (`run_tests` → `grep` → `write_file` → `run_tests`), `3 passed in 0.01s` |
| Eval, 1 run | `uv run python -m basic_agent.evals --runs 1` | `50% (1/2)`, `mean-bug` ok (12.1s), `route-weather` model-fail (2.2s) |
| Eval, 3 runs | `uv run python -m basic_agent.evals --runs 3` | `33% (2/6)`, `mean-bug` 2 ok / 1 HTTP-400 tool-JSON error (paced 44.8s), `route-weather` 3 model-fails |
| Sessions 1–4 still pass | `routing_smoke`, `lead_agent` | ✓ |

---

## Eval-design triage table

| Symptom | Cause | Fix |
|---|---|---|
| `Failed to spawn: pytest` or `no tests ran` | Missing dev dep or hyphenated `test-stats.py` filename | `uv add --dev pytest`, use `python -m pytest`, name file `test_stats.py` |
| `AttributeError: 'Pacer' object has no attribute 'acquire'` | `pacing.py` uses `PacingCallback` inside `invoke_with_retry` | Remove manual `Pacer` calls from `evals.py`; let `invoke_with_retry` pace |
| Eval passes but code is unchanged | `ROOT` was module-global; agent fixed original instead of copy | Closure factory: `make_coding_tools(root)` per run |
| Eval passes on `tests_pass` but `stats.py` has the bug | Agent edited `test_stats.py` | Byte-compare `test_stats.py`; refuse `conftest.py` writes |
| `OpenAIInvalidRequestError: 400 - Failed to parse tool call arguments as JSON` | Model emitted invalid JSON for tool args; caught by generic `Exception` | Logged as `harness` with 0 tokens; optionally classify tool-parse 400s as `model` |
| Run takes 45s+ with low token count | `PacingCallback` slept to stay under the 6,800 TPM sliding window | Expected behavior on free tier; check `[pace]` logs |
| `route-weather` fails every run (`cause=model`) | Model calls `get_weather(city="Oslo")` without `units="F"` | Improve tool parameter descriptions (`Annotated`/`Field`) or prompt |

---

## Definition of done for Project 5

- [x] Fixture `mean-bug/` exists with `stats.py` buggy and `test_stats.py` with 3 tests, exactly 1 failing.
- [x] `pytest` runs from the fixture dir via `python -m pytest`.
- [x] Four tools: `read_file`, `write_file`, `grep`, `run_tests`, all fenced by `safe()`.
- [x] Tools are per-workspace closures, not module-globals.
- [x] Coding agent fixes the bug in 4 tool calls and stops after `3 passed`.
- [x] `tests_pass` byte-compares `test_stats.py` against the fixture.
- [x] `write_file` refuses `conftest.py`.
- [x] Eval runner implements `called_with`, `tests_pass`, `fresh_copy`, `count_tool_calls`, `total_tokens`, and `report`.
- [x] `fixture: None` routing cases are handled asynchronously in `make_agent`.
- [x] `invoke_with_retry` + `PacingCallback` pace and retry every run.
- [x] Report prints four numbers (pass rate, avg steps, tokens/task, failures by cause).
- [x] Per-run `cause` classifies `ok` / `model` / `harness` / `provider`.
- [x] `evals/summary.json` written for later inspection.
- [x] Sessions 1–4 still pass.
- [x] `outputs/`, `evals/runs/`, `evals/summary.json` gitignored.

---

## Commands reference (copy-paste)

```bash
# Branch + pytest
cd ~/agents-course/basic-agent
git checkout -b session5-coding-evals
uv add --dev pytest
uv sync
uv run python -m basic_agent.routing_smoke

# Fixture sanity (before agent)
cd fixtures/mean-bug
uv --project ../../ run python -m pytest -q    # 1 failed, 2 passed
cd ../../

# Agent fixes the bug (on the fixture, then reset with git checkout)
uv run python -m basic_agent.coding_agent
git checkout fixtures/mean-bug/stats.py

# Eval: single run smoke check
uv run python -m basic_agent.evals --runs 1
uv run python -m basic_agent.evals --runs 1 --ids mean-bug

# Eval: multi-run set
uv run python -m basic_agent.evals --runs 3

# Read the local trace instead of LangSmith
uv run python -m basic_agent.coding_agent 2>&1 | tee evals/trace.txt

# Cleanup
rm -rf evals/runs evals/summary.json outputs
git checkout fixtures/mean-bug/stats.py

# gitignore additions
cat >> .gitignore <<'EOF'
outputs/
evals/runs/
evals/summary.json
EOF
```