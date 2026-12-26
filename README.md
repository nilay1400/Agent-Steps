# Learning Coding Agent

[راهنمای کامل فارسی](README.fa.md)

A small Python coding agent that accepts a natural-language request, reads a task workspace, writes source code, runs reference tests in Docker, and repairs failures. The function names in the examples are **not** built into the agent.

The project keeps the original model/tool/feedback architecture and the LangChain model integration. It replaces unrelated course demonstrations with one readable execution path. There is no web server, database, MCP server, or multi-agent orchestration to configure.

## 1. What runs where?

| Component | Purpose | Location |
|---|---|---|
| Python + uv | Run the agent and manage dependencies | Windows **or** Ubuntu |
| Model provider | Choose tool calls and generate source | An API configured in `.env` |
| WSL 2 | Provide Linux on Windows | Managed by Windows |
| Docker Desktop | Run Linux test containers | Windows, using a Linux backend |
| Sandbox container | Execute generated Python and reference tests | Disposable, offline container |

WSL alone is not the sandbox. The agent stays outside the container so it can call the model API; generated code is executed **only inside Docker**. You do not need to enter a container manually.

Choose **PowerShell** below for the shortest setup. The Ubuntu alternative is in section 5. Use one environment consistently; Windows and Linux virtual environments are different.

## 2. First-time setup: Windows / PowerShell

Run commands from the repository root, containing `pyproject.toml`.

### Step 1 — Check WSL

Open PowerShell:

~~~powershell
wsl --list --verbose
~~~

Ubuntu should show version `2`. If it already does, nothing needs changing. If it shows version 1, use its exact listed name:

~~~powershell
wsl --set-version Ubuntu 2
~~~

If Ubuntu is missing, use `wsl --install -d Ubuntu`, restart if prompted, then open Ubuntu once to create its Linux username and password. See [Microsoft's WSL commands](https://learn.microsoft.com/windows/wsl/basic-commands).

### Step 2 — Start Docker Desktop

Open Docker Desktop and wait for its engine to run. Enable its WSL 2 backend in Settings if necessary. Use Linux containers. In PowerShell:

~~~powershell
docker version
docker info --format '{{.OSType}}'
~~~

The second command must print `linux`. You need both the client and a responding server. `docker --version` alone does not establish that the engine is running. See [Docker's WSL setup](https://docs.docker.com/desktop/features/wsl/).

### Step 3 — Install uv and dependencies

If `uv --version` works, skip installation. Otherwise:

~~~powershell
winget install --id=astral-sh.uv -e
~~~

Open a new PowerShell window afterward. See [uv installation](https://docs.astral.sh/uv/getting-started/installation/).

For this checkout:

~~~powershell
cd C:\Users\saminshahbazi\Documents\GitHub\work_proj\Agent-Steps
uv python install 3.12
uv sync --locked
uv run basic-agent --help
~~~

For another checkout, replace the path. `uv sync` creates `.venv`; manual activation is unnecessary. The committed `uv.lock` records dependency versions.

### Step 4 — Build the sandbox image

~~~powershell
docker build -t learning-agent-sandbox:local sandbox
~~~

An **image** is a reusable template containing Python, pytest, and the trusted runner. A **container** is one execution of that template. Building initially needs internet to download dependencies; test execution has no network access.

Rebuild after editing `sandbox/Dockerfile` or `sandbox/runner.py`. Docker Compose is unnecessary.

### Step 5 — Check the sandbox without an API key

~~~powershell
uv run basic-agent --workspace fixtures/mean-bug --check
$LASTEXITCODE
~~~

Expected: `Status: failed`, exit code `1`, and **1 failed, 2 passed** in the report. The example deliberately contains a bug. This proves the tests detect it; it is not an installation failure.

The console prints the exact report location: `runs/<run-id>/report.md`. Each run has a different ID.

### Step 6 — Configure the model

Preserve an existing `.env`; create it only if absent:

~~~powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
~~~

Set:

~~~dotenv
OPENAI_API_KEY=your-provider-key
OPENAI_BASE_URL=https://api.groq.com/openai/v1
MODEL=llama-3.3-70b-versatile
~~~

This example uses a [Groq model supporting tool use](https://console.groq.com/docs/model/llama-3.3-70b-versatile). You can keep an existing compatible provider/model. URL, key, and model must match the provider. Omit `OPENAI_BASE_URL` to use the client's default endpoint when appropriate.

The program reads `.env` from the **current directory**. Existing environment variables take precedence. The key stays outside Docker. Requests, source snippets, and test feedback go to the configured model provider; use non-sensitive learning tasks. Model calls may consume paid credits.

### Step 7 — Run the agent

Create a missing source module:

~~~powershell
uv run basic-agent --workspace fixtures/text-task --task-file fixtures/text-task/task.md
~~~

Or repair existing code:

~~~powershell
uv run basic-agent --workspace fixtures/mean-bug --task-file fixtures/mean-bug/task.md
~~~

Expected successful outcomes: **9 passed** for text normalization; **3 passed** for bug repair. Model behavior is not deterministic; inspect the independent test result.

Inline Persian or English requests also work:

~~~powershell
uv run basic-agent --workspace fixtures/mean-bug --task "باگ محاسبه را اصلاح کن، تست‌ها را اجرا کن و نتیجه را فارسی توضیح بده."
~~~

No person edits source during a run. The agent writes only into `runs/<run-id>/workspace/`. Input examples remain unchanged and reusable.

## 3. Read the results

~~~text
runs/<run-id>/
  workspace/      # resulting implementation
  reference/      # original snapshot, outside the agent's write tools
  report.md       # readable request, changes, summary, final tests
  report.json     # status, counters, changes, independent verification
  changes.diff    # source diff against the input
  actions.jsonl   # executed tool calls and feedback, if any
~~~

The model summary is separate from independent verification. API errors, failed tests, empty suites, skipped tests, and expected failures cannot produce a successful run. Partial source and reports survive provider errors.

The report explicitly records whether the original input, reference snapshot, and protected files stayed unchanged. Test modules should import task code by its absolute module name (for example, `from solution import solve`); relative imports into the original source snapshot are outside this runner's supported layout.

| Exit code | Meaning |
|---|---|
| `0` | Independent verification passed, without a recorded execution error |
| `1` | Test failure, exhausted steps without success, or recorded agent/provider error |
| `2` | Invalid arguments, setup failure, or another CLI-level error |

`--check` also uses 0/1 for test success/failure. Open the reported workspace to inspect the implementation. The program does not automatically overwrite the original input.

## 4. Architecture and learning path

~~~mermaid
flowchart TD
    A[CLI: request + task directory] --> B[Copy workspace + reference snapshot]
    B --> C[Model requests tools]
    C --> D[Read or write source]
    C --> E[Run reference tests in Docker]
    D --> C
    E --> C
    C --> F[Independent final test + integrity check]
    F -->|Failed and budget remains| C
    F --> G[Report + source diff]
~~~

Read these files in order:

1. [coding_agent.py](src/basic_agent/coding_agent.py): CLI, bounded model/tool loop, repair feedback, final verification, reporting.
2. [coding_tools.py](src/basic_agent/coding_tools.py): list, read, write, and test tools.
3. [workspace.py](src/basic_agent/workspace.py): copies, path checks, write policy, byte comparisons, diffs.
4. [sandbox.py](src/basic_agent/sandbox.py): Docker command, limits, timeout, output handling, cleanup.
5. [runner.py](sandbox/runner.py): fixed pytest invocation and rejection of empty/skipped/xfail runs.

LangChain supplies [tool binding and messages](https://docs.langchain.com/oss/python/langchain/models); the loop is ordinary Python so the control flow stays visible. Tools execute sequentially, with no framework graph or persistent memory.

Before accepting completion, the controller runs tests itself. If the model says “done” while tests fail, it receives the failure and continues within its step budget. A final edit cannot reuse an earlier passing result.

## 5. Alternative: Ubuntu / WSL

Skip this section if PowerShell works for you.

Enable integration for Ubuntu in Docker Desktop's WSL settings; labels vary by version. Do not install a second Docker daemon in Ubuntu just for this project. See [Docker's WSL development guide](https://docs.docker.com/desktop/features/wsl/use-wsl/).

Enter Ubuntu from PowerShell:

~~~powershell
wsl -d Ubuntu
~~~

The following commands are **Bash**, inside Ubuntu:

~~~bash
docker info --format '{{.OSType}}'
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
uv --version
~~~

Skip installing uv if already present. Keep the Linux copy under your Linux home. Copy this checkout, including current changes but excluding the Windows environment and generated runs:

~~~bash
mkdir -p ~/projects/Agent-Steps
tar -C /mnt/c/Users/saminshahbazi/Documents/GitHub/work_proj/Agent-Steps --exclude=.git --exclude=.venv --exclude=runs --exclude=__pycache__ --exclude=.pytest_cache --exclude=.idea --exclude=.env -cf - . | tar -C ~/projects/Agent-Steps -xf -
cd ~/projects/Agent-Steps
uv python install 3.12
uv sync --locked
docker build -t learning-agent-sandbox:local sandbox
uv run basic-agent --workspace fixtures/mean-bug --check
~~~

Use a new/empty destination; adjust the Windows path when needed. This copy has no Git history; cloning your committed repository is another option. Do not share a `.venv` between Windows and Linux.

Configure the Linux copy's own `.env`:

~~~bash
test -f .env || cp .env.example .env
nano .env
uv run basic-agent --workspace fixtures/text-task --task-file fixtures/text-task/task.md
~~~

In nano: Ctrl+O, Enter to save; Ctrl+X to exit. Outputs are under this copy's `runs/`. Use `explorer.exe .` to open the current Linux directory in Windows Explorer.

## 6. Your own task

Create a **small, separate** directory containing reference tests and starting source/data. Do not use this entire agent repository as `--workspace`.

~~~text
my-task/
  task.md
  test_solution.py
  solution.py       # optional: can be missing
~~~

Write reference tests before running the agent. Name them `test_*.py` or `*_test.py`. State the required module, function signature, behavior, edge cases, and dependency constraints in `task.md`.

~~~powershell
uv run basic-agent --workspace my-task --task-file my-task/task.md --max-steps 20 --test-timeout 60
~~~

The code has no special knowledge of `mean`, `normalize_text`, detection, or YOLO. For additional packages, a human must add pinned dependencies to the Dockerfile and rebuild **before** the run; runtime installation is unavailable. An ML task also needs trusted assets/weights prepared beforehand. The supplied lightweight image supports standard-library Python tasks plus pytest.

All CLI options: `uv run basic-agent --help`.

| Option | Default / purpose |
|---|---|
| `--workspace` | Required task directory |
| `--task` / `--task-file` | Inline request / UTF-8 request file; mutually exclusive |
| `--check` | Tests only; no model |
| `--runs-dir` | `runs`; must be outside the input directory |
| `--max-steps` | `20` model turns; at most 8 tool calls per turn |
| `--test-timeout` | `60` seconds per test invocation |
| `--image` | `learning-agent-sandbox:local` |

Model requests have a 60-second timeout, at most two SDK retries, and a 4096-token response limit. Steps bound turns, not money or total wall-clock time.

## 7. Sandbox boundaries

Task and reference snapshots are read-only during tests. The write tool can change ordinary `.py` source only. Tests, configuration, data, and startup/test framework hooks are protected. Byte comparisons check the original task, reference snapshot, and protected working files before/after each run. Hidden files, environments, Git metadata, and run directories are excluded when copying. Symlinks and Windows junctions are rejected.

The container is non-root, offline, with dropped capabilities, no privilege escalation, no Docker socket or host credentials, a read-only root filesystem, a 32 MB temporary directory, 256 MB memory, one CPU, and a 64-process limit. Timeout or output over 1 MB stops it; only the last 12 KB of test output is retained. See [Docker runtime controls](https://docs.docker.com/engine/containers/run/).

Scope: small trusted educational suites, up to 1 MB per file and 25 MB per workspace. Installed task packages, custom pytest plugins/config, GPUs, writable project directories, and large model assets need an explicitly adapted image/runner.

Passing tests is evidence about tested behavior, not a proof of all requirements. Docker is not a VM-grade boundary for determined hostile code. Python running in pytest's interpreter can attempt to manipulate the test process. This project prevents direct test-file edits and common accidental escapes; it is not an adversarial grading service.

## 8. Test the project itself

Offline tests need neither Docker nor a model key:

~~~powershell
uv run pytest -q
~~~

Real Docker integration tests, with no model key:

~~~powershell
$env:RUN_DOCKER_TESTS = "1"
uv run pytest -q
Remove-Item Env:RUN_DOCKER_TESTS
~~~

Bash:

~~~bash
RUN_DOCKER_TESTS=1 uv run pytest -q
~~~

Coverage includes protected files, path traversal, false completion, last-edit verification, provider failure, real failing/passing code, runtime isolation, rejected empty/skipped suites, and timeout cleanup. A symlink test skips on Windows accounts without symlink privileges. Docker tests skip unless enabled. These are project-test skips, not task acceptance-test skips.

## 9. Troubleshooting

| Symptom | Action |
|---|---|
| Docker cannot connect / named pipe error | Start Docker Desktop; retry `docker info` |
| Docker reports `windows` | Switch to Linux containers |
| `docker` missing in Ubuntu | Enable integration for that distribution |
| Image missing | Run the build command in section 2 |
| Build/download failure | Check internet/proxy; keep runtime isolation flags |
| Initial example fails | Expected before repair; inspect the seeded-bug report |
| AuthenticationError / 401 | Check the key and matching provider URL |
| Model missing / malformed tool calls | Use an available tool-calling model |
| RateLimitError / 429 | Wait for quota reset, reduce usage, or choose another model |
| ImportError in sandbox | Install dependencies at image build time and rebuild |
| Files inaccessible | Check Docker sharing and task permissions |
| Timeout / exit 137 | Inspect loops/memory use; raise timeout only for legitimate long tasks |
| No tests / skips / xfail | Supply real reference assertions |
| Persian text looks wrong | Use UTF-8 task files and view the Markdown report in an editor |

Previous session notes, unrelated sample agents, generated evals, demo memory databases, and tracked IDE files were removed. Your local `.env` is preserved. New run artifacts are ignored by Git.
