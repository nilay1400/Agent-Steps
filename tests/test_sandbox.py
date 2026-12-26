"""Opt-in real Docker tests; no API key required."""

import os
import subprocess
from pathlib import Path

import pytest

from basic_agent.sandbox import DockerSandbox
from basic_agent.workspace import Workspace

pytestmark = [pytest.mark.docker, pytest.mark.skipif(
    os.getenv("RUN_DOCKER_TESTS") != "1", reason="Set RUN_DOCKER_TESTS=1 to run real Docker tests."
)]
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "mean-bug"


@pytest.fixture
def sandbox():
    instance = DockerSandbox()
    instance.preflight()
    return instance


def task_workspace(tmp_path, source, tests):
    task = tmp_path / "task"
    task.mkdir()
    (task / "solution.py").write_text(source, encoding="utf-8")
    (task / "test_solution.py").write_text(tests, encoding="utf-8")
    return Workspace(task, tmp_path / "runs")


def test_real_failure_then_fix_and_unchanged_reference(tmp_path, sandbox):
    workspace = Workspace(FIXTURE, tmp_path)
    assert not sandbox.run_tests(workspace).passed
    source = (workspace.root / "stats.py").read_text()
    workspace.write("stats.py", source.replace("(len(xs) - 1)", "len(xs)"))
    result = sandbox.run_tests(workspace)
    assert result.passed, result.output
    assert "3 passed" in result.output
    workspace.verify()


def test_runtime_isolation(tmp_path, sandbox):
    source = """import os, socket
from pathlib import Path
def check():
    assert os.getuid() != 0
    assert 'OPENAI_API_KEY' not in os.environ
    assert not Path('/var/run/docker.sock').exists()
    assert not Path('/workspace/.env').exists()
    for path in ['/workspace/created.py', '/reference/test_solution.py', '/runner/runner.py']:
        try:
            Path(path).write_text('tamper')
        except OSError:
            pass
        else:
            raise AssertionError('Writable protected mount: ' + path)
    with socket.socket() as sock:
        sock.settimeout(1)
        assert sock.connect_ex(('1.1.1.1', 443)) != 0
    return True
"""
    ws = task_workspace(tmp_path, source, "from solution import check\ndef test_isolation(): assert check()\n")
    result = sandbox.run_tests(ws)
    assert result.passed, result.output


@pytest.mark.parametrize("tests", [
    "# no tests\n",
    "import pytest\n@pytest.mark.skip(reason='skip')\ndef test_one(): pass\n",
    "import pytest\npytest.skip('skip module', allow_module_level=True)\n",
    "import pytest\n@pytest.mark.xfail\ndef test_one(): assert False\n",
])
def test_empty_skipped_and_xfailed_suites_are_not_success(tmp_path, sandbox, tests):
    ws = task_workspace(tmp_path, "", tests)
    assert not sandbox.run_tests(ws).passed


def test_timeout_stops_container(tmp_path, sandbox):
    ws = task_workspace(tmp_path, "import time\ntime.sleep(30)\n", "import solution\ndef test_one(): assert True\n")
    sandbox.timeout = 3
    result = sandbox.run_tests(ws)
    assert result.timed_out
    assert not result.passed
    active = subprocess.run(["docker", "ps", "--filter", "name=learning-agent-", "--format", "{{.Names}}"], capture_output=True, text=True, check=True)
    assert not active.stdout.strip()


def test_premature_zero_exit_is_not_success(tmp_path, sandbox):
    ws = task_workspace(tmp_path, "import os\nos._exit(0)\n", "import solution\ndef test_one(): assert False\n")
    result = sandbox.run_tests(ws)
    assert not result.passed
    assert "did not confirm" in result.output


def test_excessive_output_is_bounded(tmp_path, sandbox):
    ws = task_workspace(tmp_path, "def noise():\n    print('x' * 1_100_000)\n    return False\n",
                        "from solution import noise\ndef test_noise(): assert noise()\n")
    result = sandbox.run_tests(ws)
    assert not result.passed
    assert "output exceeded" in result.output
    assert len(result.output) < 13_000
