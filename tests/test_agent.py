"""Offline regression tests: no API calls and no generated Python on the host."""

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from basic_agent.coding_agent import main, run_agent, save_report
from basic_agent.sandbox import TestResult as Result
from basic_agent.workspace import Workspace

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "mean-bug"
FIXED = "def mean(xs):\n    return sum(xs) / len(xs)\n\ndef add(a, b):\n    return a + b\n"


@pytest.fixture
def workspace(tmp_path):
    return Workspace(FIXTURE, tmp_path)


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.messages = []

    def bind_tools(self, tools):
        assert {t.name for t in tools} == {"list_files", "read_file", "write_file", "run_tests"}
        return self

    def invoke(self, messages):
        self.messages = list(messages)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class ScriptedSandbox:
    def __init__(self, *codes):
        self.codes = iter(codes)
        self.calls = 0

    def run_tests(self, workspace):
        workspace.verify()
        self.calls += 1
        return Result(next(self.codes), "Test feedback")


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call-1", "type": "tool_call"}])


def test_copy_and_protected_integrity(workspace):
    original = (FIXTURE / "stats.py").read_bytes()
    workspace.write("stats.py", FIXED)
    workspace.write("src/helper.py", "VALUE = 1\n")
    workspace.verify()
    assert (FIXTURE / "stats.py").read_bytes() == original
    assert (workspace.root / "test_stats.py").read_bytes() == (FIXTURE / "test_stats.py").read_bytes()
    changed, patch = workspace.changes()
    assert changed == ["src/helper.py", "stats.py"]
    assert "+    return sum(xs) / len(xs)" in patch


@pytest.mark.parametrize("path", ["../escape.py", "/tmp/a.py", "C:/a.py", "a\\b.py", ".env", "a/.secret.py", "NUL.py", "a:stream.py", "a./x.py"])
def test_path_escape_rejected(workspace, path):
    with pytest.raises(ValueError):
        workspace.write(path, "pass")


@pytest.mark.parametrize("path", ["test_stats.py", "TEST_STATS.PY", "stats_test.py", "tests/helper.py", "test/helper.py", "conftest.py", "a/conftest.py", "sitecustomize.py", "pytest.py", "pytest/__init__.py", "pyproject.toml"])
def test_protected_writes_rejected(workspace, path):
    with pytest.raises(ValueError):
        workspace.write(path, "pass")
    workspace.verify()


def test_external_tampering_detected(workspace):
    (workspace.root / "test_stats.py").write_bytes(b"# changed\r\n")
    with pytest.raises(ValueError, match="Protected file"):
        workspace.verify()


def test_reference_tampering_detected(workspace):
    (workspace.reference / "test_stats.py").write_text("# changed")
    with pytest.raises(ValueError, match="Reference snapshot"):
        workspace.verify()


def test_empty_new_file_is_listed_as_a_change(workspace):
    workspace.write("package/__init__.py", "")
    assert workspace.changes()[0] == ["package/__init__.py"]


def test_no_tests_and_nested_runs_rejected(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    with pytest.raises(ValueError, match="reference test"):
        Workspace(source, tmp_path / "runs")
    (source / "test_one.py").write_text("def test_one(): assert True\n")
    with pytest.raises(ValueError, match="outside"):
        Workspace(source, source / "runs")


def test_symlink_read_rejected(workspace, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET")
    link = workspace.root / "linked.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("This Windows account cannot create symlinks.")
    with pytest.raises(ValueError, match="Links"):
        workspace.safe("linked.py")


def test_false_completion_is_repaired_and_reported(workspace):
    model = ScriptedModel(AIMessage(content="Done!"), call("write_file", path="stats.py", content=FIXED), AIMessage(content="Fixed the mean calculation."))
    sandbox = ScriptedSandbox(1, 0)
    result = run_agent(model, workspace, sandbox, "Fix the bug", 4)
    assert result["status"] == "passed"
    assert result["integrity_verified"]
    assert result["steps"] == 3
    assert sandbox.calls == 2
    save_report(workspace, result)
    assert json.loads((workspace.run_dir / "report.json").read_text())["changed_files"] == ["stats.py"]
    assert "Independent verification" in (workspace.run_dir / "report.md").read_text()


def test_last_edit_must_be_verified_even_at_step_limit(workspace):
    model = ScriptedModel(call("run_tests"), call("write_file", path="stats.py", content="broken syntax!"))
    sandbox = ScriptedSandbox(0, 1)
    result = run_agent(model, workspace, sandbox, "Fix it", 2)
    assert result["status"] == "failed"
    assert result["final_tests"]["exit_code"] == 1
    assert sandbox.calls == 2


def test_provider_failure_preserves_work_and_does_not_claim_success(workspace):
    model = ScriptedModel(call("write_file", path="stats.py", content=FIXED), RuntimeError("provider failure"))
    result = run_agent(model, workspace, ScriptedSandbox(0), "Fix it", 3)
    assert result["status"] == "error"
    assert result["final_tests"]["passed"]
    assert (workspace.root / "stats.py").read_text() == FIXED


def test_rejected_tool_is_feedback_not_crash(workspace):
    model = ScriptedModel(call("write_file", path="test_stats.py", content=""), AIMessage(content="Done"))
    result = run_agent(model, workspace, ScriptedSandbox(1), "Fix it", 2)
    assert result["status"] == "failed"
    assert any(isinstance(m, ToolMessage) and "Tool error" in m.content for m in model.messages)


def test_cli_rejects_missing_task_before_api_or_docker(monkeypatch):
    monkeypatch.setattr("sys.argv", ["basic-agent", "--workspace", str(FIXTURE)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
