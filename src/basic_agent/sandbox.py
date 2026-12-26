"""The only place generated Python is executed: a disposable Linux container."""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass
from threading import Thread
from uuid import uuid4

from basic_agent.workspace import Workspace

DEFAULT_IMAGE = "learning-agent-sandbox:local"


@dataclass
class TestResult:
    exit_code: int
    output: str
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed}


class DockerSandbox:
    def __init__(self, image: str = DEFAULT_IMAGE, timeout: int = 60):
        self.image = image
        self.timeout = timeout

    def preflight(self) -> None:
        for command, hint in [
            (["docker", "info", "--format", "{{.OSType}}"], "Start Docker Desktop with Linux containers."),
            (["docker", "image", "inspect", self.image], "Build the image: docker build -t learning-agent-sandbox:local sandbox"),
        ]:
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=15)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f"Docker unavailable. {hint}") from exc
            if result.returncode or (command[1] == "info" and result.stdout.strip() != "linux"):
                raise RuntimeError(hint)

    def run_tests(self, workspace: Workspace) -> TestResult:
        workspace.verify()
        name = f"learning-agent-{uuid4().hex}"
        command = [
            "docker", "run", "--rm", "--pull", "never", "--name", name,
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--memory", "256m", "--memory-swap", "256m", "--cpus", "1",
            "--pids-limit", "64", "--ulimit", "nofile=256:256",
            "--log-driver", "none", "--init",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m,mode=1777",
            "--workdir", "/workspace",
        ]
        for source, target in [(workspace.root, "/workspace"), (workspace.reference, "/reference")]:
            if "," in str(source):
                raise ValueError("Docker mount paths must not contain commas.")
            command += ["--mount", f"type=bind,source={source},target={target},readonly"]
        command += [self.image, *workspace.tests]
        timed_out = False
        # Drain the pipe continuously, retaining only the tail and limiting total output.
        tail = bytearray()
        total = 0
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            def read_output():
                nonlocal total
                while chunk := process.stdout.read(4096):
                    total += len(chunk)
                    tail.extend(chunk)
                    del tail[:-12_000]
                    if total > 1_000_000:
                        process.kill()
                        break

            reader = Thread(target=read_output, daemon=True)
            reader.start()
            try:
                exit_code = process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                exit_code, timed_out = 124, True
                process.kill()
            finally:
                # Killing docker's client alone does not stop its container.
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15, check=False)
                process.wait(timeout=5)
                reader.join(timeout=5)
        text = tail.decode("utf-8", errors="replace")
        if total > 12_000:
            text = "[earlier output truncated]\n" + text
        if total > 1_000_000:
            exit_code = 125
            text += "\nSandbox output exceeded 1 MB."
        if timed_out:
            text += f"\nSandbox timed out after {self.timeout}s."
        if exit_code == 0 and not re.search(r"Reference checks: [1-9]\d* passed; 0 skipped/xfail", text):
            exit_code = 1
            text += "\nReference runner did not confirm completed tests."
        workspace.verify()
        return TestResult(exit_code, text, timed_out)
