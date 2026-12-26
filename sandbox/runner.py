"""Trusted entry point baked into the image; the agent cannot replace it."""

import sys
from pathlib import Path

import pytest


class RequirePassingTests:
    def __init__(self):
        self.passed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report):
        self.passed += report.when == "call" and report.passed and not hasattr(report, "wasxfail")
        self.skipped += report.skipped or hasattr(report, "wasxfail")

    def pytest_collectreport(self, report):
        self.skipped += report.skipped

    def pytest_sessionfinish(self, session, exitstatus):
        if not self.passed or self.skipped:
            session.exitstatus = 1
        print(f"\nReference checks: {self.passed} passed; {self.skipped} skipped/xfail (must be zero).")


if __name__ == "__main__":
    # Import pytest before exposing generated modules, preventing pytest.py shadowing.
    sys.path[:0] = ["/workspace", "/workspace/src"]
    tests = [str(Path("/reference") / path) for path in sys.argv[1:]]
    if not tests:
        raise SystemExit("No reference tests supplied.")
    raise SystemExit(pytest.main([
        "-q", "-c", "/dev/null", "--rootdir=/reference", "--confcutdir=/reference",
        "--import-mode=importlib", "-p", "no:cacheprovider", "--basetemp=/tmp/pytest",
        *tests,
    ], plugins=[RequirePassingTests()]))
