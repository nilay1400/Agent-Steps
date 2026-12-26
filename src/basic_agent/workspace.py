"""Copy a small task and keep reference inputs outside the agent's write access."""

from __future__ import annotations

import difflib
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4

IGNORED = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".idea", "runs", "node_modules"}
BLOCKED_MODULES = {"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.py", "unittest.py"}
MAX_FILE_BYTES = 1_000_000
MAX_WORKSPACE_BYTES = 25_000_000


def is_test(path: str) -> bool:
    p = PurePosixPath(path.lower())
    return p.suffix == ".py" and (p.name.startswith("test_") or p.name.endswith("_test.py"))


def editable(path: str) -> bool:
    p = PurePosixPath(path.lower())
    return (
        p.suffix == ".py"
        and not is_test(path)
        and p.name not in BLOCKED_MODULES
        and not any(part.lower() in {"tests", "test", "pytest", "unittest"} for part in p.parts)
    )


def files(root: Path) -> dict[str, bytes]:
    """Reject links instead of accidentally reading or copying outside the task."""
    result = {}
    total = 0
    for directory, dirs, names in root.walk():
        dirs[:] = sorted(d for d in dirs if d not in IGNORED and not d.startswith("."))
        for name in dirs + sorted(names):
            if name in IGNORED or name.startswith("."):
                continue
            path = directory / name
            relative = path.relative_to(root)
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"Links are not supported: {relative}")
            if not path.is_file():
                continue
            total += path.stat().st_size
            if path.stat().st_size > MAX_FILE_BYTES or total > MAX_WORKSPACE_BYTES:
                raise ValueError("Use a small task: each file <= 1 MB, total <= 25 MB.")
            result[relative.as_posix()] = path.read_bytes()
    return result


class Workspace:
    def __init__(self, source: Path, runs: Path):
        self.source = source.resolve(strict=True)
        if not self.source.is_dir():
            raise ValueError("Workspace must be a directory.")
        self.original = files(self.source)
        self.tests = sorted(name for name in self.original if is_test(name))
        if not self.tests:
            raise ValueError("Provide at least one test_*.py or *_test.py reference test.")
        self.run_dir = runs.resolve() / uuid4().hex
        if self.run_dir.is_relative_to(self.source):
            raise ValueError("The run directory must be outside the input workspace.")
        self.root = self.run_dir / "workspace"
        self.reference = self.run_dir / "reference"
        self.root.mkdir(parents=True)
        self.reference.mkdir()
        for name, content in self.original.items():
            for directory in (self.root, self.reference):
                target = directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)

    def safe(self, name: str) -> Path:
        # A single portable path syntax also rejects Windows drives and ADS paths.
        p = PurePosixPath(name)
        if not name or "\\" in name or ":" in name or p.is_absolute() or any(
            part in {"..", "."} or part.startswith(".") or part in IGNORED
            or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved() for part in p.parts
        ):
            raise ValueError("Use a relative workspace path with forward slashes.")
        target = self.root.joinpath(*p.parts)
        cursor = target
        while cursor != self.root:
            if cursor.is_symlink() or cursor.is_junction():
                raise ValueError("Links are not allowed.")
            cursor = cursor.parent
        if not target.resolve().is_relative_to(self.root):
            raise ValueError("Path is outside the workspace.")
        return target

    def write(self, name: str, content: str) -> None:
        target = self.safe(name)
        if not editable(name):
            raise ValueError("Only Python source files are writable; tests and configuration are protected.")
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("File exceeds 1 MB.")
        current = files(self.root)
        if sum(map(len, current.values())) - len(current.get(name, b"")) + len(data) > MAX_WORKSPACE_BYTES:
            raise ValueError("Workspace exceeds 25 MB.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def verify(self) -> None:
        if files(self.source) != self.original:
            raise ValueError("Original input workspace changed during this run.")
        if files(self.reference) != self.original:
            raise ValueError("Reference snapshot changed during this run.")
        current = files(self.root)
        for name in self.original.keys() | current.keys():
            if not editable(name) and current.get(name) != self.original.get(name):
                raise ValueError(f"Protected file changed: {name}")

    def changes(self) -> tuple[list[str], str]:
        current = files(self.root)
        changed, patches = [], []
        for name in sorted(self.original.keys() | current.keys()):
            before, after = self.original.get(name, b""), current.get(name, b"")
            if self.original.get(name) == current.get(name):
                continue
            changed.append(name)
            patches.extend(difflib.unified_diff(
                before.decode("utf-8", errors="replace").splitlines(keepends=True),
                after.decode("utf-8", errors="replace").splitlines(keepends=True),
                fromfile=f"a/{name}", tofile=f"b/{name}",
            ))
        return changed, "".join(patches)
