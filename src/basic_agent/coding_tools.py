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
