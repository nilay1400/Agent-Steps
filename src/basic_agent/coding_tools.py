"""Small, explicit capabilities; no shell tool and no host Python execution."""

import json

from langchain_core.tools import tool

from basic_agent.sandbox import DockerSandbox
from basic_agent.workspace import Workspace, files


def make_coding_tools(workspace: Workspace, sandbox: DockerSandbox) -> dict:
    @tool
    def list_files() -> str:
        """List the task's files with paths relative to the workspace."""
        return "\n".join(files(workspace.root))[:12_000]

    @tool
    def read_file(path: str, start_line: int = 1, line_count: int = 150) -> str:
        """Read a UTF-8 file with line numbers. Paginate large files with start_line."""
        if start_line < 1 or not 1 <= line_count <= 200:
            raise ValueError("start_line >= 1; line_count between 1 and 200.")
        lines = workspace.safe(path).read_text(encoding="utf-8").splitlines()
        end = min(len(lines), start_line + line_count - 1)
        text = "\n".join(f"{i + 1}: {lines[i]}" for i in range(start_line - 1, end))
        return f"Lines {start_line}-{end} of {len(lines)}\n{text}"[:16_000]

    @tool
    def write_file(path: str, content: str) -> str:
        """Create or replace a Python source file. Tests and config cannot be changed."""
        workspace.write(path, content)
        return f"Written: {path}"

    @tool
    def run_tests() -> str:
        """Execute all original reference tests in Docker; return exit code and output."""
        return json.dumps(sandbox.run_tests(workspace).to_dict(), ensure_ascii=False)

    return {t.name: t for t in (list_files, read_file, write_file, run_tests)}
