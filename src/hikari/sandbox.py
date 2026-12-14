"""Workspace-confined file and process tools for the agent.

This is a *safety-oriented* harness, not a security boundary. Generated code is
still untrusted: it runs in a subprocess with a timeout and a sanitized
environment. Do not run HIKARI on untrusted tasks with host secrets mounted.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_READ = 40_000
MAX_WRITE = 300_000
MAX_OUTPUT = 12_000

ALLOWED = {
    "python", "python.exe", "py", "pytest", "pytest.exe",
    "git", "dir", "ls", "type", "cat", "findstr", "rg", "echo",
    "node", "npm", "npx", "make", "cmake", "where", "pwd",
}

_BLOCKED = re.compile(r"(&&|\|\||[;|<>`]|\$\(|Invoke-|Start-Process|Remove-Item|rd\s+/s|del\s+/f)", re.I)


class ToolError(RuntimeError):
    pass


@dataclass
class CommandResult:
    ok: bool
    output: str
    returncode: int
    elapsed_s: float


class Workspace:
    def __init__(self, root: str | Path, *, allow_write: bool = True):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.allow_write = allow_write

    def resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"path escapes workspace: {path}")
        return p

    # ---- files ---------------------------------------------------------
    def list_files(self, path: str = ".", limit: int = 200) -> str:
        p = self.resolve(path)
        if not p.exists():
            raise ToolError(f"not found: {path}")
        if p.is_file():
            return f"{path} ({p.stat().st_size} bytes)"
        lines = []
        for child in sorted(p.iterdir(), key=lambda c: (c.is_file(), c.name.lower()))[:limit]:
            kind = "dir " if child.is_dir() else "file"
            size = "" if child.is_dir() else f" {child.stat().st_size}B"
            lines.append(f"{kind} {child.name}{size}")
        return "\n".join(lines) or "(empty)"

    def read_file(self, path: str, start_line: int = 1, end_line: int = 0) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"not a file: {path}")
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, start_line)
        end = len(lines) if end_line <= 0 else min(len(lines), end_line)
        body = "\n".join(f"{i:5d}: {lines[i-1]}" for i in range(start, end + 1))
        if len(body) > MAX_READ:
            body = body[:MAX_READ] + "\n...[truncated]"
        return body

    def write_file(self, path: str, content: str) -> str:
        if not self.allow_write:
            raise ToolError("write disabled")
        if len(content) > MAX_WRITE:
            raise ToolError("content too large")
        p = self.resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
        return f"wrote {len(content)} chars to {path}"

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        if not self.allow_write:
            raise ToolError("write disabled")
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"not a file: {path}")
        text = p.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count == 0:
            raise ToolError("old_text not found")
        if count > 1:
            raise ToolError(f"old_text occurs {count} times; add more context")
        p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8", newline="\n")
        return f"edited {path}"

    def search_text(self, pattern: str, path: str = ".", max_results: int = 60) -> str:
        import re
        p = self.resolve(path)
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"invalid regex: {exc}") from exc
        skip = {".git", "__pycache__", ".pytest_cache", "node_modules"}
        files = [p] if p.is_file() else [
            f for f in p.rglob("*")
            if f.is_file() and not any(part in skip for part in f.parts)
            and f.suffix.lower() in {".py", ".md", ".txt", ".toml", ".cfg", ".ini", ".json", ".yaml", ".yml", ".js", ".ts"}
            and f.stat().st_size <= 2_000_000
        ]
        hits = []
        for f in files:
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "\x00" in text[:1000]:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    rel = f.relative_to(self.root)
                    hits.append(f"{rel}:{i}: {line.strip()[:240]}")
                    if len(hits) >= max_results:
                        return "\n".join(hits) + f"\n... (limit {max_results})"
        return "\n".join(hits) if hits else "(no matches)"

    # ---- processes -----------------------------------------------------
    def _parse(self, command: str) -> list[str]:
        if _BLOCKED.search(command):
            raise ToolError("shell chaining/redirection is not allowed")
        parts = shlex.split(command, posix=False)
        if not parts:
            raise ToolError("empty command")
        exe = Path(parts[0]).name.lower()
        if exe not in ALLOWED:
            raise ToolError(f"command not allowed: {parts[0]!r}. Allowed: {sorted(ALLOWED)}")
        # Always run Python through the project's venv interpreter, never a
        # system Python that may lack the project's dependencies.
        if exe in {"python", "python.exe", "py"}:
            parts[0] = sys.executable
        elif exe in {"pytest", "pytest.exe"}:
            parts = [sys.executable, "-m", "pytest", *parts[1:]]
        if Path(parts[0]).name.lower().startswith("python") and len(parts) == 1:
            parts += ["-c", "print('ready')"]
        return parts

    def run_command(self, command: str, timeout: int = 120, cwd: str = ".") -> CommandResult:
        import time
        args = self._parse(command)
        workdir = self.resolve(cwd)
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "PYTHONPATH": str(workdir / "src"),
            "HF_HOME": str(self.root.parent / "datasets" / "hf_cache"),
            "NO_COLOR": "1",
        }
        t0 = time.time()
        try:
            proc = subprocess.run(
                args, cwd=workdir, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout, shell=False,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(False, f"TIMEOUT after {timeout}s", -1, time.time() - t0)
        out = (proc.stdout or "") + (("\nSTDERR:\n" + proc.stderr) if proc.stderr else "")
        if len(out) > MAX_OUTPUT:
            out = out[:MAX_OUTPUT] + "\n...[truncated]"
        return CommandResult(proc.returncode == 0, out.strip() or "(no output)", proc.returncode, time.time() - t0)

    def run_tests(self, timeout: int = 180, cwd: str = ".") -> CommandResult:
        return self.run_command("python -m pytest -q", timeout=timeout, cwd=cwd)

    def run_python(self, code: str, timeout: int = 60) -> CommandResult:
        """Execute a scratch Python snippet without shell parsing."""
        import time
        if len(code) > 20_000:
            raise ToolError("snippet too large")
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "PYTHONPATH": str(self.root / "src"),
            "NO_COLOR": "1",
        }
        t0 = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code], cwd=self.root, env=env,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, shell=False,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(False, f"TIMEOUT after {timeout}s", -1, time.time() - t0)
        out = (proc.stdout or "") + (("\nSTDERR:\n" + proc.stderr) if proc.stderr else "")
        return CommandResult(proc.returncode == 0, out.strip()[:MAX_OUTPUT] or "(no output)",
                             proc.returncode, time.time() - t0)


def run_python_file(path: Path, timeout: int = 15, workdir: Path | None = None) -> CommandResult:
    """Run a standalone Python file with a timeout (used by HumanEval/MBPP)."""
    import time
    t0 = time.time()
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "NO_COLOR": "1",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(path)], cwd=workdir or path.parent, env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, shell=False,
        )
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return CommandResult(proc.returncode == 0, out.strip()[:MAX_OUTPUT], proc.returncode, time.time() - t0)
    except subprocess.TimeoutExpired:
        return CommandResult(False, f"TIMEOUT after {timeout}s", -1, time.time() - t0)


def temp_workspace(prefix: str = "hikari_") -> Path:
    base = Path(tempfile.gettempdir()) if False else Path(__file__).resolve().parents[2] / "results" / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, dirs_exist_ok=True)
