"""HIKARI coding agent: a bounded plan -> act -> verify loop."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .client import LlamaClient, extract_json_tool_call
from .sandbox import ToolError, Workspace

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative directory, default '.'"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 0, "description": "0 = end of file"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with complete content.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact, unique occurrence of old_text with new_text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Regex-search text/code files in the workspace. Returns path:line: text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "max_results": {"type": "integer", "default": 60},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run an allowed command (python, pytest, git, dir, ...) in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "default": 120},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository test suite (python -m pytest -q).",
            "parameters": {
                "type": "object",
                "properties": {"timeout": {"type": "integer", "default": 180}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a short Python snippet in the workspace (for scratch checks).",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "integer", "default": 60},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish the task after tests pass. Summarize what changed.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

SYSTEM = """You are HIKARI, an autonomous coding agent working inside a sandboxed repository.

Workflow:
1. Read the task and list the repository. Use search_text to locate the relevant code.
2. Reproduce the failure with run_tests before editing.
3. Make the smallest correct patch. Do not invent APIs; read the code first.
4. Run run_tests after every edit. If it fails, read the traceback and fix the root cause.
5. Re-read the task statement and check every edge case it mentions (empty input,
   boundary values, separators, mutation, update/recency).
6. call finish only after the full test suite passes following your last edit.

Rules:
- Never touch files outside the workspace. Never use network or destructive commands.
- Do not modify tests. Do not claim success without a passing run_tests in this session.
- If a tool call is rejected, adapt; do not retry the identical command.
- Use edit_file for existing files. Use write_file only for new or very small files,
  and keep each tool call short; truncated tool-call JSON is rejected by the server.
- Use run_python for scratch checks (it avoids shell quoting problems).
"""


@dataclass
class AgentStep:
    index: int
    thought: str
    tool: str
    args: dict
    observation: str
    elapsed_s: float


@dataclass
class AgentResult:
    success: bool
    summary: str
    steps: list[AgentStep] = field(default_factory=list)
    error: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "summary": self.summary,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 2),
            "steps": [s.__dict__ for s in self.steps],
        }


class HikariAgent:
    def __init__(
        self,
        client: LlamaClient,
        workspace: Workspace,
        *,
        max_steps: int = 24,
        max_tokens_per_step: int = 1400,
        verbose: bool = False,
        require_test_pass: bool = True,
        on_step=None,
    ):
        self.client = client
        self.ws = workspace
        self.max_steps = max_steps
        self.max_tokens_per_step = max_tokens_per_step
        self.verbose = verbose
        self.require_test_pass = require_test_pass
        self.on_step = on_step
        self.last_edit_step = 0
        self.last_test_step = 0
        self.last_test_ok_step = 0
        self.changed: set[str] = set()
        self.task = ""
        self.reviews = 0
        self.recent_calls: list[str] = []
        self.block_run_python = False

    def _review(self) -> str:
        """Strict second pass: compare the task statement with the changed code."""
        files = []
        for rel in sorted(self.changed)[:4]:
            try:
                files.append(f"--- {rel} ---\n{self.ws.read_file(rel, 1, 220)}")
            except Exception:  # noqa: BLE001
                continue
        prompt = (
            "TASK:\n" + self.task.strip() + "\n\nCHANGED FILES:\n" + "\n\n".join(files) +
            "\n\nAll visible tests currently pass. Check EVERY sentence of the task statement "
            "against the changed code. Reply with exactly `LGTM` if all requirements are met. "
            "Otherwise list only the concrete requirements that are missing or wrong, one per line."
        )
        try:
            res = self.client.chat(
                [{"role": "system", "content": "You are a strict senior code reviewer. Be terse."},
                 {"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=350, enable_thinking=False, timeout=300,
            )
            return res.content.strip()
        except Exception as exc:  # noqa: BLE001
            return f"LGTM (review unavailable: {exc})"

    def _dispatch(self, name: str, args: dict, step: int) -> tuple[str, bool]:
        """Return (observation, finished)."""
        try:
            if name == "list_files":
                return self.ws.list_files(args.get("path", ".")), False
            if name == "read_file":
                return self.ws.read_file(
                    args["path"], int(args.get("start_line", 1)), int(args.get("end_line", 0))
                ), False
            if name == "search_text":
                return self.ws.search_text(
                    args["pattern"], args.get("path", "."), int(args.get("max_results", 60))
                ), False
            if name == "write_file":
                obs = self.ws.write_file(args["path"], args["content"])
                self.last_edit_step = step
                self.changed.add(args["path"])
                return obs, False
            if name == "edit_file":
                obs = self.ws.edit_file(args["path"], args["old_text"], args["new_text"])
                self.last_edit_step = step
                self.changed.add(args["path"])
                return obs, False
            if name == "run_command":
                cmd = args["command"]
                r = self.ws.run_command(cmd, int(args.get("timeout", 120)))
                if "pytest" in cmd.lower():
                    self.last_test_step = step
                    if r.ok:
                        self.last_test_ok_step = step
                return f"exit={r.returncode}\n{r.output}", False
            if name == "run_tests":
                r = self.ws.run_tests(int(args.get("timeout", 180)))
                self.last_test_step = step
                if r.ok:
                    self.last_test_ok_step = step
                return f"exit={r.returncode}\n{r.output}", False
            if name == "run_python":
                if self.block_run_python:
                    return (
                        "TOOL ERROR: run_python is disabled for this task after a malformed call. "
                        "Use write_file to create a scratch .py file and run_command to execute it.",
                        False,
                    )
                r = self.ws.run_python(args["code"], int(args.get("timeout", 60)))
                return f"exit={r.returncode}\n{r.output}", False
            if name == "finish":
                if self.require_test_pass and (
                    self.last_test_step == 0 or self.last_test_ok_step < self.last_edit_step
                ):
                    return (
                        "FINISH BLOCKED: the test suite has not passed after your last edit. "
                        "Run run_tests, fix failures, then finish.",
                        False,
                    )
                if self.reviews < 2 and self.changed:
                    self.reviews += 1
                    findings = self._review()
                    if not findings.upper().startswith("LGTM"):
                        return (
                            "REVIEW BLOCKED. A strict reviewer found unmet task requirements:\n"
                            + findings[:2500]
                            + "\nFix them, run tests again, then finish.",
                            False,
                        )
                return args.get("summary", "finished"), True
            return f"unknown tool: {name}", False
        except ToolError as exc:
            return f"TOOL ERROR: {exc}", False
        except KeyError as exc:
            return f"TOOL ERROR: missing argument {exc}", False

    def _emit(self, step: AgentStep) -> None:
        if self.on_step is None:
            return
        try:
            self.on_step(step)
        except Exception:  # noqa: BLE001
            pass

    def run(self, task: str, *, reset: bool = False) -> AgentResult:
        t0 = time.time()
        self.last_edit_step = 0
        self.last_test_step = 0
        self.last_test_ok_step = 0
        self.changed = set()
        self.task = task
        self.reviews = 0
        self.recent_calls = []
        self.block_run_python = False
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": task},
        ]
        steps: list[AgentStep] = []
        no_tool = 0
        malformed = 0
        for i in range(1, self.max_steps + 1):
            try:
                res = self.client.chat(
                    messages,
                    tools=TOOL_SPECS,
                    temperature=0.0,
                    max_tokens=self.max_tokens_per_step,
                    enable_thinking=False,
                    timeout=900,
                )
            except Exception as exc:  # noqa: BLE001
                text = str(exc)
                if "malformed tool call" in text.lower() or "parse tool call" in text.lower():
                    malformed += 1
                    self.block_run_python = True
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your previous tool call was malformed or truncated. Do not repeat it. "
                            "Do not use run_python again for this task. Use edit_file with a small exact "
                            "patch for existing files, or write a short scratch file and run it with run_command."
                        ),
                    })
                    if malformed >= 3:
                        return AgentResult(False, "", steps, "repeated malformed tool calls", time.time() - t0)
                    continue
                return AgentResult(False, "", steps, f"model error: {exc}", time.time() - t0)

            calls = res.tool_calls
            assistant: dict[str, Any] = {"role": "assistant", "content": res.content or ""}
            if calls:
                assistant["tool_calls"] = calls
                messages.append(assistant)
                for call in calls:
                    fn = call.get("function", {}) if isinstance(call, dict) else {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    else:
                        args = raw_args or {}
                    key = name + ":" + json.dumps(args, sort_keys=True, ensure_ascii=False)[:600]
                    if self.recent_calls.count(key) >= 2:
                        obs, finished = (
                            "REPETITION BLOCKED: this exact tool call was already tried twice. "
                            "Change approach; do not repeat it.",
                            False,
                        )
                    else:
                        self.recent_calls.append(key)
                        self.recent_calls = self.recent_calls[-24:]
                        obs, finished = self._dispatch(name, args, i)
                    steps.append(AgentStep(i, res.content[:500], name, args, obs[:4000], res.elapsed_s))
                    self._emit(steps[-1])
                    if self.verbose:
                        print(f"[{i}] {name} {json.dumps(args, ensure_ascii=False)[:200]} -> {obs[:300]}")
                    if finished:
                        return AgentResult(True, obs, steps, "", time.time() - t0)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.get("id", f"call_{i}_{name}"),
                        "content": obs[:6000],
                    })
                continue

            # Fallback: model described a tool call as text/JSON.
            parsed = extract_json_tool_call(res.content)
            if parsed:
                name = parsed.get("name") or parsed.get("tool") or ""
                args = parsed.get("arguments") or parsed.get("args") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                obs, finished = self._dispatch(name, args, i)
                steps.append(AgentStep(i, res.content[:500], name, args, obs[:4000], res.elapsed_s))
                self._emit(steps[-1])
                messages.append({"role": "assistant", "content": res.content})
                messages.append({"role": "user", "content": f"<tool_response>\n{obs[:6000]}\n</tool_response>"})
                if finished:
                    return AgentResult(True, obs, steps, "", time.time() - t0)
                continue

            no_tool += 1
            messages.append({"role": "assistant", "content": res.content})
            if no_tool >= 3:
                return AgentResult(False, res.content[-1000:], steps, "agent stopped calling tools", time.time() - t0)
            messages.append({
                "role": "user",
                "content": "Continue the task using tools. Run the tests before finishing, then call finish.",
            })

        return AgentResult(False, "", steps, f"max steps ({self.max_steps}) reached", time.time() - t0)
