"""End-to-end agentic coding benchmark: fix real failing repositories.

Each task lives in benchmarks/agentic/<name>/ with:
  task.md          - instruction shown to the agent
  repo/            - workspace copy
  hidden/          - tests the agent never sees (used for verification)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ..agent import HikariAgent
from ..client import LlamaClient
from ..config import BENCH_DIR, LOGS_DIR
from ..sandbox import Workspace, run_python_file
from .common import env_info, save_result

TASKS_DIR = BENCH_DIR / "agentic"

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None


def verify(workdir: Path, hidden_dir: Path) -> tuple[bool, str]:
    if not hidden_dir.is_dir():
        return False, "missing hidden tests"
    for test in sorted(hidden_dir.glob("*.py")):
        dst = workdir / "tests" / f"test_hidden_{test.stem}.py"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(test, dst)
    # Import path for src layout.
    (workdir / "conftest.py").write_text(
        "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parent / 'src'))\n",
        encoding="utf-8",
    )
    scripts = sorted((workdir / "tests").glob("test_hidden_*.py"))
    outputs = []
    ok = True
    for s in scripts:
        import subprocess, os, sys
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(s)], cwd=workdir,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            env={**os.environ, "PYTHONPATH": str(workdir / "src"), "PYTHONIOENCODING": "utf-8"},
        )
        outputs.append(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            ok = False
    return ok, "\n".join(outputs)[-4000:]


def _memory_watch(stop, out: dict) -> None:
    if psutil is None:
        return
    import os
    import time
    me = psutil.Process(os.getpid())
    srv = None
    try:
        pid_file = LOGS_DIR / "server.pid"
        if pid_file.exists():
            srv = psutil.Process(int(pid_file.read_text().strip()))
    except Exception:  # noqa: BLE001
        srv = None
    while not stop.is_set():
        try:
            out["harness_peak_mb"] = max(out.get("harness_peak_mb", 0), round(me.memory_info().rss / 1e6, 1))
            if srv is not None:
                out["server_peak_mb"] = max(out.get("server_peak_mb", 0), round(srv.memory_info().rss / 1e6, 1))
            out["system_peak_gb"] = max(out.get("system_peak_gb", 0), round(psutil.virtual_memory().used / 1e9, 2))
        except Exception:  # noqa: BLE001
            break
        time.sleep(0.5)


def run_task(name: str, max_steps: int, max_tokens_step: int = 700) -> dict:
    src = TASKS_DIR / name
    if not (src / "repo").is_dir():
        return {"task": name, "resolved": False, "error": "task repo missing"}
    work = TASKS_DIR.parent.parent / "results" / "tmp" / f"agent_{name}_{int(time.time())}"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(src / "repo", work)
    task = (src / "task.md").read_text(encoding="utf-8")
    client = LlamaClient(timeout=1200)
    ws = Workspace(work)
    agent = HikariAgent(client, ws, max_steps=max_steps, max_tokens_per_step=max_tokens_step, verbose=True)
    t0 = time.time()
    stop = __import__("threading").Event()
    mem = {}
    th = __import__("threading").Thread(target=_memory_watch, args=(stop, mem), daemon=True)
    th.start()
    result = agent.run(task)
    ok, test_out = verify(work, src / "hidden")
    stop.set()
    th.join(timeout=2)
    return {
        "task": name,
        "resolved": bool(ok),
        "agent_success": result.success,
        "summary": result.summary[:1000],
        "error": result.error,
        "steps": len(result.steps),
        "elapsed_s": round(time.time() - t0, 1),
        "harness_peak_mb": mem.get("harness_peak_mb"),
        "server_peak_mb": mem.get("server_peak_mb"),
        "system_peak_gb": mem.get("system_peak_gb"),
        "hidden_tests": test_out,
        "workspace": str(work),
        "trace": result.to_dict(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--max-tokens-step", type=int, default=700)
    ap.add_argument("--out", default="agentic")
    args = ap.parse_args()
    names = [x for x in args.tasks.split(",") if x] or sorted(
        p.name for p in TASKS_DIR.iterdir() if (p / "repo").is_dir()
    )
    payload = {"env": env_info(), "config": vars(args), "tasks": []}
    for name in names:
        print(f"== {name} ==", flush=True)
        row = run_task(name, args.max_steps, args.max_tokens_step)
        print(json.dumps({k: row[k] for k in row if k != "trace"}, ensure_ascii=False)[:1500], flush=True)
        payload["tasks"].append(row)
        save_result(args.out, payload)
    resolved = sum(1 for r in payload["tasks"] if r["resolved"])
    payload["summary"] = {
        "tasks": len(payload["tasks"]), "resolved": resolved,
        "resolve_rate": round(resolved / len(payload["tasks"]), 4) if payload["tasks"] else 0.0,
        "avg_steps": round(sum(r["steps"] for r in payload["tasks"]) / max(1, len(payload["tasks"])), 2),
    }
    save_result(args.out, payload)
    print("SUMMARY", json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
