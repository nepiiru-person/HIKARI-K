"""Shared helpers for benchmarks: reproducible result files and environment capture."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

from ..config import RESULTS_DIR

try:
    from importlib.metadata import version as _pkg_version
except Exception:  # noqa: BLE001
    _pkg_version = None


def now_stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def gpu_snapshot() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        rows = []
        for line in out:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                rows.append({
                    "index": parts[0], "name": parts[1],
                    "mem_used_mib": int(float(parts[2])), "mem_total_mib": int(float(parts[3])),
                    "util_pct": float(parts[4]), "power_w": float(parts[5]),
                })
        return rows
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]


def env_info() -> dict:
    info = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": __import__("os").cpu_count(),
        "cwd": str(Path.cwd()),
        "gpu": gpu_snapshot(),
    }
    if _pkg_version is not None:
        for pkg in ("torch", "transformers"):
            try:
                info[pkg] = _pkg_version(pkg)
            except Exception:  # noqa: BLE001
                pass
    return info


def save_result(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload.setdefault("name", name)
    payload.setdefault("finished_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    latest = RESULTS_DIR / f"{name}.json"
    latest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    history = RESULTS_DIR / "history"
    history.mkdir(exist_ok=True)
    (history / f"{name}_{now_stamp()}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return latest


def memwatch(stop_flag, out: dict, interval: float = 1.5):
    """Poll GPU memory in a background thread while a long request runs."""
    import threading
    peak = 0
    stop_flag = stop_flag if stop_flag is not None else threading.Event()
    while not stop_flag.is_set():
        for g in gpu_snapshot():
            peak = max(peak, g.get("mem_used_mib", 0))
        time.sleep(interval)
    out["peak_vram_mib"] = peak
