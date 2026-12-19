"""Start a fresh 16k llama-server, run one benchmark suite, stop the server.

Usage:
    python scripts/run_suite.py mbpp --limit 100 --seed 0 --out mbpp
    python scripts/run_suite.py gsm8k --limit 100 --out gsm8k
    python scripts/run_suite.py agentic --max-steps 24 --out agentic

Why: the long-lived server proved unstable across idle periods on this build.
Each suite gets a clean process; the JSON result is written incrementally.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hikari.profiles import get_profile  # noqa: E402

LLAMA = ROOT / "vendor" / "llama" / "llama-server.exe"
PROFILE = get_profile(os.environ.get("HIKARI_PROFILE", "qwen35-4b"))
MODEL = PROFILE.gguf
PORT = int(os.environ.get("HIKARI_LLAMA_PORT", "8765"))
CTX = int(os.environ.get("HIKARI_SUITE_CTX", str(PROFILE.ctx)))
KV = os.environ.get("HIKARI_SUITE_KV", PROFILE.kv)
BATCH = int(os.environ.get("HIKARI_SUITE_BATCH", str(PROFILE.batch)))
UBATCH = int(os.environ.get("HIKARI_SUITE_UBATCH", str(PROFILE.ubatch)))

SERVER_ARGS = [
    str(LLAMA), "-m", str(MODEL),
    "--host", "127.0.0.1", "--port", str(PORT),
    "--ctx-size", str(CTX), "-ngl", PROFILE.ngl, "--device", "CUDA0",
]
if PROFILE.load_mode:
    SERVER_ARGS += ["--load-mode", PROFILE.load_mode]
SERVER_ARGS += [
    "--flash-attn", "on", "--cache-type-k", KV, "--cache-type-v", KV,
    "--batch-size", str(BATCH), "--ubatch-size", str(UBATCH),
    "--threads", "4",
    "--parallel", str(PROFILE.parallel),
    "--ctx-checkpoints", str(PROFILE.checkpoints), "--cache-ram", str(PROFILE.cache_ram),
    "--jinja", "--metrics", "--no-webui",
    *PROFILE.extra,
]
if getattr(PROFILE, "mmproj", None):
    SERVER_ARGS += ["--mmproj", str(PROFILE.mmproj)]


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    if not MODEL.exists():
        print(f"model missing: {MODEL}", file=sys.stderr)
        return 2
    if not os.environ.get("HIKARI_SKIP_FIT"):
        ram = os.environ.get("HIKARI_RAM_GB", "4")
        fit = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_model_fit.py"),
             "--profile", PROFILE.name, "--ctx", str(CTX), "--ram", ram, "--vram", "8"],
            cwd=ROOT,
        )
        if fit.returncode != 0:
            print("Model does not fit the configured memory budget; aborting.", file=sys.stderr)
            return 2
    suite = sys.argv[1]
    extra = sys.argv[2:]
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    out = open(logs / f"server_{suite}.out.log", "w", encoding="utf-8")
    err = open(logs / f"server_{suite}.err.log", "w", encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    proc = subprocess.Popen(SERVER_ARGS, cwd=ROOT, stdout=out, stderr=err, env=env)
    (logs / "server.pid").write_text(str(proc.pid), encoding="ascii")
    try:
        for _ in range(90):
            try:
                if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                raise SystemExit(f"server exited early, see logs/server_{suite}.err.log")
            time.sleep(2)
        else:
            raise SystemExit("server did not become healthy")
        print(f"server ready (ctx={CTX}, pid={proc.pid}); running {suite}", flush=True)
        env2 = {**env, "PYTHONPATH": str(ROOT / "src"), "HF_HOME": str(ROOT / "datasets" / "hf_cache")}
        env2.setdefault("HIKARI_CTX", str(CTX))
        env2.setdefault("HIKARI_BASE_URL", f"http://127.0.0.1:{PORT}")
        env2.setdefault("HIKARI_LLAMA_PORT", str(PORT))
        rc = subprocess.call([sys.executable, "-u", "-m", f"hikari.bench.{suite}", *extra], cwd=ROOT, env=env2)
        return rc
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, text=True)
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        out.close()
        err.close()


if __name__ == "__main__":
    raise SystemExit(main())
