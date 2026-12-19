"""Project paths and runtime settings. Everything stays inside the project root."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("HIKARI_ROOT", Path(__file__).resolve().parents[2]))

MODELS_DIR = ROOT / "models"
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"
BENCH_DIR = ROOT / "benchmarks"

MODEL_GGUF = MODELS_DIR / "qwen35-4b" / "Qwen3.5-4B-Q4_K_M.gguf"
LLAMA_SERVER = ROOT / "vendor" / "llama" / "llama-server.exe"

def _port_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if 1 <= value <= 65535 else default


LLAMA_PORT = _port_env("HIKARI_LLAMA_PORT", 8766)
OPENAI_PORT = _port_env("HIKARI_OPENAI_PORT", 8765)
GUI_PORT = _port_env("HIKARI_GUI_PORT", 8770)

# Clients can talk to either the standalone llama-server or the GUI OpenAI gateway
# (both default to 8765; the GUI sidecar uses 8766 for its internal llama-server).
BASE_URL = os.environ.get("HIKARI_BASE_URL", f"http://127.0.0.1:{OPENAI_PORT}")
MODEL_NAME = os.environ.get("HIKARI_MODEL", "qwen3.5-4b")
CTX_SIZE = int(os.environ.get("HIKARI_CTX", "262144"))

# Keep Hugging Face caches inside the project, per the workspace constraint.
os.environ.setdefault("HF_HOME", str(DATASETS_DIR / "hf_cache"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DATASETS_DIR / "hf_cache" / "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(DATASETS_DIR / "hf_cache" / "transformers"))

for _d in (RESULTS_DIR, LOGS_DIR, DATASETS_DIR, BENCH_DIR):
    _d.mkdir(parents=True, exist_ok=True)
