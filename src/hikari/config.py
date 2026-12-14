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

BASE_URL = os.environ.get("HIKARI_BASE_URL", "http://127.0.0.1:8765")
MODEL_NAME = os.environ.get("HIKARI_MODEL", "qwen3.5-4b")
CTX_SIZE = int(os.environ.get("HIKARI_CTX", "262144"))

# Keep Hugging Face caches inside the project, per the workspace constraint.
os.environ.setdefault("HF_HOME", str(DATASETS_DIR / "hf_cache"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DATASETS_DIR / "hf_cache" / "datasets"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(DATASETS_DIR / "hf_cache" / "transformers"))

for _d in (RESULTS_DIR, LOGS_DIR, DATASETS_DIR, BENCH_DIR):
    _d.mkdir(parents=True, exist_ok=True)
