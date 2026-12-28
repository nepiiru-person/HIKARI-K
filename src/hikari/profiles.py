"""Model runtime profiles loaded from ``models.json``.

All model definitions now live in the project JSON file (see
``src/hikari/model_registry.py``).  This module keeps the historical public API
(``PROFILES`` / ``get_profile`` / ``ModelProfile``) used by scripts and tests.
"""
from __future__ import annotations

from pathlib import Path

from . import model_registry
from .model_registry import ROOT, ModelProfile

QWEN4_MMPROJ = ROOT / "models" / "qwen4-35b-a3b" / "mmproj" / "mmproj-F16.gguf"
QWEN4_LOOP_GGUF = ROOT / "vendor" / "looped-qwen4" / "looped-qwen4-loop.gguf"
QWEN4_LOOP_SERVER = ROOT / "vendor" / "llama-qwen4-loop" / "llama-server.exe"

PROFILES: dict[str, ModelProfile] = {}


def reload() -> None:
    doc = model_registry.load_doc()
    profiles, _catalog = model_registry.build_runtime(doc)
    PROFILES.clear()
    PROFILES.update(profiles)


def get_profile(name: str | None) -> ModelProfile:
    key = name or "qwen35-4b"
    if key not in PROFILES:
        raise KeyError(f"unknown profile {key!r}; choices: {sorted(PROFILES)}")
    return PROFILES[key]


reload()
