"""Model catalog, download jobs, and local deletion for HIKARI-K.

Downloads are user-initiated (GUI model action button or scripts/models.py) and
land under ``models/<profile>/``. Shared artifacts such as the Qwen4 Engram
table live in ``models/qwen4-35b-a3b/engram/`` and are reused by all Qwen4
quantizations.
"""
from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .profiles import PROFILES, ROOT, get_profile

MODELS_DIR = ROOT / "models"
DISK_MARGIN_BYTES = 512 * 1024 * 1024
SHARED_QWEN4_ENGRAM = "qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf"
SHARED_QWEN4_MMPROJ = "qwen4-35b-a3b/mmproj/mmproj-F16.gguf"
_QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
_QWEN4_ENGRAM_REPO_FILE = "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf"
_QWEN4_ENGRAM_BYTES = 11_520_258_240
_QWEN4_MMPROJ_BYTES = 899_283_200


@dataclass(frozen=True)
class RemoteFile:
    repo_file: str
    dest: str  # relative to MODELS_DIR, POSIX separators
    size_bytes: int = 0


@dataclass(frozen=True)
class CatalogEntry:
    repo_id: str
    files: tuple[RemoteFile, ...]


def _single(repo_id: str, repo_file: str, dest: str, size_bytes: int) -> CatalogEntry:
    return CatalogEntry(repo_id, (RemoteFile(repo_file, dest, size_bytes),))


def _qwen4(main_file: str, dest: str, size_bytes: int) -> CatalogEntry:
    return CatalogEntry(
        _QWEN4_REPO,
        (
            RemoteFile(main_file, dest, size_bytes),
            RemoteFile(_QWEN4_ENGRAM_REPO_FILE, SHARED_QWEN4_ENGRAM, _QWEN4_ENGRAM_BYTES),
            RemoteFile("mmproj-F16.gguf", SHARED_QWEN4_MMPROJ, _QWEN4_MMPROJ_BYTES),
        ),
    )


def _qwen4_text(main_file: str, dest: str, size_bytes: int) -> CatalogEntry:
    # Looped text-only profiles do not load the vision projector.
    return CatalogEntry(
        _QWEN4_REPO,
        (
            RemoteFile(main_file, dest, size_bytes),
            RemoteFile(_QWEN4_ENGRAM_REPO_FILE, SHARED_QWEN4_ENGRAM, _QWEN4_ENGRAM_BYTES),
        ),
    )


CATALOG: dict[str, CatalogEntry] = {
    "qwen35-4b": _single(
        "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf",
        "qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888,
    ),
    "ornith-15-9b": _single(
        "ornith-ai/Ornith-1.5-9B-GGUF", "Ornith-1.5-9B-Q4_K_M.gguf",
        "ornith-15-9b/Ornith-1.5-9B-Q4_K_M.gguf", 5_780_090_816,
    ),
    "ornith-15-9b-163k": _single(
        "ornith-ai/Ornith-1.5-9B-GGUF", "Ornith-1.5-9B-Q4_K_M.gguf",
        "ornith-15-9b/Ornith-1.5-9B-Q4_K_M.gguf", 5_780_090_816,
    ),
    "gemma4-12b": _single(
        "google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf",
        "gemma4-12b/gemma-4-12b-it-qat-q4_0.gguf", 6_975_879_296,
    ),
    "gemma4-26b-a4b": _single(
        "google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf",
        "gemma4-26b-a4b/gemma-4-26B_q4_0-it.gguf", 14_439_363_584,
    ),
    "deepseek-r1-8b": _single(
        "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF", "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
        "deepseek-r1-0528-qwen3-8b/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf", 5_027_785_216,
    ),
    "phi4-mini": _single(
        "unsloth/Phi-4-mini-instruct-GGUF", "Phi-4-mini-instruct-Q4_K_M.gguf",
        "phi-4-mini/Phi-4-mini-instruct-Q4_K_M.gguf", 2_491_874_272,
    ),
    "qwen38-27b-q3": _single(
        "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q3_K_XL.gguf",
        "qwen3.8-27b/Qwen3.8-27B-UD-Q3_K_XL.gguf", 13_146_393_504,
    ),
    "ornith-35b-a3b-q4": _single(
        "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "Ornith-1.5-35B-Q4_K_M.gguf",
        "ornith-15-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf", 21_713_463_040,
    ),
    "ornith-35b-a3b-q3": _single(
        "bartowski/Ornith-1.5-35B-A3B-GGUF", "Ornith-1.5-35B-A3B-Q3_K_M.gguf",
        "ornith-15-35b-a3b/Ornith-1.5-35B-A3B-Q3_K_M.gguf", 16_696_952_480,
    ),
    "ornith-35b-a3b-q2": _single(
        "bartowski/Ornith-1.5-35B-A3B-GGUF", "Ornith-1.5-35B-A3B-Q2_K.gguf",
        "ornith-15-35b-a3b/Ornith-1.5-35B-A3B-Q2_K.gguf", 13_085_779_616,
    ),
    "qwen4-35b-a3b-131k": _qwen4(
        "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        9_752_076_384,
    ),
    "qwen4-35b-a3b-q4-xl": _qwen4(
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        24_719_106_144,
    ),
    "qwen4-35b-a3b-q2-xl": _qwen4(
        "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        16_161_538_144,
    ),
    "qwen4-35b-a3b-iq2-xxs": _qwen4(
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        11_876_524_128,
    ),
    "qwen4-35b-a3b-iq2-xxs-loop": _qwen4_text(
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        11_876_524_128,
    ),
    "qwen4-35b-a3b-iq1s-loop": _qwen4_text(
        "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        9_752_076_384,
    ),
    "qwen4-35b-a3b-iq2-xxs-loop-vision": _qwen4(
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        11_876_524_128,
    ),
    "qwen4-35b-a3b-iq1s-loop-vision": _qwen4(
        "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        9_752_076_384,
    ),
    "qwen4-35b-a3b-iq2-xxs-loop-vision-150k": _qwen4(
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        11_876_524_128,
    ),
    "qwen4-35b-a3b-iq1s-loop-vision-150k": _qwen4(
        "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        9_752_076_384,
    ),
    "qwen4-35b-a3b-q4": _single(
        "bartowski/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_K_M.gguf",
        "qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf", 37_308_182_816,
    ),
    "qwen4-35b-a3b-q3": _single(
        "bartowski/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q3_K_M.gguf",
        "qwen4-35b-a3b/Qwen4-35B-A3B-Q3_K_M.gguf", 29_715_747_104,
    ),
    "bonsai-25-27b-q2": _single(
        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        "bonsai-25-27b/Ternary-Bonsai-2.5-27B-Q2_0.gguf", 7_673_194_848,
    ),
    "bonsai-25-27b-ptq": _single(
        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        "bonsai-25-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", 5_993_834_848,
    ),
}

_LOCK = threading.Lock()
_JOB: dict | None = None
# jobs in tests / callers may pass an alternative models directory
_models_dir_override: Path | None = None


def _models_dir() -> Path:
    return _models_dir_override or MODELS_DIR


def catalog_entry(profile_name: str) -> CatalogEntry | None:
    return CATALOG.get(profile_name)


def required_files(profile_name: str) -> list[Path]:
    get_profile(profile_name)  # validate
    entry = CATALOG.get(profile_name)
    if entry is not None:
        return [_models_dir() / f.dest for f in entry.files]
    return [get_profile(profile_name).gguf]


def is_profile_available(profile_name: str) -> bool:
    try:
        files = required_files(profile_name)
    except KeyError:
        return False
    return all(p.exists() for p in files)


def profile_size_bytes(profile_name: str) -> int:
    entry = CATALOG.get(profile_name)
    if entry is not None:
        return sum(f.size_bytes for f in entry.files)
    p = get_profile(profile_name)
    if p.gguf.exists():
        return p.gguf.stat().st_size
    return int(p.weights_gb * 1e9)


def missing_bytes(profile_name: str) -> int:
    entry = CATALOG.get(profile_name)
    if entry is None:
        p = get_profile(profile_name)
        return 0 if p.gguf.exists() else int(p.weights_gb * 1e9)
    total = 0
    for f in entry.files:
        target = _models_dir() / f.dest
        if not target.exists():
            total += f.size_bytes
    return total


def delete_model(profile_name: str) -> dict:
    p = get_profile(profile_name)
    root = _models_dir().resolve()
    target = p.gguf.resolve()
    if root not in target.parents:
        return {"ok": False, "error": "refusing to delete outside models directory"}
    if not target.exists():
        return {"ok": False, "error": f"model file is already missing: {target.name}"}
    try:
        freed = target.stat().st_size
        target.unlink()
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "profile": profile_name,
        "path": str(target),
        "freed_bytes": freed,
        "freed_gb": round(freed / 1e9, 2),
    }


def _public_job(job: dict) -> dict:
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    if job.get("status") == "downloading":
        progress = _progress_bytes(job)
        total = int(job.get("total_bytes") or 0)
        out["bytes"] = min(progress, total) if total else progress
        out["pct"] = round(100.0 * out["bytes"] / total, 1) if total else 0.0
    return out


def _progress_bytes(job: dict) -> int:
    total = 0
    for target in job.get("_targets", ()):
        try:
            if target.exists():
                total += target.stat().st_size
        except OSError:
            pass
    stage: Path | None = job.get("_stage")
    if stage is not None and stage.exists():
        for root, _dirs, files in os.walk(stage):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
    return total


def _set_job(**kwargs) -> None:
    with _LOCK:
        if _JOB is not None:
            _JOB.update(kwargs)


def _download_worker(job: dict, entry: CatalogEntry, missing: list[tuple[RemoteFile, Path]]) -> None:
    stage: Path = job["_stage"]
    try:
        from huggingface_hub import hf_hub_download

        for idx, (rf, target) in enumerate(missing):
            _set_job(current_file=rf.dest, files_done=idx)
            target.parent.mkdir(parents=True, exist_ok=True)
            path = hf_hub_download(
                repo_id=entry.repo_id,
                filename=rf.repo_file,
                local_dir=str(stage),
            )
            src = Path(path)
            if not src.exists():
                raise RuntimeError(f"download did not produce {rf.repo_file}")
            if target.exists():
                target.unlink()
            shutil.move(str(src), str(target))
            _set_job(files_done=idx + 1)
        shutil.rmtree(stage.parent, ignore_errors=True)
        with _LOCK:
            if _JOB is not None:
                _JOB.update(
                    status="done",
                    current_file="",
                    finished_at=time.time(),
                    bytes=_JOB.get("total_bytes", 0),
                    pct=100.0,
                )
    except Exception as exc:  # noqa: BLE001
        with _LOCK:
            if _JOB is not None:
                _JOB.update(status="error", error=str(exc), finished_at=time.time())


def start_download(profile_name: str) -> dict:
    """Start a background download of the profile's catalog files."""
    global _JOB
    if profile_name not in PROFILES:
        return {"ok": False, "error": f"unknown profile: {profile_name}"}
    entry = CATALOG.get(profile_name)
    if entry is None:
        return {"ok": False, "error": f"no download source is configured for {profile_name}"}
    with _LOCK:
        if _JOB is not None and _JOB.get("status") == "downloading":
            return {"ok": False, "error": f"download already in progress: {_JOB['profile']}"}
    if is_profile_available(profile_name):
        return {"ok": False, "error": "model is already installed"}
    missing = []
    for rf in entry.files:
        target = _models_dir() / rf.dest
        if not target.exists():
            missing.append((rf, target))
    if not missing:
        return {"ok": False, "error": "required files are already present"}
    total_bytes = sum(rf.size_bytes for rf, _ in missing)
    free = shutil.disk_usage(_models_dir().anchor or _models_dir()).free
    if free < total_bytes + DISK_MARGIN_BYTES:
        return {
            "ok": False,
            "error": (
                f"not enough free disk space: need {total_bytes / 1e9:.1f} GB "
                f"(+0.5 GB margin), free {free / 1e9:.1f} GB"
            ),
        }
    stage = _models_dir() / "_downloads" / profile_name
    stage.mkdir(parents=True, exist_ok=True)
    job = {
        "id": uuid.uuid4().hex[:8],
        "profile": profile_name,
        "repo_id": entry.repo_id,
        "status": "downloading",
        "started": time.time(),
        "finished_at": 0.0,
        "total_bytes": total_bytes,
        "bytes": 0,
        "pct": 0.0,
        "files_total": len(missing),
        "files_done": 0,
        "current_file": missing[0][0].dest,
        "error": "",
        "_stage": stage,
        "_targets": [target for _, target in missing],
    }
    with _LOCK:
        if _JOB is not None and _JOB.get("status") == "downloading":
            return {"ok": False, "error": f"download already in progress: {_JOB['profile']}"}
        _JOB = job
        threading.Thread(target=_download_worker, args=(job, entry, missing), daemon=True).start()
        return {"ok": True, "download": _public_job(job)}


def download_snapshot() -> dict | None:
    with _LOCK:
        if _JOB is None:
            return None
        return _public_job(_JOB)
