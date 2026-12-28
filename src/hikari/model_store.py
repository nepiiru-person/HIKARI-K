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

from . import model_registry
from .model_registry import CatalogEntry, RemoteFile
from .profiles import PROFILES, ROOT, get_profile

MODELS_DIR = ROOT / "models"
DISK_MARGIN_BYTES = 512 * 1024 * 1024
SHARED_QWEN4_ENGRAM = "qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf"
SHARED_QWEN4_MMPROJ = "qwen4-35b-a3b/mmproj/mmproj-F16.gguf"

CATALOG: dict[str, CatalogEntry] = {}


def reload_catalog() -> None:
    doc = model_registry.load_doc()
    _profiles, catalog = model_registry.build_runtime(doc)
    CATALOG.clear()
    CATALOG.update(catalog)


reload_catalog()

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
    entry = CATALOG.get(profile_name)
    targets: list[Path] = []
    if entry is not None:
        for f in entry.files:
            if getattr(f, "shared", False):
                continue
            target = (_models_dir() / f.dest).resolve()
            if target not in targets:
                targets.append(target)
    if not targets:
        targets = [p.gguf.resolve()]
    for target in targets:
        if root not in target.parents:
            return {"ok": False, "error": "refusing to delete outside models directory"}
    existing = [t for t in targets if t.exists()]
    if not existing:
        return {"ok": False, "error": f"model file is already missing: {p.gguf.name}"}
    freed = 0
    deleted: list[str] = []
    try:
        for target in existing:
            freed += target.stat().st_size
            target.unlink()
            deleted.append(str(target))
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "profile": profile_name,
        "path": deleted[0],
        "deleted_files": deleted,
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


def start_download(profile_name: str, display_profile: str | None = None) -> dict:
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
        "profile": display_profile or profile_name,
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
