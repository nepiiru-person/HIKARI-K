"""Local tuning profiles: storage, hardware fingerprinting, and candidates.

Machine-specific tuning results live in ``tuning.json`` (gitignored by
default) instead of being hard-coded in the model registry or launcher.
Each profile key contains up to two sections:

* ``auto``   - written by the background tuner; only applied when the
               hardware and model/engine fingerprint still match.
* ``manual`` - written by the user (TUI, CLI, or direct JSON edit); takes
               precedence over ``auto`` and is applied with a warning when
               the hardware differs.

The built-in baseline in the launcher stays portable for other machines.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import psutil  # type: ignore
except Exception:  # noqa: BLE001
    psutil = None

from .config import ROOT

TUNING_VERSION = 1
DEFAULT_TUNING_PATH = ROOT / "tuning.json"
_TRIM_MODES = ("off", "continuous", "after_load")
_DEVICE_RE = re.compile(r"^CUDA\d+(,CUDA\d+)*$")


# ---------------------------------------------------------------------------
# paths and JSON I/O
# ---------------------------------------------------------------------------
def tuning_path(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        p = Path(path)
        return p if p.is_absolute() else ROOT / p
    raw = os.environ.get("HIKARI_TUNING_JSON", "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else ROOT / p
    return DEFAULT_TUNING_PATH


def empty_store() -> dict[str, Any]:
    return {"version": TUNING_VERSION, "profiles": {}}


def _normalize_store(raw: Any) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    if not isinstance(raw, dict):
        return empty_store(), ["tuning.json is not a JSON object; ignoring"]
    profiles = raw.get("profiles")
    if not isinstance(profiles, dict):
        profiles = {}
        if "profiles" in raw:
            warnings.append("tuning.json 'profiles' is not an object; ignoring")
    clean: dict[str, Any] = {}
    for key, entry in profiles.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            warnings.append(f"ignoring invalid tuning profile {key!r}")
            continue
        item: dict[str, Any] = {}
        if isinstance(entry.get("target"), dict):
            item["target"] = entry["target"]
        for section in ("auto", "manual"):
            sec = entry.get(section)
            if isinstance(sec, dict) and isinstance(sec.get("config"), dict):
                item[section] = sec
            elif sec is not None:
                warnings.append(f"ignoring invalid '{section}' section in {key}")
        if item:
            clean[key] = item
    named_raw = raw.get("named_tunings")
    named_out: list[dict[str, Any]] = []
    if named_raw is not None:
        if isinstance(named_raw, dict):
            named_items = list(named_raw.values())
        elif isinstance(named_raw, list):
            named_items = named_raw
        else:
            named_items = []
            warnings.append("tuning.json 'named_tunings' is not a list or object; ignoring")
        seen_names: dict[tuple[str, str], int] = {}
        for item in named_items:
            if not isinstance(item, dict):
                warnings.append("ignoring invalid named tuning")
                continue
            name = str(item.get("name") or "").strip()
            target = item.get("target")
            config = item.get("config")
            key = str(target.get("key") or "") if isinstance(target, dict) else ""
            parsed = parse_key(key)
            if not name or len(name) > 80 or not isinstance(target, dict) \
                    or parsed is None or not isinstance(config, dict):
                warnings.append(f"ignoring invalid named tuning {name or key!r}")
                continue
            kind = str(target.get("kind") or ("qwen4" if key.startswith("qwen4-") else "standard"))
            if kind not in ("qwen4", "standard"):
                kind = "qwen4" if key.startswith("qwen4-") else "standard"
            tgt = {"key": key, **parsed, "kind": kind, "title": str(target.get("title") or "")}
            model_id = str(tgt.get("model_id") or "")
            rec = {
                "name": name,
                "model_id": model_id,
                "target": tgt,
                "config": deepcopy(config),
                "metrics": deepcopy(item.get("metrics")) if isinstance(item.get("metrics"), dict) else {},
                "mode": str(item.get("mode") or ""),
                "job_id": str(item.get("job_id") or ""),
                "created_at": str(item.get("created_at") or ""),
                "hardware_fingerprint": str(item.get("hardware_fingerprint") or ""),
            }
            sig = (model_id, name)
            if sig in seen_names:
                named_out[seen_names[sig]] = rec
            else:
                seen_names[sig] = len(named_out)
                named_out.append(rec)
    result: dict[str, Any] = {
        "version": int(raw.get("version") or TUNING_VERSION),
        "profiles": clean,
    }
    if named_out:
        result["named_tunings"] = named_out
    return result, warnings


def load_store(path: str | os.PathLike[str] | None = None, *,
               with_warnings: bool = False) -> Any:
    p = tuning_path(path)
    warnings: list[str] = []
    raw: Any = None
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"failed to read {p.name}: {exc}")
    if raw is None:
        bak = p.with_name(p.name + ".bak")
        if p.exists() and bak.exists():
            try:
                raw = json.loads(bak.read_text(encoding="utf-8"))
                warnings.append(f"recovered {p.name} from {bak.name}")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"failed to read {bak.name}: {exc}")
    store, more = _normalize_store(raw if raw is not None else empty_store())
    warnings.extend(more)
    if with_warnings:
        return store, warnings
    return store


def save_store(store: dict[str, Any], path: str | os.PathLike[str] | None = None) -> Path:
    p = tuning_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean: dict[str, Any] = {
        "version": TUNING_VERSION,
        "profiles": {
            k: {s: v for s, v in entry.items()}
            for k, entry in (store.get("profiles") or {}).items()
            if isinstance(k, str) and isinstance(entry, dict)
        },
    }
    named = store.get("named_tunings")
    if isinstance(named, list) and named:
        clean["named_tunings"] = [
            {k: deepcopy(v) for k, v in item.items()}
            for item in named
            if isinstance(item, dict)
        ]
    if p.exists():
        try:
            shutil.copy2(p, p.with_name(p.name + ".bak"))
        except OSError:
            pass
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(clean, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_name, p)
    finally:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
    return p


def list_named_tunings(model_id: str | None = None,
                       path: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    store = load_store(path)
    items = store.get("named_tunings")
    if not isinstance(items, list):
        return []
    out = [deepcopy(item) for item in items if isinstance(item, dict)]
    if model_id is not None:
        out = [item for item in out if str(item.get("model_id") or "") == str(model_id)]
    return out


def get_named_tuning(model_id: str, name: str,
                     path: str | os.PathLike[str] | None = None) -> dict[str, Any] | None:
    for item in list_named_tunings(model_id, path=path):
        if str(item.get("name") or "") == str(name):
            return item
    return None


def save_named_tuning(name: str, target: dict[str, Any], config: dict[str, Any],
                      metrics: dict[str, Any] | None = None, *,
                      mode: str = "", job_id: str = "",
                      hardware: dict[str, Any] | None = None,
                      path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    name_s = str(name or "").strip()
    if not name_s:
        raise ValueError("name is required")
    if len(name_s) > 80:
        raise ValueError("name must be 80 characters or fewer")
    if not isinstance(target, dict):
        raise ValueError("target must be an object")
    key = str(target.get("key") or "")
    parsed = parse_key(key)
    if parsed is None:
        raise ValueError("invalid tuning target key")
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    kind = str(target.get("kind") or ("qwen4" if key.startswith("qwen4-") else "standard"))
    if kind not in ("qwen4", "standard"):
        raise ValueError("target kind must be qwen4 or standard")
    tgt = {"key": key, **parsed, "kind": kind, "title": str(target.get("title") or "")}
    model_id = str(tgt.get("model_id") or "")
    hw = hardware if isinstance(hardware, dict) else {}
    rec: dict[str, Any] = {
        "name": name_s,
        "model_id": model_id,
        "target": tgt,
        "config": deepcopy(config),
        "metrics": deepcopy(metrics) if isinstance(metrics, dict) else {},
        "mode": str(mode or ""),
        "job_id": str(job_id or ""),
        "created_at": now_iso(),
        "hardware_fingerprint": str(hw.get("fingerprint") or ""),
    }
    store = load_store(path)
    items = store.get("named_tunings")
    items = list(items) if isinstance(items, list) else []
    items = [
        item for item in items
        if not (isinstance(item, dict) and str(item.get("model_id") or "") == model_id
                and str(item.get("name") or "") == name_s)
    ]
    items.append(rec)
    store["named_tunings"] = items
    save_store(store, path)
    return deepcopy(rec)


def remove_named_tuning(model_id: str, name: str,
                        path: str | os.PathLike[str] | None = None) -> bool:
    store = load_store(path)
    items = store.get("named_tunings")
    if not isinstance(items, list):
        return False
    new_items = [
        item for item in items
        if not (isinstance(item, dict) and str(item.get("model_id") or "") == str(model_id)
                and str(item.get("name") or "") == str(name))
    ]
    if len(new_items) == len(items):
        return False
    if new_items:
        store["named_tunings"] = new_items
    else:
        store.pop("named_tunings", None)
    save_store(store, path)
    return True


# ---------------------------------------------------------------------------
# keys and target metadata
# ---------------------------------------------------------------------------
def make_key(model_id: str, quant: str, loop: int | None, vision: bool, ctx: int) -> str:
    loop_i = int(loop or 1)
    return (f"{model_id}|{quant or 'default'}|loop{loop_i}|"
            f"vision-{'on' if vision else 'off'}|ctx{int(ctx)}")


def parse_key(key: str) -> dict[str, Any] | None:
    parts = str(key or "").split("|")
    if len(parts) != 5:
        return None
    try:
        loop_i = int(parts[2].removeprefix("loop"))
        ctx_i = int(parts[4].removeprefix("ctx"))
    except ValueError:
        return None
    if not parts[3].startswith("vision-"):
        return None
    return {
        "model_id": parts[0],
        "quant": parts[1],
        "loop": loop_i,
        "vision": parts[3] == "vision-on",
        "ctx": ctx_i,
    }


def target_from_key(key: str, *, kind: str = "qwen4", title: str = "") -> dict[str, Any] | None:
    parsed = parse_key(key)
    if parsed is None:
        return None
    parsed.update({"key": key, "kind": kind, "title": title or parsed["model_id"]})
    return parsed


# ---------------------------------------------------------------------------
# hardware and artifact fingerprints
# ---------------------------------------------------------------------------
def _run_nvidia_smi() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.total,memory.free,pci.bus_id,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:  # noqa: BLE001
        return []
    rows: list[dict[str, Any]] = []
    for line in (out or "").strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "name": parts[1],
                "vram_total_mib": int(float(parts[2])),
                "vram_free_mib": int(float(parts[3])),
                "pci_bus_id": parts[4],
                "driver": parts[5],
            })
        except ValueError:
            continue
    return rows


_HW_CACHE: dict[str, Any] = {"at": 0.0, "value": None}
_HW_CACHE_TTL = 10.0


def clear_hardware_cache() -> None:
    _HW_CACHE["at"] = 0.0
    _HW_CACHE["value"] = None


def detect_hardware(*, force: bool = False) -> dict[str, Any]:
    now = time.monotonic()
    cached = _HW_CACHE.get("value")
    if not force and cached is not None and now - float(_HW_CACHE.get("at") or 0.0) < _HW_CACHE_TTL:
        return deepcopy(cached)
    vm = psutil.virtual_memory() if psutil is not None else None
    cpu = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "") or platform.machine()
    hw: dict[str, Any] = {
        "os": platform.system(),
        "machine": platform.machine(),
        "cpu": cpu.strip(),
        "cpu_threads": os.cpu_count() or 0,
        "ram_total_gb": round(vm.total / 1e9, 2) if vm is not None else 0.0,
        "gpus": _run_nvidia_smi(),
    }
    hw["fingerprint"] = hardware_fingerprint(hw)
    _HW_CACHE["value"] = deepcopy(hw)
    _HW_CACHE["at"] = now
    return hw


def hardware_fingerprint(hw: dict[str, Any] | None) -> str:
    hw = hw or {}
    gpus = sorted(
        (
            {
                "index": g.get("index"),
                "name": str(g.get("name") or ""),
                "vram_total_mib": int(g.get("vram_total_mib") or g.get("total_mib") or 0),
                "pci_bus_id": str(g.get("pci_bus_id") or ""),
            }
            for g in (hw.get("gpus") or [])
        ),
        key=lambda x: (x["pci_bus_id"], x["index"] if x["index"] is not None else 0),
    )
    payload = {
        "os": hw.get("os") or platform.system(),
        "machine": hw.get("machine") or platform.machine(),
        "cpu": str(hw.get("cpu") or "").strip(),
        "ram_total_gb": round(float(hw.get("ram_total_gb") or 0.0), 1),
        "gpus": gpus,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def artifact_fingerprint(entries: dict[str, str | os.PathLike[str] | None]) -> str:
    items = []
    for name in sorted(entries):
        value = entries[name]
        if not value:
            continue
        p = Path(value)
        try:
            size = p.stat().st_size if p.exists() else -1
        except OSError:
            size = -1
        items.append({"name": name, "file": p.name, "size": size})
    raw = json.dumps(items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def artifact_manifest(entries: dict[str, str | os.PathLike[str] | None]) -> dict[str, Any]:
    files = {}
    for name, value in entries.items():
        if not value:
            continue
        p = Path(value)
        try:
            size = p.stat().st_size if p.exists() else None
        except OSError:
            size = None
        files[name] = {"path": str(p), "size": size}
    return {"fingerprint": artifact_fingerprint(entries), "files": files}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate_config(config: Any, kind: str = "qwen4") -> list[str]:
    errors: list[str] = []
    if not isinstance(config, dict):
        return ["config must be an object"]
    for key in ("batch", "ubatch", "threads"):
        if key in config:
            val = config[key]
            if isinstance(val, bool) or not isinstance(val, int):
                errors.append(f"{key} must be an integer")
            elif key == "threads" and not (1 <= val <= 512):
                errors.append("threads must be 1..512")
            elif key in ("batch", "ubatch") and not (1 <= val <= 131072):
                errors.append(f"{key} must be 1..131072")
    if isinstance(config.get("batch"), int) and isinstance(config.get("ubatch"), int):
        if config["ubatch"] > config["batch"]:
            errors.append("ubatch must be <= batch")
    if kind == "qwen4":
        for key, lo, hi in (("cache_mib", 0, 131072), ("kv_resident", 0, 1048576)):
            if key in config:
                val = config[key]
                if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                    errors.append(f"{key} must be an integer {lo}..{hi}")
        dev = config.get("device")
        if dev not in (None, "") and (not isinstance(dev, str) or not _DEVICE_RE.match(dev)):
            errors.append("device must look like CUDA0 or CUDA0,CUDA1")
        mp = config.get("mmproj_device", "")
        if mp not in (None, "", "CPU") and (not isinstance(mp, str) or not re.match(r"^CUDA\d+$", mp)):
            errors.append("mmproj_device must be CPU, CUDA0.., or empty")
        if "layer_major" in config and not isinstance(config["layer_major"], bool):
            errors.append("layer_major must be boolean")
    env = config.get("env")
    if env is not None:
        if not isinstance(env, dict):
            errors.append("env must be an object")
        else:
            for k, v in env.items():
                if not isinstance(k, str) or not k or isinstance(v, (dict, list)):
                    errors.append("env keys/values must be strings")
                    break
    trim = config.get("trim")
    if trim is not None:
        if not isinstance(trim, dict):
            errors.append("trim must be an object")
        else:
            mode = trim.get("mode", "off")
            if mode not in _TRIM_MODES:
                errors.append("trim.mode must be off, continuous, or after_load")
            for key, lo in (("above_mb", 0.0), ("emergency_mb", 0.0),
                            ("emergency_interval_s", 0.05), ("emergency_cooldown_s", 0.0)):
                if key in trim:
                    val = trim[key]
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or val < lo:
                        errors.append(f"trim.{key} must be a number >= {lo}")
    warmup = config.get("warmup")
    if warmup is not None:
        if not isinstance(warmup, dict):
            errors.append("warmup must be an object")
        else:
            if "enabled" in warmup and not isinstance(warmup["enabled"], bool):
                errors.append("warmup.enabled must be boolean")
            if "max_tokens" in warmup:
                val = warmup["max_tokens"]
                if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 4096):
                    errors.append("warmup.max_tokens must be 1..4096")
    extra = config.get("extra_args")
    if extra is not None:
        if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
            errors.append("extra_args must be an array of strings")
    return errors


# ---------------------------------------------------------------------------
# active profile resolution
# ---------------------------------------------------------------------------
def resolve_active_profile(
    key: str,
    kind: str = "qwen4",
    *,
    hardware: dict[str, Any] | None = None,
    artifact: str | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Resolve manual -> matching auto -> baseline for ``key``."""
    store, load_warnings = load_store(path, with_warnings=True)
    warnings = list(load_warnings)
    entry = (store.get("profiles") or {}).get(key) or {}
    auto = entry.get("auto") if isinstance(entry.get("auto"), dict) else None
    manual = entry.get("manual") if isinstance(entry.get("manual"), dict) else None
    hw = hardware if hardware is not None else detect_hardware()
    hw_fp = str(hw.get("fingerprint") or hardware_fingerprint(hw))

    auto_ok = False
    auto_warnings: list[str] = []
    auto_metrics = None
    if auto:
        auto_cfg = auto.get("config")
        errors = validate_config(auto_cfg, kind)
        if errors:
            auto_warnings.append("auto profile config is invalid: " + "; ".join(errors[:3]))
        else:
            fp = str(auto.get("hardware_fingerprint") or "")
            if fp and fp != hw_fp:
                auto_warnings.append("auto profile was measured on different hardware")
            elif artifact and auto.get("artifact_fingerprint") and str(auto.get("artifact_fingerprint")) != artifact:
                auto_warnings.append("auto profile was measured with different model/engine files")
            else:
                auto_ok = True
                auto_metrics = auto.get("metrics")

    manual_ok = False
    manual_errors: list[str] = []
    manual_metrics = None
    manual_hw_match: bool | None = None
    if manual:
        manual_cfg = manual.get("config")
        manual_errors = validate_config(manual_cfg, kind)
        if manual_errors:
            warnings.append("manual profile config is invalid: " + "; ".join(manual_errors[:4]))
        else:
            manual_ok = True
            manual_metrics = manual.get("metrics")
            mfp = str(manual.get("hardware_fingerprint") or "")
            manual_hw_match = (not mfp) or (mfp == hw_fp)
            if mfp and not manual_hw_match:
                warnings.append("manual profile was created on different hardware; applying anyway")

    result: dict[str, Any] = {
        "key": key,
        "kind": kind,
        "source": "baseline",
        "config": None,
        "metrics": None,
        "entry": entry,
        "auto": auto,
        "manual": manual,
        "auto_ok": auto_ok,
        "auto_metrics": auto_metrics,
        "auto_warnings": auto_warnings,
        "manual_ok": manual_ok,
        "manual_errors": manual_errors,
        "manual_metrics": manual_metrics,
        "manual_hardware_match": manual_hw_match,
        "warnings": warnings,
        "hardware_fingerprint": hw_fp,
    }
    if manual_ok:
        result["source"] = "manual"
        result["config"] = deepcopy(manual.get("config") or {})
        result["metrics"] = manual_metrics
        return result
    if auto_ok:
        result["source"] = "auto"
        result["config"] = deepcopy(auto.get("config") or {})
        result["metrics"] = auto_metrics
        result["warnings"].extend(auto_warnings)
        return result
    result["warnings"].extend(auto_warnings)
    return result


def _get_entry(store: dict[str, Any], key: str) -> dict[str, Any]:
    profiles = store.setdefault("profiles", {})
    entry = profiles.get(key)
    if not isinstance(entry, dict):
        entry = {}
        profiles[key] = entry
    return entry


def _metric_score(metrics: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(metrics, dict):
        return None
    try:
        avg = float(metrics.get("decode_tok_s_avg"))
    except (TypeError, ValueError):
        return None
    try:
        mn = float(metrics.get("decode_tok_s_min"))
    except (TypeError, ValueError):
        mn = avg
    return avg, mn


def metrics_better(new_metrics: dict[str, Any] | None,
                   old_metrics: dict[str, Any] | None) -> bool:
    """True when ``new_metrics`` beats ``old_metrics`` (avg decode, min tie-break)."""
    new = _metric_score(new_metrics)
    old = _metric_score(old_metrics)
    if new is None:
        return False
    if old is None:
        return True
    eps = 1e-9
    if new[0] > old[0] + eps:
        return True
    if abs(new[0] - old[0]) <= eps and new[1] > old[1] + eps:
        return True
    return False


def save_auto_profile(
    key: str,
    target: dict[str, Any],
    config: dict[str, Any],
    metrics: dict[str, Any],
    hardware: dict[str, Any],
    artifacts: dict[str, Any],
    *,
    mode: str = "quick",
    path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> bool:
    """Save an auto profile unless an existing matching auto is better.

    Returns True when the store was written.  Manual profiles are never
    touched here.  An existing auto profile is only compared (and protected
    from regression) when its hardware and artifact fingerprints match.
    """
    errors = validate_config(config, str(target.get("kind") or "qwen4"))
    if errors:
        raise ValueError("invalid tuning config: " + "; ".join(errors))
    store = load_store(path)
    entry = _get_entry(store, key)
    hw_fp = str(hardware.get("fingerprint") or hardware_fingerprint(hardware))
    art_fp = str((artifacts or {}).get("fingerprint") or artifact_fingerprint({}))
    existing = entry.get("auto")
    if isinstance(existing, dict) and not force:
        same_hw = str(existing.get("hardware_fingerprint") or "") == hw_fp
        same_art = str(existing.get("artifact_fingerprint") or "") == art_fp
        if same_hw and same_art and not metrics_better(metrics, existing.get("metrics")):
            return False
    entry["target"] = {
        k: target.get(k) for k in ("model_id", "quant", "loop", "vision", "ctx", "kind") if k in target
    }
    entry["auto"] = {
        "config": deepcopy(config),
        "metrics": deepcopy(metrics),
        "mode": mode,
        "measured_at": now_iso(),
        "hardware": deepcopy(hardware),
        "hardware_fingerprint": hw_fp,
        "artifact_fingerprint": art_fp,
        "artifacts": deepcopy(artifacts or {}),
    }
    save_store(store, path)
    return True


def save_manual_profile(
    key: str,
    target: dict[str, Any],
    config: dict[str, Any],
    *,
    metrics: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> None:
    kind = str(target.get("kind") or "qwen4")
    errors = validate_config(config, kind)
    if errors:
        raise ValueError("invalid tuning config: " + "; ".join(errors))
    store = load_store(path)
    entry = _get_entry(store, key)
    entry["target"] = {
        k: target.get(k) for k in ("model_id", "quant", "loop", "vision", "ctx", "kind") if k in target
    }
    hw = hardware or detect_hardware()
    entry["manual"] = {
        "config": deepcopy(config),
        "metrics": deepcopy(metrics) if metrics is not None else None,
        "updated_at": now_iso(),
        "hardware": deepcopy(hw),
        "hardware_fingerprint": str(hw.get("fingerprint") or hardware_fingerprint(hw)),
    }
    save_store(store, path)


def reset_profile(
    key: str,
    *,
    which: str = "manual",
    path: str | os.PathLike[str] | None = None,
) -> bool:
    store = load_store(path)
    profiles = store.get("profiles") or {}
    entry = profiles.get(key)
    if not isinstance(entry, dict):
        return False
    changed = False
    if which in ("manual", "all") and "manual" in entry:
        entry.pop("manual", None)
        changed = True
    if which in ("auto", "all") and "auto" in entry:
        entry.pop("auto", None)
        changed = True
    if not entry or not any(k in entry for k in ("auto", "manual")):
        profiles.pop(key, None)
    if changed:
        save_store(store, path)
    return changed


def reset_all_auto(path: str | os.PathLike[str] | None = None) -> int:
    store = load_store(path)
    profiles = store.get("profiles") or {}
    count = 0
    for key in list(profiles):
        entry = profiles.get(key)
        if isinstance(entry, dict) and "auto" in entry:
            entry.pop("auto", None)
            count += 1
            if not any(k in entry for k in ("auto", "manual")):
                profiles.pop(key, None)
    if count:
        save_store(store, path)
    return count


def list_entries_with_status(
    keys: list[str] | None = None,
    *,
    kind_by_key: dict[str, str] | None = None,
    hardware: dict[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    store = load_store(path)
    hw = hardware if hardware is not None else detect_hardware()
    out: dict[str, dict[str, Any]] = {}
    for key, entry in (store.get("profiles") or {}).items():
        if keys is not None and key not in keys:
            continue
        if not isinstance(entry, dict):
            continue
        kind = (kind_by_key or {}).get(key) or str((entry.get("target") or {}).get("kind") or "qwen4")
        resolved = resolve_active_profile(key, kind, hardware=hw, path=path)
        out[key] = {
            "key": key,
            "target": entry.get("target") or parse_key(key) or {},
            "auto": entry.get("auto"),
            "manual": entry.get("manual"),
            "active_source": resolved["source"],
            "auto_ok": resolved["auto_ok"],
            "manual_ok": resolved["manual_ok"],
            "manual_errors": resolved["manual_errors"],
            "warnings": resolved["warnings"],
        }
    return out


# ---------------------------------------------------------------------------
# canonical config helpers
# ---------------------------------------------------------------------------
def config_hash(config: dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_trim(trim: dict[str, Any] | None) -> dict[str, Any]:
    out = {
        "mode": "off",
        "above_mb": 5000.0,
        "emergency_mb": 10000.0,
        "emergency_interval_s": 2.0,
        "emergency_cooldown_s": 30.0,
    }
    if isinstance(trim, dict):
        out.update(trim)
    return out


def normalize_warmup(warmup: dict[str, Any] | None) -> dict[str, Any]:
    out = {"enabled": True, "max_tokens": 64}
    if isinstance(warmup, dict):
        out.update(warmup)
    return out


# ---------------------------------------------------------------------------
# candidate generation
# ---------------------------------------------------------------------------
def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _dedupe(candidates: list[dict[str, Any]], limit: int | None = None) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for cand in candidates:
        sig = _canonical_json(cand)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(deepcopy(cand))
        if limit and len(out) >= limit:
            break
    return out


def _gpu_list(hardware: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for g in hardware.get("gpus") or []:
        try:
            rows.append({
                "index": int(g.get("index", len(rows))),
                "name": str(g.get("name") or f"GPU{len(rows)}"),
                "total": int(g.get("vram_total_mib") or g.get("total_mib") or 0),
                "free": int(g.get("vram_free_mib") or 0),
            })
        except (TypeError, ValueError):
            continue
    rows.sort(key=lambda x: x["index"])
    return rows


def _thread_options(hardware: dict[str, Any], baseline_threads: int) -> list[int]:
    logical = int(hardware.get("cpu_threads") or os.cpu_count() or 8)
    opts = [baseline_threads]
    for val in (max(1, logical // 2), logical):
        if val not in opts and 1 <= val <= 64:
            opts.append(val)
    return opts


def merge_config(base: dict[str, Any] | None, override: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge a tuning config over a baseline (env/trim/warmup are nested)."""
    out = deepcopy(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_config(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _qwen4_device_for(mmproj_device: str, gpus: list[dict[str, Any]]) -> str:
    if mmproj_device == "CUDA1" and len(gpus) >= 2:
        return "CUDA0,CUDA1"
    return "CUDA0"


def _qwen4_mmproj_options(target: dict[str, Any], hardware: dict[str, Any],
                          baseline: dict[str, Any]) -> list[str]:
    if not target.get("vision"):
        return [""]
    gpus = _gpu_list(hardware)
    opts: list[str] = []
    if len(gpus) >= 2:
        g1 = gpus[1]
        if g1["total"] >= 3072 and (g1["free"] == 0 or g1["free"] >= 1800):
            opts.append("CUDA1")
    elif len(gpus) == 1 and gpus[0]["total"] >= 12288:
        opts.append("CUDA0")
    opts.append("CPU")
    base_dev = str(baseline.get("mmproj_device") or "")
    if base_dev and base_dev not in opts:
        opts.insert(0, base_dev)
    return opts


def _cache_options(hardware: dict[str, Any], baseline: dict[str, Any]) -> list[int]:
    gpus = _gpu_list(hardware)
    base_cache = int(baseline.get("cache_mib") or 0)
    if gpus:
        total = gpus[0]["total"]
        free = gpus[0]["free"] or total
        max_by_total = int(total * 0.75 - 1500)
        max_by_free = int(free * 0.85)
        max_cache = max(0, min(max_by_total, max_by_free, 8192))
    else:
        max_cache = max(base_cache, 2048)
    ladder = [8192, 7168, 6144, 5120, 4608, 4096, 3584, 3072, 2816, 2048, 1536, 1024]
    opts = [v for v in ladder if 512 <= v <= max_cache]
    if base_cache > 0 and base_cache not in opts:
        opts.append(base_cache)
    opts = sorted(set(opts), reverse=True)
    return opts


def _qwen4_candidates(target: dict[str, Any], hardware: dict[str, Any],
                      baseline: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    base = deepcopy(baseline)
    gpus = _gpu_list(hardware)
    cache_opts = _cache_options(hardware, base)
    mmproj_opts = _qwen4_mmproj_options(target, hardware, base)
    thread_opts = _thread_options(hardware, int(base.get("threads") or 4))
    batch_base = int(base.get("batch") or 4096)
    ubatch_base = int(base.get("ubatch") or 4096)
    batch_opts = sorted({v for v in (1024, 2048, 4096, 8192) if v >= 512} | {batch_base})
    ubatch_opts = sorted({v for v in (512, 1024, 2048, 4096) if v <= 8192} | {ubatch_base})

    def with_mmproj(cfg: dict[str, Any], mp: str) -> dict[str, Any]:
        c = deepcopy(cfg)
        c["mmproj_device"] = mp
        c["device"] = _qwen4_device_for(mp, gpus)
        return c

    def with_activation(cfg: dict[str, Any], *, layer_major: bool, fast_env: bool) -> dict[str, Any]:
        c = deepcopy(cfg)
        c["layer_major"] = bool(layer_major)
        env = dict(base.get("env") or {})
        env.pop("LLAMA_LM_HOST_FAST", None)
        env.pop("GGML_CUDA_HC_PROMPT_FUSE", None)
        env.pop("LLAMA_MOE_LAYER_MAJOR_SERVER", None)
        env.pop("LLAMA_MOE_LAYER_MAJOR", None)
        if fast_env:
            env.update({"LLAMA_LM_HOST_FAST": "1", "GGML_CUDA_HC_PROMPT_FUSE": "1"})
        if c["layer_major"]:
            env.update({"LLAMA_MOE_LAYER_MAJOR_SERVER": "1", "LLAMA_MOE_LAYER_MAJOR": "1"})
        c["env"] = env
        return c

    def preferred_mmproj() -> str:
        # Prefer a GPU option when the hardware can host it; otherwise CPU.
        for mp in mmproj_opts:
            if mp.startswith("CUDA"):
                return mp
        return mmproj_opts[0] if mmproj_opts else ""

    base_lm = bool(base.get("layer_major"))
    base_env = dict(base.get("env") or {})

    # A strong combined candidate (mmproj placement + cache + ubatch + env).
    guess = deepcopy(base)
    if cache_opts:
        guess["cache_mib"] = max(cache_opts)
    if batch_base >= 4096:
        guess["ubatch"] = 2048
    elif batch_base >= 2048:
        guess["ubatch"] = min(1024, batch_base)
    else:
        guess["ubatch"] = max(1, min(ubatch_base, batch_base))
    guess = with_mmproj(guess, preferred_mmproj())
    multi = "," in str(guess.get("device") or "")
    guess = with_activation(guess, layer_major=bool(base_lm or multi), fast_env=True)
    guess["trim"] = deepcopy(base.get("trim"))
    guess["warmup"] = deepcopy(base.get("warmup"))

    cands: list[dict[str, Any]] = [base, guess]

    if mode == "quick":
        # Cache alternatives (highest feasible and nearest lower step).
        for cache in cache_opts[:2]:
            c = deepcopy(guess)
            c["cache_mib"] = cache
            cands.append(c)
        # ubatch alternatives
        for ub in (2048, 1024, 512):
            if ub != int(guess.get("ubatch") or 0) and ub <= batch_base:
                c = deepcopy(guess)
                c["ubatch"] = ub
                cands.append(c)
                break
        if len(cache_opts) > 2:
            c = deepcopy(guess)
            c["cache_mib"] = cache_opts[2]
            cands.append(c)
        # batch alternative
        for batch in (8192, 2048, 1024):
            if batch != batch_base:
                c = deepcopy(guess)
                c["batch"] = batch
                c["ubatch"] = min(int(c.get("ubatch") or batch), batch)
                cands.append(c)
                break
        # mmproj alternative
        for mp in mmproj_opts:
            if mp != guess.get("mmproj_device"):
                cands.append(with_mmproj(deepcopy(guess), mp))
                break
        # thread alternatives
        for th in thread_opts:
            if th != int(guess.get("threads") or 0):
                c = deepcopy(guess)
                c["threads"] = th
                cands.append(c)
                break
        # env / layer-major alternative
        cands.append(with_activation(
            deepcopy(guess),
            layer_major=not bool(guess.get("layer_major")),
            fast_env=False,
        ))
        c = deepcopy(guess)
        c["env"] = dict(base_env)
        c["layer_major"] = base_lm
        cands.append(c)
        return _dedupe(cands, 8)

    # Full search: broader sweep across every knob, keeping trim/warmup fixed.
    for cache in cache_opts:
        c = deepcopy(guess)
        c["cache_mib"] = cache
        cands.append(c)
    for batch in batch_opts:
        for ub in ubatch_opts:
            if ub > batch:
                continue
            c = deepcopy(guess)
            c["batch"] = batch
            c["ubatch"] = ub
            cands.append(c)
    for mp in mmproj_opts:
        cands.append(with_mmproj(deepcopy(guess), mp))
        cands.append(with_mmproj(deepcopy(base), mp))
    for th in thread_opts:
        c = deepcopy(guess)
        c["threads"] = th
        cands.append(c)
    for lm in (True, False):
        cands.append(with_activation(deepcopy(guess), layer_major=lm, fast_env=True))
        cands.append(with_activation(deepcopy(guess), layer_major=lm, fast_env=False))
        c2 = deepcopy(base)
        c2["layer_major"] = lm
        c2["env"] = dict(base_env)
        cands.append(c2)
    for mp in mmproj_opts:
        c = with_mmproj(deepcopy(guess), mp)
        c["env"] = dict(base_env)
        c["layer_major"] = base_lm
        cands.append(c)
    return _dedupe(cands, 36)


def _standard_candidates(target: dict[str, Any], hardware: dict[str, Any],
                         baseline: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    base = deepcopy(baseline)
    threads = _thread_options(hardware, int(base.get("threads") or 4))
    batch_base = int(base.get("batch") or 512)
    ub_base = int(base.get("ubatch") or 128)
    batch_opts = [v for v in (256, 512, 1024, 2048, 4096) if v >= ub_base]
    batch_opts = sorted(set(batch_opts) | {batch_base})
    ub_opts = sorted({v for v in (64, 128, 256, 512, 1024) if v <= max(batch_opts)} | {ub_base})
    alt_threads = next((t for t in threads if t != int(base.get("threads") or 0)), threads[0])

    guess = deepcopy(base)
    guess["batch"] = max(1024, min(2048, batch_base)) if batch_base <= 2048 else batch_base
    guess["ubatch"] = min(256 if guess["batch"] < 2048 else 512, guess["batch"])
    guess["threads"] = alt_threads

    cands: list[dict[str, Any]] = [base, guess]
    if mode == "quick":
        for batch, ub, th in (
            (batch_base, min(256, batch_base), int(base.get("threads") or 4)),
            (min(1024, batch_base) if batch_base != 512 else 1024, min(256, batch_base), int(base.get("threads") or 4)),
            (batch_base, min(512, batch_base), alt_threads),
            (max(1024, batch_base), min(512, batch_base), alt_threads),
            (min(4096, max(1024, batch_base * 2)), min(1024, min(4096, max(1024, batch_base * 2))), alt_threads),
        ):
            c = deepcopy(base)
            c["batch"] = int(batch)
            c["ubatch"] = max(1, min(int(ub), int(batch)))
            c["threads"] = int(th)
            cands.append(c)
        return _dedupe(cands, 8)

    for batch in batch_opts:
        for ub in ub_opts:
            if ub > batch:
                continue
            for th in threads:
                c = deepcopy(base)
                c["batch"] = batch
                c["ubatch"] = ub
                c["threads"] = th
                cands.append(c)
                if len(cands) >= 28:
                    return _dedupe(cands, 28)
    return _dedupe(cands, 28)


def generate_candidates(
    target: dict[str, Any],
    hardware: dict[str, Any],
    baseline: dict[str, Any],
    mode: str = "quick",
    *,
    max_candidates: int | None = None,
) -> list[dict[str, Any]]:
    """Generate ordered, deduplicated candidate configs for a target."""
    kind = str(target.get("kind") or "qwen4")
    base = deepcopy(baseline or {})
    mode_l = str(mode or "quick").strip().lower()
    gen_mode = "full" if mode_l == "full" else "quick"
    if kind == "qwen4":
        cands = _qwen4_candidates(target, hardware, base, gen_mode)
    else:
        cands = _standard_candidates(target, hardware, base, gen_mode)
    if max_candidates:
        cands = cands[:max(1, int(max_candidates))]
    return cands
