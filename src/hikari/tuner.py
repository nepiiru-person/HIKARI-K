"""Automatic local tuning: isolated candidate launches and decode benchmarks.

The tuner is deliberately independent from the GUI server manager.  The GUI
stops a loaded model only after explicit confirmation, then starts a single
background tuning job here.  Each candidate is launched on its own temporary
localhost port so failures (for example CUDA OOM) can be skipped without
affecting the active configuration.

Only the selected profile's ``auto`` section is ever written.  Existing manual
profiles are never modified, and :func:`hikari.tuning.save_auto_profile`
refuses to replace a better ``auto`` profile measured on matching hardware and
artifacts.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import requests

try:
    import psutil  # type: ignore
except Exception:  # noqa: BLE001
    psutil = None

from . import launch
from . import model_registry
from . import profiles as profiles_mod
from . import tuning
from .config import LOGS_DIR, ROOT
from .qwen4_tuning import WARMUP_SYSTEM_PROMPT

BENCH_PROMPT = (
    "Explain in clear, concrete terms how a local large language model uses "
    "quantized weights, KV cache, and batching during inference. Give three "
    "short practical observations."
)
BENCH_MAX_TOKENS = 128
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_STAGE_FINALISTS = {"light": 2, "medium": 3, "quick": 3, "full": 4}
_MODE_LIMITS = {
    "light": {"qwen4": 4, "standard": 4},
    "medium": {"qwen4": 8, "standard": 8},
    "quick": {"qwen4": 8, "standard": 8},
    "full": {"qwen4": 36, "standard": 28},
}
_VARIANT_CTX_LIMITS = {"light": 2, "medium": 3, "quick": 3, "full": 4}

_JOB_LOCK = threading.RLock()
_JOB: dict[str, Any] | None = None


class _Cancelled(Exception):
    pass


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------
def _coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _title_for(target: dict[str, Any]) -> str:
    kind = str(target.get("kind") or "")
    model = str(target.get("model_id") or "")
    quant = str(target.get("quant") or "")
    vision = "ON" if target.get("vision") else "OFF"
    if kind == "qwen4":
        return (
            f"{model} {quant} loop{int(target.get('loop') or 1)} "
            f"Vision {vision} ctx{int(target.get('ctx') or 0)}"
        )
    return f"{model} {quant} Vision {vision} ctx{int(target.get('ctx') or 0)}"


def resolve_target(raw: dict[str, Any] | str | None) -> dict[str, Any]:
    """Normalize a target request into a canonical tuning target dict."""
    if isinstance(raw, str):
        raw = {"profile": raw}
    if not isinstance(raw, dict):
        raw = {}
    if isinstance(raw.get("target"), dict):
        raw = dict(raw["target"])
    raw = dict(raw)

    doc = model_registry.load_doc()
    models = list(doc.get("models") or [])
    q4_model = next((m for m in models if m.get("kind") == "qwen4"), None)
    requested = str(
        raw.get("model_id") or raw.get("profile") or raw.get("id")
        or raw.get("name") or raw.get("model") or ""
    ).strip()
    model: dict[str, Any] | None = None
    chosen_q: dict[str, Any] | None = None

    if requested:
        model = model_registry.find_model(doc, requested)
        if model is None:
            for m in models:
                for q in m.get("quantizations") or []:
                    if str(q.get("profile") or "") == requested:
                        model = m
                        chosen_q = q
                        break
                if model is not None:
                    break
        if model is None and q4_model is not None:
            q4_id = str(q4_model.get("id") or "")
            if requested == q4_id or requested.startswith(q4_id + "-"):
                model = q4_model
    else:
        model = q4_model or (models[0] if models else None)

    if model is None and requested:
        # Explicitly selected local-only/legacy profile: keep it usable.
        try:
            profiles_mod.reload()
        except Exception:  # noqa: BLE001
            pass
        try:
            base_profile = profiles_mod.get_profile(requested)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"unknown model/profile: {requested}") from exc
        kind = "qwen4" if "qwen4" in str(base_profile.gguf).lower() else "standard"
        quant = str(raw.get("quant") or getattr(base_profile, "quant", "") or "default")
        vision = _coerce_bool(raw.get("vision", False))
        loop = int(raw.get("loop") or (1 if kind == "qwen4" else 1))
        ctx_raw = raw.get("ctx") if raw.get("ctx") not in (None, "") else getattr(base_profile, "ctx", 0)
        ctx = int(ctx_raw)
        if kind == "qwen4":
            probe = profiles_mod.get_profile(requested)
            title = ""
            target = {
                "key": tuning.make_key(requested, quant, loop, vision, ctx),
                "model_id": requested, "quant": quant, "loop": loop,
                "vision": vision, "ctx": ctx, "kind": "qwen4",
            }
            target["title"] = _title_for(target)
            return target
        target = launch.standard_target(requested, quant, vision, ctx, title=title)
        target["title"] = _title_for(target)
        return target

    if model is None:
        raise ValueError("no models are configured in models.json")
    kind = str(model.get("kind") or "standard")
    if kind not in ("qwen4", "standard"):
        kind = "standard"
    quant = raw.get("quant")
    qlist = list(model.get("quantizations") or [])
    if quant and qlist:
        qmatch = next(
            (q for q in qlist if str(q.get("quant") or "").lower() == str(quant).lower()),
            None,
        )
        if qmatch is None:
            raise ValueError(f"unknown quantization for {model.get('id')}: {quant}")
        chosen_q = chosen_q or qmatch
        quant = str(qmatch.get("quant") or quant)
    elif chosen_q is not None:
        quant = str(chosen_q.get("quant") or quant or "")
    else:
        quant = str(
            raw.get("quant") or model.get("selected_quant")
            or model.get("default_quant")
            or ((qlist[0].get("quant") if qlist else "") or getattr(
                profiles_mod.PROFILES.get(str(model.get("id") or "")), "quant", "") or "default")
        )
        if qlist:
            chosen_q = next(
                (q for q in qlist if str(q.get("quant") or "").lower() == quant.lower()),
                qlist[0],
            )
            quant = str(chosen_q.get("quant") or quant)

    model_id = str(model.get("id") or requested)
    if kind == "qwen4":
        default_loop = int(
            (chosen_q or {}).get("default_loop")
            or model.get("default_loop") or 1
        )
        loop = int(raw.get("loop") if raw.get("loop") not in (None, "", 0) else default_loop)
        if loop not in (1, 2, 3):
            raise ValueError("loop must be 1, 2, or 3")
        if "vision" in raw:
            vision = _coerce_bool(raw.get("vision"))
        else:
            vision = bool(model.get("vision_enabled", model.get("default_vision", False)))
        if not model.get("supports_vision", True):
            vision = False
        ctx_val = raw.get("ctx") if raw.get("ctx") not in (None, "") else model.get("ctx")
        if ctx_val in (None, ""):
            if chosen_q and chosen_q.get("profile") in profiles_mod.PROFILES:
                ctx_val = profiles_mod.get_profile(chosen_q["profile"]).ctx
            elif model_id in profiles_mod.PROFILES:
                ctx_val = profiles_mod.get_profile(model_id).ctx
        ctx = int(ctx_val or 131072)
        target = launch.qwen4_target(model_id, quant, loop, vision, ctx)
    else:
        loop = 1
        if "vision" in raw:
            vision = _coerce_bool(raw.get("vision"))
        else:
            vision = bool(model.get("vision_enabled", False) and model.get("supports_vision", False))
        if not model.get("supports_vision", False):
            vision = False
        ctx = int(raw.get("ctx") or model.get("ctx") or 262144)
        target = launch.standard_target(model_id, quant, vision, ctx)
    target["title"] = _title_for(target)
    return target


def scoped_presets() -> list[dict[str, Any]]:
    """Return the auto-tuning scope presets for this project."""
    doc = model_registry.load_doc()
    models = list(doc.get("models") or [])
    out: list[dict[str, Any]] = []
    q4 = next((m for m in models if m.get("kind") == "qwen4"), None)
    if q4 is not None:
        qid = str(q4.get("id") or "")
        qctx = int(q4.get("ctx") or 131072)
        for quant, loop, vision, label in (
            ("IQ2_XXS", 1, True, "Qwen4 IQ2_XXS loop1 Vision ON"),
            ("IQ2_XXS", 1, False, "Qwen4 IQ2_XXS loop1 Vision OFF"),
            ("IQ1_S", 3, False, "Qwen4 IQ1_S loop3 text-only"),
        ):
            try:
                t = resolve_target({
                    "model_id": qid, "quant": quant, "loop": loop,
                    "vision": vision, "ctx": qctx,
                })
            except ValueError:
                continue
            t["title"] = label
            t["scoped"] = True
            out.append(t)
    q35 = next((m for m in models if str(m.get("id")) == "qwen3.5-4b"), None)
    if q35 is None:
        q35 = next(
            (m for m in models if m.get("kind") == "standard" and int(m.get("ctx") or 0) == 262144),
            None,
        )
    if q35 is not None:
        try:
            t = resolve_target({
                "model_id": str(q35.get("id") or ""), "quant": "Q4_K_M",
                "vision": False, "ctx": 262144,
            })
            t["title"] = "Qwen3.5 4B Q4_K_M ctx262144"
            t["scoped"] = True
            out.append(t)
        except ValueError:
            pass
    return out


def is_scoped_target(target: dict[str, Any]) -> bool:
    key = str(target.get("key") or "")
    return any(str(p.get("key") or "") == key for p in scoped_presets())


# ---------------------------------------------------------------------------
# target preparation / preflight
# ---------------------------------------------------------------------------
def _require_files(entries: dict[str, Path]) -> list[str]:
    missing: list[str] = []
    for label, path in entries.items():
        if not path or not Path(path).exists():
            missing.append(f"{label}: {path}")
    return missing


def prepare_target(target: dict[str, Any] | None = None, *,
                   hardware: dict[str, Any] | None = None,
                   store_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Resolve files, baseline, artifacts, and the fixed trim/warmup policy."""
    target = resolve_target(target)
    hw = hardware if hardware is not None else tuning.detect_hardware(force=True)
    kind = str(target.get("kind") or "qwen4")
    model_id = str(target.get("model_id") or "")
    quant = str(target.get("quant") or "")
    vision = bool(target.get("vision"))
    ctx = int(target.get("ctx") or 0)
    loop = int(target.get("loop") or 1) if kind == "qwen4" else 1

    doc = model_registry.load_doc()
    model = model_registry.find_model(doc, model_id)
    if model is not None and (model.get("quantizations") or []):
        _m, chosen_q, _resolved = model_registry.resolve_model_variant(doc, model_id, quant)
    else:
        _m, chosen_q = model, None
    profile_name = ""
    if isinstance(chosen_q, dict):
        profile_name = str(chosen_q.get("profile") or "")
    if not profile_name:
        profile_name = model_id
    try:
        base = profiles_mod.get_profile(profile_name)
    except KeyError:
        profiles_mod.reload()
        base = profiles_mod.get_profile(profile_name)

    if kind == "qwen4":
        paths = launch.normalize_qwen4_paths(None)
        variant = dict(chosen_q) if isinstance(chosen_q, dict) else {
            "quant": quant, "profile": profile_name,
        }
        baseline_portable = launch.qwen4_baseline_config(quant, loop, vision, ctx)
        resolved = launch.resolve_qwen4_config(
            quant, base, ctx, vision, loop,
            model_id=model_id, profile_name=profile_name, variant=variant,
            paths=paths, hardware=hw, store_path=store_path,
        )
        active_cfg = resolved.get("tuning_config") if isinstance(resolved.get("tuning_config"), dict) else {}
        fixed_trim = tuning.normalize_trim(
            active_cfg.get("trim") if isinstance(active_cfg.get("trim"), dict)
            else baseline_portable.get("trim")
        )
        fixed_warmup = tuning.normalize_warmup(
            active_cfg.get("warmup") if isinstance(active_cfg.get("warmup"), dict)
            else baseline_portable.get("warmup")
        )
        search_baseline = deepcopy(baseline_portable)
        search_baseline["trim"] = deepcopy(fixed_trim)
        search_baseline["warmup"] = deepcopy(fixed_warmup)
        artifacts = launch.qwen4_artifact_manifest(paths, base.gguf, vision, loop)
        required: dict[str, Path] = {
            "server": paths["server"],
            "model": base.gguf,
            "engram": paths["engram"],
        }
        if vision:
            required["mmproj"] = paths["mmproj"]
        if loop > 1:
            required["loop_gguf"] = paths["loop_gguf"]
        missing = _require_files(required)
        if missing:
            raise ValueError("missing required files: " + "; ".join(missing))
        return {
            "target": target,
            "key": target["key"],
            "kind": kind,
            "title": target.get("title") or _title_for(target),
            "hardware": hw,
            "baseline": search_baseline,
            "baseline_portable": baseline_portable,
            "fixed_trim": fixed_trim,
            "fixed_warmup": fixed_warmup,
            "artifacts": artifacts,
            "base": base,
            "profile_name": profile_name,
            "variant": variant,
            "paths": paths,
            "active_source": resolved.get("source"),
            "warnings": list(resolved.get("tuning_warnings") or []),
        }

    # Standard llama-server path.
    server = Path(getattr(base, "server", None) or launch.default_llama_server())
    mmproj = Path(base.mmproj) if getattr(base, "mmproj", None) else None
    paths = {"server": server, "mmproj": mmproj}
    resolved = launch.resolve_standard_config(
        model_id, base, quant, ctx, vision,
        profile_name=profile_name, paths=paths, hardware=hw, store_path=store_path,
    )
    baseline = launch.standard_baseline_config(base)
    artifacts = resolved.get("artifacts") or launch.standard_artifact_manifest(
        base.gguf, server, vision=vision, mmproj=mmproj,
    )
    required = {"server": server, "model": base.gguf}
    if vision:
        if mmproj is None:
            raise ValueError("vision projector is not configured for this model")
        required["mmproj"] = mmproj
    missing = _require_files(required)
    if missing:
        raise ValueError("missing required files: " + "; ".join(missing))
    return {
        "target": target,
        "key": target["key"],
        "kind": "standard",
        "title": target.get("title") or _title_for(target),
        "hardware": hw,
        "baseline": baseline,
        "baseline_portable": deepcopy(baseline),
        "fixed_trim": None,
        "fixed_warmup": None,
        "artifacts": artifacts,
        "base": base,
        "profile_name": profile_name,
        "variant": None,
        "paths": paths,
        "active_source": resolved.get("tuning_source"),
        "warnings": list(resolved.get("tuning_warnings") or []),
    }


def _profile_ctx_max(target: dict[str, Any]) -> int:
    model_id = str(target.get("model_id") or "")
    ctx0 = int(target.get("ctx") or 0)
    try:
        doc = model_registry.load_doc()
        model = model_registry.find_model(doc, model_id)
    except Exception:  # noqa: BLE001
        model = None
    if model is not None:
        try:
            return int(model.get("ctx_max") or model.get("ctx") or ctx0 or 0)
        except (TypeError, ValueError):
            pass
    if model_id:
        try:
            profiles_mod.reload()
            prof = profiles_mod.get_profile(model_id)
            return int(getattr(prof, "ctx", ctx0) or ctx0)
        except Exception:  # noqa: BLE001
            pass
    return ctx0


def _variant_quant_options(target: dict[str, Any]) -> list[str]:
    quant0 = str(target.get("quant") or "")
    opts: list[str] = []
    try:
        doc = model_registry.load_doc()
        model = model_registry.find_model(doc, str(target.get("model_id") or ""))
    except Exception:  # noqa: BLE001
        model = None
    if model is not None:
        opts = [
            str(q.get("quant") or "")
            for q in model.get("quantizations") or []
            if q.get("quant")
        ]
    if quant0:
        if quant0 in opts:
            opts.remove(quant0)
        opts.insert(0, quant0)
    return opts or [quant0 or "default"]


def _variant_ctx_options(target: dict[str, Any], mode: str) -> list[int]:
    ctx0 = int(target.get("ctx") or 0)
    max_ctx = _profile_ctx_max(target)
    pool: list[int] = []
    for val in (max_ctx, 131072, 65536, 32768):
        if val >= 256 and (max_ctx <= 0 or val <= max_ctx) and val not in pool:
            pool.append(val)
    ordered: list[int] = []
    if ctx0:
        ordered.append(ctx0)
    for val in pool:
        if val not in ordered:
            ordered.append(val)
    limit = _VARIANT_CTX_LIMITS.get(str(mode or "quick").strip().lower(), 3)
    return ordered[:max(1, limit)]


def _variant_targets(target: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    """Build ctx x quant targets for variant search (current target first)."""
    quants = _variant_quant_options(target)
    ctxs = _variant_ctx_options(target, mode)
    targets: list[dict[str, Any]] = []
    seen: set[str] = set()
    for quant in quants:
        for ctx in ctxs:
            raw = {
                "model_id": target.get("model_id"),
                "quant": quant,
                "loop": target.get("loop"),
                "vision": target.get("vision"),
                "ctx": ctx,
            }
            try:
                vt = resolve_target(raw)
            except ValueError:
                continue
            key = str(vt.get("key") or "")
            if not key or key in seen:
                continue
            seen.add(key)
            targets.append(vt)
    base_key = str(target.get("key") or "")
    if base_key:
        match = next((i for i, vt in enumerate(targets) if vt.get("key") == base_key), -1)
        if match > 0:
            targets.insert(0, targets.pop(match))
        elif match < 0:
            targets.insert(0, deepcopy(target))
    return targets


def logs_root() -> Path:
    return Path(LOGS_DIR) / "tuning"


# ---------------------------------------------------------------------------
# real benchmark runner
# ---------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise _Cancelled()


def _tail(path: Path, limit: int = 1200) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[-limit:]
    except Exception:  # noqa: BLE001
        return ""


def _terminate(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
        else:
            proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass


def _empty_working_set(pid: int) -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes
        psapi = ctypes.windll.psapi
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        handle = k32.OpenProcess(0x1F0FFF, False, pid)
        if not handle:
            return False
        try:
            return bool(psapi.EmptyWorkingSet(handle))
        finally:
            k32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return False


def _rss_mb(pid: int) -> float | None:
    if psutil is None:
        return None
    try:
        return round(psutil.Process(pid).memory_info().rss / 1e6, 1)
    except Exception:  # noqa: BLE001
        return None


def _trim_watchdog(pid: int, above_mb: float, interval: float, cooldown: float,
                   stop: threading.Event) -> None:
    last = 0.0
    while not stop.is_set():
        rss = _rss_mb(pid)
        if rss is not None and rss > above_mb:
            now = time.monotonic()
            if cooldown <= 0 or now - last >= cooldown:
                if _empty_working_set(pid):
                    last = now
        stop.wait(max(0.05, interval))


def _start_trim_policy(pid: int, cfg_like: dict[str, Any]) -> tuple[threading.Event | None, threading.Thread | None]:
    trim = cfg_like.get("trim") or {}
    mode = str(trim.get("mode") or "off")
    if mode == "off":
        return None, None
    if mode == "after_load":
        above = float(trim.get("above_mb") or 0.0)
        if above > 0:
            rss = _rss_mb(pid)
            if rss is not None and rss > above:
                _empty_working_set(pid)
        threshold = max(above, float(trim.get("emergency_mb") or 0.0))
        interval = float(trim.get("emergency_interval_s") or 2.0)
        cooldown = float(trim.get("emergency_cooldown_s") or 30.0)
    else:
        threshold = float(trim.get("above_mb") or 0.0)
        interval = 0.25
        cooldown = 0.0
    if threshold <= 0:
        return None, None
    stop = threading.Event()
    th = threading.Thread(
        target=_trim_watchdog,
        args=(pid, threshold, interval, cooldown, stop),
        name="hikari-tune-trim", daemon=True,
    )
    th.start()
    return stop, th


def _sample_vram() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        ).stdout
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for line in (out or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "used_mib": int(float(parts[1])),
                "total_mib": int(float(parts[2])),
            })
        except ValueError:
            continue
    return rows


def _sample_resources(pid: int) -> dict[str, Any]:
    return {"ram_rss_mb": _rss_mb(pid), "vram": _sample_vram()}


def _healthy(port: int, timeout: float = 1.5) -> bool:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _post_chat(port: int, messages: list[dict[str, Any]], max_tokens: int,
               timeout: float, *, model: str = "hikari-tuning",
               cancel: threading.Event | None = None) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code == 400 and "chat_template_kwargs" in r.text:
        payload.pop("chat_template_kwargs", None)
        r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"chat HTTP {r.status_code}: {r.text[:240]}")
    try:
        data = r.json()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"invalid chat response: {exc}") from exc
    if cancel is not None and cancel.is_set():
        raise _Cancelled()
    return data


def _parse_pass(data: dict[str, Any], elapsed_s: float) -> dict[str, Any]:
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    decode = timings.get("predicted_per_second")
    if not isinstance(decode, (int, float)) or decode <= 0:
        predicted_ms = timings.get("predicted_ms")
        if isinstance(predicted_ms, (int, float)) and predicted_ms > 0 and completion_tokens > 0:
            decode = completion_tokens / (predicted_ms / 1000.0)
        elif completion_tokens > 0 and elapsed_s > 0:
            decode = completion_tokens / elapsed_s
    if not isinstance(decode, (int, float)) or decode <= 0:
        decode = 0.0
    prefill = timings.get("prompt_per_second")
    if not isinstance(prefill, (int, float)) or prefill <= 0:
        prefill = None
    return {
        "decode_tok_s": round(float(decode), 3),
        "prefill_tok_s": round(float(prefill), 3) if prefill is not None else None,
        "elapsed_s": round(float(elapsed_s), 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def _aggregate_metrics(passes: list[dict[str, Any]], load_s: float | None = None,
                       samples: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    decodes = [
        float(p.get("decode_tok_s")) for p in passes
        if isinstance(p.get("decode_tok_s"), (int, float)) and float(p.get("decode_tok_s")) > 0
    ]
    prefills = [
        float(p.get("prefill_tok_s")) for p in passes
        if isinstance(p.get("prefill_tok_s"), (int, float)) and float(p.get("prefill_tok_s")) > 0
    ]
    metrics: dict[str, Any] = {}
    if decodes:
        metrics["decode_tok_s_avg"] = round(sum(decodes) / len(decodes), 3)
        metrics["decode_tok_s_min"] = round(min(decodes), 3)
        metrics["decode_tok_s_max"] = round(max(decodes), 3)
    if prefills:
        metrics["prefill_tok_s_avg"] = round(sum(prefills) / len(prefills), 3)
    if load_s is not None:
        metrics["load_s"] = round(float(load_s), 2)
    metrics["passes"] = len(passes)
    vram_peak: dict[int, dict[str, Any]] = {}
    ram_peak = None
    for sample in samples or []:
        rss = sample.get("ram_rss_mb")
        if isinstance(rss, (int, float)):
            ram_peak = rss if ram_peak is None else max(ram_peak, rss)
        for gpu in sample.get("vram") or []:
            idx = int(gpu.get("index", 0))
            used = int(gpu.get("used_mib") or 0)
            prev = vram_peak.get(idx)
            if prev is None or used > prev["used_mib"]:
                vram_peak[idx] = {
                    "index": idx, "used_mib": used,
                    "total_mib": int(gpu.get("total_mib") or 0),
                }
    if ram_peak is not None:
        metrics["ram_peak_mb"] = round(float(ram_peak), 1)
    if vram_peak:
        metrics["vram_peak_mib"] = [vram_peak[i] for i in sorted(vram_peak)]
    return metrics


def _build_candidate_launch(prepared: dict[str, Any], cfg: dict[str, Any], port: int):
    target = prepared["target"]
    kind = prepared["kind"]
    if kind == "qwen4":
        cfg_like = launch.resolve_qwen4_config(
            target["quant"], prepared["base"], target["ctx"], target["vision"],
            target["loop"], model_id=target["model_id"],
            profile_name=prepared["profile_name"], variant=prepared.get("variant"),
            paths=prepared["paths"], hardware=prepared["hardware"],
            config_override=cfg, source="tuning-candidate",
        )
        args = launch.qwen4_server_args(port, cfg_like)
        extra_env = launch.qwen4_server_env(cfg_like)
        base_env = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": "0",
        }
        warmup_specs = launch.qwen4_warmup_specs(cfg_like)
        warmup_tokens = int(cfg_like.get("warmup_max_tokens") or 64)
        return cfg_like, args, {**base_env, **extra_env}, warmup_specs, warmup_tokens
    cfg_like = launch.resolve_standard_config(
        target["model_id"], prepared["base"], target["quant"], target["ctx"],
        target["vision"], profile_name=prepared["profile_name"],
        paths=prepared["paths"], hardware=prepared["hardware"],
        config_override=cfg, source="tuning-candidate",
    )
    args = launch.standard_server_args(
        port, prepared["base"], target["ctx"], target["vision"], cfg_like["config"],
        server=prepared["paths"]["server"], mmproj=prepared["paths"].get("mmproj"),
    )
    extra_env = launch.standard_server_env(prepared["base"])
    base_env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    return cfg_like, args, {**base_env, **extra_env}, [], 0


def run_candidate(prepared: dict[str, Any], cfg: dict[str, Any], passes: int, *,
                  run_dir: Path, index: int, stage: str,
                  cancel: threading.Event | None = None,
                  progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Launch one candidate on an isolated port and measure decode speed."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    out_path = run_dir / f"{stage}_{index:02d}.out.log"
    err_path = run_dir / f"{stage}_{index:02d}.err.log"
    timeout_s = float(os.environ.get("HIKARI_TUNING_LOAD_TIMEOUT", "420"))
    proc: subprocess.Popen | None = None
    out_f = err_f = None
    trim_stop: threading.Event | None = None
    trim_thread: threading.Thread | None = None
    samples: list[dict[str, Any]] = []
    warnings: list[str] = []
    try:
        _check_cancel(cancel)
        cfg_like, args, extra_env, warmup_specs, warmup_tokens = _build_candidate_launch(
            prepared, cfg, port,
        )
        env = {**os.environ, "PYTHONUTF8": "1", **extra_env}
        out_f = open(out_path, "w", encoding="utf-8")
        err_f = open(err_path, "w", encoding="utf-8")
        if progress:
            progress(f"launching on port {port}")
        t0 = time.monotonic()
        proc = subprocess.Popen(
            args, cwd=ROOT, env=env, stdout=out_f, stderr=err_f,
            creationflags=CREATE_NO_WINDOW,
        )
        loaded = False
        while time.monotonic() - t0 < timeout_s:
            _check_cancel(cancel)
            if proc.poll() is not None:
                tail = _tail(err_path)
                return {
                    "ok": False, "skipped": True,
                    "error": f"server exited during load (code {proc.returncode}): {tail}",
                    "load_s": round(time.monotonic() - t0, 2),
                }
            if _healthy(port):
                loaded = True
                break
            time.sleep(0.25)
        if not loaded:
            return {
                "ok": False, "skipped": True,
                "error": f"server did not become healthy within {timeout_s:.0f}s: {_tail(err_path)}",
                "load_s": round(time.monotonic() - t0, 2),
            }
        load_s = time.monotonic() - t0
        samples.append(_sample_resources(proc.pid))
        trim_stop, trim_thread = _start_trim_policy(proc.pid, cfg_like)
        if trim_stop is not None:
            time.sleep(0.3)

        if warmup_specs:
            if progress:
                progress(f"warming up ({len(warmup_specs)} prompts)")
            for prompt_id, prompt in warmup_specs:
                _check_cancel(cancel)
                if proc.poll() is not None:
                    return {"ok": False, "skipped": True,
                            "error": "server exited during warmup"}
                try:
                    _post_chat(
                        port,
                        [
                            {"role": "system", "content": WARMUP_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        warmup_tokens, timeout=180.0,
                        model=str(prepared["target"].get("model_id") or "hikari-tuning"),
                        cancel=cancel,
                    )
                except _Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"warmup {prompt_id}: {exc}")
            samples.append(_sample_resources(proc.pid))

        pass_results: list[dict[str, Any]] = []
        for pass_no in range(max(1, int(passes))):
            _check_cancel(cancel)
            if proc.poll() is not None:
                return {"ok": False, "skipped": True,
                        "error": f"server exited before pass {pass_no + 1}"}
            if progress:
                progress(f"benchmark pass {pass_no + 1}/{passes}")
            started = time.monotonic()
            try:
                data = _post_chat(
                    port,
                    [
                        {"role": "system", "content": WARMUP_SYSTEM_PROMPT},
                        {"role": "user", "content": BENCH_PROMPT},
                    ],
                    BENCH_MAX_TOKENS, timeout=300.0,
                    model=str(prepared["target"].get("model_id") or "hikari-tuning"),
                    cancel=cancel,
                )
            except _Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "skipped": True,
                        "error": f"benchmark pass {pass_no + 1} failed: {exc}"}
            info = _parse_pass(data, time.monotonic() - started)
            if info["decode_tok_s"] <= 0:
                return {"ok": False, "skipped": True,
                        "error": "server response did not contain decode timings"}
            pass_results.append(info)
            samples.append(_sample_resources(proc.pid))

        metrics = _aggregate_metrics(pass_results, load_s, samples)
        return {
            "ok": True,
            "skipped": False,
            "passes": pass_results,
            "metrics": metrics,
            "load_s": round(load_s, 2),
            "warnings": warnings,
            "port": port,
            "logs": {"out": str(out_path), "err": str(err_path)},
        }
    except _Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False, "skipped": True, "error": str(exc),
        }
    finally:
        if trim_stop is not None:
            trim_stop.set()
        if trim_thread is not None:
            trim_thread.join(timeout=1.0)
        _terminate(proc)
        for fh in (out_f, err_f):
            try:
                if fh is not None:
                    fh.close()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# job execution / status
# ---------------------------------------------------------------------------
def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {k: deepcopy(v) for k, v in job.items() if not k.startswith("_")}


def _update_job(job: dict[str, Any], **fields: Any) -> None:
    with _JOB_LOCK:
        job.update(fields)
        job["updated_at"] = tuning.now_iso()


def _norm_metrics(raw: dict[str, Any], passes: list[dict[str, Any]],
                  load_s: float | None) -> dict[str, Any]:
    metrics = raw.get("metrics")
    from_metrics = isinstance(metrics, dict)
    if from_metrics:
        out = deepcopy(metrics)
    elif passes:
        out = _aggregate_metrics(passes, load_s, raw.get("samples") if isinstance(raw.get("samples"), list) else None)
    else:
        out = {}
    # Accept flat shortcut fields from injected runners / simple tests.  Flat
    # summary fields override values derived from ``passes`` but not an
    # explicit ``metrics`` object.
    for src, dst in (
        ("decode_tok_s_avg", "decode_tok_s_avg"),
        ("decode_tok_s_min", "decode_tok_s_min"),
        ("decode_tok_s_max", "decode_tok_s_max"),
        ("decode_tok_s", "decode_tok_s_avg"),
    ):
        val = raw.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if not from_metrics or dst not in out:
                out[dst] = float(val)
    if load_s is None:
        raw_load = raw.get("load_s")
        if isinstance(raw_load, (int, float)) and not isinstance(raw_load, bool):
            load_s = float(raw_load)
    if "decode_tok_s_avg" in out:
        avg = round(float(out["decode_tok_s_avg"]), 3)
        out["decode_tok_s_avg"] = avg
        out.setdefault("decode_tok_s_min", avg)
        out.setdefault("decode_tok_s_max", avg)
    if load_s is not None and "load_s" not in out:
        out["load_s"] = round(float(load_s), 2)
    if passes and "passes" not in out:
        out["passes"] = len(passes)
    return out


def _normalize_result(raw: Any, cfg: dict[str, Any], index: int, stage: str) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    passes = [p for p in (raw.get("passes") or []) if isinstance(p, dict)]
    load_s = raw.get("load_s")
    metrics = _norm_metrics(raw, passes, float(load_s) if isinstance(load_s, (int, float)) else None)
    ok = bool(raw.get("ok")) and not bool(raw.get("skipped"))
    if ok and not isinstance(metrics.get("decode_tok_s_avg"), (int, float)):
        ok = False
    out = {
        "index": int(index),
        "stage": stage,
        "ok": ok,
        "skipped": bool(raw.get("skipped")) or not ok,
        "error": str(raw.get("error") or ("no decode metric" if not ok else "")),
        "config": deepcopy(cfg),
        "passes": passes,
        "metrics": metrics,
        "warnings": list(raw.get("warnings") or []),
    }
    if isinstance(load_s, (int, float)):
        out["load_s"] = float(load_s)
    if isinstance(raw.get("logs"), dict):
        out["logs"] = dict(raw["logs"])
    if isinstance(raw.get("screen_metrics"), dict):
        out["screen_metrics"] = deepcopy(raw["screen_metrics"])
    if raw.get("finalist_error"):
        out["finalist_error"] = str(raw["finalist_error"])
    return out


def _rank_key(result: dict[str, Any]) -> tuple[float, float, int]:
    metrics = result.get("metrics") or {}
    try:
        avg = float(metrics.get("decode_tok_s_avg") or 0.0)
    except (TypeError, ValueError):
        avg = 0.0
    try:
        mn = float(metrics.get("decode_tok_s_min") or avg)
    except (TypeError, ValueError):
        mn = avg
    return (-avg, -mn, int(result.get("index") or 0))


def _metrics_for_save(result: dict[str, Any], mode: str) -> dict[str, Any]:
    metrics = deepcopy(result.get("metrics") or {})
    metrics["source"] = f"auto-tune:{mode}"
    metrics["measured_at"] = tuning.now_iso()
    if result.get("stage"):
        metrics["final_stage"] = result["stage"]
    return metrics


def _write_summary(job: dict[str, Any], run_dir: Path) -> None:
    target_dir = logs_root()
    target_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    with _JOB_LOCK:
        payload = _public_job(job)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        (run_dir / "summary.json").write_text(text, encoding="utf-8")
        last = target_dir / "last_run.json"
        tmp = last.with_name(last.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, last)
    except Exception:  # noqa: BLE001
        pass


def _annotate_result(result: dict[str, Any], prepared: dict[str, Any]) -> dict[str, Any]:
    target = deepcopy(prepared.get("target") or {})
    result["target_key"] = str(prepared.get("key") or target.get("key") or "")
    result["target"] = target
    for field in ("quant", "ctx", "loop", "vision"):
        if field in target:
            result[field] = target[field]
    return result


def _execute_job(job: dict[str, Any], variants: list[dict[str, Any]],
                 entries: list[tuple[int, dict[str, Any]]], mode: str,
                 finalist_count: int) -> None:
    run_dir = Path(job["log_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    cancel: threading.Event = job["_cancel"]
    runner: Callable[..., dict[str, Any]] = job["_runner"]
    results: list[dict[str, Any]] = []
    entry_variants = [int(vi) for vi, _cfg in entries]
    try:
        total_screen = len(entries)
        total_finalists = min(finalist_count, total_screen)
        _update_job(
            job, stage="screening",
            message=f"screening {total_screen} candidates (1 pass each)",
            total_screen=total_screen, completed_screen=0,
            total_finalists=total_finalists, completed_finalists=0,
        )

        def progress_cb(text: str) -> None:
            with _JOB_LOCK:
                cur = dict(job.get("current") or {})
                cur["detail"] = text
                job["current"] = cur
                job["updated_at"] = tuning.now_iso()

        for i, (vi, cfg) in enumerate(entries):
            _check_cancel(cancel)
            prep = variants[vi]
            tgt = prep.get("target") or {}
            tag = f" {tgt.get('quant')} ctx{tgt.get('ctx')}" if len(variants) > 1 else ""
            _update_job(job, current={"index": i, "stage": "screening",
                                      "detail": "starting", "label": f"candidate {i + 1}/{total_screen}{tag}"})
            try:
                raw = runner(
                    prep, deepcopy(cfg), 1,
                    run_dir=run_dir, index=i, stage="screening",
                    cancel=cancel, progress=progress_cb,
                )
            except _Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raw = {"ok": False, "skipped": True, "error": str(exc)}
            result = _normalize_result(raw, cfg, i, "screening")
            _annotate_result(result, prep)
            results.append(result)
            with _JOB_LOCK:
                job["completed_screen"] = i + 1
                job["candidates"] = [_public_result(r) for r in results]
                job["message"] = (
                    f"screening {i + 1}/{total_screen}: "
                    + (f"{result['metrics'].get('decode_tok_s_avg', 0):.2f} tok/s"
                       if result["ok"] else f"skipped ({result['error'][:90]})")
                )
            _write_summary(job, run_dir)

        successful = [r for r in results if r.get("ok")]
        if not successful:
            raise RuntimeError("all candidates failed or were skipped")

        finalist_indices = [r["index"] for r in sorted(successful, key=_rank_key)[:finalist_count]]
        total_finalists = len(finalist_indices)
        _update_job(
            job, stage="finalists", total_finalists=total_finalists,
            completed_finalists=0,
            message=f"finalists {total_finalists} candidates (2 passes each)",
            finalists=list(finalist_indices),
        )
        for done, idx in enumerate(finalist_indices):
            _check_cancel(cancel)
            prior = results[idx]
            vi = entry_variants[idx]
            prep = variants[vi]
            _update_job(job, current={
                "index": idx, "stage": "finalists",
                "detail": "starting", "label": f"finalist {done + 1}/{total_finalists}",
            })
            try:
                raw = runner(
                    prep, deepcopy(prior["config"]), 2,
                    run_dir=run_dir, index=idx, stage="finalist",
                    cancel=cancel, progress=progress_cb,
                )
            except _Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raw = {"ok": False, "skipped": True, "error": str(exc)}
            if isinstance(raw, dict) and raw.get("ok") and not raw.get("skipped"):
                final = _normalize_result(raw, prior["config"], idx, "finalist")
                _annotate_result(final, prep)
                final["screen_metrics"] = deepcopy(prior.get("metrics") or {})
                results[idx] = final
            else:
                err = str(raw.get("error") if isinstance(raw, dict) else "finalist failed")
                fallback = deepcopy(prior)
                fallback["stage"] = "finalist-fallback"
                fallback["finalist_error"] = err
                results[idx] = fallback
            with _JOB_LOCK:
                job["completed_finalists"] = done + 1
                job["candidates"] = [_public_result(r) for r in results]
                cur_res = results[idx]
                job["message"] = (
                    f"finalist {done + 1}/{total_finalists}: "
                    + (f"{cur_res['metrics'].get('decode_tok_s_avg', 0):.2f} tok/s"
                       if cur_res.get("ok") else f"failed ({cur_res.get('error', '')[:90]})")
                )
            _write_summary(job, run_dir)

        _check_cancel(cancel)
        final_success = [r for r in results if r.get("ok")]
        if not final_success:
            raise RuntimeError("all finalist candidates failed")
        best = sorted(final_success, key=_rank_key)[0]
        best_prep = variants[entry_variants[best["index"]]]
        best_target = deepcopy(best_prep.get("target") or job.get("target") or {})
        best_key = str(best_prep.get("key") or job.get("key") or "")
        best_metrics = _metrics_for_save(best, mode)
        _update_job(job, stage="saving", message="saving auto profile", best={
            "index": best["index"],
            "config": deepcopy(best["config"]),
            "metrics": deepcopy(best_metrics),
        }, best_key=best_key, best_target=best_target)
        saved = tuning.save_auto_profile(
            best_key, best_target, best["config"], best_metrics,
            best_prep.get("hardware") or job.get("hardware") or {},
            best_prep.get("artifacts") or job.get("artifacts") or {},
            mode=mode,
        )
        if saved:
            label = f" ({best_key})" if len(variants) > 1 else ""
            message = (
                f"saved auto profile{label}: {best_metrics.get('decode_tok_s_avg', 0):.2f} tok/s "
                f"(min {best_metrics.get('decode_tok_s_min', 0):.2f})"
            )
        else:
            message = "kept existing matching auto profile (measured result was not faster)"
        name_s = str(job.get("name") or "")
        named_saved = False
        named_record: dict[str, Any] | None = None
        named_error = ""
        if name_s:
            try:
                named_record = tuning.save_named_tuning(
                    name_s, best_target, best["config"], best_metrics,
                    mode=mode, job_id=str(job.get("id") or ""),
                    hardware=best_prep.get("hardware") or job.get("hardware") or {},
                )
                named_saved = True
            except Exception as exc:  # noqa: BLE001
                named_error = str(exc)
                with _JOB_LOCK:
                    job["warnings"] = list(job.get("warnings") or []) + [
                        f"failed to save named tuning: {exc}"
                    ]
        finished = tuning.now_iso()
        _update_job(
            job, state="done", stage="done", current=None, message=message,
            finished_at=finished, saved=bool(saved),
            best={
                "index": best["index"],
                "config": deepcopy(best["config"]),
                "metrics": deepcopy(best_metrics),
                "target_key": best_key,
                "target": deepcopy(best_target),
            },
            best_config=deepcopy(best["config"]),
            best_metrics=deepcopy(best_metrics),
            best_key=best_key,
            best_target=best_target,
            named_saved=named_saved,
            named_tuning=deepcopy(named_record) if named_record is not None else None,
            named_error=named_error,
            error="",
        )
    except _Cancelled:
        _update_job(
            job, state="cancelled", stage="cancelled", current=None,
            message="cancelled", error="", finished_at=tuning.now_iso(),
        )
    except Exception as exc:  # noqa: BLE001
        _update_job(
            job, state="error", stage="error", current=None,
            message=f"tuning failed: {exc}", error=str(exc),
            finished_at=tuning.now_iso(),
        )
    finally:
        with _JOB_LOCK:
            if job.get("started_at") and job.get("finished_at"):
                try:
                    from datetime import datetime
                    t0 = datetime.fromisoformat(str(job["started_at"]))
                    t1 = datetime.fromisoformat(str(job["finished_at"]))
                    job["duration_s"] = round((t1 - t0).total_seconds(), 1)
                except Exception:  # noqa: BLE001
                    pass
            job["candidates"] = [_public_result(r) for r in results]
        _write_summary(job, run_dir)


def _public_result(result: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(result)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def is_running() -> bool:
    with _JOB_LOCK:
        return bool(_JOB is not None and _JOB.get("state") == "running")


def active_job_id() -> str:
    with _JOB_LOCK:
        if _JOB is not None and _JOB.get("state") == "running":
            return str(_JOB.get("id") or "")
    return ""


def status_payload() -> dict[str, Any]:
    with _JOB_LOCK:
        job = _public_job(_JOB) if _JOB is not None else None
        running = bool(_JOB is not None and _JOB.get("state") == "running")
    return {"running": running, "job": job}


def start_tuning(
    target: dict[str, Any] | str | None = None,
    mode: str = "quick",
    *,
    max_candidates: int | None = None,
    finalists: int | None = None,
    search_variants: bool = False,
    name: str = "",
    prepare: Callable[..., dict[str, Any]] | None = None,
    runner: Callable[..., dict[str, Any]] | None = None,
    store_path: str | os.PathLike[str] | None = None,
    allow_unscoped: bool = True,
) -> dict[str, Any]:
    """Validate preflight and start a single background tuning job."""
    global _JOB
    mode_s = str(mode or "quick").strip().lower()
    if mode_s not in ("light", "medium", "quick", "full"):
        return {"ok": False, "error": "mode must be 'light', 'medium', 'quick', or 'full'"}
    name_s = str(name or "").strip()
    if len(name_s) > 80:
        return {"ok": False, "error": "name must be 80 characters or fewer"}
    if is_running():
        return {"ok": False, "error": "a tuning job is already running"}
    try:
        normalized = resolve_target(target)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not allow_unscoped and not is_scoped_target(normalized):
        return {"ok": False, "error": "target is outside the auto-tuning scope; select it explicitly"}
    prep_fn = prepare or prepare_target

    def run_prepare(tgt: dict[str, Any]) -> dict[str, Any]:
        try:
            return prep_fn(tgt, store_path=store_path)
        except TypeError:
            return prep_fn(tgt)

    warnings_extra: list[str] = []
    variants: list[dict[str, Any]] = []
    if search_variants:
        for vt in _variant_targets(normalized, mode_s):
            try:
                prepared_v = run_prepare(vt)
                if not isinstance(prepared_v, dict) or not prepared_v.get("baseline"):
                    raise ValueError("target preparation returned no baseline")
                if "target" not in prepared_v or "key" not in prepared_v:
                    raise ValueError("target preparation returned incomplete metadata")
            except Exception as exc:  # noqa: BLE001
                warnings_extra.append(f"{vt.get('key') or vt.get('model_id')}: {exc}")
                continue
            variants.append(prepared_v)
        if not variants:
            err = warnings_extra[-1] if warnings_extra else "no available variants"
            return {"ok": False, "error": f"preflight failed: {err}"}
    else:
        try:
            prepared_v = run_prepare(normalized)
            if not isinstance(prepared_v, dict) or not prepared_v.get("baseline"):
                raise ValueError("target preparation returned no baseline")
            if "target" not in prepared_v or "key" not in prepared_v:
                raise ValueError("target preparation returned incomplete metadata")
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"preflight failed: {exc}"}
        variants = [prepared_v]

    prepared = variants[0]
    hw = prepared.get("hardware") or tuning.detect_hardware(force=True)
    entries: list[tuple[int, dict[str, Any]]] = []
    if not search_variants:
        baseline = deepcopy(prepared["baseline"])
        # Enforce the fixed trim/warmup policy on every generated candidate.
        if prepared.get("kind") == "qwen4":
            fixed_trim = prepared.get("fixed_trim") or baseline.get("trim")
            fixed_warmup = prepared.get("fixed_warmup") or baseline.get("warmup")
            if isinstance(fixed_trim, dict):
                baseline["trim"] = deepcopy(fixed_trim)
            if isinstance(fixed_warmup, dict):
                baseline["warmup"] = deepcopy(fixed_warmup)
        try:
            candidates = tuning.generate_candidates(
                prepared["target"], hw, baseline, mode_s,
                max_candidates=max_candidates,
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"candidate generation failed: {exc}"}
        if not candidates:
            return {"ok": False, "error": "no candidates were generated"}
        if prepared.get("kind") == "qwen4":
            fixed_trim = prepared.get("fixed_trim")
            fixed_warmup = prepared.get("fixed_warmup")
            for cfg in candidates:
                if isinstance(fixed_trim, dict):
                    cfg["trim"] = deepcopy(fixed_trim)
                if isinstance(fixed_warmup, dict):
                    cfg["warmup"] = deepcopy(fixed_warmup)
        kind_key = "qwen4" if prepared.get("kind") == "qwen4" else "standard"
        limit = _MODE_LIMITS[mode_s][kind_key]
        candidates = candidates[:limit]
        entries = [(0, cfg) for cfg in candidates]
    else:
        per_variant: list[list[dict[str, Any]]] = []
        for prep in variants:
            base_v = deepcopy(prep["baseline"])
            if prep.get("kind") == "qwen4":
                fixed_trim = prep.get("fixed_trim") or base_v.get("trim")
                fixed_warmup = prep.get("fixed_warmup") or base_v.get("warmup")
                if isinstance(fixed_trim, dict):
                    base_v["trim"] = deepcopy(fixed_trim)
                if isinstance(fixed_warmup, dict):
                    base_v["warmup"] = deepcopy(fixed_warmup)
            try:
                cands = tuning.generate_candidates(prep["target"], hw, base_v, "light")
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": f"candidate generation failed: {exc}"}
            if prep.get("kind") == "qwen4":
                fixed_trim = prep.get("fixed_trim")
                fixed_warmup = prep.get("fixed_warmup")
                for cfg in cands:
                    if isinstance(fixed_trim, dict):
                        cfg["trim"] = deepcopy(fixed_trim)
                    if isinstance(fixed_warmup, dict):
                        cfg["warmup"] = deepcopy(fixed_warmup)
            per_variant.append(cands)
        # Round-robin across ctx/quant variants so small levels still cover
        # every variant at least once before deepening the config search.
        for ci in range(max((len(c) for c in per_variant), default=0)):
            for vi, cands in enumerate(per_variant):
                if ci < len(cands):
                    entries.append((vi, cands[ci]))
        if not entries:
            return {"ok": False, "error": "no candidates were generated"}
        kind_key = "qwen4" if prepared.get("kind") == "qwen4" else "standard"
        limit = _MODE_LIMITS[mode_s][kind_key]
        if isinstance(max_candidates, int) and not isinstance(max_candidates, bool) and max_candidates > 0:
            limit = min(limit, max_candidates)
        entries = entries[:limit]

    finalist_count = finalists if isinstance(finalists, int) and finalists > 0 else _STAGE_FINALISTS[mode_s]
    finalist_count = min(finalist_count, len(entries))

    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = logs_root() / job_id
    now = tuning.now_iso()
    job: dict[str, Any] = {
        "id": job_id,
        "state": "running",
        "mode": mode_s,
        "target": deepcopy(prepared["target"]),
        "key": prepared["key"],
        "title": prepared.get("title") or prepared["target"].get("title") or prepared["key"],
        "hardware": deepcopy(hw),
        "artifacts": deepcopy(prepared.get("artifacts") or {}),
        "started_at": now,
        "updated_at": now,
        "finished_at": "",
        "duration_s": None,
        "stage": "preflight",
        "message": "starting",
        "error": "",
        "current": None,
        "candidates": [],
        "best": None,
        "best_config": None,
        "best_metrics": None,
        "best_key": None,
        "best_target": None,
        "saved": False,
        "log_dir": str(run_dir),
        "total_screen": len(entries),
        "completed_screen": 0,
        "total_finalists": finalist_count,
        "completed_finalists": 0,
        "finalists": [],
        "search_variants": bool(search_variants),
        "name": name_s,
        "named_saved": False,
        "named_tuning": None,
        "named_error": "",
        "variants": [
            {
                "key": v.get("key"),
                "title": v.get("title") or (v.get("target") or {}).get("title") or v.get("key"),
                "quant": (v.get("target") or {}).get("quant"),
                "ctx": (v.get("target") or {}).get("ctx"),
                "loop": (v.get("target") or {}).get("loop"),
                "vision": (v.get("target") or {}).get("vision"),
            }
            for v in variants
        ],
        "existing_auto": None,
        "warnings": list(prepared.get("warnings") or []) + warnings_extra,
        "cancel_requested": False,
        "_cancel": threading.Event(),
        "_runner": runner or run_candidate,
        "_variants": variants,
        "_candidates": entries,
    }
    try:
        store_path_val = store_path
        resolved = tuning.resolve_active_profile(
            prepared["key"], str(prepared.get("kind") or "qwen4"),
            hardware=hw, artifact=str((prepared.get("artifacts") or {}).get("fingerprint") or ""),
            path=store_path_val,
        )
        job["existing_auto"] = deepcopy(resolved.get("auto"))
    except Exception:  # noqa: BLE001
        pass

    th = threading.Thread(
        target=_thread_main,
        args=(job, variants, entries, mode_s, finalist_count),
        name=f"hikari-tuner-{job_id}", daemon=True,
    )
    job["_thread"] = th
    with _JOB_LOCK:
        if _JOB is not None and _JOB.get("state") == "running":
            return {"ok": False, "error": "a tuning job is already running"}
        _JOB = job
    th.start()
    return {"ok": True, "job": _public_job(job)}


def _thread_main(job: dict[str, Any], variants: list[dict[str, Any]],
                 entries: list[tuple[int, dict[str, Any]]], mode: str,
                 finalist_count: int) -> None:
    _execute_job(job, variants, entries, mode, finalist_count)
    _update_job(job, updated_at=tuning.now_iso())


def cancel_tuning() -> bool:
    with _JOB_LOCK:
        if _JOB is None or _JOB.get("state") != "running":
            return False
        job = _JOB
        job["cancel_requested"] = True
        cancel = job.get("_cancel")
        if isinstance(cancel, threading.Event):
            cancel.set()
        job["message"] = "cancelling..."
        job["updated_at"] = tuning.now_iso()
        return True


def wait_for_idle(timeout: float = 5.0) -> bool:
    """Wait for the current job thread to exit (useful for CLI/tests)."""
    with _JOB_LOCK:
        th = _JOB.get("_thread") if _JOB is not None else None
    if th is None:
        return True
    th.join(timeout=timeout)
    return not th.is_alive()


def reset_job_for_tests() -> None:
    global _JOB
    th = None
    with _JOB_LOCK:
        if _JOB is not None and _JOB.get("state") == "running":
            c = _JOB.get("_cancel")
            if isinstance(c, threading.Event):
                c.set()
            th = _JOB.get("_thread")
    if th is not None:
        th.join(timeout=5.0)
    with _JOB_LOCK:
        _JOB = None
