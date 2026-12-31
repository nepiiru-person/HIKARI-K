"""Shared launch configuration for Qwen4 (looped engine) and standard models.

Portable baselines live here; machine-specific tuning is resolved from
``tuning.json`` through :mod:`hikari.tuning` with the precedence
``manual -> fingerprint-matching auto -> baseline``.
"""
from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import ROOT
from .qwen4_tuning import WARMUP_MAX_TOKENS, WARMUP_PROMPTS
from .tuning import (
    artifact_fingerprint,
    artifact_manifest,
    hardware_fingerprint,
    make_key,
    merge_config,
    normalize_trim,
    normalize_warmup,
    resolve_active_profile,
)

QWEN4_DEFAULT_MMPROJ = ROOT / "models" / "qwen4-35b-a3b" / "mmproj" / "mmproj-F16.gguf"
QWEN4_DEFAULT_LOOP_GGUF = ROOT / "vendor" / "looped-qwen4" / "looped-qwen4-loop.gguf"
QWEN4_DEFAULT_LOOP_SERVER = ROOT / "vendor" / "llama-qwen4-loop" / "llama-server.exe"
QWEN4_DEFAULT_ENGRAM = (
    ROOT / "models" / "qwen4-35b-a3b" / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf"
)
DEFAULT_TRIM: dict[str, Any] = {
    "mode": "continuous",
    "above_mb": 5000.0,
    "emergency_mb": 10000.0,
    "emergency_interval_s": 2.0,
    "emergency_cooldown_s": 30.0,
}
_CUDA_DEV_RE = re.compile(r"^CUDA(\d+)$")


def coerce_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


# ---------------------------------------------------------------------------
# default paths
# ---------------------------------------------------------------------------
def default_llama_server() -> Path:
    env = os.environ.get("HIKARI_LLAMA_SERVER", "").strip()
    candidates = [Path(env)] if env else []
    candidates += [
        ROOT / "vendor" / "llama-b13435" / "llama-server.exe",
        ROOT / "vendor" / "llama" / "llama-server.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def qwen4_default_paths() -> dict[str, Path]:
    return {
        "server": QWEN4_DEFAULT_LOOP_SERVER,
        "mmproj": QWEN4_DEFAULT_MMPROJ,
        "loop_gguf": QWEN4_DEFAULT_LOOP_GGUF,
        "engram": QWEN4_DEFAULT_ENGRAM,
    }


def normalize_qwen4_paths(paths: dict[str, Any] | None = None) -> dict[str, Path]:
    out = qwen4_default_paths()
    for key in ("server", "mmproj", "loop_gguf", "engram"):
        if paths and paths.get(key):
            out[key] = Path(paths[key])
    return out


# ---------------------------------------------------------------------------
# portable baselines
# ---------------------------------------------------------------------------
def qwen4_mode(vision: bool, ctx: int) -> str:
    if not vision:
        return "text"
    return "vision_short" if int(ctx) < 65536 else "vision_long"


def qwen4_baseline_config(quant: str, loop: int, vision: bool, ctx: int) -> dict[str, Any]:
    """Portable baseline for a Qwen4 target (no machine-specific values)."""
    mode = qwen4_mode(vision, ctx)
    if mode == "text":
        cache_mib = 3584
    elif mode == "vision_short":
        cache_mib = 1792
    else:
        if quant == "IQ1_S" and int(loop) == 2:
            cache_mib = 4096
        else:
            cache_mib = 3584
    return {
        "cache_mib": cache_mib,
        "batch": 4096,
        "ubatch": 4096,
        "threads": 8 if mode == "vision_long" else 4,
        "device": "CUDA0",
        "mmproj_device": "CPU" if mode == "vision_long" else "",
        "layer_major": False,
        "kv_resident": 8192,
        "env": {
            "LLAMA_QSA_COMPACT_INDEXER": "1",
            "GGML_CUDA_KV_RESIDENT_GATHER": "1",
        },
        "trim": deepcopy(DEFAULT_TRIM),
        "warmup": {"enabled": False, "max_tokens": WARMUP_MAX_TOKENS},
    }


def standard_baseline_config(profile) -> dict[str, Any]:
    return {
        "batch": int(getattr(profile, "batch", 512) or 512),
        "ubatch": int(getattr(profile, "ubatch", 128) or 128),
        "threads": 4,
    }


# ---------------------------------------------------------------------------
# artifacts / targets
# ---------------------------------------------------------------------------
def qwen4_artifact_manifest(paths: dict[str, Path], model_gguf, vision: bool,
                            loop: int) -> dict[str, Any]:
    entries: dict[str, Any] = {
        "server": paths["server"],
        "model": model_gguf,
        "engram": paths["engram"],
    }
    if vision:
        entries["mmproj"] = paths["mmproj"]
    if int(loop or 1) > 1:
        entries["loop_gguf"] = paths["loop_gguf"]
    return artifact_manifest(entries)


def standard_artifact_manifest(model_gguf, server, *, vision: bool = False,
                               mmproj=None) -> dict[str, Any]:
    entries: dict[str, Any] = {"model": model_gguf, "server": server}
    if vision and mmproj:
        entries["mmproj"] = mmproj
    return artifact_manifest(entries)


def qwen4_target(model_id: str, quant: str, loop: int, vision: bool, ctx: int,
                 title: str = "") -> dict[str, Any]:
    target: dict[str, Any] = {
        "key": make_key(model_id, quant, loop, vision, ctx),
        "model_id": model_id,
        "quant": quant,
        "loop": int(loop),
        "vision": bool(vision),
        "ctx": int(ctx),
        "kind": "qwen4",
    }
    if title:
        target["title"] = title
    return target


def standard_target(model_id: str, quant: str, vision: bool, ctx: int,
                    title: str = "", *, kind: str = "standard") -> dict[str, Any]:
    target: dict[str, Any] = {
        "key": make_key(model_id, quant, 1, vision, ctx),
        "model_id": model_id,
        "quant": quant,
        "loop": 1,
        "vision": bool(vision),
        "ctx": int(ctx),
        "kind": kind,
    }
    if title:
        target["title"] = title
    return target


# ---------------------------------------------------------------------------
# Qwen4 resolution / args / env
# ---------------------------------------------------------------------------
def resolve_qwen4_config(
    quant: str,
    base,
    ctx,
    vision,
    loop,
    *,
    model_id: str,
    profile_name: str = "",
    variant: dict | None = None,
    paths: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    store_path: str | os.PathLike[str] | None = None,
    config_override: dict[str, Any] | None = None,
    source: str | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    try:
        ctx_i = int(ctx if ctx not in (None, "") else getattr(base, "ctx", 0))
    except (TypeError, ValueError):
        raise ValueError("context must be an integer") from None
    base_ctx = int(getattr(base, "ctx", 0) or 0)
    if not (4096 <= ctx_i <= base_ctx):
        raise ValueError(f"context must be 4096..{base_ctx}")
    try:
        loop_i = int(loop)
    except (TypeError, ValueError):
        raise ValueError("loop must be 1, 2, or 3") from None
    if loop_i not in (1, 2, 3):
        raise ValueError(
            "loop must be 1, 2, or 3 (loop4 requires a loop file with 4-pass tensors)"
        )
    vision_b = coerce_bool(vision)
    mode = qwen4_mode(vision_b, ctx_i)
    long_vision = vision_b and ctx_i >= 65536
    paths_n = normalize_qwen4_paths(paths)
    baseline = qwen4_baseline_config(quant, loop_i, vision_b, ctx_i)
    key = make_key(model_id, quant, loop_i, vision_b, ctx_i)
    target = qwen4_target(model_id, quant, loop_i, vision_b, ctx_i)
    artifacts = qwen4_artifact_manifest(paths_n, base.gguf, vision_b, loop_i)

    if config_override is not None:
        final_cfg = merge_config(baseline, config_override)
        resolved_source = source or "override"
        warnings_list = list(warnings or [])
        metrics = None
        resolved: dict[str, Any] = {
            "hardware_fingerprint": (
                str((hardware or {}).get("fingerprint") or hardware_fingerprint(hardware or {}))
            ),
            "manual_hardware_match": None,
        }
    else:
        resolved = resolve_active_profile(
            key, "qwen4", hardware=hardware, artifact=artifacts["fingerprint"],
            path=store_path,
        )
        resolved_source = source or str(resolved.get("source") or "baseline")
        warnings_list = list(warnings or []) + list(resolved.get("warnings") or [])
        metrics = resolved.get("metrics")
        if resolved_source in ("manual", "auto") and resolved.get("config") is not None:
            final_cfg = merge_config(baseline, resolved.get("config"))
        else:
            final_cfg = baseline

    trim = normalize_trim(final_cfg.get("trim"))
    warmup_cfg = normalize_warmup(final_cfg.get("warmup"))
    env_cfg = {
        str(k): str(v) for k, v in (final_cfg.get("env") or {}).items()
    } if isinstance(final_cfg.get("env"), dict) else {}
    device = str(final_cfg.get("device") or "CUDA0")
    mmproj_device = str(final_cfg.get("mmproj_device") or "")
    warmup_enabled = bool(warmup_cfg.get("enabled", False))
    try:
        warmup_max_tokens = int(warmup_cfg.get("max_tokens") or WARMUP_MAX_TOKENS)
    except (TypeError, ValueError):
        warmup_max_tokens = WARMUP_MAX_TOKENS

    return {
        "quant": str(quant),
        "variant": variant,
        "base": base,
        "profile": profile_name,
        "ctx": ctx_i,
        "vision": vision_b,
        "loop": loop_i,
        "long_vision": long_vision,
        "mode": mode,
        "cache_mib": int(final_cfg.get("cache_mib", baseline["cache_mib"])),
        "batch": int(final_cfg.get("batch", baseline["batch"])),
        "ubatch": int(final_cfg.get("ubatch", baseline["ubatch"])),
        "threads": int(final_cfg.get("threads", baseline["threads"])),
        "device": device,
        "mmproj_device": mmproj_device,
        "gpu1_mmproj": mmproj_device == "CUDA1",
        "layer_major": bool(final_cfg.get("layer_major", False)),
        "kv_resident": int(final_cfg.get("kv_resident", 8192)),
        "env": env_cfg,
        "trim": trim,
        "trim_mode": str(trim.get("mode") or "off"),
        "trim_above_mb": float(trim.get("above_mb") or 0.0),
        "trim_after_load": str(trim.get("mode") or "off") == "after_load",
        "trim_emergency_mb": float(trim.get("emergency_mb") or 0.0),
        "trim_emergency_interval_s": float(trim.get("emergency_interval_s") or 2.0),
        "trim_emergency_cooldown_s": float(trim.get("emergency_cooldown_s") or 0.0),
        "warmup": warmup_enabled,
        "warmup_config": warmup_cfg,
        "warmup_max_tokens": warmup_max_tokens,
        "tuning_config": final_cfg,
        "tuning_key": key,
        "tuning_target": target,
        "tuning_source": resolved_source,
        "source": resolved_source,
        "tuning_warnings": warnings_list,
        "tuning_metrics": metrics,
        "manual_hardware_match": resolved.get("manual_hardware_match"),
        "hardware_fingerprint": resolved.get("hardware_fingerprint"),
        "artifacts": artifacts,
        "paths": paths_n,
    }


def qwen4_server_env(cfg: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {
        "LLAMA_QSA_COMPACT_INDEXER": "1",
        "GGML_CUDA_KV_RESIDENT_GATHER": "1",
    }
    explicit = {
        str(k): str(v) for k, v in (cfg.get("env") or {}).items()
    } if isinstance(cfg.get("env"), dict) else {}
    device = str(cfg.get("device") or "CUDA0")
    if "CUDA_VISIBLE_DEVICES" not in explicit:
        indices: list[str] = []
        for part in device.split(","):
            m = _CUDA_DEV_RE.match(part.strip())
            if m:
                indices.append(m.group(1))
        if indices and (len(indices) > 1 or any(i != "0" for i in indices)):
            env["CUDA_VISIBLE_DEVICES"] = ",".join(indices)
    if cfg.get("layer_major"):
        env["LLAMA_MOE_LAYER_MAJOR_SERVER"] = "1"
        env["LLAMA_MOE_LAYER_MAJOR"] = "1"
    env.update(explicit)
    return env


def qwen4_warmup_specs(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    if not cfg.get("warmup"):
        return []
    return list(WARMUP_PROMPTS)


def qwen4_server_args(
    port: int,
    cfg: dict[str, Any],
    *,
    server=None,
    mmproj=None,
    loop_gguf=None,
    engram=None,
) -> list[str]:
    paths = cfg.get("paths") or {}
    srv = Path(server or paths.get("server") or QWEN4_DEFAULT_LOOP_SERVER)
    mmproj_p = Path(mmproj or paths.get("mmproj") or QWEN4_DEFAULT_MMPROJ)
    loop_p = Path(loop_gguf or paths.get("loop_gguf") or QWEN4_DEFAULT_LOOP_GGUF)
    engram_p = Path(engram or paths.get("engram") or QWEN4_DEFAULT_ENGRAM)
    base = cfg["base"]
    ctx = int(cfg["ctx"])
    loop = int(cfg["loop"])
    vision = bool(cfg["vision"])
    long_vision = bool(cfg.get("long_vision", vision and ctx >= 65536))
    mmproj_device = str(cfg.get("mmproj_device") or "")
    device = str(cfg.get("device") or (
        f"CUDA0,{mmproj_device}" if cfg.get("gpu1_mmproj") and mmproj_device else "CUDA0"
    ))
    split = ("," in device) or (mmproj_device not in ("", "CPU", "CUDA0"))
    args = [
        str(srv), "-m", str(base.gguf),
        "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(ctx), "-ngl", "all", "--device", device,
    ]
    if split:
        args += ["--split-mode", "none", "--main-gpu", "0"]
    args += [
        "--load-mode", "auto",
        "--flash-attn", "on", "--cache-type-k", base.kv, "--cache-type-v", base.kv,
        "--batch-size", str(cfg["batch"]),
        "--ubatch-size", str(cfg.get("ubatch", 4096)),
        "--threads", str(cfg["threads"]), "--parallel", "1",
        "--ctx-checkpoints", "0", "--cache-ram", "0",
        "--jinja", "--metrics", "--no-webui",
        "--ple", str(engram_p),
        "--cpu-moe", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--fit", "off", "--moe-cache-mib", str(cfg["cache_mib"]),
    ]
    kv_resident = int(cfg.get("kv_resident") or 0)
    if kv_resident > 0:
        args += ["--kv-resident", str(kv_resident)]
    if vision:
        if mmproj_device == "CPU":
            args += ["--no-mmproj-offload"]
        elif mmproj_device.startswith("CUDA"):
            args += ["--mmproj-offload", "--mmproj-device", mmproj_device]
        if long_vision:
            args += ["--mtmd-batch-max-tokens", "4096"]
        args += ["--mmproj", str(mmproj_p)]
    if loop > 1:
        args += ["--loop-file", str(loop_p), "--loop", str(loop), "--loop-cd", "0"]
    else:
        args += ["--loop", "1"]
    extra_args = cfg.get("extra_args")
    if not isinstance(extra_args, list):
        tuning_cfg = cfg.get("tuning_config")
        extra_args = tuning_cfg.get("extra_args") if isinstance(tuning_cfg, dict) else None
    if isinstance(extra_args, list):
        args += [str(x) for x in extra_args if isinstance(x, str) and x]
    return args


# ---------------------------------------------------------------------------
# standard model resolution / args
# ---------------------------------------------------------------------------
def resolve_standard_config(
    model_id: str,
    profile,
    quant: str,
    ctx,
    vision,
    *,
    profile_name: str = "",
    paths: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    store_path: str | os.PathLike[str] | None = None,
    config_override: dict[str, Any] | None = None,
    source: str | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    try:
        ctx_i = int(ctx if ctx not in (None, "", 0) else profile.ctx)
    except (TypeError, ValueError):
        raise ValueError("context must be an integer") from None
    if not (256 <= ctx_i <= int(profile.ctx)):
        raise ValueError(f"context must be 256..{int(profile.ctx)}")
    vision_b = coerce_bool(vision)
    quant_s = str(quant or getattr(profile, "quant", "") or "default")
    baseline = standard_baseline_config(profile)
    key = make_key(model_id, quant_s, 1, vision_b, ctx_i)
    target = standard_target(model_id, quant_s, vision_b, ctx_i)
    server = (paths or {}).get("server") or getattr(profile, "server", None) or default_llama_server()
    mmproj = (paths or {}).get("mmproj") if paths and paths.get("mmproj") else getattr(profile, "mmproj", None)
    paths_n = {"server": Path(server), "mmproj": Path(mmproj) if mmproj else None}
    artifacts = standard_artifact_manifest(
        profile.gguf, paths_n["server"], vision=vision_b, mmproj=paths_n["mmproj"],
    )
    if config_override is not None:
        final_cfg = merge_config(baseline, config_override)
        resolved_source = source or "override"
        warnings_list = list(warnings or [])
        metrics = None
        resolved: dict[str, Any] = {
            "hardware_fingerprint": (
                str((hardware or {}).get("fingerprint") or hardware_fingerprint(hardware or {}))
            ),
            "manual_hardware_match": None,
        }
    else:
        resolved = resolve_active_profile(
            key, "standard", hardware=hardware, artifact=artifacts["fingerprint"],
            path=store_path,
        )
        resolved_source = source or str(resolved.get("source") or "baseline")
        warnings_list = list(warnings or []) + list(resolved.get("warnings") or [])
        metrics = resolved.get("metrics")
        if resolved_source in ("manual", "auto") and resolved.get("config") is not None:
            final_cfg = merge_config(baseline, resolved.get("config"))
        else:
            final_cfg = baseline
    return {
        "model_id": model_id,
        "profile_name": profile_name,
        "profile": profile,
        "quant": quant_s,
        "ctx": ctx_i,
        "vision": vision_b,
        "config": final_cfg,
        "batch": int(final_cfg.get("batch", baseline["batch"])),
        "ubatch": int(final_cfg.get("ubatch", baseline["ubatch"])),
        "threads": int(final_cfg.get("threads", baseline["threads"])),
        "tuning_config": final_cfg,
        "tuning_key": key,
        "tuning_target": target,
        "tuning_source": resolved_source,
        "source": resolved_source,
        "tuning_warnings": warnings_list,
        "tuning_metrics": metrics,
        "manual_hardware_match": resolved.get("manual_hardware_match"),
        "hardware_fingerprint": resolved.get("hardware_fingerprint"),
        "artifacts": artifacts,
        "paths": paths_n,
    }


def standard_server_args(
    port: int,
    profile,
    ctx: int,
    vision,
    config: dict[str, Any] | None,
    *,
    server=None,
    mmproj=None,
) -> list[str]:
    cfg = config or standard_baseline_config(profile)
    srv = server or getattr(profile, "server", None) or default_llama_server()
    args = [
        str(srv), "-m", str(profile.gguf),
        "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(ctx), "-ngl", str(profile.ngl),
        "--device", "CUDA0", "--flash-attn", "on",
        "--cache-type-k", profile.kv, "--cache-type-v", profile.kv,
        "--batch-size", str(cfg.get("batch", profile.batch)),
        "--ubatch-size", str(cfg.get("ubatch", profile.ubatch)),
        "--threads", str(cfg.get("threads", 4)),
        "--parallel", str(profile.parallel),
        "--ctx-checkpoints", str(profile.checkpoints),
        "--cache-ram", str(profile.cache_ram),
    ]
    if profile.load_mode:
        args += ["--load-mode", profile.load_mode]
    mm = mmproj if mmproj is not None else getattr(profile, "mmproj", None)
    include_mmproj = bool(mm) and (vision is None or bool(vision))
    if include_mmproj:
        args += ["--mmproj", str(mm)]
    extra = profile.extra
    if (
        getattr(profile, "extra_long", ())
        and getattr(profile, "long_ctx_threshold", 0)
        and ctx >= profile.long_ctx_threshold
    ):
        extra = profile.extra_long
    args += list(extra)
    args += ["--jinja", "--metrics", "--no-webui"]
    return args


def standard_server_env(profile) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in getattr(profile, "env", ()):
        key, _, value = str(item).partition("=")
        if key:
            env[key] = value
    return env
