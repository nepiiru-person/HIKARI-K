"""HIKARI-K API sidecar for the WPF desktop client (no HTML UI).

The WPF app launches this on 127.0.0.1:8770 (or --port / HIKARI_GUI_PORT)
and talks to the JSON endpoints: status/profiles/benchmarks/logs,
server start/stop, model download/delete, chat, agent runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import uuid
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None

from . import launch as launch_mod
from . import model_registry as model_registry
from . import model_store as model_store_mod
from . import profiles as profiles_mod
from . import tuning as tuning_mod
from . import tuner as tuner_mod
from .agent import HikariAgent
from .client import LlamaClient
from .config import GUI_PORT, LLAMA_PORT, LOGS_DIR, OPENAI_PORT, RESULTS_DIR, ROOT
from .model_store import (
    catalog_entry,
    delete_model,
    download_snapshot,
    is_profile_available,
    missing_bytes,
    profile_size_bytes,
    start_download,
)
from .profiles import PROFILES, QWEN4_LOOP_GGUF, QWEN4_LOOP_SERVER, QWEN4_MMPROJ, get_profile
from .qwen4_tuning import WARMUP_MAX_TOKENS
from .sandbox import Workspace


QWEN4_FAMILY_NAME = ""
QWEN4_VARIANTS: tuple[dict, ...] = ()
QWEN4_LOOP_OPTIONS: tuple[dict, ...] = ()
_MODELS_JSON_MTIME: float = -1.0


def _qwen4_model_doc(doc: dict | None = None) -> dict | None:
    doc = doc if doc is not None else model_registry.load_doc()
    for m in doc.get("models", []):
        if m.get("kind") == "qwen4":
            return m
    return None


QWEN4_ENGRAM = ROOT / "models" / "qwen4-35b-a3b" / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf"


def _sync_qwen4_globals(doc: dict | None = None) -> None:
    global QWEN4_FAMILY_NAME, QWEN4_VARIANTS, QWEN4_LOOP_OPTIONS
    m = _qwen4_model_doc(doc)
    if not m:
        return
    QWEN4_FAMILY_NAME = str(m.get("id") or QWEN4_FAMILY_NAME)
    QWEN4_VARIANTS = tuple(
        {
            "quant": str(v.get("quant", "")),
            "profile": str(v.get("profile", "")),
            "hint": str(v.get("hint", "")),
            "default_loop": int(v.get("default_loop") or m.get("default_loop") or 3),
        }
        for v in (m.get("quantizations") or [])
        if v.get("profile")
    )
    QWEN4_LOOP_OPTIONS = tuple(dict(x) for x in (m.get("loops") or []))


def _reload_models() -> None:
    global _MODELS_JSON_MTIME
    doc = model_registry.load_doc()
    profiles_mod.reload()
    model_store_mod.reload_catalog()
    _sync_qwen4_globals(doc)
    try:
        _MODELS_JSON_MTIME = model_registry.MODELS_JSON.stat().st_mtime
    except OSError:
        _MODELS_JSON_MTIME = -1.0


def _maybe_reload_models() -> None:
    try:
        mtime = model_registry.MODELS_JSON.stat().st_mtime
    except OSError:
        mtime = -1.0
    if mtime != _MODELS_JSON_MTIME:
        _reload_models()


_sync_qwen4_globals()
try:
    _MODELS_JSON_MTIME = model_registry.MODELS_JSON.stat().st_mtime
except OSError:
    _MODELS_JSON_MTIME = -1.0


def qwen4_variant(quant: str | None) -> dict:
    key = str(quant or "").strip().lower()
    if not key:
        return QWEN4_VARIANTS[0]
    for v in QWEN4_VARIANTS:
        if v["quant"].lower() == key:
            return v
    raise ValueError(f"unknown Qwen4 quantization: {quant!r}")


def canonical_model_id(name: str) -> str:
    """One public model ID for every Qwen4 35B-A3B configuration."""
    raw = str(name or "").strip()
    if raw == QWEN4_FAMILY_NAME or raw.startswith(QWEN4_FAMILY_NAME + "-"):
        return QWEN4_FAMILY_NAME
    return raw


def resolve_storage_profile(profile_name: str, quant: str | None = None) -> str:
    """Map the public Qwen4 ID (+ quantization) to its internal catalog profile."""
    name = str(profile_name or "").strip()
    if name == QWEN4_FAMILY_NAME:
        return qwen4_variant(quant)["profile"]
    if name.startswith(QWEN4_FAMILY_NAME + "-") and name in PROFILES:
        return name
    return name


def _qwen4_paths() -> dict:
    return {
        "server": QWEN4_LOOP_SERVER,
        "mmproj": QWEN4_MMPROJ,
        "loop_gguf": QWEN4_LOOP_GGUF,
        "engram": QWEN4_ENGRAM,
    }


def resolve_qwen4_config(quant: str | None, ctx, vision, loop, *,
                         config_override: dict | None = None,
                         source: str | None = None,
                         warnings: list[str] | None = None) -> dict:
    variant = qwen4_variant(quant)
    base = get_profile(variant["profile"])
    raw_loop = variant["default_loop"] if loop in (None, "", 0) else loop
    try:
        loop_i = int(raw_loop)
    except (TypeError, ValueError):
        raise ValueError("loop must be 1, 2, or 3") from None
    return launch_mod.resolve_qwen4_config(
        variant["quant"], base, ctx, vision, loop_i,
        model_id=QWEN4_FAMILY_NAME or "qwen4-35b-a3b",
        profile_name=variant["profile"],
        variant=variant,
        paths=_qwen4_paths(),
        config_override=config_override,
        source=source,
        warnings=warnings,
    )


def qwen4_server_env(cfg: dict) -> dict[str, str]:
    return launch_mod.qwen4_server_env(cfg)


def qwen4_warmup_specs(cfg: dict) -> list[tuple[str, str]]:
    """Return generic warmup prompts when warmup is enabled for this profile."""
    return launch_mod.qwen4_warmup_specs(cfg)


def qwen4_server_args(port: int, cfg: dict) -> list[str]:
    return launch_mod.qwen4_server_args(
        port, cfg,
        server=QWEN4_LOOP_SERVER,
        mmproj=QWEN4_MMPROJ,
        loop_gguf=QWEN4_LOOP_GGUF,
        engram=QWEN4_ENGRAM,
    )


LLAMA_SERVER = launch_mod.default_llama_server()


def _empty_working_set(pid: int) -> bool:
    """Release a Windows process working set once (best effort)."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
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


# ---------------------------------------------------------------------------
# llama-server lifecycle
# ---------------------------------------------------------------------------
class ServerManager:
    def __init__(self, port: int = LLAMA_PORT) -> None:
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None
        self.profile_name = ""
        self.ctx = 0
        self.options: dict = {}
        self.started_at = 0.0
        self.error = ""
        self.log_out = None
        self.log_err = None
        self._trim_stop: threading.Event | None = None
        self._trim_thread: threading.Thread | None = None
        self._warming = False
        self._warmup_stop: threading.Event | None = None
        self._warmup_thread: threading.Thread | None = None
        self._warmup_total = 0
        self._warmup_completed = 0
        self._warmup_current = ""
        self._warmup_error = ""
        self._warmup_started_at = 0.0
        self.lock = threading.Lock()

    def _server_health(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health", timeout=2).status_code == 200
        except Exception:
            return False

    def healthy(self) -> bool:
        """True only when llama-server is healthy and warmup has finished."""
        return self._server_health() and not self._warming

    def props(self) -> dict:
        try:
            return requests.get(f"{self.base_url}/props", timeout=3).json()
        except Exception:
            return {}

    def _args(self, profile, ctx: int, vision: bool | None = None,
              config: dict | None = None) -> list[str]:
        return launch_mod.standard_server_args(
            self.port, profile, ctx, vision, config,
            server=getattr(profile, "server", None) or LLAMA_SERVER,
            mmproj=getattr(profile, "mmproj", None),
        )

    def start(self, profile_name: str, ctx: int, quant: str | None = None,
              vision: bool | None = None, loop: int | None = None,
              tuning_name: str | None = None) -> dict:
        with self.lock:
            self.error = ""
            if self.healthy():
                return {"ok": False, "error": "llama-server is already running (managed or external)"}
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": "server process is still alive"}
            extra_env: dict[str, str]
            options: dict = {}
            warmup_specs: list[tuple[str, str]] = []
            warmup_max_tokens = WARMUP_MAX_TOKENS
            trim_after_load = False
            trim_mode = "off"
            trim_above_mb = 0.0
            trim_emergency_mb = 10000.0
            trim_emergency_interval = 2.0
            trim_emergency_cooldown = 30.0
            public_name = profile_name
            doc = model_registry.load_doc()
            q4_doc = _qwen4_model_doc(doc)
            is_qwen4 = bool(
                profile_name == QWEN4_FAMILY_NAME
                or (q4_doc is not None and profile_name == str(q4_doc.get("id")))
            )
            if is_qwen4:
                named = None
                if tuning_name:
                    for mid in (QWEN4_FAMILY_NAME or "qwen4-35b-a3b", "qwen4-35b-a3b"):
                        named = tuning_mod.get_named_tuning(mid, tuning_name)
                        if named is not None:
                            break
                    if named is None:
                        return {"ok": False, "error": f"named tuning not found: {tuning_name}"}
                    nt = named.get("target") if isinstance(named.get("target"), dict) else {}
                    if nt.get("quant"):
                        quant = str(nt["quant"])
                    if nt.get("ctx") not in (None, ""):
                        ctx = int(nt["ctx"])
                    if "vision" in nt:
                        vision = bool(nt["vision"])
                    if nt.get("loop"):
                        loop = int(nt["loop"])
                try:
                    cfg = resolve_qwen4_config(
                        quant, ctx, vision if vision is not None else False, loop,
                        config_override=named.get("config") if named else None,
                        source="named" if named else None,
                    )
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
                variant = cfg["variant"]
                if not is_profile_available(variant["profile"]):
                    return {"ok": False, "error": f"model files missing for Qwen4 {cfg['quant']}: {cfg['base'].gguf}"}
                if cfg["vision"] and not Path(QWEN4_MMPROJ).exists():
                    return {"ok": False, "error": f"vision projector missing: {QWEN4_MMPROJ}"}
                if cfg["loop"] > 1 and not Path(QWEN4_LOOP_GGUF).exists():
                    return {"ok": False, "error": f"loop file missing: {QWEN4_LOOP_GGUF}"}
                if not Path(QWEN4_LOOP_SERVER).exists():
                    return {"ok": False, "error": f"Qwen4 loop engine missing: {QWEN4_LOOP_SERVER}"}
                ctx = cfg["ctx"]
                args = qwen4_server_args(self.port, cfg)
                extra_env = qwen4_server_env(cfg)
                trim_mode = str(cfg.get("trim_mode") or "off")
                trim_above_mb = float(cfg.get("trim_above_mb", 0.0))
                trim_after_load = bool(cfg.get("trim_after_load", False))
                trim_emergency_mb = float(cfg.get("trim_emergency_mb", 10000.0))
                trim_emergency_interval = float(cfg.get("trim_emergency_interval_s", 2.0))
                trim_emergency_cooldown = float(cfg.get("trim_emergency_cooldown_s", 30.0))
                warmup_specs = qwen4_warmup_specs(cfg)
                warmup_max_tokens = int(cfg.get("warmup_max_tokens") or WARMUP_MAX_TOKENS)
                options = {
                    "quant": cfg["quant"],
                    "vision": cfg["vision"],
                    "loop": cfg["loop"],
                    "mode": cfg["mode"],
                    "cache_mib": cfg["cache_mib"],
                    "batch": cfg["batch"],
                    "ubatch": cfg["ubatch"],
                    "threads": cfg["threads"],
                    "device": cfg.get("device", "CUDA0"),
                    "mmproj_device": cfg.get("mmproj_device", ""),
                    "gpu1_mmproj": bool(cfg.get("gpu1_mmproj")),
                    "trim_mode": trim_mode,
                    "trim_above_mb": trim_above_mb,
                    "trim_after_load": trim_after_load,
                    "warmup": bool(warmup_specs),
                    "tuning_source": cfg.get("tuning_source", "baseline"),
                    "tuning_key": cfg.get("tuning_key", ""),
                    "tuning_warnings": list(cfg.get("tuning_warnings") or []),
                }
                if tuning_name:
                    options["tuning_name"] = tuning_name
                public_name = QWEN4_FAMILY_NAME
            else:
                model = model_registry.find_model(doc, profile_name, include_local=True)
                storage_profile = profile_name
                chosen_q: dict | None = None
                if model is not None and model.get("quantizations"):
                    qnames = [str(q.get("quant")) for q in model.get("quantizations") or []]
                    if quant and str(quant) not in qnames:
                        return {"ok": False, "error": f"unknown quantization: {quant}"}
                    if not quant and model.get("selected_quant") not in qnames:
                        return {"ok": False, "error": "no quantization selected"}
                    _m, chosen_q, resolved = model_registry.resolve_model_variant(doc, profile_name, quant)
                    if resolved is None:
                        return {"ok": False, "error": f"no quantization configured for {profile_name}"}
                    storage_profile = resolved
                    public_name = str(model.get("id") or profile_name)
                if storage_profile not in PROFILES:
                    return {"ok": False, "error": f"unknown model: {profile_name}"}
                p = get_profile(storage_profile)
                if not is_profile_available(storage_profile):
                    return {"ok": False, "error": f"model files missing for {public_name}: {p.gguf}"}
                named = None
                named_tgt: dict = {}
                if tuning_name:
                    for mid in (public_name, storage_profile, profile_name):
                        named = tuning_mod.get_named_tuning(mid, tuning_name)
                        if named is not None:
                            break
                    if named is None:
                        return {"ok": False, "error": f"named tuning not found: {tuning_name}"}
                    named_tgt = named.get("target") if isinstance(named.get("target"), dict) else {}
                    if named_tgt.get("ctx") not in (None, ""):
                        ctx = named_tgt.get("ctx")
                    if "vision" in named_tgt:
                        vision = bool(named_tgt.get("vision"))
                try:
                    ctx_i = int(ctx or (model or {}).get("ctx") or p.ctx)
                except (TypeError, ValueError):
                    return {"ok": False, "error": "context must be an integer"}
                if not (256 <= ctx_i <= p.ctx):
                    return {"ok": False, "error": f"context must be 256..{p.ctx}"}
                if model is not None:
                    vision_val = bool(model.get("vision_enabled", False)) if vision is None else bool(vision)
                else:
                    vision_val = bool(p.mmproj) if vision is None else bool(vision)
                if vision_val and not getattr(p, "mmproj", None):
                    return {"ok": False, "error": f"vision is not available for {public_name}"}
                quant_label = str((chosen_q or {}).get("quant") or p.quant or "")
                if named_tgt.get("quant"):
                    quant_label = str(named_tgt["quant"])
                try:
                    std_cfg = launch_mod.resolve_standard_config(
                        public_name, p, quant_label, ctx_i, bool(vision_val),
                        profile_name=storage_profile,
                        paths={
                            "server": getattr(p, "server", None) or LLAMA_SERVER,
                            "mmproj": getattr(p, "mmproj", None),
                        },
                        config_override=named.get("config") if named else None,
                        source="named" if named else None,
                    )
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
                args = self._args(
                    p, ctx_i,
                    vision=vision_val if getattr(p, "mmproj", None) else None,
                    config=std_cfg["config"],
                )
                extra_env = launch_mod.standard_server_env(p)
                trim_above_mb = getattr(p, "trim_above_mb", 0.0)
                trim_mode = "continuous" if trim_above_mb > 0 else "off"
                ctx = ctx_i
                options = {
                    "quant": quant_label,
                    "vision": bool(vision_val and getattr(p, "mmproj", None)),
                    "loop": 1,
                    "mode": "vision" if vision_val else "text",
                    "batch": std_cfg["batch"],
                    "ubatch": std_cfg["ubatch"],
                    "threads": std_cfg["threads"],
                    "tuning_source": std_cfg.get("tuning_source", "baseline"),
                    "tuning_key": std_cfg.get("tuning_key", ""),
                    "tuning_warnings": list(std_cfg.get("tuning_warnings") or []),
                }
                if tuning_name:
                    options["tuning_name"] = tuning_name
            LOGS_DIR.mkdir(exist_ok=True)
            out_path = LOGS_DIR / "gui_server.out.log"
            err_path = LOGS_DIR / "gui_server.err.log"
            self.log_out = open(out_path, "w", encoding="utf-8")
            self.log_err = open(err_path, "w", encoding="utf-8")
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"}
            env.update(extra_env)
            try:
                self.proc = subprocess.Popen(
                    args, cwd=ROOT, env=env,
                    stdout=self.log_out, stderr=self.log_err,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)
                return {"ok": False, "error": self.error}
            if trim_mode == "after_load":
                self._start_trim_watchdog(
                    self.proc.pid,
                    max(trim_above_mb, trim_emergency_mb),
                    interval=trim_emergency_interval,
                    cooldown=trim_emergency_cooldown,
                )
            elif trim_mode == "continuous":
                self._start_trim_watchdog(self.proc.pid, trim_above_mb)
            self.profile_name = public_name
            self.ctx = ctx
            self.options = options
            self.started_at = time.time()
            self.error = ""
            self._reset_warmup_state()
            if warmup_specs:
                self._start_qwen4_warmup(
                    warmup_specs,
                    trim_after_load=trim_after_load,
                    max_tokens=warmup_max_tokens,
                )
            return {"ok": True, "pid": self.proc.pid, "profile": public_name, "ctx": ctx, **options}

    def _stop_trim_watchdog(self) -> None:
        if self._trim_stop is not None:
            self._trim_stop.set()
        if self._trim_thread is not None:
            self._trim_thread.join(timeout=1.5)
        self._trim_stop = None
        self._trim_thread = None

    def _start_trim_watchdog(self, pid: int, above_mb: float, *,
                             interval: float = 0.25, cooldown: float = 0.0) -> None:
        self._stop_trim_watchdog()
        if above_mb <= 0 or os.name != "nt" or psutil is None:
            return
        try:
            import ctypes
            psapi = ctypes.windll.psapi
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
        except Exception:  # noqa: BLE001
            return
        stop = threading.Event()
        self._trim_stop = stop

        def watch() -> None:
            handle = k32.OpenProcess(0x1F0FFF, False, pid)
            if not handle:
                return
            last_trim = 0.0
            try:
                while not stop.is_set():
                    try:
                        if self.proc is None or self.proc.poll() is not None:
                            break
                        if psutil.Process(pid).memory_info().rss / 1e6 > above_mb:
                            now = time.monotonic()
                            if cooldown <= 0 or now - last_trim >= cooldown:
                                if psapi.EmptyWorkingSet(handle):
                                    last_trim = now
                    except Exception:  # noqa: BLE001
                        break
                    stop.wait(max(0.05, interval))
            finally:
                k32.CloseHandle(handle)

        th = threading.Thread(target=watch, daemon=True)
        self._trim_thread = th
        th.start()

    def _reset_warmup_state(self) -> None:
        self._warming = False
        self._warmup_stop = None
        self._warmup_thread = None
        self._warmup_total = 0
        self._warmup_completed = 0
        self._warmup_current = ""
        self._warmup_error = ""
        self._warmup_started_at = 0.0

    def _warmup_snapshot(self) -> dict | None:
        if not self._warmup_total and not self._warming and not self._warmup_error:
            return None
        return {
            "active": bool(self._warming),
            "completed": int(self._warmup_completed),
            "total": int(self._warmup_total),
            "current": self._warmup_current,
            "error": self._warmup_error,
            "elapsed_s": round(time.time() - self._warmup_started_at, 1) if self._warmup_started_at else 0.0,
        }

    def _start_qwen4_warmup(self, specs: list[tuple[str, str]], *,
                            trim_after_load: bool = False,
                            max_tokens: int = WARMUP_MAX_TOKENS) -> None:
        """Warm the MoE cache with generic prompts after model load.

        The server is reported as ``starting`` (and the gateway refuses /v1
        requests) until this background warmup completes.
        """
        stop = threading.Event()
        self._warmup_stop = stop
        self._warming = True
        self._warmup_total = len(specs)
        self._warmup_completed = 0
        self._warmup_current = ""
        self._warmup_error = ""
        self._warmup_started_at = time.time()
        port = self.port
        system_prompt = get_system_prompt() or DEFAULT_SYSTEM_PROMPT

        def worker() -> None:
            try:
                deadline = time.time() + 180.0
                loaded = False
                while time.time() < deadline and not stop.is_set():
                    if self.proc is None or self.proc.poll() is not None:
                        return
                    if self._server_health():
                        loaded = True
                        break
                    stop.wait(0.25)
                if not loaded or stop.is_set():
                    return
                if trim_after_load and self.proc is not None:
                    _empty_working_set(self.proc.pid)
                    stop.wait(0.3)
                url = f"http://127.0.0.1:{port}/v1/chat/completions"
                for prompt_id, prompt in specs:
                    if stop.is_set():
                        return
                    if self.proc is None or self.proc.poll() is not None:
                        return
                    self._warmup_current = prompt_id
                    payload = {
                        "model": QWEN4_FAMILY_NAME or "qwen4-35b-a3b",
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        "max_tokens": int(max_tokens or WARMUP_MAX_TOKENS),
                        "temperature": 0.0,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    try:
                        r = requests.post(url, json=payload, timeout=180)
                        if r.status_code == 400 and "chat_template_kwargs" in r.text:
                            payload.pop("chat_template_kwargs", None)
                            r = requests.post(url, json=payload, timeout=180)
                        if r.status_code != 200:
                            self._warmup_error = f"{prompt_id}: HTTP {r.status_code} {r.text[:160]}"
                            break
                    except Exception as exc:  # noqa: BLE001
                        if not stop.is_set() and self.proc is not None and self.proc.poll() is None:
                            self._warmup_error = f"{prompt_id}: {exc}"[:240]
                        break
                    self._warmup_completed += 1
            finally:
                self._warmup_current = ""
                self._warming = False

        th = threading.Thread(target=worker, daemon=True)
        self._warmup_thread = th
        th.start()

    def _stop_warmup(self) -> None:
        if self._warmup_stop is not None:
            self._warmup_stop.set()
        th = self._warmup_thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        self._warming = False

    def stop(self) -> dict:
        with self.lock:
            self.error = ""
            self._stop_trim_watchdog()
            if self._warmup_stop is not None:
                self._warmup_stop.set()
            if self.proc is None:
                self._stop_warmup()
                self._reset_warmup_state()
                return {"ok": True, "message": "not running (managed)"}
            pid = self.proc.pid
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            try:
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
            for f in (self.log_out, self.log_err):
                try:
                    if f:
                        f.close()
                except Exception:  # noqa: BLE001
                    pass
            self._stop_warmup()
            self._reset_warmup_state()
            self.proc = None
            self.profile_name = ""
            self.ctx = 0
            self.options = {}
            self.started_at = 0
            return {"ok": True}

    def log_tail(self, lines: int = 120) -> str:
        p = LOGS_DIR / "gui_server.err.log"
        if not p.exists():
            return ""
        try:
            text = p.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(text[-lines:])
        except Exception:
            return ""

    def status(self) -> dict:
        managed = self.proc is not None and self.proc.poll() is None
        raw_healthy = self._server_health()
        warming = bool(managed and self._warming)
        ready = raw_healthy and not warming
        external = (not managed) and raw_healthy
        props = self.props() if ready else {}
        if self.proc is not None and self.proc.poll() is not None and not raw_healthy:
            self.error = "server process exited; see the log"
        return {
            "running": ready,
            "managed": managed,
            "starting": managed and not ready,
            "external": external,
            "warming_up": warming,
            "warmup": self._warmup_snapshot(),
            "profile": self.profile_name,
            "ctx": self.ctx or props.get("default_generation_settings", {}).get("n_ctx"),
            "options": dict(self.options),
            "pid": self.proc.pid if managed else None,
            "uptime_s": round(time.time() - self.started_at) if managed and self.started_at else 0,
            "health": ready,
            "log_tail": self.log_tail() if self.proc is not None else "",
            "modalities": props.get("modalities"),
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# OpenAI-compatible gateway (persistent listener, 502 when no model loaded)
# ---------------------------------------------------------------------------
GATEWAY_SERVER: ThreadingHTTPServer | None = None
GATEWAY_THREAD: threading.Thread | None = None
GATEWAY_PORT = OPENAI_PORT
GATEWAY_HOST = "127.0.0.1"
GATEWAY_ERROR = ""
GATEWAY_LOCK = threading.Lock()
GUI_LISTEN_PORT = GUI_PORT
SETTINGS_PATH = LOGS_DIR / "gui_settings.json"


def _valid_port(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535


def _load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _save_settings(updates: dict) -> None:
    data = _load_settings()
    data.update(updates)
    try:
        LOGS_DIR.mkdir(exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def saved_openai_port() -> int | None:
    value = _load_settings().get("openai_port")
    return value if _valid_port(value) else None


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant. Answer in the user's language."


def get_system_prompt() -> str:
    data = _load_settings()
    if "system_prompt" in data and isinstance(data["system_prompt"], str):
        return data["system_prompt"].strip()
    return DEFAULT_SYSTEM_PROMPT


def inject_system_prompt(messages: list, prompt: str) -> list:
    """Ensure the configured system prompt is the first (single) system message."""
    if not prompt.strip() or not isinstance(messages, list):
        return messages
    prompt = prompt.strip()
    system_parts = [prompt]
    rest = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, str):
                c = content.strip()
                if c and c != prompt:
                    system_parts.append(c)
            else:
                rest.append(m)
        else:
            rest.append(m)
    return [{"role": "system", "content": "\n\n".join(system_parts)}] + rest


def inject_system_prompt_payload(payload: dict, path: str, method: str = "POST") -> bool:
    """Apply the configured system prompt to an OpenAI chat-completions payload."""
    if method != "POST" or path not in ("/v1/chat/completions", "/chat/completions"):
        return False
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        return False
    prompt = get_system_prompt()
    if not prompt:
        return False
    new_msgs = inject_system_prompt(msgs, prompt)
    if new_msgs is msgs:
        return False
    payload["messages"] = new_msgs
    return True


def _detect_loaded_name() -> str:
    if not MANAGER.healthy():
        return ""
    if MANAGER.profile_name:
        return canonical_model_id(MANAGER.profile_name)
    try:
        props = MANAGER.props()
        raw = props.get("model_path") or props.get("model_alias") or ""
        if raw:
            name = Path(str(raw)).name
            if "Qwen4-35B-A3B" in name:
                return QWEN4_FAMILY_NAME
            return name
    except Exception:  # noqa: BLE001
        pass
    return ""


def _matches_loaded(requested: str, loaded: str) -> bool:
    req = canonical_model_id(requested).lower()
    if not req:
        return True
    loaded_c = canonical_model_id(loaded)
    names = {loaded.strip().lower(), loaded_c.lower()}
    profile = PROFILES.get(loaded)
    if profile is not None:
        names.add(profile.gguf.name.lower())
        names.add(profile.gguf.stem.lower())
        names.add(profile.name.lower())
        names.add(canonical_model_id(profile.name).lower())
    return req in names


def _model_is_available(model: dict) -> bool:
    if model.get("kind") == "qwen4":
        return any(is_profile_available(v["profile"]) for v in QWEN4_VARIANTS if v.get("profile"))
    for q in model.get("quantizations") or []:
        pname = q.get("profile") or model_registry.auto_profile_name(str(model.get("id") or ""), str(q.get("quant") or "default"))
        if pname in PROFILES and is_profile_available(pname):
            return True
    return False


def _model_object(name: str, loaded: bool) -> dict:
    _maybe_reload_models()
    doc = model_registry.load_doc()
    canonical = canonical_model_id(name)
    q4_model = _qwen4_model_doc(doc)
    q4_id = str(q4_model.get("id")) if q4_model else QWEN4_FAMILY_NAME
    if q4_model is not None and (canonical == q4_id or name == q4_id or q4_id in (name, canonical_model_id(name))):
        opts = MANAGER.options if loaded else {}
        default_ctx = int(q4_model.get("ctx_max") or q4_model.get("ctx") or 163840)
        default_quants = [str(v.get("quant")) for v in q4_model.get("quantizations") or []]
        try:
            license_name = str(PROFILES[QWEN4_VARIANTS[0]["profile"]].license) if QWEN4_VARIANTS else "Apache-2.0"
        except Exception:  # noqa: BLE001
            license_name = "Apache-2.0"
        return {
            "id": q4_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "hikari-k",
            "loaded": bool(loaded),
            "status": "loaded" if loaded else "not_loaded",
            "context_length": MANAGER.ctx if loaded else default_ctx,
            "quantization": opts.get("quant", "") if loaded else " / ".join(default_quants),
            "license": license_name,
            "loop": opts.get("loop", 0),
            "vision": bool(opts.get("vision", False)),
            "vision_supported": bool(q4_model.get("supports_vision", True)),
            "favorite": bool(q4_model.get("favorite", False)),
        }
    model = model_registry.find_model(doc, name, include_local=True)
    if model is None:
        # allow lookup by runtime profile name (legacy callers)
        for m in model_registry.all_models(doc):
            for q in m.get("quantizations") or []:
                if q.get("profile") == name:
                    model = m
                    break
            if model is not None:
                break
    if model is not None and model.get("kind") != "qwen4":
        mid = str(model.get("id") or name)
        _m, q, pname = model_registry.resolve_model_variant(doc, mid, None)
        p = PROFILES.get(pname) if pname else None
        try:
            ctx_len = MANAGER.ctx if (loaded and MANAGER.ctx) else int(model.get("ctx") or model.get("ctx_max") or (p.ctx if p else 0))
        except (TypeError, ValueError):
            ctx_len = p.ctx if p else 0
        quant = str((q or {}).get("quant") or model.get("selected_quant") or (p.quant if p else ""))
        license_name = ""
        if p is not None:
            license_name = p.license
        if not license_name:
            license_name = str((model.get("runtime") or {}).get("license") or "")
        return {
            "id": mid,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "hikari-k",
            "loaded": bool(loaded),
            "status": "loaded" if loaded else "not_loaded",
            "context_length": ctx_len,
            "quantization": quant,
            "license": license_name,
            "vision": bool(MANAGER.options.get("vision")) if loaded else bool(model.get("vision_enabled", False)),
            "vision_supported": bool(model.get("supports_vision", False)),
            "favorite": bool(model.get("favorite", False)),
        }
    profile = PROFILES.get(name)
    return {
        "id": name,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "hikari-k",
        "loaded": bool(loaded),
        "status": "loaded" if loaded else "not_loaded",
        "context_length": profile.ctx if profile else 0,
        "quantization": profile.quant if profile else "",
        "license": profile.license if profile else "",
    }


def _models_payload() -> dict:
    _maybe_reload_models()
    loaded = canonical_model_id(_detect_loaded_name())
    doc = model_registry.load_doc()
    names: list[str] = []
    if loaded:
        names.append(loaded)
    for m in model_registry.all_models(doc):
        mid = str(m.get("id") or "")
        if not mid or mid == loaded:
            continue
        if _model_is_available(m):
            names.append(mid)
    # legacy fallback if a loaded runtime profile is not represented in JSON
    if loaded and loaded not in names:
        names.append(loaded)
    seen: set[str] = set()
    data = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        data.append(_model_object(name, name == loaded))
    return {"object": "list", "data": data}


def _openai_error(message: str, err_type: str = "server_error", code: str | None = None, param: str | None = None) -> dict:
    return {"error": {"message": message, "type": err_type, "param": param, "code": code}}


def _not_loaded_error(loaded: str = "") -> tuple[int, dict]:
    return 502, _openai_error(
        "No model is loaded in HIKARI-K. Load a model in the GUI first.",
        "server_error", "model_not_loaded",
    )


class GatewayHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HIKARI-Gateway/1.0"

    def log_message(self, fmt, *args):  # noqa: A003
        print("[openai] " + fmt % args)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

    def _error(self, status: int, message: str, err_type: str = "server_error",
               code: str | None = None, param: str | None = None) -> None:
        self._send_json(status, _openai_error(message, err_type, code, param))

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0:
            raise ValueError("invalid Content-Length")
        if length > 64 * 1024 * 1024:
            raise ValueError("request body too large")
        return self.rfile.read(length) if length else b""

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self._handle()

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle()

    def do_POST(self) -> None:  # noqa: N802
        self._handle()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle()

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle()

    def _handle(self) -> None:
        method = self.command
        parsed = urlparse(self.path)
        norm = (parsed.path or "/").rstrip("/") or "/"

        if norm in ("/v1/models", "/models") and method in ("GET", "HEAD"):
            self._send_json(200, _models_payload())
            return

        if norm.startswith("/v1/models/") and method in ("GET", "HEAD"):
            model_id = canonical_model_id(unquote(norm[len("/v1/models/"):]))
            loaded = _detect_loaded_name()
            if loaded and _matches_loaded(model_id, loaded):
                self._send_json(200, _model_object(loaded, True))
                return
            qwen4_available = model_id == QWEN4_FAMILY_NAME and any(
                is_profile_available(v["profile"]) for v in QWEN4_VARIANTS)
            if qwen4_available or (model_id in PROFILES and is_profile_available(model_id)):
                self._send_json(502, _openai_error(
                    f"Model '{model_id}' is not loaded. Loaded model: {loaded or 'none'}. "
                    "Load it in the HIKARI-K TUI/API first.",
                    "server_error", "model_not_loaded",
                ))
                return
            self._error(404, f"Model '{model_id}' not found.", "invalid_request_error", "model_not_found")
            return

        if norm == "/health":
            if MANAGER.healthy():
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(503, {"status": "no model loaded"})
            return

        body = b""
        if method in ("POST", "PUT", "PATCH"):
            try:
                body = self._read_body()
            except ValueError as exc:
                self._error(400, str(exc), "invalid_request_error")
                return

        if norm.startswith("/v1"):
            loaded = _detect_loaded_name()
            if not loaded:
                self._send_json(*_not_loaded_error())
                return
            payload = None
            if body:
                try:
                    payload = json.loads(body.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    self._error(400, "Request body must be valid JSON.", "invalid_request_error")
                    return
            if isinstance(payload, dict):
                req_model = payload.get("model")
                if isinstance(req_model, str) and req_model.strip() and not _matches_loaded(req_model, loaded):
                    self._send_json(502, _openai_error(
                        f"Model '{req_model}' is not loaded. Loaded model: {loaded}. "
                        "Load it in the HIKARI-K TUI/API first.",
                        "server_error", "model_not_loaded",
                    ))
                    return
                if inject_system_prompt_payload(payload, norm, method):
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            stream_flag = bool(payload.get("stream")) if isinstance(payload, dict) else False
            self._proxy(method, parsed, body, stream_flag)
            return

        if not MANAGER.healthy():
            self._send_json(*_not_loaded_error())
            return
        self._proxy(method, parsed, body, False)

    def _proxy(self, method: str, parsed, body: bytes, stream_flag: bool) -> None:
        url = f"{MANAGER.base_url}{(parsed.path or '/')}"
        if parsed.query:
            url += "?" + parsed.query
        headers = {}
        if self.headers.get("Content-Type"):
            headers["Content-Type"] = self.headers["Content-Type"]
        if self.headers.get("Accept"):
            headers["Accept"] = self.headers["Accept"]
        try:
            r = requests.request(
                method, url, data=body if body else None, headers=headers,
                stream=True, timeout=(10, 3600),
            )
        except requests.RequestException as exc:
            self._error(502, f"Model backend is unavailable: {exc}", "server_error", "backend_unavailable")
            return
        try:
            ctype = r.headers.get("Content-Type") or "application/json"
            streaming = stream_flag and "text/event-stream" in ctype.lower()
            if streaming:
                self.send_response(r.status_code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self._cors_headers()
                self.end_headers()
                self.close_connection = True
                try:
                    for chunk in r.iter_content(chunk_size=None):
                        if not chunk:
                            continue
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return
            content = r.content
            self.send_response(r.status_code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self._cors_headers()
            self.end_headers()
            if method != "HEAD":
                try:
                    self.wfile.write(content)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
        finally:
            r.close()


def _bind_gateway(host: str, port: int) -> tuple[GatewayHTTPServer, threading.Thread]:
    srv = GatewayHTTPServer((host, port), GatewayHandler)
    th = threading.Thread(target=srv.serve_forever, name="openai-gateway", daemon=True)
    th.start()
    return srv, th


def start_gateway(host: str, port: int) -> tuple[bool, str]:
    global GATEWAY_SERVER, GATEWAY_THREAD, GATEWAY_PORT, GATEWAY_ERROR
    with GATEWAY_LOCK:
        try:
            srv, th = _bind_gateway(host, port)
        except OSError as exc:
            GATEWAY_SERVER = None
            GATEWAY_THREAD = None
            GATEWAY_PORT = port
            GATEWAY_ERROR = f"cannot bind 127.0.0.1:{port}: {exc}"
            return False, GATEWAY_ERROR
        GATEWAY_SERVER = srv
        GATEWAY_THREAD = th
        GATEWAY_PORT = port
        GATEWAY_ERROR = ""
        return True, ""


def change_openai_port(port: int) -> tuple[bool, str]:
    global GATEWAY_SERVER, GATEWAY_THREAD, GATEWAY_PORT, GATEWAY_ERROR
    with GATEWAY_LOCK:
        if GATEWAY_SERVER is not None and port == GATEWAY_PORT:
            return True, ""
        try:
            srv, th = _bind_gateway(GATEWAY_HOST, port)
        except OSError as exc:
            return False, f"port {port} is unavailable: {exc}"
        old = GATEWAY_SERVER
        GATEWAY_SERVER = srv
        GATEWAY_THREAD = th
        GATEWAY_PORT = port
        GATEWAY_ERROR = ""
    if old is not None:
        try:
            old.shutdown()
            old.server_close()
        except Exception:  # noqa: BLE001
            pass
    return True, ""


def settings_payload() -> dict:
    return {
        "openai_port": GATEWAY_PORT,
        "openai_url": f"http://127.0.0.1:{GATEWAY_PORT}/v1",
        "openai_running": GATEWAY_SERVER is not None,
        "openai_error": GATEWAY_ERROR,
        "gui_port": GUI_LISTEN_PORT,
        "llama_port": MANAGER.port,
        "models_json": str(model_registry.MODELS_JSON),
        "system_prompt": get_system_prompt(),
        "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
    }


def update_openai_port(port: int) -> dict:
    if not _valid_port(port):
        return {"ok": False, "error": "port must be 1..65535"}
    if port == GUI_LISTEN_PORT:
        return {"ok": False, "error": f"port {port} is used by the TUI control API"}
    if port == MANAGER.port:
        return {"ok": False, "error": f"port {port} is used by the internal llama-server"}
    ok, err = change_openai_port(port)
    if not ok:
        return {"ok": False, "error": err}
    _save_settings({"openai_port": port})
    return {"ok": True, **settings_payload()}


def update_system_prompt(prompt: object) -> dict:
    if not isinstance(prompt, str):
        return {"ok": False, "error": "prompt must be a string"}
    if len(prompt) > 65536:
        return {"ok": False, "error": "prompt is too long (max 65536 chars)"}
    _save_settings({"system_prompt": prompt.strip()})
    return {"ok": True, **settings_payload()}


# ---------------------------------------------------------------------------
# system / results
# ---------------------------------------------------------------------------
def gpu_status() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()
        rows = []
        for line in out:
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 6:
                rows.append({
                    "index": p[0], "name": p[1],
                    "used_mib": int(float(p[2])), "total_mib": int(float(p[3])),
                    "util_pct": float(p[4]), "temp_c": float(p[5]),
                })
        return rows
    except Exception:
        return []


def system_status(manager: ServerManager) -> dict:
    vm = psutil.virtual_memory() if psutil else None
    proc_rss = None
    if psutil and manager.proc is not None and manager.proc.poll() is None:
        try:
            proc_rss = round(psutil.Process(manager.proc.pid).memory_info().rss / 1e6, 1)
        except Exception:  # noqa: BLE001
            proc_rss = None
    return {
        "ram_total_gb": round(vm.total / 1e9, 2) if vm else None,
        "ram_used_gb": round(vm.used / 1e9, 2) if vm else None,
        "ram_available_gb": round(vm.available / 1e9, 2) if vm else None,
        "ram_pct": vm.percent if vm else None,
        "server_rss_mb": proc_rss,
        "cpu_pct": psutil.cpu_percent(interval=None) if psutil else None,
        "gpu": gpu_status(),
    }


def _quant_payload(model: dict, q: dict) -> dict:
    mid = str(model.get("id") or "")
    quant = str(q.get("quant") or "default")
    pname = q.get("profile") or model_registry.auto_profile_name(mid, quant)
    p = PROFILES.get(pname)
    entry = catalog_entry(pname)
    available = bool(p is not None and is_profile_available(pname))
    if p is not None:
        size_gb = round(profile_size_bytes(pname) / 1e9, 2)
        missing_gb = round(missing_bytes(pname) / 1e9, 2)
    else:
        total = sum(int(f.get("size_bytes") or 0) for f in q.get("files") or [])
        size_gb = round(total / 1e9, 2)
        missing_gb = 0.0 if available else size_gb
    repo = entry.repo_id if entry is not None else model_registry.repo_id_from_hf_url(str(model.get("hf_url") or ""))
    runtime = model.get("runtime") or {}
    return {
        "quant": quant,
        "hint": str(q.get("hint") or ""),
        "default_loop": int(q.get("default_loop") or model.get("default_loop") or 3),
        "available": available,
        "size_gb": size_gb,
        "missing_gb": missing_gb,
        "downloadable": bool(repo),
        "repo": repo,
        "license": p.license if p is not None else str(runtime.get("license") or ""),
        "note": p.note if p is not None else str(runtime.get("note") or model.get("note") or ""),
        "selected": quant == str(model.get("selected_quant") or ""),
    }


def qwen4_family_payload() -> dict:
    _maybe_reload_models()
    doc = model_registry.load_doc()
    m = _qwen4_model_doc(doc)
    if m is None:
        return {}
    variants = [_quant_payload(m, q) for q in m.get("quantizations") or []]
    if not variants:
        return {}
    default = variants[0]
    max_ctx = 0
    for q in m.get("quantizations") or []:
        pname = q.get("profile")
        if pname and pname in PROFILES:
            max_ctx = max(max_ctx, PROFILES[pname].ctx)
    if not max_ctx:
        max_ctx = int(m.get("ctx_max") or m.get("ctx") or 163840)
    selected = str(m.get("selected_quant") or default["quant"])
    saved_ctx = int(m.get("ctx") or max_ctx)
    mmproj_rel = (m.get("mmproj") or {}).get("dest") if isinstance(m.get("mmproj"), dict) else ""
    mmproj_exists = bool(mmproj_rel and (model_store_mod.MODELS_DIR / mmproj_rel).exists())
    return {
        "name": str(m.get("id") or QWEN4_FAMILY_NAME),
        "title": str(m.get("name") or "Qwen4 35B-A3B"),
        "display_name": str(m.get("name") or "Qwen4 35B-A3B"),
        "model": str(m.get("model") or m.get("name") or "Qwen4 35B-A3B"),
        "available": any(v["available"] for v in variants),
        "ctx": saved_ctx,
        "ctx_max": max_ctx,
        "max_ctx": max_ctx,
        "quant": " / ".join(str(v["quant"]) for v in variants),
        "selected_quant": selected,
        "quantizations": variants,
        "size_gb": default["size_gb"],
        "downloadable": any(v["downloadable"] for v in variants),
        "missing_gb": default["missing_gb"],
        "repo": default["repo"],
        "vision": mmproj_exists,
        "vision_supported": bool(m.get("supports_vision", True)),
        "vision_enabled": bool(m.get("vision_enabled", False)),
        "favorite": bool(m.get("favorite", False)),
        "hf_url": str(m.get("hf_url") or ""),
        "in_json": True,
        "source": "json",
        "license": default["license"],
        "note": str(m.get("note") or
                    "量子化・画像入力・コンテキスト長・loop回数を選択可能。"
                    "loop: 1=なし / 2=推奨 / 3=最深（loop4は現行テンプレート非対応）。"),
        "ngl": "all",
        "order": 2,
        "configurable": "qwen4",
        "variants": variants,
        "loops": [dict(x) for x in (m.get("loops") or QWEN4_LOOP_OPTIONS)],
        "default_variant": str(m.get("default_quant") or default["quant"]),
        "default_loop": int(m.get("default_loop") or 3),
        "default_vision": bool(m.get("default_vision", False)),
    }


def _standard_model_payload(doc: dict, m: dict, order: int) -> dict:
    mid = str(m.get("id") or "")
    quants = m.get("quantizations") or []
    variants = [_quant_payload(m, q) for q in quants]
    selected = str(m.get("selected_quant") or (variants[0]["quant"] if variants else ""))
    if variants and not any(v["quant"] == selected for v in variants):
        selected = str(variants[0]["quant"])
        # align the payload entries selected flags
    for v in variants:
        v["selected"] = v["quant"] == selected
    sel_payload = next((v for v in variants if v["quant"] == selected), variants[0] if variants else None)
    _m, _q, pname = model_registry.resolve_model_variant(doc, mid, selected) if quants else (m, None, None)
    p = PROFILES.get(pname) if pname else None
    runtime = m.get("runtime") or {}
    try:
        ctx_max = int(m.get("ctx_max") or (p.ctx if p else runtime.get("ctx_max") or 131072))
    except (TypeError, ValueError):
        ctx_max = p.ctx if p else 131072
    try:
        saved_ctx = int(m.get("ctx") or ctx_max)
    except (TypeError, ValueError):
        saved_ctx = ctx_max
    if saved_ctx > ctx_max:
        saved_ctx = ctx_max
    vision_supported = bool(m.get("supports_vision") or (p is not None and getattr(p, "mmproj", None)))
    vision_enabled = bool(m.get("vision_enabled", False)) and vision_supported
    mmproj_exists = bool(p is not None and getattr(p, "mmproj", None) and Path(p.mmproj).exists())
    available = any(v["available"] for v in variants)
    size_gb = sel_payload["size_gb"] if sel_payload else round(sum(
        int(f.get("size_bytes") or 0) for q in quants for f in (q.get("files") or [])) / 1e9, 2)
    missing_gb = sel_payload["missing_gb"] if sel_payload else size_gb
    downloadable = any(v["downloadable"] for v in variants)
    repo = (sel_payload or {}).get("repo") or model_registry.repo_id_from_hf_url(str(m.get("hf_url") or ""))
    title = str(m.get("name") or mid)
    return {
        "name": mid,
        "title": title,
        "display_name": title,
        "model": p.gguf.name if p is not None else title,
        "available": available,
        "selected_available": bool(sel_payload and sel_payload["available"]),
        "ctx": saved_ctx,
        "context": saved_ctx,
        "ctx_max": ctx_max,
        "max_ctx": ctx_max,
        "quant": selected,
        "selected_quant": selected,
        "variants": variants,
        "quantizations": variants,
        "size_gb": size_gb,
        "downloadable": downloadable,
        "missing_gb": missing_gb,
        "repo": repo,
        "hf_url": str(m.get("hf_url") or ""),
        "favorite": bool(m.get("favorite", False)),
        "in_json": not bool(m.get("local_only")),
        "local_only": bool(m.get("local_only")),
        "source": str(m.get("source") or ("local" if m.get("local_only") else "json")),
        "vision": mmproj_exists,
        "vision_supported": vision_supported,
        "vision_enabled": vision_enabled,
        "license": p.license if p is not None else str(runtime.get("license") or ""),
        "note": str(m.get("note") or (p.note if p is not None else runtime.get("note") or "")),
        "ngl": p.ngl if p is not None else str(runtime.get("ngl") or "auto"),
        "order": order,
    }


def profiles_payload() -> list[dict]:
    _maybe_reload_models()
    doc = model_registry.load_doc()
    out: list[dict] = []
    for order, m in enumerate(model_registry.all_models(doc)):
        if m.get("kind") == "qwen4":
            payload = qwen4_family_payload()
            if payload:
                out.append(payload)
        else:
            out.append(_standard_model_payload(doc, m, order))
    out.sort(key=lambda x: (0 if x.get("favorite") else 1, x.get("order", 999),
                            not x.get("available", False), x.get("name", "")))
    return out


def _read_result(name: str) -> dict | None:
    p = RESULTS_DIR / f"{name}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def benchmarks_payload() -> dict:
    cards = []
    needle = _read_result("needle")
    if needle:
        cards.append({
            "id": "needle", "title": "Needle 262k", "value": f"{needle.get('summary', {}).get('hits', 0)}/4 exact",
            "detail": "Qwen3.5-4B, 261,701 prompt tokens, peak 7,361 MiB",
        })
    for name, title, key in (
        ("humaneval_v2", "HumanEval", "pass@1"),
        ("mbpp", "MBPP (100)", "pass@1"),
        ("gsm8k", "GSM8K (100)", "accuracy"),
    ):
        d = _read_result(name)
        if d:
            s = d.get("summary", {})
            cards.append({
                "id": name, "title": title,
                "value": f"{s.get(key, 0):.1%}",
                "detail": f"{s.get('passed', 0)}/{s.get('total', 0)} · {s.get('elapsed_s', 0)}s",
            })
    ag = _read_result("agentic_final")
    if ag:
        s = ag.get("summary", {})
        cards.append({
            "id": "agentic", "title": "Agentic repo repair",
            "value": f"{s.get('resolved', 0)}/{s.get('tasks', 0)}",
            "detail": f"hidden tests · avg {s.get('avg_steps', 0)} steps",
        })
    hima = _read_result("hima_1m")
    if hima:
        cards.append({
            "id": "hima", "title": "HIMA 1.14M", "value": "exact" if hima.get("exact_match") else "fail",
            "detail": f"{hima.get('doc_tokens_estimate', 0):,} tokens · retrieval",
        })
    m163 = _read_result("memory_ornith9b_163k")
    if m163:
        r = m163.get("request", {})
        cards.append({
            "id": "ornith163", "title": "Ornith 9B 163k",
            "value": f"{r.get('decode_tok_s', 0):.1f} tok/s",
            "detail": f"{r.get('prompt_tokens', 0):,} tokens · VRAM {m163.get('peak', {}).get('vram', [{}])[0].get('used_mib', 0)} MiB",
        })
    return {"cards": cards}


# ---------------------------------------------------------------------------
# agent runs
# ---------------------------------------------------------------------------
AGENT_RUNS: dict[str, dict] = {}
AGENT_LOCK = threading.Lock()


def _agent_worker(run_id: str, task: str, workspace: Path, max_steps: int, base_url: str) -> None:
    run = AGENT_RUNS[run_id]
    try:
        agent = HikariAgent(
            LlamaClient(base_url=base_url, timeout=1200), Workspace(workspace),
            max_steps=max_steps, max_tokens_per_step=700,
            on_step=lambda s: run["steps"].append(s.__dict__),
        )
        result = agent.run(task)
        run["status"] = "done"
        run["success"] = result.success
        run["summary"] = result.summary
        run["error"] = result.error
        run["elapsed_s"] = round(result.elapsed_s, 1)
    except Exception as exc:  # noqa: BLE001
        run["status"] = "error"
        run["error"] = str(exc)
    finally:
        run["finished_at"] = time.time()


def start_agent(task: str, workspace_text: str, max_steps: int) -> dict:
    raw = Path(workspace_text or "benchmarks/agentic/lru/repo")
    path = (raw if raw.is_absolute() else ROOT / raw).resolve()
    if path != ROOT and ROOT not in path.parents:
        return {"ok": False, "error": "workspace must be inside the HIKARI project root"}
    path.mkdir(parents=True, exist_ok=True)
    rid = uuid.uuid4().hex[:12]
    run = {
        "id": rid, "task": task, "workspace": str(path), "status": "running",
        "steps": [], "success": None, "summary": "", "error": "", "started": time.time(),
    }
    with AGENT_LOCK:
        AGENT_RUNS[rid] = run
    threading.Thread(
        target=_agent_worker, args=(rid, task, path, max_steps, MANAGER.base_url), daemon=True
    ).start()
    return {"ok": True, "id": rid}


# ---------------------------------------------------------------------------
# tuning API helpers
# ---------------------------------------------------------------------------
def _kind_for_key(key: str) -> str:
    parsed = tuning_mod.parse_key(key) or {}
    model_id = str(parsed.get("model_id") or "")
    try:
        doc = model_registry.load_doc()
        model = model_registry.find_model(doc, model_id)
        if model is not None:
            kind = str(model.get("kind") or "standard")
            return "qwen4" if kind == "qwen4" else "standard"
    except Exception:  # noqa: BLE001
        pass
    if model_id == QWEN4_FAMILY_NAME or model_id.startswith("qwen4-"):
        return "qwen4"
    return "standard"


def tuning_payload() -> dict:
    hw = tuning_mod.detect_hardware()
    presets = tuner_mod.scoped_presets()
    store, store_warnings = tuning_mod.load_store(with_warnings=True)
    keys = set((store.get("profiles") or {}).keys()) | {str(p.get("key") or "") for p in presets}
    kind_by_key = {key: _kind_for_key(key) for key in keys if key}
    entries = tuning_mod.list_entries_with_status(
        sorted(keys), kind_by_key=kind_by_key, hardware=hw,
    )
    for p in presets:
        key = str(p.get("key") or "")
        if key and key not in entries:
            resolved = tuning_mod.resolve_active_profile(
                key, str(p.get("kind") or kind_by_key.get(key) or "qwen4"), hardware=hw,
            )
            entries[key] = {
                "key": key, "target": dict(p),
                "auto": None, "manual": None,
                "active_source": resolved["source"],
                "auto_ok": False, "manual_ok": False,
                "manual_errors": [], "warnings": list(resolved.get("warnings") or []),
            }
        elif key in entries and not entries[key].get("target"):
            entries[key]["target"] = dict(p)
    # Enrich each entry with the resolved active config so the TUI can show
    # exactly what will launch and seed manual edits from the right baseline.
    for key, info in entries.items():
        if not isinstance(info, dict):
            continue
        kind = kind_by_key.get(key) or str((info.get("target") or {}).get("kind") or "qwen4")
        raw_target = dict(info.get("target") or tuning_mod.parse_key(key) or {})
        raw_target.setdefault("key", key)
        raw_target.setdefault("kind", kind)
        try:
            prepared = tuner_mod.prepare_target(raw_target, hardware=hw)
            resolved = tuning_mod.resolve_active_profile(
                key, kind, hardware=hw,
                artifact=str((prepared.get("artifacts") or {}).get("fingerprint") or ""),
            )
            baseline = deepcopy(prepared.get("baseline_portable") or {})
            cfg = deepcopy(baseline)
            if resolved.get("source") in ("manual", "auto") and isinstance(resolved.get("config"), dict):
                cfg = tuning_mod.merge_config(baseline, resolved["config"])
            info["active_source"] = resolved.get("source")
            info["auto_ok"] = bool(resolved.get("auto_ok"))
            info["manual_ok"] = bool(resolved.get("manual_ok"))
            info["manual_errors"] = list(resolved.get("manual_errors") or [])
            info["warnings"] = list(resolved.get("warnings") or [])
            info["metrics"] = deepcopy(resolved.get("metrics")) if resolved.get("metrics") is not None else None
            info["baseline"] = baseline
            info["config"] = cfg
            info["artifact_fingerprint"] = str((prepared.get("artifacts") or {}).get("fingerprint") or "")
            info["target"] = deepcopy(prepared.get("target") or raw_target)
        except Exception as exc:  # noqa: BLE001
            info["resolve_error"] = str(exc)
            info["warnings"] = list(info.get("warnings") or [])
    last_run = None
    try:
        last_path = tuner_mod.logs_root() / "last_run.json"
        if last_path.exists():
            last_run = json.loads(last_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        last_run = None
    return {
        "path": str(tuning_mod.tuning_path()),
        "exists": tuning_mod.tuning_path().exists(),
        "hardware": hw,
        "targets": presets,
        "named_tunings": tuning_mod.list_named_tunings(),
        "entries": entries,
        "store_warnings": store_warnings,
        "status": tuner_mod.status_payload(),
        "last_run": last_run,
        "logs_dir": str(tuner_mod.logs_root()),
    }


def _target_from_body(body: dict) -> dict | None:
    raw = body.get("target")
    if raw is None:
        if body.get("key"):
            parsed = tuning_mod.parse_key(str(body.get("key")))
            if parsed is None:
                raise ValueError("invalid tuning profile key")
            raw = parsed
        elif body.get("profile") or body.get("model_id"):
            raw = body
        else:
            return None
    if isinstance(raw, dict) and not raw.get("kind") and raw.get("key"):
        raw = {**(tuning_mod.parse_key(str(raw.get("key"))) or {}), **raw}
    return tuner_mod.resolve_target(raw)


def start_tuning_request(body: dict) -> dict:
    if tuner_mod.is_running():
        return {"ok": False, "error": "a tuning job is already running", "needs_confirmation": False}
    try:
        target = _target_from_body(body)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    loaded_managed = bool(
        MANAGER.proc is not None and MANAGER.proc.poll() is None
    )
    loaded_external = bool((not loaded_managed) and MANAGER.healthy())
    if loaded_managed or loaded_external:
        if not body.get("confirm_stop"):
            return {
                "ok": False, "needs_confirmation": True, "loaded": True,
                "error": "a model is loaded; confirm stopping it before tuning",
            }
        if loaded_external:
            return {
                "ok": False, "needs_confirmation": False, "loaded": True,
                "error": "an external llama-server is running; stop it before tuning",
            }
        stop_res = MANAGER.stop()
        if not stop_res.get("ok"):
            return {"ok": False, "error": "failed to stop loaded model: " + str(stop_res.get("error", ""))}
    kwargs = {}
    if isinstance(body.get("max_candidates"), int) and not isinstance(body.get("max_candidates"), bool):
        kwargs["max_candidates"] = max(1, int(body["max_candidates"]))
    if isinstance(body.get("finalists"), int) and not isinstance(body.get("finalists"), bool):
        kwargs["finalists"] = max(1, int(body["finalists"]))
    raw_search = body.get("search_variants", body.get("find_ctx_quant"))
    if raw_search:
        kwargs["search_variants"] = True
    raw_name = str(body.get("name") or "").strip()
    if raw_name:
        kwargs["name"] = raw_name
    res = tuner_mod.start_tuning(
        target, str(body.get("mode") or "quick"), **kwargs,
    )
    if not res.get("ok"):
        return res
    return {"ok": True, "job": res.get("job"), **tuner_mod.status_payload()}


def save_manual_tuning_request(body: dict) -> dict:
    try:
        target = _target_from_body(body)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if target is None:
        return {"ok": False, "error": "target is required"}
    config = body.get("config")
    if not isinstance(config, dict):
        return {"ok": False, "error": "config must be a JSON object"}
    key = str(target.get("key") or "")
    kind = str(target.get("kind") or "qwen4")
    errors = tuning_mod.validate_config(config, kind)
    if errors:
        return {"ok": False, "error": "invalid config: " + "; ".join(errors)}
    hw = tuning_mod.detect_hardware()
    metrics = None
    try:
        store = tuning_mod.load_store()
        old = ((store.get("profiles") or {}).get(key) or {}).get("manual") or {}
        old_cfg = old.get("config") if isinstance(old, dict) else None
        if isinstance(body.get("metrics"), dict):
            metrics = body["metrics"]
        elif isinstance(old_cfg, dict) and old_cfg == config and isinstance(old.get("metrics"), dict):
            metrics = old.get("metrics")
    except Exception:  # noqa: BLE001
        pass
    try:
        tuning_mod.save_manual_profile(
            key, target, config, metrics=metrics, hardware=hw,
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"failed to save manual profile: {exc}"}
    return {"ok": True, "key": key, "target": target, "config": config}


def reset_tuning_request(body: dict) -> dict:
    which = str(body.get("which") or "manual").strip().lower()
    if which in ("both", "profile"):
        which = "all"
    if which not in ("manual", "auto", "all"):
        return {"ok": False, "error": "which must be manual, auto, or all"}
    key = str(body.get("key") or "").strip()
    if not key:
        try:
            target = _target_from_body(body)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        key = str((target or {}).get("key") or "")
    if not key and body.get("all") and which == "auto":
        count = tuning_mod.reset_all_auto()
        return {"ok": True, "reset_auto": count}
    if not key:
        return {"ok": False, "error": "target or key is required"}
    changed = tuning_mod.reset_profile(key, which=which)
    return {"ok": True, "key": key, "which": which, "changed": bool(changed)}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
MANAGER = ServerManager()


class Handler(BaseHTTPRequestHandler):
    server_version = "HIKARI-GUI/0.3"

    def log_message(self, fmt, *args):  # noqa: A003
        print("[gui] " + fmt % args)

    def _json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: int = 400) -> None:
        self._json({"ok": False, "error": message}, status)

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > 64 * 1024 * 1024:
            raise ValueError("request too large")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            return self._json({
                "ok": True, "service": "HIKARI-K API sidecar", "ui": "TUI",
                "version": 2, "features": ["system_prompt", "qwen4_config", "tuning"],
            })
        if path == "/api/status":
            _maybe_reload_models()
            return self._json({
                "ok": True,
                "server": MANAGER.status(),
                "system": system_status(MANAGER),
                "download": download_snapshot(),
                "tuning": tuner_mod.status_payload(),
                "llama_base_url": MANAGER.base_url,
                **settings_payload(),
            })
        if path == "/api/tuning":
            _maybe_reload_models()
            return self._json({"ok": True, **tuning_payload()})
        if path == "/api/tuning/status":
            return self._json({"ok": True, **tuner_mod.status_payload()})
        if path == "/api/settings":
            return self._json({"ok": True, **settings_payload()})
        if path == "/api/profiles":
            _maybe_reload_models()
            return self._json({"ok": True, "profiles": profiles_payload()})
        if path == "/api/models/json":
            _maybe_reload_models()
            doc = model_registry.load_doc()
            return self._json({"ok": True, "path": str(model_registry.MODELS_JSON), "doc": doc})
        if path == "/api/models":
            _maybe_reload_models()
            return self._json({"ok": True, "profiles": profiles_payload(),
                               "json_path": str(model_registry.MODELS_JSON)})
        if path == "/api/benchmarks":
            return self._json({"ok": True, **benchmarks_payload()})
        if path == "/api/logs":
            return self._json({"ok": True, "log": MANAGER.log_tail(200)})
        if path.startswith("/api/agent/"):
            rid = path.rsplit("/", 1)[-1]
            run = AGENT_RUNS.get(rid)
            if not run:
                return self._error("unknown agent run", 404)
            return self._json({"ok": True, "run": run})
        return self._error("not found", 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._error(f"bad json: {exc}", 400)

        if path == "/api/server/start":
            if tuner_mod.is_running():
                return self._error("tuning is running; wait for it to finish or cancel it first", 409)
            start_kwargs: dict = {
                "quant": body.get("quant"),
                "vision": body.get("vision"),
                "loop": body.get("loop"),
            }
            tuning_name = str(body.get("tuning_name") or "").strip()
            if tuning_name:
                start_kwargs["tuning_name"] = tuning_name
            return self._json(MANAGER.start(
                body.get("profile", "qwen35-4b"), int(body.get("ctx") or 0),
                **start_kwargs,
            ))
        if path == "/api/tuning/start":
            res = start_tuning_request(body)
            status = 200 if res.get("ok") else (409 if res.get("needs_confirmation") or tuner_mod.is_running() else 400)
            return self._json(res, status)
        if path == "/api/tuning/cancel":
            cancelled = tuner_mod.cancel_tuning()
            return self._json({"ok": True, "cancelled": cancelled, **tuner_mod.status_payload()})
        if path == "/api/tuning/manual":
            res = save_manual_tuning_request(body)
            return self._json(res, 200 if res.get("ok") else 400)
        if path == "/api/tuning/reset":
            res = reset_tuning_request(body)
            return self._json(res, 200 if res.get("ok") else 400)
        if path == "/api/server/stop":
            return self._json(MANAGER.stop())
        if path == "/api/settings/openai_port":
            raw_port = body.get("port")
            if isinstance(raw_port, bool) or not isinstance(raw_port, (int, str)):
                return self._error("port must be an integer 1..65535", 400)
            try:
                port = int(raw_port)
            except (TypeError, ValueError):
                return self._error("port must be an integer 1..65535", 400)
            res = update_openai_port(port)
            return self._json(res, 200 if res.get("ok") else 400)
        if path == "/api/settings/system_prompt":
            res = update_system_prompt(body.get("prompt"))
            return self._json(res, 200 if res.get("ok") else 400)
        if path in ("/api/models/json/add", "/api/models/add"):
            url = str(body.get("url") or body.get("hf_url") or "")
            doc = model_registry.load_doc()
            res = model_registry.add_model_from_url(
                doc, url, model_id=body.get("id") or body.get("model_id"), name=body.get("name"),
            )
            if res.get("ok"):
                model_registry.save_doc(doc)
                _reload_models()
            return self._json(res, 200 if res.get("ok") else 400)
        if path in ("/api/models/json/update", "/api/models/update"):
            model_id = str(body.get("id") or body.get("model_id") or "")
            doc = model_registry.load_doc()
            old_model = model_registry.find_model(doc, model_id)
            updates = {
                k: body[k]
                for k in ("new_id", "name", "hf_url", "favorite", "vision_enabled",
                          "quant", "ctx", "ctx_max")
                if k in body
            }
            res = model_registry.update_model(doc, model_id, updates)
            if res.get("ok"):
                model_registry.save_doc(doc)
                _reload_models()
                new_id = str((res.get("model") or {}).get("id") or model_id)
                if MANAGER.profile_name == model_id and new_id != model_id:
                    MANAGER.profile_name = new_id
                if old_model and old_model.get("kind") == "qwen4" and new_id != model_id and MANAGER.profile_name == model_id:
                    MANAGER.profile_name = new_id
            return self._json(res, 200 if res.get("ok") else 400)
        if path in ("/api/models/json/delete", "/api/models/remove_from_json"):
            model_id = str(body.get("id") or body.get("model_id") or "")
            doc = model_registry.load_doc()
            res = model_registry.delete_model_entry(doc, model_id)
            if res.get("ok"):
                model_registry.save_doc(doc)
                _reload_models()
            return self._json(res, 200 if res.get("ok") else 400)
        if path in ("/api/models/quantizations/refresh", "/api/models/refresh_quantizations"):
            model_id = str(body.get("id") or body.get("model_id") or body.get("profile") or "")
            doc = model_registry.load_doc()
            res = model_registry.refresh_quantizations(doc, model_id)
            if res.get("ok"):
                model_registry.save_doc(doc)
                _reload_models()
            return self._json(res, 200 if res.get("ok") else 400)
        if path == "/api/models/download":
            raw = str(body.get("profile") or body.get("model_id") or body.get("id") or "")
            quant = body.get("quant")
            doc = model_registry.load_doc()
            q4_model = _qwen4_model_doc(doc)
            if raw == QWEN4_FAMILY_NAME or (q4_model is not None and raw == str(q4_model.get("id"))):
                try:
                    storage = resolve_storage_profile(raw, quant)
                except ValueError as exc:
                    return self._error(str(exc), 400)
                return self._json(start_download(storage, display_profile=QWEN4_FAMILY_NAME))
            model = model_registry.find_model(doc, raw, include_local=True)
            if model is not None and model.get("quantizations"):
                qnames = [str(q.get("quant")) for q in model.get("quantizations") or []]
                if quant and str(quant) not in qnames:
                    return self._error(f"unknown quantization: {quant}", 400)
                _m, q, pname = model_registry.resolve_model_variant(doc, raw, quant)
                if pname is None:
                    return self._error(f"no quantization configured for {raw}", 400)
                return self._json(start_download(pname, display_profile=raw))
            return self._json(start_download(raw))
        if path == "/api/models/delete":
            running = MANAGER.healthy() or (MANAGER.proc is not None and MANAGER.proc.poll() is None)
            if running:
                return self._error("stop the loaded model before deleting model files", 409)
            raw = str(body.get("profile") or body.get("model_id") or body.get("id") or "")
            quant = body.get("quant")
            doc = model_registry.load_doc()
            q4_model = _qwen4_model_doc(doc)
            if raw == QWEN4_FAMILY_NAME or (q4_model is not None and raw == str(q4_model.get("id"))):
                try:
                    storage = resolve_storage_profile(raw, quant)
                except ValueError as exc:
                    return self._error(str(exc), 400)
            else:
                model = model_registry.find_model(doc, raw, include_local=True)
                if model is not None and model.get("quantizations"):
                    qnames = [str(q.get("quant")) for q in model.get("quantizations") or []]
                    if quant and str(quant) not in qnames:
                        return self._error(f"unknown quantization: {quant}", 400)
                    _m, _q, pname = model_registry.resolve_model_variant(doc, raw, quant)
                    if pname is None:
                        return self._error(f"no quantization configured for {raw}", 400)
                    storage = pname
                else:
                    storage = raw
            try:
                res = delete_model(storage)
            except KeyError as exc:
                return self._error(str(exc), 400)
            if res.get("ok") and raw != storage:
                res["profile"] = raw
            if res.get("ok"):
                _reload_models()
            return self._json(res, 200 if res.get("ok") else 400)
        if path == "/api/chat":
            if not MANAGER.healthy():
                return self._error("llama-server is not running", 503)
            messages = body.get("messages") or []
            if not isinstance(messages, list) or not messages:
                return self._error("messages must be a non-empty list", 400)
            prompt = get_system_prompt()
            if prompt:
                messages = inject_system_prompt(messages, prompt)
            max_tokens = max(1, min(int(body.get("max_tokens", 768)), 8192))
            temperature = max(0.0, min(float(body.get("temperature", 0.2)), 2.0))
            try:
                res = LlamaClient(base_url=MANAGER.base_url, timeout=1200).chat(
                    messages, max_tokens=max_tokens, temperature=temperature,
                    enable_thinking=bool(body.get("enable_thinking", False)),
                )
                return self._json({
                    "ok": True, "content": res.content, "reasoning": res.reasoning,
                    "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                    "elapsed_s": round(res.elapsed_s, 2),
                    "tokens_per_s": round(res.tokens_per_s, 2),
                })
            except Exception as exc:  # noqa: BLE001
                return self._error(str(exc), 502)
        if path == "/api/agent/start":
            if not MANAGER.healthy():
                return self._error("llama-server is not running", 503)
            task = str(body.get("task", "")).strip()
            if not task:
                return self._error("task is empty", 400)
            steps = max(1, min(int(body.get("max_steps", 20)), 40))
            return self._json(start_agent(task, str(body.get("workspace", "")), steps))
        return self._error("not found", 404)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if psutil is not None:
        try:
            return bool(psutil.pid_exists(pid))
        except Exception:  # noqa: BLE001
            pass
    if os.name == "nt":
        try:
            import ctypes
            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            k32 = ctypes.windll.kernel32
            handle = k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(handle)
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _start_parent_watchdog(parent_pid: int, httpd: ThreadingHTTPServer) -> None:
    """Shut the sidecar down when the TUI process that launched it disappears.

    Closing a terminal window kills the TUI without running its cleanup.  Without
    this watchdog the sidecar (and a loaded llama-server) would be left orphaned,
    holding ports 8770/8765 and VRAM forever.
    """
    if parent_pid <= 0:
        return

    def watch() -> None:
        while _pid_alive(parent_pid):
            time.sleep(1.0)
        try:
            tuner_mod.cancel_tuning()
            tuner_mod.wait_for_idle(10.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            MANAGER.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            httpd.shutdown()
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=watch, name="parent-watchdog", daemon=True).start()


def main() -> None:
    global MANAGER, GUI_LISTEN_PORT, GATEWAY_HOST
    ap = argparse.ArgumentParser(description="HIKARI-K API sidecar (used by the WPF client)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=GUI_PORT, help="GUI API sidecar port (default: HIKARI_GUI_PORT or 8770)")
    ap.add_argument("--llama-port", type=int, default=LLAMA_PORT, help="internal llama-server port (default: HIKARI_LLAMA_PORT or 8766)")
    ap.add_argument("--openai-port", type=int, default=None, help="OpenAI-compatible gateway port (default: HIKARI_OPENAI_PORT, saved GUI setting, or 8765)")
    ap.add_argument("--parent-pid", type=int, default=0, help="exit automatically when this process disappears (used by TUI)")
    args = ap.parse_args()
    for label, value in (("--port", args.port), ("--llama-port", args.llama_port)):
        if not (1 <= value <= 65535):
            ap.error(f"{label} must be 1..65535")
    if args.openai_port is not None:
        openai_port = args.openai_port
    else:
        env_port = os.environ.get("HIKARI_OPENAI_PORT", "").strip()
        saved = saved_openai_port()
        try:
            env_value = int(env_port) if env_port else None
        except ValueError:
            env_value = None
        if env_value is not None and 1 <= env_value <= 65535:
            openai_port = env_value
        elif saved is not None:
            openai_port = saved
        else:
            openai_port = OPENAI_PORT
    if not (1 <= openai_port <= 65535):
        ap.error("--openai-port must be 1..65535")
    GUI_LISTEN_PORT = args.port
    GATEWAY_HOST = args.host
    MANAGER = ServerManager(args.llama_port)
    gateway_ok = False
    if openai_port in (args.port, args.llama_port):
        globals()["GATEWAY_PORT"] = openai_port
        globals()["GATEWAY_ERROR"] = (
            f"OpenAI port {openai_port} conflicts with the GUI ({args.port}) or llama-server ({args.llama_port}) port"
        )
    else:
        gateway_ok, gateway_err = start_gateway(args.host, openai_port)
        if not gateway_ok:
            print(f"WARNING: OpenAI gateway failed to start: {gateway_err}", flush=True)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    if args.parent_pid > 0:
        _start_parent_watchdog(args.parent_pid, httpd)
    print(
        f"HIKARI API sidecar: http://{args.host}:{args.port} "
        f"(OpenAI gateway :{openai_port}, llama-server :{args.llama_port})"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        tuner_mod.cancel_tuning()
        tuner_mod.wait_for_idle(10.0)
        MANAGER.stop()
        httpd.server_close()
        if GATEWAY_SERVER is not None:
            try:
                GATEWAY_SERVER.shutdown()
                GATEWAY_SERVER.server_close()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
