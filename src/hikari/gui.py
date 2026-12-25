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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None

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
from .sandbox import Workspace


QWEN4_FAMILY_NAME = "qwen4-35b-a3b"
QWEN4_ENGRAM = ROOT / "models" / "qwen4-35b-a3b" / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf"
QWEN4_VARIANTS = (
    {
        "quant": "IQ2_XXS",
        "profile": "qwen4-35b-a3b-iq2-xxs-loop-vision",
        "hint": "高品質 · 12GB級",
        "default_loop": 3,
    },
    {
        "quant": "IQ1_S",
        "profile": "qwen4-35b-a3b-iq1s-loop-vision",
        "hint": "高速・軽量 · 10GB級",
        "default_loop": 2,
    },
)
QWEN4_LOOP_OPTIONS = (
    {"value": 1, "label": "1 · なし", "hint": "loopなし（軽量・高速）"},
    {"value": 2, "label": "2 · 推奨", "hint": "バランス（IQ1_S 推奨）"},
    {"value": 3, "label": "3 · 最深", "hint": "深い推論（IQ2_XXS 推奨）"},
)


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


def resolve_qwen4_config(quant: str | None, ctx, vision, loop) -> dict:
    variant = qwen4_variant(quant)
    base = get_profile(variant["profile"])
    try:
        ctx_i = int(ctx or base.ctx)
    except (TypeError, ValueError):
        raise ValueError("context must be an integer") from None
    if not (4096 <= ctx_i <= base.ctx):
        raise ValueError(f"context must be 4096..{base.ctx}")
    if isinstance(vision, str):
        vision_b = vision.strip().lower() in ("1", "true", "yes", "on")
    else:
        vision_b = bool(vision)
    raw_loop = variant["default_loop"] if loop in (None, "", 0) else loop
    try:
        loop_i = int(raw_loop)
    except (TypeError, ValueError):
        raise ValueError("loop must be 1, 2, or 3") from None
    if loop_i not in (1, 2, 3):
        raise ValueError("loop must be 1, 2, or 3 (loop4 requires a loop file with 4-pass tensors)")
    long_vision = vision_b and ctx_i >= 65536
    batch = 4096
    threads = 4
    if not vision_b:
        cache_mib = 3584
        mode = "text"
    elif not long_vision:
        cache_mib = 1792
        mode = "vision_short"
    else:
        mode = "vision_long"
        threads = 8
        if variant["quant"] == "IQ1_S":
            cache_mib = 3584 if loop_i == 3 else 4096
        elif loop_i == 1:
            cache_mib = 4608
            batch = 8192
        else:
            cache_mib = 3584
    return {
        "quant": variant["quant"],
        "variant": variant,
        "base": base,
        "profile": variant["profile"],
        "ctx": ctx_i,
        "vision": vision_b,
        "loop": loop_i,
        "long_vision": long_vision,
        "mode": mode,
        "cache_mib": cache_mib,
        "batch": batch,
        "threads": threads,
    }


def qwen4_server_env(cfg: dict) -> dict[str, str]:
    env = {
        "LLAMA_QSA_COMPACT_INDEXER": "1",
        "GGML_CUDA_KV_RESIDENT_GATHER": "1",
    }
    if (cfg["quant"] == "IQ2_XXS" and cfg["vision"] and cfg["long_vision"]
            and cfg["loop"] == 1):
        env["LLAMA_LM_HOST_FAST"] = "1"
        env["GGML_CUDA_HC_PROMPT_FUSE"] = "1"
    return env


def qwen4_server_args(port: int, cfg: dict) -> list[str]:
    base = cfg["base"]
    ctx = cfg["ctx"]
    loop = cfg["loop"]
    vision = cfg["vision"]
    long_vision = cfg["long_vision"]
    args = [
        str(QWEN4_LOOP_SERVER), "-m", str(base.gguf),
        "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(ctx), "-ngl", "all", "--device", "CUDA0",
        "--load-mode", "auto",
        "--flash-attn", "on", "--cache-type-k", base.kv, "--cache-type-v", base.kv,
        "--batch-size", str(cfg["batch"]), "--ubatch-size", "4096",
        "--threads", str(cfg["threads"]), "--parallel", "1",
        "--ctx-checkpoints", "0", "--cache-ram", "0",
        "--jinja", "--metrics", "--no-webui",
        "--ple", str(QWEN4_ENGRAM),
        "--cpu-moe", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--fit", "off", "--moe-cache-mib", str(cfg["cache_mib"]),
        "--kv-resident", "8192",
    ]
    if vision:
        if long_vision:
            args += ["--no-mmproj-offload", "--mtmd-batch-max-tokens", "4096"]
        args += ["--mmproj", str(QWEN4_MMPROJ)]
    if loop > 1:
        args += ["--loop-file", str(QWEN4_LOOP_GGUF), "--loop", str(loop), "--loop-cd", "0"]
    else:
        args += ["--loop", "1"]
    return args


def _default_llama_server() -> Path:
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


LLAMA_SERVER = _default_llama_server()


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
        self.lock = threading.Lock()

    def healthy(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health", timeout=2).status_code == 200
        except Exception:
            return False

    def props(self) -> dict:
        try:
            return requests.get(f"{self.base_url}/props", timeout=3).json()
        except Exception:
            return {}

    def _args(self, profile, ctx: int) -> list[str]:
        args = [
            str(getattr(profile, "server", None) or LLAMA_SERVER), "-m", str(profile.gguf),
            "--host", "127.0.0.1", "--port", str(self.port),
            "--ctx-size", str(ctx), "-ngl", str(profile.ngl),
            "--device", "CUDA0", "--flash-attn", "on",
            "--cache-type-k", profile.kv, "--cache-type-v", profile.kv,
            "--batch-size", str(profile.batch), "--ubatch-size", str(profile.ubatch),
            "--threads", "4", "--parallel", str(profile.parallel),
            "--ctx-checkpoints", str(profile.checkpoints), "--cache-ram", str(profile.cache_ram),
        ]
        if profile.load_mode:
            args += ["--load-mode", profile.load_mode]
        mmproj = getattr(profile, "mmproj", None)
        if mmproj:
            args += ["--mmproj", str(mmproj)]
        extra = profile.extra
        if (getattr(profile, "extra_long", ()) and getattr(profile, "long_ctx_threshold", 0)
                and ctx >= profile.long_ctx_threshold):
            extra = profile.extra_long
        args += list(extra)
        args += ["--jinja", "--metrics", "--no-webui"]
        return args

    def start(self, profile_name: str, ctx: int, quant: str | None = None,
              vision: bool | None = None, loop: int | None = None) -> dict:
        with self.lock:
            if self.healthy():
                return {"ok": False, "error": "llama-server is already running (managed or external)"}
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": "server process is still alive"}
            extra_env: dict[str, str]
            options: dict = {}
            if profile_name == QWEN4_FAMILY_NAME:
                try:
                    cfg = resolve_qwen4_config(
                        quant, ctx, vision if vision is not None else False, loop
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
                trim_above_mb = 5000.0
                options = {
                    "quant": cfg["quant"],
                    "vision": cfg["vision"],
                    "loop": cfg["loop"],
                    "mode": cfg["mode"],
                    "cache_mib": cfg["cache_mib"],
                    "batch": cfg["batch"],
                }
            else:
                p = get_profile(profile_name)
                if not is_profile_available(profile_name):
                    return {"ok": False, "error": f"model files missing for {profile_name}: {p.gguf}"}
                ctx = int(ctx or p.ctx)
                if not (4096 <= ctx <= p.ctx):
                    return {"ok": False, "error": f"context must be 4096..{p.ctx}"}
                args = self._args(p, ctx)
                extra_env = {}
                for item in getattr(p, "env", ()):
                    key, _, value = item.partition("=")
                    if key:
                        extra_env[key] = value
                trim_above_mb = getattr(p, "trim_above_mb", 0.0)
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
            self._start_trim_watchdog(self.proc.pid, trim_above_mb)
            self.profile_name = profile_name
            self.ctx = ctx
            self.options = options
            self.started_at = time.time()
            self.error = ""
            return {"ok": True, "pid": self.proc.pid, "profile": profile_name, "ctx": ctx, **options}

    def _stop_trim_watchdog(self) -> None:
        if self._trim_stop is not None:
            self._trim_stop.set()
        if self._trim_thread is not None:
            self._trim_thread.join(timeout=1.5)
        self._trim_stop = None
        self._trim_thread = None

    def _start_trim_watchdog(self, pid: int, above_mb: float) -> None:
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
            try:
                while not stop.is_set():
                    try:
                        if self.proc is None or self.proc.poll() is not None:
                            break
                        if psutil.Process(pid).memory_info().rss / 1e6 > above_mb:
                            psapi.EmptyWorkingSet(handle)
                    except Exception:  # noqa: BLE001
                        break
                    stop.wait(0.25)
            finally:
                k32.CloseHandle(handle)

        th = threading.Thread(target=watch, daemon=True)
        self._trim_thread = th
        th.start()

    def stop(self) -> dict:
        with self.lock:
            self._stop_trim_watchdog()
            if self.proc is None:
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
        healthy = self.healthy()
        external = (not managed) and healthy
        props = self.props() if healthy else {}
        if self.proc is not None and self.proc.poll() is not None and not healthy:
            self.error = "server process exited; see the log"
        return {
            "running": healthy,
            "managed": managed,
            "starting": managed and not healthy,
            "external": external,
            "profile": self.profile_name,
            "ctx": self.ctx or props.get("default_generation_settings", {}).get("n_ctx"),
            "options": dict(self.options),
            "pid": self.proc.pid if managed else None,
            "uptime_s": round(time.time() - self.started_at) if managed and self.started_at else 0,
            "health": healthy,
            "log_tail": self.log_tail() if managed else "",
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


def _model_object(name: str, loaded: bool) -> dict:
    profile = PROFILES.get(name)
    if profile is None and canonical_model_id(name) == QWEN4_FAMILY_NAME:
        opts = MANAGER.options if loaded else {}
        return {
            "id": QWEN4_FAMILY_NAME,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "hikari-k",
            "loaded": bool(loaded),
            "status": "loaded" if loaded else "not_loaded",
            "context_length": MANAGER.ctx if loaded else 163840,
            "quantization": opts.get("quant", "") if loaded else "IQ2_XXS / IQ1_S",
            "license": "Apache-2.0",
            "loop": opts.get("loop", 0),
            "vision": bool(opts.get("vision", False)),
        }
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
    loaded = canonical_model_id(_detect_loaded_name())
    names: list[str] = []
    if loaded:
        names.append(loaded)
    for name in PROFILES:
        if name.startswith(QWEN4_FAMILY_NAME + "-"):
            continue
        if name != loaded and is_profile_available(name):
            names.append(name)
    if QWEN4_FAMILY_NAME not in names and any(
            is_profile_available(v["profile"]) for v in QWEN4_VARIANTS):
        names.append(QWEN4_FAMILY_NAME)
    return {"object": "list", "data": [_model_object(name, name == loaded) for name in names]}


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


def qwen4_family_payload() -> dict:
    variants = []
    for v in QWEN4_VARIANTS:
        p = PROFILES[v["profile"]]
        entry = catalog_entry(v["profile"])
        variants.append({
            "quant": v["quant"],
            "hint": v["hint"],
            "default_loop": v["default_loop"],
            "available": is_profile_available(v["profile"]),
            "size_gb": round(profile_size_bytes(v["profile"]) / 1e9, 2),
            "missing_gb": round(missing_bytes(v["profile"]) / 1e9, 2),
            "downloadable": entry is not None,
            "repo": entry.repo_id if entry is not None else "",
            "license": p.license,
            "note": p.note,
        })
    default = variants[0]
    return {
        "name": QWEN4_FAMILY_NAME,
        "model": "Qwen4-35B-A3B",
        "available": any(v["available"] for v in variants),
        "ctx": max(PROFILES[v["profile"]].ctx for v in QWEN4_VARIANTS),
        "quant": "IQ2_XXS / IQ1_S",
        "size_gb": default["size_gb"],
        "downloadable": any(v["downloadable"] for v in variants),
        "missing_gb": default["missing_gb"],
        "repo": default["repo"],
        "vision": Path(QWEN4_MMPROJ).exists(),
        "license": default["license"],
        "note": "量子化・画像入力・コンテキスト長・loop回数をGUIから選択可能。"
                "loop: 1=なし / 2=推奨 / 3=最深（loop4は現行テンプレート非対応）。",
        "ngl": "all",
        "order": 2,
        "configurable": "qwen4",
        "variants": variants,
        "loops": [dict(x) for x in QWEN4_LOOP_OPTIONS],
        "default_variant": default["quant"],
        "default_loop": default["default_loop"],
        "default_vision": False,
        "max_ctx": max(PROFILES[v["profile"]].ctx for v in QWEN4_VARIANTS),
    }


def profiles_payload() -> list[dict]:
    preferred = {"qwen35-4b": 0, "ornith-15-9b": 1}
    out = []
    for name, p in PROFILES.items():
        if getattr(p, "hidden", False) or name.startswith("qwen4-35b-a3b"):
            continue
        entry = catalog_entry(name)
        out.append({
            "name": name,
            "model": p.gguf.name,
            "available": is_profile_available(name),
            "ctx": p.ctx,
            "quant": p.quant,
            "size_gb": round(profile_size_bytes(name) / 1e9, 2),
            "downloadable": entry is not None,
            "missing_gb": round(missing_bytes(name) / 1e9, 2),
            "repo": entry.repo_id if entry is not None else "",
            "vision": bool(getattr(p, "mmproj", None) and Path(p.mmproj).exists()),
            "license": p.license,
            "note": p.note,
            "ngl": p.ngl,
            "order": preferred.get(name, 50),
        })
    out.append(qwen4_family_payload())
    out.sort(key=lambda x: (x["order"], not x["available"], x["name"]))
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
                "version": 2, "features": ["system_prompt", "qwen4_config"],
            })
        if path == "/api/status":
            return self._json({
                "ok": True,
                "server": MANAGER.status(),
                "system": system_status(MANAGER),
                "download": download_snapshot(),
                "llama_base_url": MANAGER.base_url,
                **settings_payload(),
            })
        if path == "/api/settings":
            return self._json({"ok": True, **settings_payload()})
        if path == "/api/profiles":
            return self._json({"ok": True, "profiles": profiles_payload()})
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
            return self._json(MANAGER.start(
                body.get("profile", "qwen35-4b"), int(body.get("ctx") or 0),
                quant=body.get("quant"), vision=body.get("vision"), loop=body.get("loop"),
            ))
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
        if path == "/api/models/download":
            raw = str(body.get("profile", ""))
            if raw == QWEN4_FAMILY_NAME:
                try:
                    storage = resolve_storage_profile(raw, body.get("quant"))
                except ValueError as exc:
                    return self._error(str(exc), 400)
                return self._json(start_download(storage, display_profile=QWEN4_FAMILY_NAME))
            return self._json(start_download(raw))
        if path == "/api/models/delete":
            running = MANAGER.healthy() or (MANAGER.proc is not None and MANAGER.proc.poll() is None)
            if running:
                return self._error("stop the loaded model before deleting model files", 409)
            raw = str(body.get("profile", ""))
            if raw == QWEN4_FAMILY_NAME:
                try:
                    storage = resolve_storage_profile(raw, body.get("quant"))
                except ValueError as exc:
                    return self._error(str(exc), 400)
            else:
                storage = raw
            try:
                res = delete_model(storage)
            except KeyError as exc:
                return self._error(str(exc), 400)
            if raw == QWEN4_FAMILY_NAME and res.get("ok"):
                res["profile"] = QWEN4_FAMILY_NAME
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


def main() -> None:
    global MANAGER, GUI_LISTEN_PORT, GATEWAY_HOST
    ap = argparse.ArgumentParser(description="HIKARI-K API sidecar (used by the WPF client)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=GUI_PORT, help="GUI API sidecar port (default: HIKARI_GUI_PORT or 8770)")
    ap.add_argument("--llama-port", type=int, default=LLAMA_PORT, help="internal llama-server port (default: HIKARI_LLAMA_PORT or 8766)")
    ap.add_argument("--openai-port", type=int, default=None, help="OpenAI-compatible gateway port (default: HIKARI_OPENAI_PORT, saved GUI setting, or 8765)")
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
    print(
        f"HIKARI API sidecar: http://{args.host}:{args.port} "
        f"(OpenAI gateway :{openai_port}, llama-server :{args.llama_port})"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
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
