#!/usr/bin/env python3
"""HIKARI-K: Looped-Qwen4 (Jason Titus v2.2) native Windows launcher.

Runs the Unsloth b13171 mix engine + Looped-Qwen4 loop patch as a native
Windows llama-server (no WSL VM memory overhead), with the measured
compact-indexer / QSA / MoE-cache settings and an optional RSS trim watchdog.

Examples:
  .venv\\Scripts\\python.exe scripts\\qwen4_loop.py start --profile iq2   # loop3 (default)
  .venv\\Scripts\\python.exe scripts\\qwen4_loop.py start --profile iq1   # loop2 (default)
  .venv\\Scripts\\python.exe scripts\\qwen4_loop.py status
  .venv\\Scripts\\python.exe scripts\\qwen4_loop.py smoke --max-tokens 64
  .venv\\Scripts\\python.exe scripts\\qwen4_loop.py logs -n 60
  .venv\\Scripts\\python.exe scripts\\qwen4_loop.py stop
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hikari import launch as launch_mod  # noqa: E402
from hikari import model_registry, profiles as profiles_mod  # noqa: E402
from hikari import tuning as tuning_mod  # noqa: E402
from hikari.qwen4_tuning import (  # noqa: E402
    WARMUP_MAX_TOKENS,
    WARMUP_PROMPTS,
    WARMUP_SYSTEM_PROMPT,
)
MODELS_JSON = Path(os.environ.get("HIKARI_MODELS_JSON") or (ROOT / "models.json"))
if not MODELS_JSON.is_absolute():
    MODELS_JSON = ROOT / MODELS_JSON
LOGS_DIR = ROOT / "logs"
PID_FILE = LOGS_DIR / "qwen4_loop.pid"
TRIM_PID_FILE = LOGS_DIR / "qwen4_loop_trim.pid"
OUT_LOG = LOGS_DIR / "qwen4_loop.out.log"
ERR_LOG = LOGS_DIR / "qwen4_loop.err.log"
SERVER = Path(os.environ.get("HIKARI_QWEN4_LOOP_SERVER", str(ROOT / "vendor" / "llama-qwen4-loop" / "llama-server.exe")))
LOOP_FILE = ROOT / "vendor" / "looped-qwen4" / "looped-qwen4-loop.gguf"
QWEN4_DIR = ROOT / "models" / "qwen4-35b-a3b"
ENGRAM = QWEN4_DIR / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf"
MMPROJ = QWEN4_DIR / "mmproj" / "mmproj-F16.gguf"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class LoopProfile:
    name: str
    quant: str
    model: Path
    cache_mib_text: int
    cache_mib_vision: int
    kv_resident_text: int = 0
    kv_resident_vision: int = 0
    kv_gather_text: bool = False
    kv_gather_vision: bool = False
    cache_mib_vision_long: int = 3584
    loop: int = 3
    ctx: int = 163840


def _load_loop_profiles() -> dict[str, LoopProfile]:
    try:
        doc = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
        raw = doc.get("loop_profiles") or {}
    except Exception:
        raw = {}
    out: dict[str, LoopProfile] = {}
    for key, item in raw.items():
        if not isinstance(item, dict):
            continue
        path = Path(str(item.get("model") or ""))
        if not path.is_absolute():
            path = ROOT / path
        out[key] = LoopProfile(
            name=str(item.get("name") or key),
            quant=str(item.get("quant") or ""),
            model=path,
            cache_mib_text=int(item.get("cache_mib_text") or 0),
            cache_mib_vision=int(item.get("cache_mib_vision") or 0),
            kv_resident_text=int(item.get("kv_resident_text") or 0),
            kv_resident_vision=int(item.get("kv_resident_vision") or 0),
            kv_gather_text=bool(item.get("kv_gather_text", False)),
            kv_gather_vision=bool(item.get("kv_gather_vision", False)),
            cache_mib_vision_long=int(item.get("cache_mib_vision_long") or 3584),
            loop=int(item.get("loop") or 3),
            ctx=int(item.get("ctx") or 163840),
        )
    return out


PROFILES: dict[str, LoopProfile] = _load_loop_profiles()


def _quant_label(profile: LoopProfile) -> str:
    raw = str(profile.quant or "").strip()
    if raw.upper().startswith("UD-"):
        raw = raw[3:]
    return raw or "IQ2_XXS"


def _qwen4_model_and_variant(quant: str) -> tuple[str, dict, object]:
    doc = model_registry.load_doc()
    for model in doc.get("models") or []:
        if model.get("kind") != "qwen4":
            continue
        for variant in model.get("quantizations") or []:
            if str(variant.get("quant") or "").lower() == str(quant).lower():
                profile_name = str(variant.get("profile") or "")
                return str(model.get("id") or "qwen4-35b-a3b"), dict(variant), profiles_mod.get_profile(profile_name)
    raise ValueError(f"Qwen4 quantization {quant!r} is not configured in models.json")


def _loop_paths(mmproj_override: str = "") -> dict[str, Path]:
    paths = {
        "server": Path(SERVER),
        "mmproj": Path(mmproj_override) if mmproj_override else Path(MMPROJ),
        "loop_gguf": Path(LOOP_FILE),
        "engram": Path(ENGRAM),
    }
    return paths


def resolve_loop_config(profile: LoopProfile, args) -> dict:
    """Resolve explicit CLI flags > manual > fingerprint-matched auto > baseline."""
    quant = _quant_label(profile)
    model_id, variant, base = _qwen4_model_and_variant(quant)
    base = replace(base, gguf=Path(profile.model))
    ctx = int(getattr(args, "ctx", profile.ctx) or profile.ctx)
    vision_long = bool(getattr(args, "vision_long", False))
    use_vision = bool(getattr(args, "mmproj", False) or getattr(args, "mmproj_path", "") or vision_long)
    loop_raw = getattr(args, "loop", 0) or profile.loop
    loop = int(loop_raw)
    paths = _loop_paths(str(getattr(args, "mmproj_path", "") or ""))
    resolved = launch_mod.resolve_qwen4_config(
        quant, base, ctx, use_vision, loop,
        model_id=model_id, profile_name=str(variant.get("profile") or ""),
        variant=variant, paths=paths,
    )
    overrides: dict = {}
    for name in ("cache_mib", "batch", "ubatch", "threads"):
        val = getattr(args, name, None)
        if val is not None:
            overrides[name] = int(val)
    kv_resident = getattr(args, "kv_resident", None)
    if kv_resident is not None and int(kv_resident) >= 0:
        overrides["kv_resident"] = int(kv_resident)
    trim_explicit = getattr(args, "trim_above_mb", None) is not None
    if trim_explicit:
        trim = dict(resolved.get("tuning_config", {}).get("trim") or {})
        val = float(args.trim_above_mb)
        if val <= 0:
            trim["mode"] = "off"
        else:
            trim["mode"] = "continuous"
            trim["above_mb"] = val
        overrides["trim"] = trim
    if not overrides:
        return resolved
    merged = tuning_mod.merge_config(resolved.get("tuning_config") or {}, overrides)
    source = str(resolved.get("tuning_source") or "baseline") + "+cli"
    return launch_mod.resolve_qwen4_config(
        quant, base, ctx, use_vision, loop,
        model_id=model_id, profile_name=str(variant.get("profile") or ""),
        variant=variant, paths=paths, config_override=merged, source=source,
    )


def http_health(port: int, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def http_json(url: str, payload: dict | None = None, timeout: float = 1800.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip().split()[0])
    except Exception:
        return None


def pid_alive(pid: int | None, name_contains: str = "") -> bool:
    if not pid:
        return False
    try:
        import psutil  # type: ignore
        if not psutil.pid_exists(pid):
            return False
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
        return name_contains.lower() in p.name().lower() if name_contains else True
    except Exception:
        return False


def kill_pid(pid: int | None) -> None:
    if not pid:
        return
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def _apply_cli_overrides(cmd: list[str], args) -> list[str]:
    # ``--kv`` on the CLI overrides both cache-type-k and cache-type-v while
    # keeping the rest of the launch builder shared with the GUI/tuner.
    for flag in ("--cache-type-k", "--cache-type-v"):
        if flag in cmd:
            cmd[cmd.index(flag) + 1] = str(args.kv)
    if str(args.loop_cd) != "0" and "--loop-cd" in cmd:
        cmd[cmd.index("--loop-cd") + 1] = str(args.loop_cd)
    cmd += list(args.extra)
    return cmd


def server_args(profile: LoopProfile, args) -> list[str]:
    cfg = resolve_loop_config(profile, args)
    cmd = launch_mod.qwen4_server_args(args.port, cfg)
    return _apply_cli_overrides(cmd, args)


def trim_working_set(pid: int) -> bool:
    """Call EmptyWorkingSet once on a Windows process (best effort)."""
    if os.name != "nt":
        return False
    try:
        psapi = ctypes.windll.psapi
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        handle = k32.OpenProcess(0x1F0FFF, False, pid)
        if not handle:
            return False
        try:
            return bool(psapi.EmptyWorkingSet(handle))
        finally:
            k32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return False


def spawn_trim_watchdog(server_pid: int, above_mb: float, interval: float, *,
                        cooldown: float = 0.0) -> int | None:
    if above_mb <= 0:
        return None
    log = open(LOGS_DIR / "qwen4_loop_trim.log", "a", encoding="utf-8")
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "_trim", "--pid", str(server_pid), "--above-mb", str(above_mb),
        "--interval", str(interval), "--cooldown", str(cooldown),
    ]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
    TRIM_PID_FILE.write_text(str(p.pid), encoding="ascii")
    return p.pid


def post_chat(port: int, messages: list[dict], max_tokens: int, timeout: float = 180.0) -> dict:
    payload = {
        "model": "qwen4-loop",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    try:
        return http_json(url, payload, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "chat_template_kwargs" in exc.read().decode("utf-8", "replace"):
            payload.pop("chat_template_kwargs", None)
            return http_json(url, payload, timeout=timeout)
        raise


def run_warmup(port: int, max_tokens: int = WARMUP_MAX_TOKENS) -> bool:
    """Warm the MoE cache with generic prompts after the server becomes healthy."""
    prompts = list(WARMUP_PROMPTS)
    total = len(prompts)
    for idx, (prompt_id, prompt) in enumerate(prompts, 1):
        t0 = time.time()
        try:
            data = post_chat(
                port,
                [
                    {"role": "system", "content": WARMUP_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                int(max_tokens or WARMUP_MAX_TOKENS),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"warmup failed {idx}/{total} ({prompt_id}): {exc}", file=sys.stderr, flush=True)
            return False
        timings = data.get("timings") or {}
        decode = timings.get("predicted_per_second")
        decode_s = f"{float(decode):.2f}" if isinstance(decode, (int, float)) else "?"
        print(f"warmup {idx}/{total} {prompt_id}: decode={decode_s} tok/s elapsed={time.time() - t0:.2f}s", flush=True)
    return True


def cmd_start(args) -> int:
    if os.name != "nt":
        print("qwen4_loop.py start is Windows-only (use the native Windows llama-server.exe)", file=sys.stderr)
        return 2
    p = PROFILES[args.profile]
    try:
        cfg = resolve_loop_config(p, args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    paths = cfg["paths"]
    required = [paths["server"], p.model, paths["engram"]]
    if cfg["loop"] > 1:
        required.append(paths["loop_gguf"])
    if cfg["vision"]:
        required.append(paths["mmproj"])
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        print("missing files:\n  " + "\n  ".join(missing), file=sys.stderr)
        print("run scripts\\build_qwen4_loop.ps1 to build the loop engine", file=sys.stderr)
        return 2
    if http_health(args.port):
        print(f"port {args.port} already has a healthy server", file=sys.stderr)
        return 1
    old = read_pid(PID_FILE)
    if pid_alive(old, "llama-server"):
        print(f"llama-server already running (pid {old}); stop it first", file=sys.stderr)
        return 1
    old_trim = read_pid(TRIM_PID_FILE)
    if pid_alive(old_trim):
        kill_pid(old_trim)

    LOGS_DIR.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    env.update(launch_mod.qwen4_server_env(cfg))
    for item in args.env:
        k, sep, v = item.partition("=")
        if not sep:
            print(f"bad --env {item!r}; expected KEY=VALUE", file=sys.stderr)
            return 2
        env[k] = v
    cmd = _apply_cli_overrides(launch_mod.qwen4_server_args(args.port, cfg), args)
    out_f = open(OUT_LOG, "w", encoding="utf-8")
    err_f = open(ERR_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out_f, stderr=err_f, creationflags=CREATE_NO_WINDOW)
    PID_FILE.write_text(str(proc.pid), encoding="ascii")
    trim_mode = str(cfg.get("trim_mode") or "off")
    trim_above = float(cfg.get("trim_above_mb") or 0.0)
    if trim_mode == "after_load":
        emergency_mb = max(trim_above, float(cfg.get("trim_emergency_mb") or 0.0))
        if emergency_mb > 0:
            trim_pid = spawn_trim_watchdog(
                proc.pid, emergency_mb, float(cfg.get("trim_emergency_interval_s") or 2.0),
                cooldown=float(cfg.get("trim_emergency_cooldown_s") or 0.0),
            )
            trim_desc = f"after-load+emergency>{emergency_mb:g}MB"
        else:
            trim_pid = None
            trim_desc = "off"
    elif trim_mode == "continuous" and trim_above > 0:
        trim_pid = spawn_trim_watchdog(proc.pid, trim_above, args.trim_interval)
        trim_desc = f"continuous>{trim_above:g}MB"
    else:
        trim_pid = None
        trim_desc = "off"
    print(f"starting {cfg['quant']} loop={cfg['loop']} ctx={cfg['ctx']} cache={cfg['cache_mib']}MiB "
          f"kvres={cfg['kv_resident']} gather={int(env.get('GGML_CUDA_KV_RESIDENT_GATHER') == '1')} "
          f"trim={trim_desc} source={cfg.get('tuning_source')} "
          f"pid={proc.pid} trim_pid={trim_pid} port={args.port} ...", flush=True)
    for warning in cfg.get("tuning_warnings") or []:
        print(f"warning: {warning}", file=sys.stderr, flush=True)
    deadline = time.time() + args.wait
    while time.time() < deadline:
        if http_health(args.port):
            if trim_mode == "after_load":
                trim_working_set(proc.pid)
                time.sleep(0.3)
            if cfg.get("warmup"):
                print(
                    f"warming up MoE cache ({len(WARMUP_PROMPTS)} generic prompts, "
                    f"{int(cfg.get('warmup_max_tokens') or WARMUP_MAX_TOKENS)} tokens each) ...",
                    flush=True,
                )
                if not run_warmup(args.port, int(cfg.get("warmup_max_tokens") or WARMUP_MAX_TOKENS)):
                    if not http_health(args.port):
                        tail = ERR_LOG.read_text(encoding="utf-8", errors="replace")[-4000:]
                        print(f"server failed during warmup:\n{tail}", file=sys.stderr)
                        return 1
                    print("warning: warmup failed; server is healthy, continuing", file=sys.stderr, flush=True)
            print(f"ready: http://127.0.0.1:{args.port}/v1  (pid {proc.pid})")
            return 0
        if proc.poll() is not None:
            tail = ERR_LOG.read_text(encoding="utf-8", errors="replace")[-4000:]
            print(f"server exited early (code {proc.returncode}):\n{tail}", file=sys.stderr)
            return 1
        time.sleep(1.0)
    tail = ERR_LOG.read_text(encoding="utf-8", errors="replace")[-2000:]
    print(f"timeout after {args.wait}s waiting for http://127.0.0.1:{args.port}/health\n{tail}", file=sys.stderr)
    return 1


def cmd_stop(args) -> int:
    trim_pid = read_pid(TRIM_PID_FILE)
    if pid_alive(trim_pid):
        kill_pid(trim_pid)
    try:
        TRIM_PID_FILE.unlink()
    except FileNotFoundError:
        pass
    pid = read_pid(PID_FILE)
    if pid and pid_alive(pid, "llama-server"):
        kill_pid(pid)
        print(f"stopped llama-server pid {pid}")
    elif pid:
        print(f"stale pid file removed (pid {pid})")
    else:
        print("not running")
    try:
        PID_FILE.unlink()
    except FileNotFoundError:
        pass
    return 0


def cmd_status(args) -> int:
    pid = read_pid(PID_FILE)
    alive = pid_alive(pid, "llama-server")
    healthy = http_health(args.port)
    props = http_json(f"http://127.0.0.1:{args.port}/props", timeout=3) if healthy else {}
    info: dict = {
        "port": args.port,
        "server": str(SERVER),
        "pid": pid,
        "alive": alive,
        "health": healthy,
        "trim_pid": read_pid(TRIM_PID_FILE),
        "props": props,
    }
    try:
        import psutil  # type: ignore
        if alive and pid:
            pr = psutil.Process(pid)
            mi = pr.memory_info()
            info["server_rss_mb"] = round(mi.rss / 1e6, 1)
            info["server_private_mb"] = round(getattr(mi, "private", mi.rss) / 1e6, 1)
        vm = psutil.virtual_memory()
        info["host_ram_used_gb"] = round(vm.used / 1e9, 2)
        info["host_ram_available_gb"] = round(vm.available / 1e9, 2)
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        info["vram"] = [
            {"index": int(x.split(",")[0]), "used_mib": int(x.split(",")[1]), "total_mib": int(x.split(",")[2])}
            for x in out if len(x.split(",")) == 3
        ]
    except Exception:
        pass
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0 if healthy else 1


def cmd_smoke(args) -> int:
    payload = {
        "model": "qwen4-loop",
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    data = http_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", payload, timeout=args.timeout)
    elapsed = time.time() - t0
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    out = {
        "elapsed_s": round(elapsed, 2),
        "usage": data.get("usage"),
        "timings": data.get("timings"),
        "response_preview": content[:500],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_logs(args) -> int:
    path = OUT_LOG if args.out else ERR_LOG
    if not path.exists():
        print(f"no log: {path}", file=sys.stderr)
        return 1
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-args.lines:]))
    return 0


def cmd_trim(args) -> int:
    if os.name != "nt":
        return 2
    try:
        import psutil  # type: ignore
    except Exception:
        return 1
    psapi = ctypes.windll.psapi
    psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x1F0FFF, False, args.pid)
    if not handle:
        return 1
    last_trim = 0.0
    cooldown = float(getattr(args, "cooldown", 0.0) or 0.0)
    try:
        while True:
            try:
                pr = psutil.Process(args.pid)
                if not pr.is_running() or pr.status() == psutil.STATUS_ZOMBIE:
                    break
                if pr.memory_info().rss / 1e6 > args.above_mb:
                    now = time.monotonic()
                    if cooldown <= 0 or now - last_trim >= cooldown:
                        if psapi.EmptyWorkingSet(handle):
                            last_trim = now
            except Exception:
                break
            time.sleep(max(0.05, args.interval))
    finally:
        k32.CloseHandle(handle)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("start", help="start the native Windows loop server")
    st.add_argument("--profile", choices=sorted(PROFILES), default="iq2")
    st.add_argument("--loop", type=int, choices=(1, 2, 3), default=0, help="loop passes (default: profile; iq1=2 recommended, iq2=3)")
    st.add_argument("--ctx", type=int, default=163840)
    st.add_argument("--cache-mib", type=int, default=None)
    st.add_argument("--kv-resident", type=int, default=None, help="resident KV window cells (0 disables; default: tuning.json / baseline)")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--kv", default="q4_0")
    st.add_argument("--threads", type=int, default=None, help="override worker threads (default: tuning.json / baseline)")
    st.add_argument("--batch", type=int, default=None, help="override logical batch size (default: tuning.json / baseline)")
    st.add_argument("--ubatch", type=int, default=None, help="override physical batch size (default: tuning.json / baseline)")
    st.add_argument("--loop-cd", default="0")
    st.add_argument("--mmproj", "--vision", action="store_true", dest="mmproj", help="enable image input (vision projector)")
    st.add_argument("--vision-long", action="store_true", help="long-context vision mode (placement/cache/batch/trim/warmup resolved from tuning.json or the portable baseline)")
    st.add_argument("--mmproj-path", default="")
    st.add_argument("--trim-above-mb", type=float, default=None, help="override RSS trim threshold in MB (0 disables; default: tuning.json / baseline)")
    st.add_argument("--trim-interval", type=float, default=0.25)
    st.add_argument("--env", action="append", default=[])
    st.add_argument("--extra", action="append", default=[])
    st.add_argument("--wait", type=float, default=300)
    st.set_defaults(func=cmd_start)

    sp = sub.add_parser("stop", help="stop the loop server and trim watchdog")
    sp.set_defaults(func=cmd_stop)

    ss = sub.add_parser("status", help="show health, pid, RSS, VRAM")
    ss.add_argument("--port", type=int, default=8765)
    ss.set_defaults(func=cmd_status)

    sm = sub.add_parser("smoke", help="send a short OpenAI-compatible request")
    sm.add_argument("--port", type=int, default=8765)
    sm.add_argument("--prompt", default="Write a detailed 100-word paragraph about the ocean.")
    sm.add_argument("--max-tokens", type=int, default=64)
    sm.add_argument("--timeout", type=float, default=1800)
    sm.set_defaults(func=cmd_smoke)

    lg = sub.add_parser("logs", help="tail server logs (stderr by default)")
    lg.add_argument("-n", "--lines", type=int, default=60)
    lg.add_argument("--out", action="store_true", help="show stdout log instead of stderr log")
    lg.set_defaults(func=cmd_logs)

    tr = sub.add_parser("_trim", help=argparse.SUPPRESS)
    tr.add_argument("--pid", type=int, required=True)
    tr.add_argument("--above-mb", type=float, required=True)
    tr.add_argument("--interval", type=float, default=0.25)
    tr.add_argument("--cooldown", type=float, default=0.0)
    tr.set_defaults(func=cmd_trim)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
