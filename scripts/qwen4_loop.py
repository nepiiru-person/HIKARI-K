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
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hikari.qwen4_tuning import (  # noqa: E402
    IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_ABOVE_MB,
    IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_COOLDOWN,
    IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_INTERVAL,
    IQ2_LOOP1_VISION_LONG_WARMUP_MAX_TOKENS,
    IQ2_LOOP1_VISION_LONG_WARMUP_PROMPTS,
    IQ2_LOOP1_VISION_LONG_WARMUP_SYSTEM_PROMPT,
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
    # tuned IQ2 loop1 (no loop) long-vision defaults
    cache_mib_vision_long_loop1: int = 0
    batch_vision_long_loop1: int = 0
    ubatch_vision_long_loop1: int = 0
    mmproj_gpu1_vision_long_loop1: bool = False
    trim_above_mb_vision_long_loop1: float = 0.0
    warmup_vision_long_loop1: bool = False
    env_vision_long_loop1: tuple[str, ...] = ()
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
        env = tuple(str(x) for x in (item.get("env_vision_long_loop1") or []))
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
            cache_mib_vision_long_loop1=int(item.get("cache_mib_vision_long_loop1") or 0),
            batch_vision_long_loop1=int(item.get("batch_vision_long_loop1") or 0),
            ubatch_vision_long_loop1=int(item.get("ubatch_vision_long_loop1") or 0),
            mmproj_gpu1_vision_long_loop1=bool(item.get("mmproj_gpu1_vision_long_loop1", False)),
            trim_above_mb_vision_long_loop1=float(item.get("trim_above_mb_vision_long_loop1") or 0.0),
            warmup_vision_long_loop1=bool(item.get("warmup_vision_long_loop1", False)),
            env_vision_long_loop1=env,
            loop=int(item.get("loop") or 3),
            ctx=int(item.get("ctx") or 163840),
        )
    return out


PROFILES: dict[str, LoopProfile] = _load_loop_profiles()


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


def server_args(profile: LoopProfile, args) -> list[str]:
    loop = args.loop or profile.loop
    vision_long = bool(getattr(args, "vision_long", False))
    use_vision = bool(args.mmproj or args.mmproj_path or vision_long)
    if args.cache_mib is not None:
        cache_mib = args.cache_mib
    elif loop == 1 and vision_long and profile.cache_mib_vision_long_loop1 > 0:
        cache_mib = profile.cache_mib_vision_long_loop1
    elif vision_long:
        cache_mib = profile.cache_mib_vision_long
    else:
        cache_mib = profile.cache_mib_vision if use_vision else profile.cache_mib_text
    if args.kv_resident is not None and args.kv_resident >= 0:
        kv_resident = args.kv_resident
    elif vision_long:
        kv_resident = 8192
    else:
        kv_resident = profile.kv_resident_vision if use_vision else profile.kv_resident_text
    threads = 8 if vision_long else args.threads
    batch = args.batch
    ubatch = args.ubatch
    if loop == 1 and vision_long:
        if profile.batch_vision_long_loop1 > 0 and args.batch == 4096:
            batch = profile.batch_vision_long_loop1
        if profile.ubatch_vision_long_loop1 > 0 and args.ubatch == 4096:
            ubatch = profile.ubatch_vision_long_loop1
    gpu1_mmproj = bool(loop == 1 and vision_long and profile.mmproj_gpu1_vision_long_loop1)
    device = "CUDA0,CUDA1" if gpu1_mmproj else "CUDA0"
    cmd = [
        str(SERVER), "-m", str(profile.model),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--ctx-size", str(args.ctx), "-ngl", "99", "--device", device,
    ]
    if gpu1_mmproj:
        cmd += ["--split-mode", "none", "--main-gpu", "0"]
    cmd += [
        "--load-mode", "auto",
        "--flash-attn", "on", "--cache-type-k", args.kv, "--cache-type-v", args.kv,
        "--batch-size", str(batch), "--ubatch-size", str(ubatch),
        "--threads", str(threads), "--parallel", "1",
        "--ctx-checkpoints", "0", "--cache-ram", "0",
        "--jinja", "--metrics", "--no-webui",
        "--ple", str(ENGRAM),
        "--cpu-moe", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--fit", "off", "--moe-cache-mib", str(cache_mib),
    ]
    if kv_resident > 0:
        cmd += ["--kv-resident", str(kv_resident)]
    if vision_long:
        if gpu1_mmproj:
            cmd += ["--mmproj-offload", "--mmproj-device", "CUDA1"]
        else:
            cmd += ["--no-mmproj-offload"]
        cmd += ["--mtmd-batch-max-tokens", "4096"]
    if use_vision:
        if args.mmproj_path:
            cmd += ["--mmproj", str(args.mmproj_path)]
        else:
            cmd += ["--mmproj", str(MMPROJ)]
    if loop > 1:
        cmd += ["--loop-file", str(LOOP_FILE), "--loop", str(loop), "--loop-cd", str(args.loop_cd)]
    else:
        cmd += ["--loop", "1"]
    cmd += list(args.extra)
    return cmd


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


def run_warmup(port: int) -> bool:
    """Warm the MoE cache with generic prompts after the server becomes healthy."""
    total = len(IQ2_LOOP1_VISION_LONG_WARMUP_PROMPTS)
    for idx, (prompt_id, prompt) in enumerate(IQ2_LOOP1_VISION_LONG_WARMUP_PROMPTS, 1):
        t0 = time.time()
        try:
            data = post_chat(
                port,
                [
                    {"role": "system", "content": IQ2_LOOP1_VISION_LONG_WARMUP_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                IQ2_LOOP1_VISION_LONG_WARMUP_MAX_TOKENS,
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
    vision_long = bool(getattr(args, "vision_long", False))
    required = [SERVER, p.model, ENGRAM]
    if (args.loop or p.loop) > 1:
        required.append(LOOP_FILE)
    if args.mmproj or args.mmproj_path or vision_long:
        required.append(MMPROJ if not args.mmproj_path else Path(args.mmproj_path))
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
    use_vision = bool(args.mmproj or args.mmproj_path or vision_long)
    loop = args.loop or p.loop
    if args.cache_mib is not None:
        cache_mib = args.cache_mib
    elif loop == 1 and vision_long and p.cache_mib_vision_long_loop1 > 0:
        cache_mib = p.cache_mib_vision_long_loop1
    elif vision_long:
        cache_mib = p.cache_mib_vision_long
    else:
        cache_mib = p.cache_mib_vision if use_vision else p.cache_mib_text
    if args.kv_resident is not None and args.kv_resident >= 0:
        kv_resident = args.kv_resident
    elif vision_long:
        kv_resident = 8192
    else:
        kv_resident = p.kv_resident_vision if use_vision else p.kv_resident_text
    trim_explicit = args.trim_above_mb is not None
    trim_above_mb = args.trim_above_mb
    if trim_above_mb is None:
        if loop == 1 and vision_long and p.trim_above_mb_vision_long_loop1 > 0:
            trim_above_mb = p.trim_above_mb_vision_long_loop1
        else:
            trim_above_mb = 5000.0
    warmup_enabled = bool(loop == 1 and vision_long and p.warmup_vision_long_loop1)
    use_after_load_trim = bool(warmup_enabled and not trim_explicit and trim_above_mb > 0)
    env = {
        **os.environ,
        "LLAMA_QSA_COMPACT_INDEXER": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    kv_gather = p.kv_gather_vision if use_vision else p.kv_gather_text
    if kv_resident > 0 and kv_gather:
        env["GGML_CUDA_KV_RESIDENT_GATHER"] = "1"
    else:
        env.pop("GGML_CUDA_KV_RESIDENT_GATHER", None)
    if loop == 1 and vision_long:
        for item in p.env_vision_long_loop1:
            k, sep, v = item.partition("=")
            if sep:
                env[k] = v
    for item in args.env:
        k, sep, v = item.partition("=")
        if not sep:
            print(f"bad --env {item!r}; expected KEY=VALUE", file=sys.stderr)
            return 2
        env[k] = v
    cmd = server_args(p, args)
    out_f = open(OUT_LOG, "w", encoding="utf-8")
    err_f = open(ERR_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out_f, stderr=err_f, creationflags=CREATE_NO_WINDOW)
    PID_FILE.write_text(str(proc.pid), encoding="ascii")
    if use_after_load_trim:
        emergency_mb = max(trim_above_mb, IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_ABOVE_MB)
        trim_pid = spawn_trim_watchdog(
            proc.pid, emergency_mb, IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_INTERVAL,
            cooldown=IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_COOLDOWN,
        )
        trim_desc = f"after-load+emergency>{emergency_mb:g}MB"
    else:
        trim_pid = spawn_trim_watchdog(proc.pid, trim_above_mb, args.trim_interval)
        trim_desc = f"{trim_above_mb:g}MB"
    print(f"starting {p.quant} loop={args.loop or p.loop} ctx={args.ctx} cache={cache_mib}MiB "
          f"kvres={kv_resident} gather={int(kv_resident > 0 and kv_gather)} trim={trim_desc} "
          f"pid={proc.pid} trim_pid={trim_pid} port={args.port} ...", flush=True)
    deadline = time.time() + args.wait
    while time.time() < deadline:
        if http_health(args.port):
            if warmup_enabled:
                if use_after_load_trim:
                    trim_working_set(proc.pid)
                    time.sleep(0.3)
                print(
                    f"warming up MoE cache ({len(IQ2_LOOP1_VISION_LONG_WARMUP_PROMPTS)} generic prompts, "
                    f"{IQ2_LOOP1_VISION_LONG_WARMUP_MAX_TOKENS} tokens each) ...",
                    flush=True,
                )
                if not run_warmup(args.port):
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
    st.add_argument("--kv-resident", type=int, default=-1, help="resident KV window cells (0 disables; default: profile)")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--kv", default="q4_0")
    st.add_argument("--threads", type=int, default=4)
    st.add_argument("--batch", type=int, default=4096)
    st.add_argument("--ubatch", type=int, default=4096)
    st.add_argument("--loop-cd", default="0")
    st.add_argument("--mmproj", "--vision", action="store_true", dest="mmproj", help="enable image input (vision projector on GPU0)")
    st.add_argument("--vision-long", action="store_true", help="long-context vision: GPU1 mmproj + cache4608/ubatch2048 + layer-major + warmup (IQ2 loop1); CPU mmproj for others")
    st.add_argument("--mmproj-path", default="")
    st.add_argument("--trim-above-mb", type=float, default=None, help="RSS trim threshold MB (default: 7500 for IQ2 loop1 vision-long one-shot after load + emergency 10000, else 5000; 0 disables)")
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
