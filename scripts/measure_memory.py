"""Measure host RAM, VRAM, speed and MoE-cache stats for the HIKARI server.

Usage:
  python scripts/measure_memory.py --mode mmap --ctx 262144 --prompt-chars 56000
  python scripts/measure_memory.py --mode no-mmap --ctx 262144 --prompt-chars 56000
  python scripts/measure_memory.py --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 \
      --no-mmproj --prompt-chars 619000 --max-tokens 128 \
      --extra="--moe-cache-mib 2816" --trim-above-mb 5000
  python scripts/measure_memory.py --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 \
      --prompt-chars 619000 --max-tokens 128 --image docs/gui.png \
      --question "Briefly describe the attached image." --trim-above-mb 5000

On Windows, --trim-above-mb releases the server's working set with
psapi.EmptyWorkingSet whenever its RSS exceeds the threshold. This keeps a
memory-mapped model within a physical RAM budget at the cost of some re-faults
(useful for tight-RAM Qwen4 experiments; off by default).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import json
import mimetypes
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from hikari.profiles import get_profile  # noqa: E402

LLAMA = Path(os.environ.get("HIKARI_LLAMA_SERVER", str(ROOT / "vendor" / "llama" / "llama-server.exe")))
PORT = int(os.environ.get("HIKARI_LLAMA_PORT", "8765"))


def vram() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return [{"index": l.split(",")[0].strip(), "used_mib": int(l.split(",")[1]), "total_mib": int(l.split(",")[2])} for l in out]
    except Exception:
        return []


def filler(chars: int) -> str:
    books = sorted((ROOT / "datasets" / "gutenberg").glob("*.txt"))
    text = "\n\n".join(b.read_text(encoding="utf-8", errors="replace") for b in books)
    while len(text) < chars + 1000:
        text += "\n\n" + text[: max(1000, chars // 2)]
    return text[:chars]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mmap", "no-mmap"], default="mmap")
    ap.add_argument("--profile", default="qwen35-4b")
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--load-mode", default="")
    ap.add_argument("--ngl", default="")
    ap.add_argument("--prompt-chars", type=int, default=56000)
    ap.add_argument("--question", default="Write a detailed 100-word paragraph about the ocean.")
    ap.add_argument("--image", default="", help="optional image path attached as an image_url data URL")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--load-timeout", type=int, default=120)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--devices", default="", help="comma-separated CUDA devices, e.g. CUDA0,CUDA1")
    ap.add_argument("--no-mmproj", action="store_true", help="do not pass the profile's vision projector (text-only test)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--extra", action="append", default=[], help="additional llama-server args (space-separated)")
    ap.add_argument("--trim-above-mb", type=float, default=0.0,
                    help="on Windows, call EmptyWorkingSet when server RSS exceeds this (0 = off)")
    ap.add_argument("--trim-interval", type=float, default=0.25,
                    help="seconds between memory samples / trimming checks")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    profile = get_profile(args.profile)
    ctx = args.ctx or profile.ctx
    port = args.port
    if not (1 <= port <= 65535):
        raise SystemExit("--port must be 1..65535")

    devices = args.devices or getattr(profile, "devices", "CUDA0")
    visible = ",".join(
        d.strip()[4:] for d in devices.split(",") if d.strip().upper().startswith("CUDA")
    ) or "0"
    before = psutil.virtual_memory()
    before_vram = vram()
    cmd = [
        str(LLAMA), "-m", str(profile.gguf), "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(ctx), "-ngl", args.ngl or profile.ngl, "--device", devices,
        "--flash-attn", "on", "--cache-type-k", profile.kv, "--cache-type-v", profile.kv,
        "--batch-size", str(profile.batch), "--ubatch-size", str(profile.ubatch),
        "--threads", str(args.threads),
        "--parallel", str(profile.parallel), "--ctx-checkpoints", str(profile.checkpoints),
        "--cache-ram", str(profile.cache_ram),
        "--jinja", "--metrics", "--no-webui",
        *profile.extra,
    ]
    mmproj = getattr(profile, "mmproj", None)
    if mmproj and not args.no_mmproj:
        cmd += ["--mmproj", str(mmproj)]
    for extra in args.extra:
        cmd.extend(extra.split())
    if args.mode == "no-mmap" and profile.load_mode:
        cmd.extend(["--load-mode", profile.load_mode])
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    out = open(logs / f"mem_{args.mode}.out.log", "w", encoding="utf-8")
    err = open(logs / f"mem_{args.mode}.err.log", "w", encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err, env=env)
    try:
        for _ in range(args.load_timeout):
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                raise SystemExit("server exited early")
            time.sleep(1)
        else:
            raise SystemExit("server did not become healthy")
        load_s = time.time() - t0
        ps = psutil.Process(proc.pid)
        mi = ps.memory_info()
        after_load = {
            "rss_mb": round(mi.rss / 1e6, 1),
            "private_mb": round(mi.private / 1e6, 1),
            "vms_mb": round(mi.vms / 1e6, 1),
            "system_used_gb": round(psutil.virtual_memory().used / 1e9, 2),
            "system_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
            "vram": vram(),
            "load_s": round(load_s, 1),
        }
        print("after_load", json.dumps(after_load), flush=True)

        peak = {"rss_mb": after_load["rss_mb"], "private_mb": after_load["private_mb"],
                "system_used_gb": after_load["system_used_gb"],
                "vram": [dict(g) for g in after_load["vram"]]}
        peak_raw = json.loads(json.dumps(peak))
        stop = threading.Event()
        trim_handle = None
        trim_count = 0
        if args.trim_above_mb > 0 and os.name == "nt":
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            ctypes.windll.psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            trim_handle = k32.OpenProcess(0x1F0FFF, False, proc.pid)
            if not trim_handle:
                print("warning: OpenProcess failed; working-set trimming disabled", flush=True)

        def update_peaks(mem_info, target: dict) -> None:
            target["rss_mb"] = max(target["rss_mb"], round(mem_info.rss / 1e6, 1))
            target["private_mb"] = max(target["private_mb"], round(mem_info.private / 1e6, 1))
            target["system_used_gb"] = max(target["system_used_gb"], round(psutil.virtual_memory().used / 1e9, 2))
            for g in vram():
                for pg in target["vram"]:
                    if pg["index"] == g["index"]:
                        pg["used_mib"] = max(pg["used_mib"], g["used_mib"])

        def watch() -> None:
            nonlocal trim_count
            while not stop.is_set():
                try:
                    mem_info = ps.memory_info()
                    update_peaks(mem_info, peak_raw)
                    if trim_handle and mem_info.rss / 1e6 > args.trim_above_mb:
                        if ctypes.windll.psapi.EmptyWorkingSet(trim_handle):
                            trim_count += 1
                            mem_info = ps.memory_info()
                    update_peaks(mem_info, peak)
                except Exception:
                    break
                time.sleep(max(0.05, args.trim_interval))

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        nonce = uuid.uuid4().hex[:10]
        text = f"Nonce {nonce}\n" + filler(args.prompt_chars) + "\n\n" + args.question
        image_bytes = 0
        if args.image:
            image_path = Path(args.image)
            image_bytes = image_path.stat().st_size
            mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
            data_url = f"data:{mime};base64," + base64.b64encode(image_path.read_bytes()).decode("ascii")
            content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        else:
            content = text
        body = {
            "model": "q",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t1 = time.time()
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=args.timeout)
        elapsed = time.time() - t1
        stop.set()
        th.join(timeout=2)
        if trim_handle:
            ctypes.windll.kernel32.CloseHandle(trim_handle)
        after_request = {}
        try:
            fmi = ps.memory_info()
            after_request = {
                "rss_mb": round(fmi.rss / 1e6, 1),
                "private_mb": round(fmi.private / 1e6, 1),
                "system_used_gb": round(psutil.virtual_memory().used / 1e9, 2),
                "system_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
                "vram": vram(),
            }
        except Exception:
            pass
        payload = {}
        try:
            payload = r.json()
        except Exception:
            pass
        usage = payload.get("usage") or {}
        timings = payload.get("timings") or {}
        response_preview = ""
        try:
            response_preview = ((payload.get("choices") or [{}])[0].get("message", {}).get("content") or "")[:400]
        except Exception:
            pass
        metrics_moe: dict[str, float] = {}
        try:
            mtxt = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=2).text
            for line in mtxt.splitlines():
                if line.startswith("llamacpp:") and "moe_cache" in line:
                    parts = line.split()
                    if len(parts) >= 2:
                        metrics_moe[parts[0]] = float(parts[-1])
        except Exception:
            pass
        import re
        logtext = ""
        try:
            logtext = (logs / f"mem_{args.mode}.err.log").read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
        pm = re.findall(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens \([^)]*?([0-9.]+) tokens per second\)", logtext)
        em = re.findall(r"(?<!prompt )eval time =\s*([0-9.]+) ms /\s*(\d+) tokens \([^)]*?([0-9.]+) tokens per second\)", logtext)
        result = {
            "mode": args.mode,
            "profile": profile.name,
            "model": str(profile.gguf),
            "ctx": ctx,
            "prompt_chars": args.prompt_chars,
            "question": args.question,
            "image": str(args.image) if args.image else None,
            "image_bytes": image_bytes,
            "before": {"system_used_gb": round(before.used / 1e9, 2), "system_available_gb": round(before.available / 1e9, 2), "vram": before_vram},
            "after_load": after_load,
            "peak": peak,
            "peak_raw": peak_raw,
            "trim": {
                "above_mb": args.trim_above_mb,
                "interval_s": args.trim_interval,
                "count": trim_count,
                "enabled": trim_handle is not None,
            },
            "after_request": after_request,
            "request": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "elapsed_s": round(elapsed, 2),
                "status": r.status_code,
                "prefill_tok_s": float(pm[-1][2]) if pm else None,
                "decode_tok_s": float(em[-1][2]) if em else None,
                "decode_tokens": int(em[-1][1]) if em else None,
            },
            "timings": timings,
            "metrics_moe": metrics_moe,
            "response_preview": response_preview,
        }
        print(json.dumps(result, indent=2), flush=True)
        path = ROOT / "results" / (args.out or f"memory_{args.mode}.json")
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, text=True)
        out.close()
        err.close()


if __name__ == "__main__":
    main()
