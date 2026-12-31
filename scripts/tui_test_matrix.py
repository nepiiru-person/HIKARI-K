#!/usr/bin/env python3
"""HIKARI-K TUI / OpenAI-compatible API test matrix.

Starts the real sidecar on isolated ports, loads each model/context/vision
configuration through /api/server/start (the same path the TUI uses), records
before/after load resource snapshots and sampler statistics, sends text prompts
(and image prompts for vision-enabled configurations), and writes per-run JSON
plus a summary JSON.

Run:
    .venv\\Scripts\\python.exe scripts\\tui_test_matrix.py
    .venv\\Scripts\\python.exe scripts\\tui_test_matrix.py --out results\\tui_test_2026-12-27
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hikari.tui as tui  # noqa: E402

GUI_PORT = 8787
LLAMA_PORT = 8788
OPENAI_PORT = 8789
GUI = f"http://127.0.0.1:{GUI_PORT}"
LLAMA = f"http://127.0.0.1:{LLAMA_PORT}"
OPENAI = f"http://127.0.0.1:{OPENAI_PORT}"

OUT_DIR = ROOT / "results" / "tui_test_2026-12-27"
ASSET_IMAGE = ROOT / "tests" / "tui_test_image.png"
SCREENSHOT_IMAGE = ROOT / "docs" / "gui.png"

TEXT_PROMPTS = [
    {
        "id": "text_en",
        "prompt": "Describe the three main advantages of running LLMs locally. Answer in three concise bullet points.",
        "max_tokens": 96,
    },
    {
        "id": "text_jp",
        "prompt": "ローカルLLMを8GBのGPUで動かす際の注意点を3つ、簡潔に箇条書きで説明してください。",
        "max_tokens": 96,
    },
    {
        "id": "text_code",
        "prompt": "Write a Python function `fib(n)` that returns the n-th Fibonacci number iteratively. Output only the code.",
        "max_tokens": 96,
    },
]

IMAGE_PROMPTS = [
    {
        "id": "image_shapes",
        "path": ASSET_IMAGE,
        "prompt": "What colors, shapes, and text are visible in this image? Be concise.",
        "max_tokens": 64,
    },
    {
        "id": "image_screenshot",
        "path": SCREENSHOT_IMAGE,
        "prompt": "Briefly describe what this screenshot shows.",
        "max_tokens": 64,
    },
]


def _round(v, n=2):
    try:
        return round(float(v), n)
    except (TypeError, ValueError):
        return v


def gpu_status() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        rows = []
        for line in out:
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 6:
                used, total = int(float(p[2])), int(float(p[3]))
                rows.append({
                    "index": int(p[0]), "name": p[1],
                    "used_mib": used, "total_mib": total,
                    "util_pct": _round(p[4], 0), "temp_c": _round(p[5], 0),
                    "vram_pct": _round(used / total * 100.0 if total else 0.0, 1),
                })
        return rows
    except Exception:  # noqa: BLE001
        return []


def disk_status() -> dict:
    out = {}
    for drive in ("P:\\", "C:\\"):
        try:
            u = shutil.disk_usage(drive)
            out[drive] = {
                "total_gb": _round(u.total / 1e9, 2),
                "used_gb": _round(u.used / 1e9, 2),
                "free_gb": _round(u.free / 1e9, 2),
                "pct": _round(u.used / u.total * 100.0, 1),
            }
        except Exception:  # noqa: BLE001
            out[drive] = {}
    return out


def snapshot() -> dict:
    vm = psutil.virtual_memory()
    # A short blocking CPU sample gives a stable instantaneous value for snapshots.
    try:
        cpu = psutil.cpu_percent(interval=0.25)
    except Exception:  # noqa: BLE001
        cpu = 0.0
    return {
        "timestamp": time.time(),
        "gpus": gpu_status(),
        "ram": {
            "total_gb": _round(vm.total / 1e9, 2),
            "used_gb": _round(vm.used / 1e9, 2),
            "available_gb": _round(vm.available / 1e9, 2),
            "pct": _round(vm.percent, 1),
        },
        "cpu_pct": _round(cpu, 1),
        "disk": disk_status(),
    }


class Sampler(threading.Thread):
    """Background CPU/RAM/GPU sampler for load and request phases."""

    def __init__(self, cpu_interval: float = 0.25, gpu_interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.cpu_interval = cpu_interval
        self.gpu_interval = gpu_interval
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self.samples: list[dict] = []

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        psutil.cpu_percent(None)  # prime
        next_gpu = 0.0
        while not self._stop_event.wait(self.cpu_interval):
            now = time.time()
            vm = psutil.virtual_memory()
            sample = {
                "t": now,
                "cpu_pct": psutil.cpu_percent(None),
                "ram_used_gb": vm.used / 1e9,
                "ram_pct": vm.percent,
            }
            if now >= next_gpu:
                sample["gpus"] = gpu_status()
                next_gpu = now + self.gpu_interval
            with self._lock:
                self.samples.append(sample)

    def summarize(self) -> dict:
        with self._lock:
            samples = list(self.samples)
        if not samples:
            return {"samples": 0}
        cpu = [s["cpu_pct"] for s in samples]
        ram_used = [s["ram_used_gb"] for s in samples]
        ram_pct = [s["ram_pct"] for s in samples]
        gpu_acc: dict[int, dict] = {}
        for s in samples:
            for g in s.get("gpus") or []:
                idx = int(g["index"])
                acc = gpu_acc.setdefault(idx, {"name": g["name"], "vram": [], "util": [], "temp": []})
                acc["vram"].append(g["used_mib"])
                acc["util"].append(float(g["util_pct"]))
                acc["temp"].append(float(g["temp_c"]))
        gpus = []
        for idx in sorted(gpu_acc):
            acc = gpu_acc[idx]
            total = 0
            for s in samples:
                for g in s.get("gpus") or []:
                    if int(g["index"]) == idx:
                        total = g["total_mib"]
            gpus.append({
                "index": idx,
                "vram_used_mib_avg": _round(sum(acc["vram"]) / len(acc["vram"]), 0),
                "vram_used_mib_max": int(max(acc["vram"])),
                "vram_pct_max": _round(max(acc["vram"]) / total * 100.0 if total else 0.0, 1),
                "util_pct_avg": _round(sum(acc["util"]) / len(acc["util"]), 1),
                "util_pct_max": _round(max(acc["util"]), 0),
                "temp_c_max": _round(max(acc["temp"]), 0),
            })
        return {
            "samples": len(samples),
            "duration_s": _round(samples[-1]["t"] - samples[0]["t"], 2),
            "cpu_pct_avg": _round(sum(cpu) / len(cpu), 1),
            "cpu_pct_max": _round(max(cpu), 1),
            "ram_used_gb_avg": _round(sum(ram_used) / len(ram_used), 2),
            "ram_used_gb_max": _round(max(ram_used), 2),
            "ram_pct_avg": _round(sum(ram_pct) / len(ram_pct), 1),
            "ram_pct_max": _round(max(ram_pct), 1),
            "gpus": gpus,
        }


def system_info() -> dict:
    vm = psutil.virtual_memory()
    cpu_name = platform.processor()
    try:
        cpu_name = (subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
            capture_output=True, text=True, timeout=15,
        ).stdout or cpu_name).strip() or cpu_name
    except Exception:  # noqa: BLE001
        pass
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_name,
        "cpu_cores": psutil.cpu_count(logical=False),
        "cpu_threads": psutil.cpu_count(logical=True),
        "ram_total_gb": _round(vm.total / 1e9, 2),
        "gpus": gpu_status(),
        "disk": disk_status(),
    }


def data_url(path: Path) -> str:
    mime = "image/png"
    if path.suffix.lower() in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def wait_healthy(timeout: float, pid: int | None = None) -> tuple[bool, float, str]:
    """Wait until the sidecar reports ready (load + automatic warmup complete)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            r = requests.get(GUI + "/api/status", timeout=2.0)
            if r.status_code == 200:
                st = r.json()
                srv = st.get("server") or {}
                if srv.get("running"):
                    return True, time.perf_counter() - t0, ""
                err = str(srv.get("error") or "")
                if err and not srv.get("starting"):
                    return False, time.perf_counter() - t0, err
        except Exception:  # noqa: BLE001
            pass
        if pid is not None:
            try:
                if not psutil.pid_exists(pid):
                    # Give the sidecar a moment to record the exit error.
                    time.sleep(0.3)
                    err = ""
                    try:
                        st = requests.get(GUI + "/api/status", timeout=5).json()
                        err = str((st.get("server") or {}).get("error") or "")
                    except Exception:  # noqa: BLE001
                        pass
                    return False, time.perf_counter() - t0, err or "server process exited"
            except Exception:  # noqa: BLE001
                pass
        time.sleep(0.1)
    return False, time.perf_counter() - t0, f"load timeout after {timeout:.0f}s"


def stop_server(timeout: float = 30.0) -> None:
    try:
        requests.post(GUI + "/api/server/stop", json={}, timeout=timeout)
    except Exception:  # noqa: BLE001
        pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(LLAMA + "/health", timeout=1.0)
            if r.status_code != 200:
                break
        except Exception:  # noqa: BLE001
            break
        time.sleep(0.25)


def request_chat(model_id: str, messages: list, max_tokens: int, timeout: float) -> dict:
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    try:
        r = requests.post(OPENAI + "/v1/chat/completions", json=payload, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return {"status": 0, "elapsed_s": _round(time.perf_counter() - t0, 2), "error": str(exc)}
    elapsed = time.perf_counter() - t0
    if r.status_code == 400 and "chat_template_kwargs" in r.text:
        payload.pop("chat_template_kwargs", None)
        t0 = time.perf_counter()
        try:
            r = requests.post(OPENAI + "/v1/chat/completions", json=payload, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return {"status": 0, "elapsed_s": _round(time.perf_counter() - t0, 2), "error": str(exc)}
        elapsed = time.perf_counter() - t0
    out = {"status": r.status_code, "elapsed_s": _round(elapsed, 3), "error": ""}
    try:
        data = r.json()
    except Exception:  # noqa: BLE001
        out["error"] = r.text[:300]
        return out
    if r.status_code != 200:
        out["error"] = str(data.get("error", data))[:400]
        return out
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    out.update({
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "prefill_tok_s": _round(timings.get("prompt_per_second"), 2) if timings.get("prompt_per_second") is not None else None,
        "decode_tok_s": _round(timings.get("predicted_per_second"), 2) if timings.get("predicted_per_second") is not None else None,
        "prompt_ms": _round(timings.get("prompt_ms"), 1),
        "predicted_ms": _round(timings.get("predicted_ms"), 1),
        "response_preview": content[:240].replace("\r", ""),
        "has_reasoning_content": bool(msg.get("reasoning_content")),
    })
    if out.get("completion_tokens"):
        out["overall_tok_s"] = _round(out["completion_tokens"] / max(elapsed, 1e-6), 2)
    return out


def model_configs(iq2_loop: int = 3, iq1_loop: int = 2) -> list[dict]:
    q4 = {
        "model_id": "qwen4-35b-a3b", "title": "Qwen4 35B-A3B", "family": "Qwen4",
        "quant": "IQ2_XXS", "loop": iq2_loop, "configurable": "qwen4",
        "contexts": [163840, 131072, 65536, 8192],
        "vision_modes": [False, True],
    }
    q4_iq1 = dict(q4, quant="IQ1_S", loop=iq1_loop)
    q35 = {
        "model_id": "qwen3.5-4b", "title": "Qwen3.5 4B", "family": "Qwen3.5",
        "quant": "Q4_K_M", "configurable": None,
        "contexts": [262144, 131072, 65536, 8192], "vision_modes": [False],
    }
    ornith = {
        "model_id": "ornith-1.5-9b", "title": "Ornith-1.5 9B", "family": "Ornith",
        "quant": "Q4_K_M", "configurable": None,
        "contexts": [163840, 131072, 65536, 8192], "vision_modes": [False],
    }
    gemma12 = {
        "model_id": "gemma4-12b", "title": "Gemma 4 12B QAT", "family": "Gemma",
        "quant": "Q4_0", "configurable": None,
        "contexts": [131072, 65536, 8192], "vision_modes": [False],
    }
    gemma26 = {
        "model_id": "gemma4-26b-a4b", "title": "Gemma 4 26B-A4B QAT", "family": "Gemma",
        "quant": "Q4_0", "configurable": None,
        "contexts": [131072, 65536, 8192], "vision_modes": [False],
    }
    out: list[dict] = []
    for cfg in (q4, q4_iq1, q35, ornith, gemma12, gemma26):
        for ctx in cfg["contexts"]:
            for vision in cfg["vision_modes"]:
                out.append({
                    "model_id": cfg["model_id"], "title": cfg["title"],
                    "family": cfg["family"], "quant": cfg["quant"],
                    "ctx": ctx, "vision": vision, "loop": cfg.get("loop"),
                    "configurable": cfg.get("configurable"),
                })
    return out


def run_id_for(cfg: dict) -> str:
    q = str(cfg["quant"]).replace(" ", "_").replace("/", "_")
    return f"{cfg['family'].lower()}_{cfg['model_id']}_{q}_{cfg['ctx']}_{'vision' if cfg['vision'] else 'text'}"


def load_payload(cfg: dict) -> dict:
    payload: dict = {
        "profile": cfg["model_id"], "ctx": int(cfg["ctx"]),
        "quant": cfg["quant"], "vision": bool(cfg["vision"]),
    }
    if cfg.get("configurable") == "qwen4":
        payload["loop"] = int(cfg.get("loop") or 3)
    return payload


def run_config(cfg: dict, load_timeout: float, request_timeout: float, cooldown: float) -> dict:
    rid = run_id_for(cfg)
    path = OUT_DIR / f"{rid}.json"
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("status") == "ok" or old.get("status") == "error":
                print(f"[skip] {rid} already recorded", flush=True)
                return old
        except Exception:  # noqa: BLE001
            pass
    stop_server()
    time.sleep(cooldown)
    before = snapshot()
    result: dict = {
        "id": rid,
        "model_id": cfg["model_id"], "title": cfg["title"], "family": cfg["family"],
        "quant": cfg["quant"], "ctx": cfg["ctx"], "vision": bool(cfg["vision"]),
        "loop": cfg.get("loop"),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "error", "error": "",
        "before": before,
        "after_load": None, "after_test": None,
        "load_s": None, "load_sampler": None, "test_sampler": None,
        "requests": [], "text_total_s": 0.0, "image_total_s": 0.0, "total_test_s": 0.0,
        "text_decode_tok_s_avg": None, "image_decode_tok_s_avg": None,
        "text_prefill_tok_s_avg": None, "image_prefill_tok_s_avg": None,
    }
    payload = load_payload(cfg)
    print(f"[run] {rid} payload={payload}", flush=True)
    load_sampler = Sampler()
    t0 = time.perf_counter()
    load_sampler.start()
    pid = None
    try:
        r = requests.post(GUI + "/api/server/start", json=payload, timeout=30)
        data = r.json()
        if r.status_code >= 400 or not data.get("ok"):
            result["status"] = "error"
            result["error"] = str(data.get("error") or data)[:600]
            result["load_s"] = _round(time.perf_counter() - t0, 2)
            load_sampler.stop(); load_sampler.join(timeout=2)
            result["load_sampler"] = load_sampler.summarize()
            return result
        pid = data.get("pid")
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = f"start request failed: {exc}"
        load_sampler.stop(); load_sampler.join(timeout=2)
        result["load_sampler"] = load_sampler.summarize()
        return result
    ok, waited, err = wait_healthy(load_timeout, pid)
    load_s = time.perf_counter() - t0
    load_sampler.stop()
    load_sampler.join(timeout=2)
    result["load_s"] = _round(load_s, 2)
    result["load_sampler"] = load_sampler.summarize()
    if not ok:
        result["status"] = "error"
        result["error"] = f"load failed after {waited:.1f}s: {err}"
        try:
            st = requests.get(GUI + "/api/status", timeout=5).json()
            result["server_error_status"] = st.get("server", {}).get("error", "")
        except Exception:  # noqa: BLE001
            pass
        stop_server()
        return result
    after_load = snapshot()
    after_load["load_s"] = result["load_s"]
    after_load["server_info"] = payload
    result["after_load"] = after_load
    print(f"  loaded in {result['load_s']}s", flush=True)

    # Test phase (load excluded from total_test_s / sampler duration accounting).
    test_sampler = Sampler()
    test_sampler.start()
    try:
        for prompt in TEXT_PROMPTS:
            time.sleep(0.2)
            req = request_chat(cfg["model_id"], [{"role": "user", "content": prompt["prompt"]}],
                               prompt["max_tokens"], request_timeout)
            req.update({"kind": "text", "id": prompt["id"], "prompt": prompt["prompt"]})
            result["requests"].append(req)
            print(f"  {prompt['id']}: status={req.get('status')} {req.get('elapsed_s')}s "
                  f"decode={req.get('decode_tok_s')} tok/s {req.get('error') or ''}", flush=True)
        if cfg["vision"]:
            for prompt in IMAGE_PROMPTS:
                time.sleep(0.2)
                content = [
                    {"type": "text", "text": prompt["prompt"]},
                    {"type": "image_url", "image_url": {"url": data_url(prompt["path"])}},
                ]
                req = request_chat(cfg["model_id"], [{"role": "user", "content": content}],
                                   prompt["max_tokens"], request_timeout)
                req.update({"kind": "image", "id": prompt["id"], "prompt": prompt["prompt"],
                            "image": str(prompt["path"].relative_to(ROOT))})
                result["requests"].append(req)
                print(f"  {prompt['id']}: status={req.get('status')} {req.get('elapsed_s')}s "
                      f"decode={req.get('decode_tok_s')} tok/s {req.get('error') or ''}", flush=True)
    finally:
        test_sampler.stop()
        test_sampler.join(timeout=2)
    result["test_sampler"] = test_sampler.summarize()
    try:
        result["after_test"] = snapshot()
    except Exception:  # noqa: BLE001
        result["after_test"] = None
    text_reqs = [r for r in result["requests"] if r.get("kind") == "text" and r.get("status") == 200]
    image_reqs = [r for r in result["requests"] if r.get("kind") == "image" and r.get("status") == 200]
    result["text_total_s"] = _round(sum(r["elapsed_s"] for r in result["requests"] if r.get("kind") == "text"), 2)
    result["image_total_s"] = _round(sum(r["elapsed_s"] for r in result["requests"] if r.get("kind") == "image"), 2)
    result["total_test_s"] = _round(result["text_total_s"] + result["image_total_s"], 2)

    def avg(vals):
        vals = [float(v) for v in vals if v is not None]
        return _round(sum(vals) / len(vals), 2) if vals else None
    result["text_decode_tok_s_avg"] = avg([r.get("decode_tok_s") for r in text_reqs])
    result["image_decode_tok_s_avg"] = avg([r.get("decode_tok_s") for r in image_reqs])
    result["text_prefill_tok_s_avg"] = avg([r.get("prefill_tok_s") for r in text_reqs])
    result["image_prefill_tok_s_avg"] = avg([r.get("prefill_tok_s") for r in image_reqs])
    ok_count = sum(1 for r in result["requests"] if r.get("status") == 200)
    if ok_count == 0 and result["requests"]:
        result["status"] = "error"
        errs = [r.get("error") for r in result["requests"] if r.get("error")]
        result["error"] = "; ".join(errs)[:600] or "all requests failed"
    else:
        result["status"] = "ok"
        failed = [r for r in result["requests"] if r.get("status") != 200]
        if failed:
            result["partial_errors"] = [
                {"id": r.get("id"), "status": r.get("status"), "error": r.get("error")} for r in failed
            ]
    stop_server()
    return result


def write_summary(runs: list[dict], out_dir: Path) -> None:
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system": system_info(),
        "prompts": {
            "text": TEXT_PROMPTS,
            "images": [dict(p, path=str(p["path"].relative_to(ROOT))) for p in IMAGE_PROMPTS],
        },
        "runs": runs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--load-timeout", type=float, default=240.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--only", default="", help="comma-separated run-id substrings")
    ap.add_argument("--iq2-loop", type=int, default=3, help="Qwen4 IQ2_XXS loop value (default 3)")
    ap.add_argument("--iq1-loop", type=int, default=2, help="Qwen4 IQ1_S loop value (default 2)")
    args = ap.parse_args()
    OUT_DIR = Path(args.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configs = model_configs(args.iq2_loop, args.iq1_loop)
    if args.only:
        needles = [x.strip().lower() for x in args.only.split(",") if x.strip()]
        configs = [c for c in configs if any(n in run_id_for(c).lower() for n in needles)]
    client = tui.SidecarClient(GUI_PORT, LLAMA_PORT, OPENAI_PORT)
    if not client.ensure(wait_s=25):
        print("sidecar failed:", client.ensure_error, file=sys.stderr)
        return 1
    runs: list[dict] = []
    try:
        for i, cfg in enumerate(configs, 1):
            print(f"=== [{i}/{len(configs)}] {run_id_for(cfg)} ===", flush=True)
            res = run_config(cfg, args.load_timeout, args.request_timeout, args.cooldown)
            runs.append(res)
            try:
                (OUT_DIR / f"{res['id']}.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                print("  write failed:", exc, flush=True)
            try:
                write_summary(runs, OUT_DIR)
            except Exception as exc:  # noqa: BLE001
                print("  summary write failed:", exc, flush=True)
            print(f"  => {res['status']} load={res.get('load_s')} total_test={res.get('total_test_s')} "
                  f"text_tok/s={res.get('text_decode_tok_s_avg')} "
                  f"image_tok/s={res.get('image_decode_tok_s_avg')} {res.get('error') or ''}", flush=True)
    finally:
        stop_server()
        client.close()
    write_summary(runs, OUT_DIR)
    print("DONE", len(runs), "runs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
