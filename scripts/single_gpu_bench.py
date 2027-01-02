#!/usr/bin/env python3
"""Single-GPU Qwen4 Vision candidate benchmark (local only).

Uses HIKARI-K's ServerManager + named tuning launch path on an isolated port,
measures whole-system RAM / process RSS / nvidia-smi GPU usage at high cadence,
and runs the 5-prompt v1 matrix (3 text + 2 image).

Candidate file format:
[
  {"id": "name", "ctx": 65536, "config": {...}, "note": "..."},
  ...
]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import psutil  # noqa: E402
import requests  # noqa: E402

import hikari.gui as gui  # noqa: E402
import hikari.tuning as tuning  # noqa: E402
import tui_test_matrix as matrix  # noqa: E402

PORT = 8799
BASE = f"http://127.0.0.1:{PORT}"
MODEL_ID = "qwen4-35b-a3b"
QUANT = "IQ2_XXS"


def r2(v, n=2):
    try:
        return round(float(v), n)
    except (TypeError, ValueError):
        return v


def gpu_status() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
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
                    "util_pct": r2(p[4], 0), "temp_c": r2(p[5], 0),
                })
        return rows
    except Exception:  # noqa: BLE001
        return []


def snapshot() -> dict:
    vm = psutil.virtual_memory()
    return {
        "timestamp": time.time(),
        "gpus": gpu_status(),
        "ram": {
            "total_gb": r2(vm.total / 1e9),
            "used_gb": r2(vm.used / 1e9),
            "available_gb": r2(vm.available / 1e9),
            "pct": r2(vm.percent, 1),
        },
    }


class RamSampler(threading.Thread):
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.phase = "load"
        self.pid = None
        self.peaks = {
            "load_sys_used_gb_max": 0.0,
            "test_sys_used_gb_max": 0.0,
            "load_rss_gb_max": 0.0,
            "test_rss_gb_max": 0.0,
            "sys_used_gb_max": 0.0,
            "min_avail_gb": 99.0,
            "rss_gb_max": 0.0,
            "samples": 0,
        }

    def set_phase(self, phase: str) -> None:
        with self.lock:
            self.phase = phase

    def run(self) -> None:
        while not self.stop_event.wait(self.interval):
            try:
                vm = psutil.virtual_memory()
                used = vm.used / 1e9
                avail = vm.available / 1e9
                rss = 0.0
                if self.pid:
                    try:
                        rss = psutil.Process(self.pid).memory_info().rss / 1e9
                    except Exception:  # noqa: BLE001
                        rss = 0.0
                with self.lock:
                    phase = self.phase
                    pk = self.peaks
                    pk["samples"] += 1
                    pk["sys_used_gb_max"] = max(pk["sys_used_gb_max"], used)
                    pk["min_avail_gb"] = min(pk["min_avail_gb"], avail)
                    pk["rss_gb_max"] = max(pk["rss_gb_max"], rss)
                    if phase == "load":
                        pk["load_sys_used_gb_max"] = max(pk["load_sys_used_gb_max"], used)
                        pk["load_rss_gb_max"] = max(pk["load_rss_gb_max"], rss)
                    else:
                        pk["test_sys_used_gb_max"] = max(pk["test_sys_used_gb_max"], used)
                        pk["test_rss_gb_max"] = max(pk["test_rss_gb_max"], rss)
            except Exception:  # noqa: BLE001
                pass

    def summarize(self) -> dict:
        with self.lock:
            pk = dict(self.peaks)
            for key in list(pk):
                if isinstance(pk[key], float):
                    pk[key] = round(pk[key], 2)
            return pk


class GpuSampler(threading.Thread):
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.phase = "load"
        self.gpus: dict[int, dict] = {}
        self.samples = 0

    def set_phase(self, phase: str) -> None:
        with self.lock:
            self.phase = phase

    def run(self) -> None:
        while not self.stop_event.wait(self.interval):
            rows = gpu_status()
            if not rows:
                continue
            with self.lock:
                phase = self.phase
                self.samples += 1
                for g in rows:
                    idx = int(g["index"])
                    acc = self.gpus.setdefault(idx, {
                        "name": g["name"], "total_mib": g["total_mib"],
                        "used_mib_max": 0, "load_used_mib_max": 0,
                        "test_used_mib_max": 0, "util_pct_max": 0.0,
                    })
                    used = int(g["used_mib"])
                    acc["used_mib_max"] = max(acc["used_mib_max"], used)
                    if phase == "load":
                        acc["load_used_mib_max"] = max(acc["load_used_mib_max"], used)
                    else:
                        acc["test_used_mib_max"] = max(acc["test_used_mib_max"], used)
                    acc["util_pct_max"] = max(acc["util_pct_max"], float(g["util_pct"] or 0))

    def summarize(self) -> dict:
        with self.lock:
            rows = []
            for idx in sorted(self.gpus):
                acc = dict(self.gpus[idx])
                acc["index"] = idx
                acc["util_pct_max"] = round(acc["util_pct_max"], 0)
                rows.append(acc)
            return {"samples": self.samples, "gpus": rows}


def request_chat(messages: list, max_tokens: int, timeout: float) -> dict:
    url = f"{BASE}/v1/chat/completions"
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    try:
        r = requests.post(url, json=payload, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return {"status": 0, "elapsed_s": r2(time.perf_counter() - t0, 3), "error": str(exc)}
    elapsed = time.perf_counter() - t0
    if r.status_code == 400 and "chat_template_kwargs" in r.text:
        payload.pop("chat_template_kwargs", None)
        t0 = time.perf_counter()
        try:
            r = requests.post(url, json=payload, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return {"status": 0, "elapsed_s": r2(time.perf_counter() - t0, 3), "error": str(exc)}
        elapsed = time.perf_counter() - t0
    out = {"status": r.status_code, "elapsed_s": r2(elapsed, 3), "error": ""}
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
    reasoning = msg.get("reasoning_content") or ""
    out.update({
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "prefill_tok_s": r2(timings.get("prompt_per_second")) if timings.get("prompt_per_second") is not None else None,
        "decode_tok_s": r2(timings.get("predicted_per_second")) if timings.get("predicted_per_second") is not None else None,
        "prompt_ms": r2(timings.get("prompt_ms"), 1),
        "predicted_ms": r2(timings.get("predicted_ms"), 1),
        "response_preview": content[:240].replace("\r", ""),
        "reasoning_preview": reasoning[:160].replace("\r", ""),
        "has_reasoning_content": bool(reasoning),
        "timings": timings,
    })
    if out.get("completion_tokens"):
        out["overall_tok_s"] = r2(out["completion_tokens"] / max(elapsed, 1e-6))
    return out


def avg(vals):
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 2) if vals else None


def wait_ready(mgr, timeout: float) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            if mgr.healthy():
                return True, time.perf_counter() - t0, ""
        except Exception:  # noqa: BLE001
            pass
        if mgr.proc is None or mgr.proc.poll() is not None:
            time.sleep(0.3)
            return False, time.perf_counter() - t0, mgr.error or "server process exited"
        time.sleep(0.15)
    return False, time.perf_counter() - t0, f"load timeout after {timeout:.0f}s"


def log_tail(n=30) -> str:
    try:
        p = ROOT / "logs" / "gui_server.err.log"
        return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except Exception:  # noqa: BLE001
        return ""


def target_for(ctx: int) -> dict:
    key = f"{MODEL_ID}|{QUANT}|loop1|vision-on|ctx{ctx}"
    target = tuning.target_from_key(key, kind="qwen4")
    target["title"] = f"probe {ctx}"
    return target


def trim_self() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        import gc
        gc.collect()
        psapi = ctypes.windll.psapi
        k32 = ctypes.windll.kernel32
        psapi.EmptyWorkingSet(k32.GetCurrentProcess())
    except Exception:  # noqa: BLE001
        pass


def free_mem_trim() -> None:
    if os.name != "nt":
        return
    import ctypes
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.OpenProcess.restype = ctypes.c_void_p
    psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    psapi.EmptyWorkingSet.restype = ctypes.c_int
    names = {
        "explorer.exe", "searchapp.exe", "searchindexer.exe",
        "textinputhost.exe", "startmenuexperiencehost.exe",
        "shellexperiencehost.exe", "backgroundtaskhost.exe",
        "node.exe", "opencode.exe", "remoting_network.exe",
        "remoting_desktop.exe", "msedgewebview2.exe",
        "backgrounddownload.exe", "msmpeng.exe",
    }
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name"]):
        try:
            if p.info["pid"] == me or (p.info["name"] or "").lower() not in names:
                continue
            h = k32.OpenProcess(0x1F0FFF, False, p.info["pid"])
            if h:
                psapi.EmptyWorkingSet(h)
                k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            pass
    trim_self()


def prewarm_model(model_file: Path) -> float:
    t0 = time.perf_counter()
    total = 0
    with open(model_file, "rb", buffering=0) as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            total += len(b)
    dt = round(time.perf_counter() - t0, 2)
    print(f"  prewarm {total/1e9:.2f} GB in {dt}s", flush=True)
    return dt


def run_candidate(cand: dict, out_dir: Path, args) -> dict:
    cid = str(cand["id"])
    ctx = int(cand["ctx"])
    cfg = cand["config"]
    path = out_dir / f"{cid}.json"
    if args.prewarm:
        prewarm_model(ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ2_XXS" /
                      "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    if args.free_mem:
        free_mem_trim()
        time.sleep(0.3)
    if args.trim_self:
        trim_self()
        time.sleep(0.5)
    result = {
        "id": cid, "ctx": ctx, "vision": True, "quant": QUANT, "loop": 1,
        "note": cand.get("note", ""), "config": cfg,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "error", "error": "",
        "before": snapshot(),
        "after_load": None, "after_test": None,
        "load_s": None, "server_start": None,
        "ram_sampler": None, "gpu_sampler": None,
        "requests": [],
        "text_total_s": 0.0, "image_total_s": 0.0, "total_test_s": 0.0,
        "text_decode_tok_s_avg": None, "image_decode_tok_s_avg": None,
        "text_prefill_tok_s_avg": None, "image_prefill_tok_s_avg": None,
        "decode_tok_s_avg": None, "decode_tok_s_min": None, "decode_tok_s_max": None,
        "prefill_tok_s_avg": None,
        "vram0_peak_total_mib": None, "vram0_baseline_mib": None,
        "vram0_model_delta_mib": None, "sys_ram_peak_gb": None, "rss_peak_gb": None,
    }
    before_gpu0 = next((g for g in result["before"]["gpus"] if g["index"] == 0), None)
    base_gpu0 = int(before_gpu0["used_mib"]) if before_gpu0 else 0
    result["vram0_baseline_mib"] = base_gpu0

    tuning_path = out_dir / f"_probe_tuning_{cid}.json"
    for p in (tuning_path, Path(str(tuning_path) + ".bak")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    os.environ["HIKARI_TUNING_JSON"] = str(tuning_path)
    tuning.save_named_tuning(
        "probe", target_for(ctx), cfg, {}, mode="probe", job_id="probe",
        hardware=tuning.detect_hardware(),
    )

    mgr = gui.ServerManager(PORT)
    ram = RamSampler()
    gpu = GpuSampler()
    print(f"=== {cid} ctx={ctx} config={json.dumps(cfg, ensure_ascii=False)} ===", flush=True)
    try:
        t0 = time.perf_counter()
        res = mgr.start(
            gui.QWEN4_FAMILY_NAME, ctx, quant=QUANT, vision=True, loop=1,
            tuning_name="probe",
        )
        result["server_start"] = {k: res.get(k) for k in (
            "ok", "error", "pid", "profile", "ctx", "quant", "vision", "loop",
            "cache_mib", "batch", "ubatch", "threads", "device", "mmproj_device",
            "trim_mode", "trim_above_mb", "warmup", "tuning_source", "tuning_name",
        )}
        if not res.get("ok"):
            result["error"] = str(res.get("error") or "start failed")
            return result
        ram.pid = res.get("pid")
        ram.start()
        gpu.start()
        ok, waited, err = wait_ready(mgr, args.load_timeout)
        load_s = round(time.perf_counter() - t0, 2)
        result["load_s"] = load_s
        if not ok:
            result["error"] = err
            result["log_tail"] = log_tail()
            return result
        time.sleep(0.4)
        result["after_load"] = snapshot()
        result["after_load"]["process_rss_gb"] = round(
            psutil.Process(res["pid"]).memory_info().rss / 1e9, 2
        ) if psutil.pid_exists(res["pid"]) else None
        try:
            result["after_load"]["warmup"] = mgr._warmup_snapshot()
        except Exception:  # noqa: BLE001
            pass
        print(f"  loaded {load_s}s gpu={[(g['index'], g['used_mib']) for g in result['after_load']['gpus']]} "
              f"ram={result['after_load']['ram']['used_gb']} rss={result['after_load']['process_rss_gb']}", flush=True)

        ram.set_phase("test")
        gpu.set_phase("test")
        srv_proc = None
        if res.get("pid") and psutil.pid_exists(res["pid"]):
            srv_proc = psutil.Process(res["pid"])
        run_text = args.prompt_set in ("full", "text")
        run_images = args.prompt_set in ("full", "images")

        def do_request(messages, max_tokens):
            c0 = None
            io0 = None
            try:
                io0 = (psutil.disk_io_counters().read_bytes if psutil.disk_io_counters() else 0,
                       psutil.Process(os.getpid()).io_counters().read_bytes)
            except Exception:  # noqa: BLE001
                io0 = None
            if srv_proc is not None:
                try:
                    t = srv_proc.cpu_times()
                    c0 = (t.user + t.system, srv_proc.num_threads(),
                          srv_proc.io_counters().read_bytes)
                except Exception:  # noqa: BLE001
                    c0 = None
            r = request_chat(messages, max_tokens, args.request_timeout)
            if c0 is not None:
                try:
                    t = srv_proc.cpu_times()
                    r["server_cpu_s"] = round(t.user + t.system - c0[0], 2)
                    r["server_threads"] = c0[1]
                    r["server_read_mb"] = round((srv_proc.io_counters().read_bytes - c0[2]) / 1048576, 1)
                except Exception:  # noqa: BLE001
                    pass
            if io0 is not None:
                try:
                    d1 = psutil.disk_io_counters()
                    r["disk_read_mb"] = round(((d1.read_bytes if d1 else 0) - io0[0]) / 1048576, 1)
                except Exception:  # noqa: BLE001
                    pass
            return r

        for prompt in (matrix.TEXT_PROMPTS if run_text else []):
            time.sleep(0.2)
            req = do_request([{"role": "user", "content": prompt["prompt"]}],
                             prompt["max_tokens"])
            req.update({"kind": "text", "id": prompt["id"], "prompt": prompt["prompt"]})
            result["requests"].append(req)
            print(f"  {prompt['id']}: status={req.get('status')} {req.get('elapsed_s')}s "
                  f"prefill={req.get('prefill_tok_s')} decode={req.get('decode_tok_s')} "
                  f"{req.get('error') or ''}", flush=True)
            if req.get("status") != 200:
                try:
                    if mgr.proc is None or mgr.proc.poll() is not None:
                        result["error"] = "server exited during prompt " + prompt["id"]
                        result["log_tail"] = log_tail()
                        break
                except Exception:  # noqa: BLE001
                    pass
        if not result["error"]:
            for prompt in (matrix.IMAGE_PROMPTS if run_images else []):
                time.sleep(0.2)
                content = [
                    {"type": "text", "text": prompt["prompt"]},
                    {"type": "image_url", "image_url": {"url": matrix.data_url(prompt["path"])}},
                ]
                req = do_request([{"role": "user", "content": content}],
                                 prompt["max_tokens"])
                req.update({"kind": "image", "id": prompt["id"], "prompt": prompt["prompt"],
                            "image": str(prompt["path"].relative_to(ROOT))})
                result["requests"].append(req)
                print(f"  {prompt['id']}: status={req.get('status')} {req.get('elapsed_s')}s "
                      f"prefill={req.get('prefill_tok_s')} decode={req.get('decode_tok_s')} "
                      f"{req.get('error') or ''}", flush=True)
                if req.get("status") != 200:
                    try:
                        if mgr.proc is None or mgr.proc.poll() is not None:
                            result["error"] = "server exited during prompt " + prompt["id"]
                            result["log_tail"] = log_tail()
                            break
                    except Exception:  # noqa: BLE001
                        pass
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["log_tail"] = log_tail()
    finally:
        try:
            if ram.is_alive():
                ram.stop_event.set()
                ram.join(timeout=2)
            if gpu.is_alive():
                gpu.stop_event.set()
                gpu.join(timeout=3)
        except Exception:  # noqa: BLE001
            pass
        try:
            result["after_test"] = snapshot()
        except Exception:  # noqa: BLE001
            result["after_test"] = None
        try:
            mgr.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            import shutil
            log_src = ROOT / "logs" / "gui_server.err.log"
            if log_src.exists():
                shutil.copyfile(log_src, out_dir / f"{cid}.err.log")
                txt = log_src.read_text(encoding="utf-8", errors="replace")
                result["log_flags"] = [
                    ln.strip() for ln in txt.splitlines()
                    if any(k in ln.lower() for k in (
                        "moe cache", "cannot map", "failed to map", "device lookup",
                        "in-graph", "cpu expert pool", "kv-resident", "moe cache v2",
                        "layer-major", "offload", "loaded multimodal",
                    ))
                ]
        except Exception:  # noqa: BLE001
            pass
        # remove temp probe store
        for p in (tuning_path, Path(str(tuning_path) + ".bak")):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        time.sleep(args.cooldown)

    result["ram_sampler"] = ram.summarize()
    result["gpu_sampler"] = gpu.summarize()
    reqs = result["requests"]
    ok_reqs = [r for r in reqs if r.get("status") == 200]
    text_reqs = [r for r in ok_reqs if r.get("kind") == "text"]
    image_reqs = [r for r in ok_reqs if r.get("kind") == "image"]
    result["text_total_s"] = round(sum(r.get("elapsed_s") or 0 for r in reqs if r.get("kind") == "text"), 2)
    result["image_total_s"] = round(sum(r.get("elapsed_s") or 0 for r in reqs if r.get("kind") == "image"), 2)
    result["total_test_s"] = round(result["text_total_s"] + result["image_total_s"], 2)
    result["text_decode_tok_s_avg"] = avg([r.get("decode_tok_s") for r in text_reqs])
    result["image_decode_tok_s_avg"] = avg([r.get("decode_tok_s") for r in image_reqs])
    result["text_prefill_tok_s_avg"] = avg([r.get("prefill_tok_s") for r in text_reqs])
    result["image_prefill_tok_s_avg"] = avg([r.get("prefill_tok_s") for r in image_reqs])
    decs = [r.get("decode_tok_s") for r in ok_reqs if isinstance(r.get("decode_tok_s"), (int, float))]
    prefs = [r.get("prefill_tok_s") for r in ok_reqs if isinstance(r.get("prefill_tok_s"), (int, float))]
    if decs:
        result["decode_tok_s_avg"] = round(sum(decs) / len(decs), 2)
        result["decode_tok_s_min"] = round(min(decs), 2)
        result["decode_tok_s_max"] = round(max(decs), 2)
    if prefs:
        result["prefill_tok_s_avg"] = round(sum(prefs) / len(prefs), 2)
    hits = sum((r.get("timings") or {}).get("moe_cache_hits") or 0 for r in ok_reqs)
    misses = sum((r.get("timings") or {}).get("moe_cache_misses") or 0 for r in ok_reqs)
    result["moe_hits"] = hits
    result["moe_misses"] = misses
    result["moe_hit_pct"] = round(100.0 * hits / (hits + misses), 2) if hits + misses else None
    cpus = [r.get("server_cpu_s") for r in ok_reqs if isinstance(r.get("server_cpu_s"), (int, float))]
    result["server_cpu_s_avg"] = avg(cpus)
    draft_n = sum((r.get("timings") or {}).get("draft_n") or 0 for r in ok_reqs)
    draft_a = sum((r.get("timings") or {}).get("draft_n_accepted") or 0 for r in ok_reqs)
    result["draft_n"] = draft_n
    result["draft_accepted"] = draft_a
    result["draft_accept_pct"] = round(100.0 * draft_a / draft_n, 2) if draft_n else None
    if not result["error"] and len(ok_reqs) == (len(matrix.TEXT_PROMPTS) if run_text else 0) + (len(matrix.IMAGE_PROMPTS) if run_images else 0):
        result["status"] = "ok"
    elif not result["error"]:
        result["error"] = "not all prompts succeeded"
    # Peaks
    gpu_rows = (result.get("gpu_sampler") or {}).get("gpus") or []
    gpu0 = next((g for g in gpu_rows if g["index"] == 0), None)
    if gpu0:
        result["vram0_peak_total_mib"] = gpu0["used_mib_max"]
        result["vram0_model_delta_mib"] = gpu0["used_mib_max"] - base_gpu0
    ram_pk = result.get("ram_sampler") or {}
    if ram_pk.get("sys_used_gb_max"):
        result["sys_ram_peak_gb"] = ram_pk["sys_used_gb_max"]
        result["rss_peak_gb"] = ram_pk["rss_gb_max"]
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--load-timeout", type=float, default=300.0)
    ap.add_argument("--request-timeout", type=float, default=300.0)
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--prompt-set", choices=("full", "text", "images"), default="full")
    ap.add_argument("--prewarm", action="store_true")
    ap.add_argument("--trim-self", action="store_true")
    ap.add_argument("--free-mem", action="store_true")
    ap.add_argument("--quant", default="IQ2_XXS")
    args = ap.parse_args()
    global QUANT
    QUANT = args.quant
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    if args.only:
        needles = [x.strip().lower() for x in args.only.split(",") if x.strip()]
        cands = [c for c in cands if any(n in c["id"].lower() for n in needles)]
    print(f"candidates: {len(cands)}", flush=True)
    for i, cand in enumerate(cands, 1):
        print(f"--- [{i}/{len(cands)}] {cand['id']} ---", flush=True)
        res = run_candidate(cand, out_dir, args)
        summary = {
            "id": res["id"], "ctx": res["ctx"], "status": res["status"],
            "load_s": res.get("load_s"),
            "decode_avg": res.get("decode_tok_s_avg"),
            "decode_min": res.get("decode_tok_s_min"),
            "decode_max": res.get("decode_tok_s_max"),
            "text_decode": res.get("text_decode_tok_s_avg"),
            "image_decode": res.get("image_decode_tok_s_avg"),
            "prefill_avg": res.get("prefill_tok_s_avg"),
            "gpu0_peak_mib": res.get("vram0_peak_total_mib"),
            "gpu0_model_delta_mib": res.get("vram0_model_delta_mib"),
            "sys_ram_peak_gb": res.get("sys_ram_peak_gb"),
            "rss_peak_gb": res.get("rss_peak_gb"),
            "error": res.get("error", ""),
        }
        print("RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
