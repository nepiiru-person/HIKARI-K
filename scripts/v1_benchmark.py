#!/usr/bin/env python3
"""v1 re-measurement benchmark for the requested model/context matrix.

Runs the real sidecar on isolated ports, loads each configuration through
/api/server/start (same path as TUI), and records load time, resource snapshots,
and the 5-prompt text/image matrix (same prompts as tui_test_matrix.py).

Raw JSON is written to results/v1_20261229/; Markdown docs/v1/*.md can be
generated afterwards with scripts/v1_render_docs.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))

import requests  # noqa: E402
import tui_test_matrix as matrix  # noqa: E402
import hikari.tui as tui  # noqa: E402

OUT_DIR = ROOT / "results" / "v1_20261229"

# (quant, loop, ctx, vision, id, label)
Q4_QUANTS = [("IQ2_XXS", 1), ("IQ1_S", 2)]
Q4_CTXS = [131072, 163840]


def build_configs() -> list[dict]:
    configs: list[dict] = []
    for quant, loop in Q4_QUANTS:
        for ctx in Q4_CTXS:
            for vision in (False, True):
                ctx_lbl = "131k" if ctx == 131072 else "163840(152k?)"
                configs.append({
                    "group": "Qwen4",
                    "model_id": "qwen4-35b-a3b",
                    "title": "Qwen4 35B-A3B",
                    "family": "qwen4",
                    "quant": quant,
                    "loop": loop,
                    "ctx": ctx,
                    "vision": vision,
                    "configurable": "qwen4",
                    "id": f"qwen4_{quant.lower()}_loop{loop}_ctx{ctx}_{'vision' if vision else 'text'}",
                    "label": f"Qwen4 {quant} loop{loop} {ctx_lbl} Vision {'ON' if vision else 'OFF'}",
                })
    configs.extend([
        {
            "group": "Qwen3.5",
            "model_id": "qwen3.5-4b",
            "title": "Qwen3.5 4B",
            "family": "qwen35",
            "quant": "Q4_K_M",
            "loop": None,
            "ctx": 262144,
            "vision": False,
            "configurable": None,
            "id": "qwen35_4b_ctx262144_text",
            "label": "Qwen3.5 4B Q4_K_M ctx262144",
        },
        {
            "group": "Gemma4-12B",
            "model_id": "gemma4-12b",
            "title": "Gemma4 12B QAT",
            "family": "gemma12",
            "quant": "Q4_0",
            "loop": None,
            "ctx": 65536,
            "vision": False,
            "configurable": None,
            "id": "gemma4_12b_ctx65536_text",
            "label": "Gemma4 12B Q4_0 ctx65536",
        },
        {
            "group": "Gemma4-26B",
            "model_id": "gemma4-26b-a4b",
            "title": "Gemma4 26B-A4B QAT",
            "family": "gemma26",
            "quant": "Q4_0",
            "loop": None,
            "ctx": 131072,
            "vision": False,
            "configurable": None,
            "id": "gemma4_26b_a4b_ctx131072_text",
            "label": "Gemma4 26B-A4B Q4_0 ctx131072",
        },
        {
            "group": "Ornith-1.5-9B",
            "model_id": "ornith-1.5-9b",
            "title": "Ornith-1.5 9B",
            "family": "ornith",
            "quant": "Q4_K_M",
            "loop": None,
            "ctx": 163840,
            "vision": False,
            "configurable": None,
            "id": "ornith_15_9b_ctx163840_text",
            "label": "Ornith-1.5 9B Q4_K_M ctx163840(152k?)",
        },
    ])
    return configs


def load_payload(cfg: dict) -> dict:
    payload: dict = {
        "profile": cfg["model_id"],
        "ctx": int(cfg["ctx"]),
        "quant": cfg["quant"],
        "vision": bool(cfg["vision"]),
    }
    if cfg.get("configurable") == "qwen4":
        payload["loop"] = int(cfg.get("loop") or 1)
    return payload


def _avg(vals):
    vals = [float(v) for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def run_config(cfg: dict, out_dir: Path, args) -> dict:
    rid = cfg["id"]
    path = out_dir / f"{rid}.json"
    result: dict = {
        "id": rid,
        "group": cfg["group"],
        "label": cfg["label"],
        "model_id": cfg["model_id"],
        "title": cfg["title"],
        "family": cfg["family"],
        "quant": cfg["quant"],
        "loop": cfg.get("loop"),
        "ctx": cfg["ctx"],
        "vision": bool(cfg["vision"]),
        "load_payload": load_payload(cfg),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "error",
        "error": "",
        "skipped_reason": "",
        "before": matrix.snapshot(),
        "after_load": None,
        "after_test": None,
        "server_status": None,
        "load_s": None,
        "load_sampler": None,
        "test_sampler": None,
        "requests": [],
        "text_total_s": 0.0,
        "image_total_s": 0.0,
        "total_test_s": 0.0,
        "text_decode_tok_s_avg": None,
        "image_decode_tok_s_avg": None,
        "text_prefill_tok_s_avg": None,
        "image_prefill_tok_s_avg": None,
        "decode_tok_s_avg": None,
        "decode_tok_s_min": None,
        "decode_tok_s_max": None,
        "prefill_tok_s_avg": None,
    }
    payload = result["load_payload"]
    print(f"[run] {rid} payload={payload}", flush=True)
    matrix.stop_server()
    time.sleep(args.cooldown)

    load_sampler = matrix.Sampler()
    t0 = time.perf_counter()
    load_sampler.start()
    pid = None
    try:
        r = requests.post(matrix.GUI + "/api/server/start", json=payload, timeout=30)
        data = r.json()
        if r.status_code >= 400 or not data.get("ok"):
            result["status"] = "skipped"
            result["error"] = str(data.get("error") or data)[:600]
            result["skipped_reason"] = "load failed: " + result["error"]
            result["load_s"] = round(time.perf_counter() - t0, 2)
            load_sampler.stop()
            load_sampler.join(timeout=2)
            result["load_sampler"] = load_sampler.summarize()
            return result
        pid = data.get("pid")
    except Exception as exc:  # noqa: BLE001
        result["status"] = "skipped"
        result["error"] = f"start request failed: {exc}"
        result["skipped_reason"] = "start request failed: " + str(exc)
        load_sampler.stop()
        load_sampler.join(timeout=2)
        result["load_sampler"] = load_sampler.summarize()
        return result

    ok, waited, err = matrix.wait_healthy(args.load_timeout, pid)
    load_s = time.perf_counter() - t0
    load_sampler.stop()
    load_sampler.join(timeout=2)
    result["load_s"] = round(load_s, 2)
    result["load_sampler"] = load_sampler.summarize()
    if not ok:
        result["status"] = "skipped"
        result["error"] = f"load failed after {waited:.1f}s: {err}"
        result["skipped_reason"] = result["error"]
        try:
            st = requests.get(matrix.GUI + "/api/status", timeout=5).json()
            result["server_error_status"] = (st.get("server") or {}).get("error", "")
        except Exception:  # noqa: BLE001
            pass
        matrix.stop_server()
        return result

    try:
        st = requests.get(matrix.GUI + "/api/status", timeout=5).json()
        srv = st.get("server") or {}
        result["server_status"] = {
            "running": srv.get("running"),
            "starting": srv.get("starting"),
            "profile": srv.get("profile"),
            "ctx": srv.get("ctx"),
            "options": srv.get("options") or {},
            "warmup": srv.get("warmup"),
        }
    except Exception:  # noqa: BLE001
        result["server_status"] = None
    after_load = matrix.snapshot()
    after_load["load_s"] = result["load_s"]
    after_load["server_info"] = payload
    result["after_load"] = after_load
    print(f"  loaded in {result['load_s']}s", flush=True)

    test_sampler = matrix.Sampler()
    test_sampler.start()
    skipped_early = ""
    try:
        for prompt in matrix.TEXT_PROMPTS:
            time.sleep(0.2)
            req = matrix.request_chat(
                cfg["model_id"], [{"role": "user", "content": prompt["prompt"]}],
                prompt["max_tokens"], args.request_timeout,
            )
            req.update({"kind": "text", "id": prompt["id"], "prompt": prompt["prompt"]})
            result["requests"].append(req)
            print(f"  {prompt['id']}: status={req.get('status')} {req.get('elapsed_s')}s "
                  f"prefill={req.get('prefill_tok_s')} decode={req.get('decode_tok_s')} "
                  f"{req.get('error') or ''}", flush=True)
            dec = req.get("decode_tok_s")
            if req.get("status") != 200:
                if req.get("status") == 0 and "timed out" in str(req.get("error", "")).lower():
                    skipped_early = f"timeout on {prompt['id']}"
                    break
                continue
            if isinstance(dec, (int, float)) and dec < args.skip_below:
                skipped_early = (
                    f"extremely slow: {prompt['id']} decode {float(dec):.2f} tok/s "
                    f"< {args.skip_below:.2f} tok/s"
                )
                break
        if not skipped_early and cfg["vision"]:
            for prompt in matrix.IMAGE_PROMPTS:
                time.sleep(0.2)
                content = [
                    {"type": "text", "text": prompt["prompt"]},
                    {"type": "image_url", "image_url": {"url": matrix.data_url(prompt["path"])}},
                ]
                req = matrix.request_chat(
                    cfg["model_id"], [{"role": "user", "content": content}],
                    prompt["max_tokens"], args.request_timeout,
                )
                req.update({"kind": "image", "id": prompt["id"], "prompt": prompt["prompt"],
                            "image": str(prompt["image_path"].relative_to(ROOT))
                            if "image_path" in prompt else str(prompt["path"].relative_to(ROOT))})
                result["requests"].append(req)
                print(f"  {prompt['id']}: status={req.get('status')} {req.get('elapsed_s')}s "
                      f"prefill={req.get('prefill_tok_s')} decode={req.get('decode_tok_s')} "
                      f"{req.get('error') or ''}", flush=True)
                dec = req.get("decode_tok_s")
                if req.get("status") != 200:
                    if req.get("status") == 0 and "timed out" in str(req.get("error", "")).lower():
                        skipped_early = f"timeout on {prompt['id']}"
                        break
                    continue
                if isinstance(dec, (int, float)) and dec < args.skip_below:
                    skipped_early = (
                        f"extremely slow: {prompt['id']} decode {float(dec):.2f} tok/s "
                        f"< {args.skip_below:.2f} tok/s"
                    )
                    break
    finally:
        test_sampler.stop()
        test_sampler.join(timeout=2)
    result["test_sampler"] = test_sampler.summarize()
    try:
        result["after_test"] = matrix.snapshot()
    except Exception:  # noqa: BLE001
        result["after_test"] = None
    ok_reqs = [r for r in result["requests"] if r.get("status") == 200]
    text_reqs = [r for r in ok_reqs if r.get("kind") == "text"]
    image_reqs = [r for r in ok_reqs if r.get("kind") == "image"]
    result["text_total_s"] = round(sum(r.get("elapsed_s") or 0 for r in result["requests"]
                                      if r.get("kind") == "text"), 2)
    result["image_total_s"] = round(sum(r.get("elapsed_s") or 0 for r in result["requests"]
                                       if r.get("kind") == "image"), 2)
    result["total_test_s"] = round(result["text_total_s"] + result["image_total_s"], 2)
    result["text_decode_tok_s_avg"] = _avg([r.get("decode_tok_s") for r in text_reqs])
    result["image_decode_tok_s_avg"] = _avg([r.get("decode_tok_s") for r in image_reqs])
    result["text_prefill_tok_s_avg"] = _avg([r.get("prefill_tok_s") for r in text_reqs])
    result["image_prefill_tok_s_avg"] = _avg([r.get("prefill_tok_s") for r in image_reqs])
    decs = [r.get("decode_tok_s") for r in ok_reqs if isinstance(r.get("decode_tok_s"), (int, float))]
    prefs = [r.get("prefill_tok_s") for r in ok_reqs if isinstance(r.get("prefill_tok_s"), (int, float))]
    if decs:
        result["decode_tok_s_avg"] = round(sum(decs) / len(decs), 2)
        result["decode_tok_s_min"] = round(min(decs), 2)
        result["decode_tok_s_max"] = round(max(decs), 2)
    if prefs:
        result["prefill_tok_s_avg"] = round(sum(prefs) / len(prefs), 2)

    if skipped_early:
        result["status"] = "skipped"
        result["skipped_reason"] = skipped_early
        result["error"] = skipped_early
    elif not ok_reqs:
        result["status"] = "error"
        errs = [r.get("error") for r in result["requests"] if r.get("error")]
        result["error"] = "; ".join(str(e) for e in errs)[:600] or "all requests failed"
    else:
        result["status"] = "ok"
        failed = [r for r in result["requests"] if r.get("status") != 200]
        if failed:
            result["partial_errors"] = [
                {"id": r.get("id"), "status": r.get("status"), "error": r.get("error")}
                for r in failed
            ]
    matrix.stop_server()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--only", default="", help="comma-separated id substrings")
    ap.add_argument("--load-timeout", type=float, default=240.0)
    ap.add_argument("--request-timeout", type=float, default=180.0)
    ap.add_argument("--cooldown", type=float, default=3.0)
    ap.add_argument("--skip-below", type=float, default=2.0,
                    help="skip remaining prompts when first decode tok/s is below this")
    ap.add_argument("--force", action="store_true", help="re-run even if a result JSON exists")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = build_configs()
    if args.only:
        needles = [x.strip().lower() for x in args.only.split(",") if x.strip()]
        configs = [c for c in configs if any(n in c["id"].lower() for n in needles)]
    client = tui.SidecarClient(matrix.GUI_PORT, matrix.LLAMA_PORT, matrix.OPENAI_PORT)
    if not client.ensure(wait_s=25):
        print("sidecar failed:", client.ensure_error, file=sys.stderr)
        return 1
    try:
        for i, cfg in enumerate(configs, 1):
            path = out_dir / f"{cfg['id']}.json"
            if path.exists() and not args.force:
                try:
                    old = json.loads(path.read_text(encoding="utf-8"))
                    if old.get("status") in ("ok", "skipped", "error"):
                        print(f"[skip-existing] {cfg['id']} {old.get('status')}", flush=True)
                        continue
                except Exception:  # noqa: BLE001
                    pass
            print(f"=== [{i}/{len(configs)}] {cfg['label']} ===", flush=True)
            res = run_config(cfg, out_dir, args)
            path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  => {res['status']} load={res.get('load_s')} "
                  f"text={res.get('text_decode_tok_s_avg')} image={res.get('image_decode_tok_s_avg')} "
                  f"{res.get('skipped_reason') or res.get('error') or ''}", flush=True)
    finally:
        matrix.stop_server()
        client.close()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
