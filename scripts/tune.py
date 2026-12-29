#!/usr/bin/env python3
"""HIKARI-K local tuning CLI (tuning.json + automatic candidate search).

Examples:
  .venv\\Scripts\\python.exe scripts\\tune.py list
  .venv\\Scripts\\python.exe scripts\\tune.py show --preset 1
  .venv\\Scripts\\python.exe scripts\\tune.py start --preset 1 --mode light
  .venv\\Scripts\\python.exe scripts\\tune.py start --preset 1 --mode medium
  .venv\\Scripts\\python.exe scripts\\tune.py start --preset 1 --mode full
  .venv\\Scripts\\python.exe scripts\\tune.py start --preset 1 --mode medium --search-variants
  .venv\\Scripts\\python.exe scripts\\tune.py manual --preset 1 --set cache_mib=4608 --set ubatch=2048
  .venv\\Scripts\\python.exe scripts\\tune.py manual --preset 1 --config manual.json
  .venv\\Scripts\\python.exe scripts\\tune.py reset --preset 1 --which manual
  .venv\\Scripts\\python.exe scripts\\tune.py last

The CLI works directly on the local ``tuning.json`` store (override with
``HIKARI_TUNING_JSON``).  Pass ``--api http://127.0.0.1:8770`` to drive a
running sidecar instead, which also supports stopping a loaded model after
confirmation when starting a tuning job.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402

from hikari import tuning, tuner  # noqa: E402
from hikari.config import LLAMA_PORT, OPENAI_PORT  # noqa: E402


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _selectors(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--preset", default="", help="preset number from `list` (1-based) or preset key/title")
    ap.add_argument("--key", default="", help="exact tuning profile key")
    ap.add_argument("--model", default="", help="model id / profile name")
    ap.add_argument("--quant", default="", help="quantization label (for example IQ2_XXS)")
    ap.add_argument("--loop", type=int, default=None, choices=(1, 2, 3), help="loop passes (Qwen4)")
    ap.add_argument("--vision", choices=("on", "off"), default=None, help="vision on/off")
    ap.add_argument("--ctx", type=int, default=None, help="context size")


def _resolve_preset(args: argparse.Namespace, presets: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = str(getattr(args, "preset", "") or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        idx = int(raw)
        if 1 <= idx <= len(presets):
            return deepcopy(presets[idx - 1])
        raise ValueError(f"preset number {idx} out of range (1..{len(presets)})")
    for p in presets:
        if raw in (str(p.get("key") or ""), str(p.get("title") or "")):
            return deepcopy(p)
    matches = [
        p for p in presets
        if raw.lower() in str(p.get("key") or "").lower()
        or raw.lower() in str(p.get("title") or "").lower()
    ]
    if len(matches) == 1:
        return deepcopy(matches[0])
    if len(matches) > 1:
        raise ValueError(f"preset {raw!r} is ambiguous; use --preset N or --key")
    raise ValueError(f"unknown preset: {raw}")


def build_target(args: argparse.Namespace, *, required: bool = True) -> dict[str, Any] | None:
    """Build a canonical tuning target from CLI selector flags."""
    presets = tuner.scoped_presets()
    preset = _resolve_preset(args, presets)
    if preset is not None:
        return preset
    key = str(getattr(args, "key", "") or "").strip()
    if key:
        parsed = tuning.parse_key(key)
        if parsed is None:
            raise ValueError(f"invalid tuning profile key: {key}")
        # Preserve the exact key even when the parsed target needs model metadata.
        target = tuner.resolve_target(parsed)
        target["key"] = key
        return target
    model = str(getattr(args, "model", "") or "").strip()
    if model:
        raw: dict[str, Any] = {"model_id": model}
        if getattr(args, "quant", ""):
            raw["quant"] = args.quant
        if getattr(args, "loop", None) is not None:
            raw["loop"] = args.loop
        vision = getattr(args, "vision", None)
        if vision is not None:
            raw["vision"] = vision == "on"
        if getattr(args, "ctx", None) is not None:
            raw["ctx"] = args.ctx
        return tuner.resolve_target(raw)
    if not required:
        return None
    lines = ["target is required: pass --preset N, --key KEY, or --model ID"]
    for i, p in enumerate(presets, 1):
        lines.append(f"  {i}. {p.get('title') or p.get('key')}  [{p.get('key')}]")
    raise ValueError("\n".join(lines))


def _kind_by_key(presets: list[dict[str, Any]]) -> dict[str, str]:
    kinds = {str(p.get("key") or ""): str(p.get("kind") or "qwen4") for p in presets}
    try:
        store = tuning.load_store()
    except Exception:  # noqa: BLE001
        store = {}
    for key, entry in (store.get("profiles") or {}).items():
        if key in kinds or not isinstance(entry, dict):
            continue
        target = entry.get("target") if isinstance(entry.get("target"), dict) else {}
        kind = str(target.get("kind") or "")
        if not kind:
            parsed = tuning.parse_key(key) or {}
            kind = "qwen4" if "qwen4" in str(parsed.get("model_id") or "") else "standard"
        kinds[key] = kind
    return kinds


def _entries(hw: dict[str, Any], presets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    store = tuning.load_store()
    keys = set((store.get("profiles") or {}).keys()) | {str(p.get("key") or "") for p in presets}
    keys.discard("")
    entries = tuning.list_entries_with_status(
        sorted(keys), kind_by_key=_kind_by_key(presets), hardware=hw,
    )
    for p in presets:
        key = str(p.get("key") or "")
        if key and key not in entries:
            resolved = tuning.resolve_active_profile(
                key, str(p.get("kind") or "qwen4"), hardware=hw,
            )
            entries[key] = {
                "key": key, "target": dict(p), "auto": None, "manual": None,
                "active_source": resolved["source"], "auto_ok": False,
                "manual_ok": False, "manual_errors": [],
                "warnings": list(resolved.get("warnings") or []),
            }
        elif key in entries and not entries[key].get("target"):
            entries[key]["target"] = dict(p)
    return entries


def _source_label(source: str) -> str:
    return {"manual": "manual", "auto": "auto", "baseline": "baseline"}.get(source, source or "baseline")


def _metric_brief(metrics: Any) -> str:
    if not isinstance(metrics, dict):
        return ""
    avg = metrics.get("decode_tok_s_avg")
    mn = metrics.get("decode_tok_s_min")
    if isinstance(avg, (int, float)):
        tail = f" (min {float(mn):.2f})" if isinstance(mn, (int, float)) else ""
        return f"{float(avg):.2f} tok/s{tail}"
    return ""


def _hardware_line(hw: dict[str, Any]) -> str:
    parts = [
        f"fp {hw.get('fingerprint') or '-'}",
        f"{hw.get('cpu_threads', '?')} threads",
        f"{hw.get('ram_total_gb', '?')} GB RAM",
    ]
    for g in hw.get("gpus") or []:
        parts.append(f"{g.get('name', 'GPU')} ({g.get('vram_total_mib', '?')} MiB)")
    return " · ".join(parts)


def _load_last_run() -> dict[str, Any] | None:
    path = tuner.logs_root() / "last_run.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _api_url(args: argparse.Namespace) -> str:
    raw = str(getattr(args, "api", "") or "").strip().rstrip("/")
    return raw


def _print_job_summary(job: dict[str, Any]) -> None:
    print(f"state     : {job.get('state')}")
    if job.get("mode"):
        print(f"mode      : {job.get('mode')}")
    title = job.get("title") or (job.get("target") or {}).get("title") or job.get("key") or ""
    if title:
        print(f"target    : {title}")
    if job.get("key"):
        print(f"key       : {job.get('key')}")
    if job.get("search_variants") and isinstance(job.get("best_target"), dict):
        bt = job["best_target"]
        print(f"best target: {bt.get('quant') or '-'} / ctx{bt.get('ctx') or '-'} ({job.get('best_key') or bt.get('key') or '-'})")
    if job.get("message"):
        print(f"message   : {job.get('message')}")
    best = job.get("best") if isinstance(job.get("best"), dict) else None
    if best:
        metrics = best.get("metrics") or {}
        print(f"best      : #{best.get('index')} {_metric_brief(metrics)}")
        print("config    : " + json.dumps(best.get("config") or {}, ensure_ascii=False))
    if job.get("saved") is not None:
        print(f"saved     : {'yes' if job.get('saved') else 'no'}")
    if job.get("log_dir"):
        print(f"log_dir   : {job.get('log_dir')}")
    if job.get("error"):
        print(f"error     : {job.get('error')}")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_list(args: argparse.Namespace) -> int:
    hw = tuning.detect_hardware()
    presets = tuner.scoped_presets()
    entries = _entries(hw, presets)
    last = _load_last_run()
    if args.json:
        _print_json({
            "path": str(tuning.tuning_path()),
            "exists": tuning.tuning_path().exists(),
            "hardware": hw,
            "targets": presets,
            "entries": entries,
            "last_run": last,
        })
        return 0
    print(f"tuning.json: {tuning.tuning_path()} ({'exists' if tuning.tuning_path().exists() else 'missing'})")
    print(f"hardware   : {_hardware_line(hw)}")
    print("presets:")
    for i, p in enumerate(presets, 1):
        key = str(p.get("key") or "")
        entry = entries.get(key) or {}
        src = _source_label(str(entry.get("active_source") or "baseline"))
        auto = entry.get("auto")
        manual = entry.get("manual")
        bits = [f"active={src}"]
        bits.append(f"auto={'yes' if auto else 'no'}")
        if auto and isinstance(auto.get("metrics"), dict):
            mb = _metric_brief(auto.get("metrics"))
            if mb:
                bits.append(f"auto_avg={mb}")
        bits.append(f"manual={'yes' if manual else 'no'}")
        if manual and isinstance(manual.get("metrics"), dict):
            mb = _metric_brief(manual.get("metrics"))
            if mb:
                bits.append(f"manual_avg={mb}")
        print(f"  {i}. {p.get('title') or key}")
        print(f"     key: {key}")
        print("     " + " · ".join(bits))
        for w in entry.get("warnings") or []:
            print(f"     warning: {w}")
    if last:
        print("last run:")
        print(f"  {last.get('finished_at') or last.get('started_at') or '-'} · "
              f"{last.get('state') or '-'} · {last.get('title') or last.get('key') or ''}")
        print(f"  {last.get('message') or ''}")
        best = last.get("best") if isinstance(last.get("best"), dict) else None
        if best:
            print(f"  best: #{best.get('index')} {_metric_brief(best.get('metrics'))}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    try:
        target = build_target(args)
        assert target is not None
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    hw = tuning.detect_hardware()
    try:
        prepared = tuner.prepare_target(target, hardware=hw)
    except Exception as exc:  # noqa: BLE001
        print(f"preflight failed: {exc}", file=sys.stderr)
        return 1
    key = str(prepared["key"])
    kind = str(prepared["kind"])
    resolved = tuning.resolve_active_profile(
        key, kind, hardware=hw,
        artifact=str((prepared.get("artifacts") or {}).get("fingerprint") or ""),
    )
    config = deepcopy(prepared["baseline_portable"])
    if resolved.get("source") in ("manual", "auto") and isinstance(resolved.get("config"), dict):
        config = tuning.merge_config(config, resolved["config"])
    payload = {
        "key": key,
        "title": prepared.get("title") or target.get("title") or key,
        "target": target,
        "active_source": resolved.get("source"),
        "hardware": hw,
        "config": config,
        "metrics": resolved.get("metrics"),
        "warnings": list(resolved.get("warnings") or []),
        "auto": resolved.get("auto"),
        "manual": resolved.get("manual"),
        "auto_ok": resolved.get("auto_ok"),
        "manual_ok": resolved.get("manual_ok"),
        "artifacts": prepared.get("artifacts"),
        "fixed_trim": prepared.get("fixed_trim"),
        "fixed_warmup": prepared.get("fixed_warmup"),
    }
    if args.json:
        _print_json(payload)
        return 0
    print(f"target : {payload['title']}")
    print(f"key    : {key}")
    print(f"source : {_source_label(str(resolved.get('source') or 'baseline'))}")
    mb = _metric_brief(resolved.get("metrics"))
    if mb:
        print(f"metrics: {mb}")
    print("config : " + json.dumps(config, ensure_ascii=False, indent=2))
    for w in payload["warnings"]:
        print(f"warning: {w}")
    return 0


def _progress_line(job: dict[str, Any]) -> str:
    parts = [f"[{job.get('state')}] {job.get('stage') or ''}".strip()]
    if job.get("total_screen"):
        parts.append(f"screen {job.get('completed_screen', 0)}/{job.get('total_screen')}")
    if job.get("total_finalists"):
        parts.append(f"finalists {job.get('completed_finalists', 0)}/{job.get('total_finalists')}")
    if job.get("message"):
        parts.append(str(job.get("message")))
    cur = job.get("current")
    if isinstance(cur, dict) and cur.get("detail"):
        parts.append(f"({cur.get('detail')})")
    return " · ".join(parts)


def _watch_job(fetch_status, cancel_fn, *, interval: float = 1.0) -> dict[str, Any]:
    last_line = ""
    job: dict[str, Any] = {}
    try:
        while True:
            status = fetch_status() or {}
            job = status.get("job") if isinstance(status.get("job"), dict) else job
            if job:
                line = _progress_line(job)
                if line != last_line:
                    print(line, flush=True)
                    last_line = line
            if not status.get("running"):
                if job:
                    break
                # API may report running=false before a job object exists.
                if status.get("ok") is False:
                    break
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("cancelling... (Ctrl+C again to exit immediately)", file=sys.stderr, flush=True)
        try:
            cancel_fn()
        except Exception as exc:  # noqa: BLE001
            print(f"cancel failed: {exc}", file=sys.stderr)
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:
                status = fetch_status() or {}
            except Exception:  # noqa: BLE001
                break
            job = status.get("job") if isinstance(status.get("job"), dict) else job
            if not status.get("running"):
                break
            time.sleep(0.5)
        return job or {"state": "cancelled", "message": "cancelled"}
    return job


def _port_healthy(port: int) -> bool:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _start_via_api(args: argparse.Namespace, target: dict[str, Any]) -> int:
    api = _api_url(args)
    body: dict[str, Any] = {"target": target, "mode": args.mode}
    if args.max_candidates:
        body["max_candidates"] = int(args.max_candidates)
    if args.finalists:
        body["finalists"] = int(args.finalists)
    if getattr(args, "search_variants", False):
        body["search_variants"] = True
    if str(getattr(args, "name", "") or "").strip():
        body["name"] = str(args.name).strip()
    if args.yes:
        body["confirm_stop"] = True
    try:
        res = requests.post(f"{api}/api/tuning/start", json=body, timeout=30.0).json()
    except Exception as exc:  # noqa: BLE001
        print(f"API request failed: {exc}", file=sys.stderr)
        return 1
    if not res.get("ok") and res.get("needs_confirmation"):
        if not sys.stdin.isatty():
            print("a model is loaded; stop it first or pass --yes", file=sys.stderr)
            return 2
        try:
            answer = input("ロード中のモデルを停止してチューニングを開始しますか？ [y/N]: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 2
        body["confirm_stop"] = True
        try:
            res = requests.post(f"{api}/api/tuning/start", json=body, timeout=30.0).json()
        except Exception as exc:  # noqa: BLE001
            print(f"API request failed: {exc}", file=sys.stderr)
            return 1
    if not res.get("ok"):
        print("start failed: " + str(res.get("error") or "unknown error"), file=sys.stderr)
        return 1
    print(f"tuning started: {res.get('job', {}).get('id', '')} ({args.mode})", flush=True)

    def fetch() -> dict[str, Any]:
        return requests.get(f"{api}/api/tuning/status", timeout=10.0).json()

    def cancel() -> None:
        requests.post(f"{api}/api/tuning/cancel", json={}, timeout=10.0)

    job = _watch_job(fetch, cancel)
    _print_job_summary(job)
    return 0 if job.get("state") == "done" else 1


def cmd_start(args: argparse.Namespace) -> int:
    try:
        target = build_target(args)
        assert target is not None
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.api:
        return _start_via_api(args, target)
    for port in (LLAMA_PORT, OPENAI_PORT):
        if _port_healthy(port):
            print(
                f"a llama-server is already healthy on port {port}; stop the loaded model first "
                "(TUI: u / s, scripts\\qwen4_loop.py stop) or use --api with --yes",
                file=sys.stderr,
            )
            return 2
    kwargs: dict[str, Any] = {
        "max_candidates": args.max_candidates,
        "finalists": args.finalists,
    }
    if getattr(args, "search_variants", False):
        kwargs["search_variants"] = True
    if str(getattr(args, "name", "") or "").strip():
        kwargs["name"] = str(args.name).strip()
    res = tuner.start_tuning(target, args.mode, **kwargs)
    if not res.get("ok"):
        print("start failed: " + str(res.get("error") or "unknown error"), file=sys.stderr)
        return 1
    job0 = res.get("job") or {}
    print(f"tuning started: {job0.get('id', '')} ({args.mode})", flush=True)
    job = _watch_job(tuner.status_payload, tuner.cancel_tuning)
    _print_job_summary(job)
    return 0 if job.get("state") == "done" else 1


def cmd_status(args: argparse.Namespace) -> int:
    if args.api:
        try:
            status = requests.get(f"{_api_url(args)}/api/tuning/status", timeout=10.0).json()
        except Exception as exc:  # noqa: BLE001
            print(f"API request failed: {exc}", file=sys.stderr)
            return 1
    else:
        status = tuner.status_payload()
    last = _load_last_run()
    if args.json:
        _print_json({"status": status, "last_run": last})
        return 0
    job = status.get("job") if isinstance(status.get("job"), dict) else None
    if status.get("running") and job:
        print("running: yes")
        print(_progress_line(job))
        if job.get("log_dir"):
            print(f"log_dir: {job.get('log_dir')}")
    else:
        print("running: no")
        if last:
            print("last run:")
            _print_job_summary(last)
        else:
            print("no tuning run recorded yet")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    if args.api:
        try:
            res = requests.post(f"{_api_url(args)}/api/tuning/cancel", json={}, timeout=10.0).json()
        except Exception as exc:  # noqa: BLE001
            print(f"API request failed: {exc}", file=sys.stderr)
            return 1
    else:
        res = {"ok": True, "cancelled": tuner.cancel_tuning(), **tuner.status_payload()}
    if args.json:
        _print_json(res)
    else:
        print("cancelled" if res.get("cancelled") else "no running tuning job")
    return 0


def cmd_last(args: argparse.Namespace) -> int:
    last = _load_last_run()
    if last is None:
        print("no tuning run recorded yet", file=sys.stderr)
        return 1
    if args.json:
        _print_json(last)
        return 0
    _print_job_summary(last)
    return 0


# ---------------------------------------------------------------------------
# manual config helpers
# ---------------------------------------------------------------------------
def _parse_set_value(raw: str) -> Any:
    text = str(raw)
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        return text


def _apply_sets(config: dict[str, Any], pairs: list[str]) -> dict[str, Any]:
    out = deepcopy(config)
    for item in pairs:
        key, sep, raw = str(item).partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"bad --set {item!r}; expected KEY=VALUE")
        parts = key.split(".")
        cur: dict[str, Any] = out
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = _parse_set_value(raw)
    return out


def _read_config_arg(raw: str) -> dict[str, Any]:
    text = str(raw)
    if text == "-":
        text = sys.stdin.read()
    elif text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    elif Path(text).exists() and not text.lstrip().startswith("{"):
        text = Path(text).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid JSON config: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("config JSON must be an object")
    return data


def cmd_manual(args: argparse.Namespace) -> int:
    try:
        target = build_target(args)
        assert target is not None
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    key = str(target.get("key") or "")
    kind = str(target.get("kind") or "qwen4")
    hw = tuning.detect_hardware()
    resolved = tuning.resolve_active_profile(key, kind, hardware=hw)
    manual = resolved.get("manual") if isinstance(resolved.get("manual"), dict) else {}
    existing_cfg = manual.get("config") if isinstance(manual.get("config"), dict) else {}

    if args.show and not args.config and not args.set and not args.from_active:
        payload = {
            "key": key,
            "target": target,
            "active_source": resolved.get("source"),
            "manual": manual or None,
            "manual_config": existing_cfg or None,
            "warnings": resolved.get("warnings") or [],
        }
        if args.json:
            _print_json(payload)
        else:
            print(f"key    : {key}")
            print(f"source : {_source_label(str(resolved.get('source') or 'baseline'))}")
            print("manual : " + (json.dumps(existing_cfg, ensure_ascii=False, indent=2) if existing_cfg else "(none)"))
            for w in payload["warnings"]:
                print(f"warning: {w}")
        return 0

    if not args.config and not args.set:
        print("nothing to change: pass --config JSON|@file, --set KEY=VALUE, --from-active, or --show",
              file=sys.stderr)
        return 2
    try:
        if args.config:
            base_cfg = _read_config_arg(args.config)
        elif args.from_active:
            if resolved.get("source") in ("manual", "auto") and isinstance(resolved.get("config"), dict):
                base_cfg = deepcopy(resolved["config"])
            else:
                try:
                    prepared = tuner.prepare_target(target, hardware=hw)
                    base_cfg = deepcopy(prepared["baseline_portable"])
                except Exception:  # noqa: BLE001
                    base_cfg = {}
        else:
            base_cfg = deepcopy(existing_cfg)
        config = _apply_sets(base_cfg, list(args.set or []))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    errors = tuning.validate_config(config, kind)
    if errors:
        print("invalid config:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 2
    if args.dry_run:
        print("dry-run: manual config not saved")
        _print_json({"key": key, "config": config})
        return 0
    preserved_metrics = None
    if existing_cfg and existing_cfg == config and isinstance(manual.get("metrics"), dict):
        preserved_metrics = manual.get("metrics")
    tuning.save_manual_profile(key, target, config, metrics=preserved_metrics, hardware=hw)
    if args.json:
        _print_json({"ok": True, "key": key, "config": config, "path": str(tuning.tuning_path())})
    else:
        print(f"saved manual profile: {key}")
        print(f"path: {tuning.tuning_path()}")
        print("config: " + json.dumps(config, ensure_ascii=False))
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    which = str(args.which or "manual").lower()
    if which not in ("manual", "auto", "all"):
        print("--which must be manual, auto, or all", file=sys.stderr)
        return 2
    if args.all_auto:
        count = tuning.reset_all_auto()
        if args.json:
            _print_json({"ok": True, "reset_auto": count})
        else:
            print(f"removed auto profiles: {count}")
        return 0
    try:
        target = build_target(args)
        assert target is not None
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    key = str(target.get("key") or "")
    changed = tuning.reset_profile(key, which=which)
    if args.json:
        _print_json({"ok": True, "key": key, "which": which, "changed": bool(changed)})
    else:
        print(("reset " if changed else "nothing to reset for ") + f"{key} ({which})")
    return 0


def _add_api_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--api", default="", help="sidecar base URL (for example http://127.0.0.1:8770)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="list scoped targets and tuning profiles")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="show the resolved active config for a target")
    _selectors(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("start", help="run automatic candidate search and save the best auto profile")
    _selectors(p)
    p.add_argument("--mode", choices=("light", "medium", "quick", "full"), default="medium",
                   help="light=4 candidates, medium/quick=8, full=36 (Qwen4) / 28 (standard)")
    p.add_argument("--max-candidates", type=int, default=None)
    p.add_argument("--finalists", type=int, default=None)
    p.add_argument("--search-variants", "--find-ctx-quant", dest="search_variants",
                   action="store_true",
                   help="also search context length and quantization variants (speed-first)")
    p.add_argument("--name", default="",
                   help="save the tuning result under this name (selectable at model load)")
    p.add_argument("--yes", action="store_true", help="with --api: confirm stopping a loaded model")
    _add_api_arg(p)
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("status", help="show the running tuning job or the last run")
    p.add_argument("--json", action="store_true")
    _add_api_arg(p)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("cancel", help="cancel the running tuning job")
    p.add_argument("--json", action="store_true")
    _add_api_arg(p)
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("last", help="show logs/tuning/last_run.json")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_last)

    p = sub.add_parser("manual", help="save a manual tuning profile in tuning.json")
    _selectors(p)
    p.add_argument("--show", action="store_true", help="show the current manual profile")
    p.add_argument("--config", default="", help="JSON object, @file, or - for stdin")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="update one field (dot path supported, e.g. env.FOO=1)")
    p.add_argument("--from-active", action="store_true", help="start from the current active config")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_manual)

    p = sub.add_parser("reset", help="remove manual and/or auto tuning profiles")
    _selectors(p)
    p.add_argument("--which", choices=("manual", "auto", "all"), default="manual")
    p.add_argument("--all-auto", action="store_true", help="remove auto profiles for every target")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_reset)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
