#!/usr/bin/env python3
"""Generate TEST_RESULTS.md (English) and TEST_RESULTS_JP.md (Japanese)
from results/tui_test_2026-12-27/summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "tui_test_2026-12-27" / "summary.json"


def fmt(v, digits=2, dash="—"):
    if v is None:
        return dash
    try:
        return f"{float(v):,.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def fmt_int(v, dash="—"):
    if v is None:
        return dash
    try:
        return f"{int(round(float(v))):,}"
    except (TypeError, ValueError):
        return str(v)


def gpu_from_snap(snap: dict | None, idx: int) -> dict:
    if not snap:
        return {}
    for g in snap.get("gpus") or []:
        try:
            if int(g.get("index")) == idx:
                return g
        except (TypeError, ValueError):
            continue
    return {}


def gpu_from_sampler(sampler: dict | None, idx: int) -> dict:
    if not sampler:
        return {}
    for g in sampler.get("gpus") or []:
        if int(g.get("index", -1)) == idx:
            return g
    return {}


def ram_pct(snap: dict | None):
    return ((snap or {}).get("ram") or {}).get("pct")


def vram(snap: dict | None, idx: int):
    return gpu_from_snap(snap, idx).get("used_mib")


def vram_pair(snap: dict | None, idx: int) -> str:
    # Display before/after in the Before→After column.
    return str(snap) if snap is None else ""


def disk_txt(snap: dict | None, drive: str) -> str:
    d = ((snap or {}).get("disk") or {}).get(drive) or {}
    if not d:
        return "—"
    return f"{d.get('pct', '—')}% ({fmt(d.get('free_gb'), 1)} GB free)"


def status_txt(run: dict) -> str:
    if run.get("status") == "ok":
        return "OK" if not run.get("partial_errors") else "OK (partial)"
    return "ERROR"


def run_label(run: dict) -> tuple[str, str, str, str]:
    model = f"{run.get('title') or run.get('model_id')}"
    quant = str(run.get("quant") or "")
    ctx = fmt_int(run.get("ctx"))
    mode = "Vision" if run.get("vision") else "Text"
    return model, quant, ctx, mode


def req_by_id(run: dict, rid: str) -> dict | None:
    for r in run.get("requests") or []:
        if r.get("id") == rid:
            return r
    return None


def req_speed(run: dict, rid: str) -> str:
    r = req_by_id(run, rid)
    if not r:
        return "—"
    if r.get("status") != 200:
        return "ERR"
    sp = fmt(r.get("decode_tok_s"), 1)
    tm = fmt(r.get("elapsed_s"), 1)
    return f"{sp} ({tm}s)"


def load_call(run: dict) -> str:
    return f"`{run.get('model_id')}`  ctx={fmt_int(run.get('ctx'))}  quant={run.get('quant')}  vision={bool(run.get('vision'))}"


def write_markdown(summary: dict, lang: str, out_path: Path) -> None:
    en = lang == "en"
    sysinfo = summary.get("system") or {}
    runs: list[dict] = summary.get("runs") or []
    generated = summary.get("generated_at") or ""
    prompts = summary.get("prompts") or {}
    L = [] if en else []

    def add(s: str = "") -> None:
        L.append(s)

    if en:
        add("**English** | [日本語](TEST_RESULTS_JP.md)")
        add()
        add("# HIKARI-K — TUI / API Test Results (2026-12-27)")
    else:
        add("[English](TEST_RESULTS.md) | **日本語**")
        add()
        add("# HIKARI-K — TUI / API テスト結果 (2026-12-27)")
    add()
    add("**Created by Nepiiru**")
    add()
    if en:
        add("Full matrix test of the real HIKARI-K TUI sidecar + OpenAI-compatible gateway: "
            "every requested model, quantization, context size, and Qwen4 vision mode, "
            "using the same `/api/server/start` path as the TUI.")
    else:
        add("実際のHIKARI-K TUIサイドカー＋OpenAI互換ゲートウェイを使い、指定された全モデル・量子化・"
            "コンテキスト長・Qwen4画像モードをTUIと同じ `/api/server/start` 経由で計測したテスト結果です。")
    add()
    add("---")
    add()
    add("## 1. " + ("Environment" if en else "テスト環境"))
    add()
    gpus = sysinfo.get("gpus") or []
    gpu_desc = ", ".join(
        f"GPU{g.get('index')}: {g.get('name')} ({g.get('total_mib', 0):,} MiB)" for g in gpus
    ) or "—"
    disk = sysinfo.get("disk") or {}
    if en:
        add("| Item | Value |")
        add("|---|---|")
        add(f"| Date | {generated} |")
        add(f"| OS | {sysinfo.get('os', '—')} |")
        add(f"| CPU | {sysinfo.get('cpu', '—')} ({sysinfo.get('cpu_cores', '—')}C / {sysinfo.get('cpu_threads', '—')}T) |")
        add(f"| RAM | {fmt(sysinfo.get('ram_total_gb'), 2)} GB |")
        add(f"| GPUs | {gpu_desc} |")
        add("| GPU usage | Models are loaded on GPU0 (`CUDA0`) only; GPU1 is the display GPU and only contributes baseline usage |")
        p_disk = disk.get("P:\\") or {}
        c_disk = disk.get("C:\\") or {}
        add(f"| Disk P: | {p_disk.get('used_gb', '—')} / {p_disk.get('total_gb', '—')} GB used ({p_disk.get('free_gb', '—')} GB free) |")
        add(f"| Disk C: | {c_disk.get('used_gb', '—')} / {c_disk.get('total_gb', '—')} GB used ({c_disk.get('free_gb', '—')} GB free) |")
        add("| Runtime | HIKARI-K TUI sidecar / OpenAI gateway + llama.cpp b13435 (Qwen4: native loop engine) |")
    else:
        add("| 項目 | 値 |")
        add("|---|---|")
        add(f"| 計測日 | {generated} |")
        add(f"| OS | {sysinfo.get('os', '—')} |")
        add(f"| CPU | {sysinfo.get('cpu', '—')} ({sysinfo.get('cpu_cores', '—')}C / {sysinfo.get('cpu_threads', '—')}T) |")
        add(f"| メモリ | {fmt(sysinfo.get('ram_total_gb'), 2)} GB |")
        add(f"| GPU | {gpu_desc} |")
        add("| GPU使用 | モデルはGPU0 (`CUDA0`) のみにロード。GPU1は表示用GPUで、ベースライン使用量のみ発生 |")
        p_disk = disk.get("P:\\") or {}
        c_disk = disk.get("C:\\") or {}
        add(f"| ディスク P: | {p_disk.get('used_gb', '—')} / {p_disk.get('total_gb', '—')} GB 使用 ({p_disk.get('free_gb', '—')} GB 空き) |")
        add(f"| ディスク C: | {c_disk.get('used_gb', '—')} / {c_disk.get('total_gb', '—')} GB 使用 ({c_disk.get('free_gb', '—')} GB 空き) |")
        add("| 実行環境 | HIKARI-K TUI sidecar / OpenAI互換ゲートウェイ + llama.cpp b13435（Qwen4はネイティブloopエンジン） |")
    add()
    add("---")
    add()
    add("## 2. " + ("Test method" if en else "テスト方法"))
    add()
    if en:
        add("- **Load / metrics**: each configuration starts from the ejected state (2s cooldown). "
            "Load time is measured from `POST /api/server/start` to the first `GET /health == 200` "
            "(first request excluded, model load only).")
        add("- **Before / After load**: CPU/RAM/GPU/disk snapshots are taken before load and immediately after load; "
            "background samplers (CPU/RAM every 0.25s, GPU0/1 every 0.5s) record average and peak values during load and during the test phase.")
        add("- **Inference**: requests are sent to the OpenAI-compatible gateway `/v1/chat/completions` "
            "(`temperature=0`, `stream=false`, thinking disabled when supported). "
            "`decode tok/s` and `prefill tok/s` come from llama.cpp `timings`; "
            "`Text/Image time` and `Total test time` are wall-clock durations **excluding load**.")
        if prompts.get("text"):
            add("- **Text prompts** (3): " + "; ".join(
                f"`{p['id']}` (max {p['max_tokens']} tokens): {p['prompt']}" for p in prompts["text"]))
        if prompts.get("images"):
            add("- **Image prompts** (2, vision configurations only): " + "; ".join(
                f"`{p['id']}` = `{p.get('path')}` (max {p['max_tokens']} tokens): {p['prompt']}" for p in prompts["images"]))
        add("- **Context**: the requested `--ctx-size` is allocated at load time; prompts are short/medium length "
            "(the test measures configured-context behavior, not full-context prefill stress).")
    else:
        add("- **ロード／計測**: 各構成はEject状態（2秒クールダウン）から開始。ロード時間は "
            "`POST /api/server/start` から最初の `GET /health == 200` まで（初回リクエストは含めず、モデルロードのみ）。")
        add("- **Before / After（ロード）**: ロード前とロード直後にCPU/RAM/GPU/ディスクのスナップショットを取得。"
            "バックグラウンドサンプラ（CPU/RAM 0.25秒間隔、GPU0/1 0.5秒間隔）でロード中とテスト中の平均・ピークを記録。")
        add("- **推論**: OpenAI互換ゲートウェイ `/v1/chat/completions` に送信"
            "（`temperature=0`, `stream=false`, 対応モデルはthinking無効）。"
            "`decode tok/s`・`prefill tok/s` は llama.cpp の `timings` から取得。"
            "`テキスト/画像の時間` と `テスト合計時間` は実時間で、**ロード時間を含みません**。")
        if prompts.get("text"):
            add("- **テキストプロンプト**（3件）: " + " / ".join(
                f"`{p['id']}`（最大{p['max_tokens']}トークン）: {p['prompt']}" for p in prompts["text"]))
        if prompts.get("images"):
            add("- **画像プロンプト**（2件、Vision構成のみ）: " + " / ".join(
                f"`{p['id']}` = `{p.get('path')}`（最大{p['max_tokens']}トークン）: {p['prompt']}" for p in prompts["images"]))
        add("- **コンテキスト**: 指定した `--ctx-size` をロード時に確保して計測。プロンプトは短〜中程度で、"
            "設定コンテキストでの動作・速度・リソースを測るものであり、最大長までの全文prefill stressではありません。")
    add()
    add("---")
    add()
    add("## 3. " + ("Performance summary" if en else "性能サマリー"))
    add()
    if en:
        add("| Model | Quant | Ctx | Mode | Load (s) | Text time (s) | Text decode tok/s | Image time (s) | Image decode tok/s | Total test (s) | Status |")
    else:
        add("| モデル | 量子化 | Ctx | モード | ロード(s) | テキスト時間(s) | テキスト decode tok/s | 画像時間(s) | 画像 decode tok/s | テスト合計(s) | 状態 |")
    add("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for r in runs:
        model, quant, ctx, mode = run_label(r)
        img_time = fmt(r.get("image_total_s"), 2) if r.get("vision") and r.get("image_total_s") else ("0.00" if r.get("vision") else "—")
        img_ts = fmt(r.get("image_decode_tok_s_avg"), 2) if r.get("vision") else "—"
        add(f"| {model} | {quant} | {ctx} | {mode} | {fmt(r.get('load_s'), 2)} | {fmt(r.get('text_total_s'), 2)} | "
            f"{fmt(r.get('text_decode_tok_s_avg'), 2)} | {img_time} | {img_ts} | {fmt(r.get('total_test_s'), 2)} | {status_txt(r)} |")
    add()
    if en:
        add("Note: `Total test` = Text time + Image time (load excluded). Text tok/s is the average decode speed of the 3 text prompts; "
            "image tok/s is the average of the 2 image prompts. Per-prompt numbers are in Section 6 and in the JSON results.")
    else:
        add("注: `テスト合計` = テキスト時間 + 画像時間（ロードを除く）。テキスト tok/s は3件の平均decode速度、"
            "画像 tok/s は2件の平均decode速度です。プロンプト別の値はセクション6とJSON結果にあります。")
    add()
    # Errors / partial notes
    errors = [r for r in runs if r.get("status") != "ok" or r.get("partial_errors")]
    if errors:
        add("### " + ("Errors / partial runs" if en else "エラー・部分失敗"))
        add()
        for r in errors:
            model, quant, ctx, mode = run_label(r)
            msg = r.get("error") or ""
            add(f"- {model} / {quant} / {ctx} / {mode}: {msg or r.get('partial_errors')}")
        add()
    add("---")
    add()
    add("## 4. " + ("Load-time resources — Before → After load" if en else "ロード時リソース — ロード前 → ロード後"))
    add()
    if en:
        add("GPU totals: GPU0 = 8,192 MiB (RTX 2080 SUPER), GPU1 = 4,096 MiB (GTX 1650, display baseline). "
            "`Core avg/max` is GPU utilization during the load phase; CPU is the load-phase average/max. "
            "Disk P:/C: is the snapshot before load (usage is effectively unchanged by model load).")
        add()
        add("| Model | Quant | Ctx | Mode | Load (s) | RAM used % Before→After | GPU0 VRAM MiB Before→After | GPU0 Core avg/max % | GPU1 VRAM MiB Before→After | GPU1 Core avg/max % | CPU avg/max % (load) | P:\\ used (free) | C:\\ used (free) |")
    else:
        add("GPU容量: GPU0 = 8,192 MiB (RTX 2080 SUPER)、GPU1 = 4,096 MiB (GTX 1650・表示用ベースライン)。"
            "`Core avg/max` はロード中のGPU使用率平均/最大、CPUはロード中の平均/最大。"
            "ディスクP:/C:はロード前スナップショット（モデルロードでは実質変化なし）。")
        add()
        add("| モデル | 量子化 | Ctx | モード | ロード(s) | RAM使用率% Before→After | GPU0 VRAM MiB Before→After | GPU0 Core avg/max % | GPU1 VRAM MiB Before→After | GPU1 Core avg/max % | CPU avg/max % (ロード) | P:\\ 使用率(空き) | C:\\ 使用率(空き) |")
    add("|---|---|---:|---|---:|---|---|---|---|---|---:|---|---|")
    for r in runs:
        model, quant, ctx, mode = run_label(r)
        b = r.get("before"); a = r.get("after_load"); ls = r.get("load_sampler") or {}
        g0 = gpu_from_sampler(ls, 0); g1 = gpu_from_sampler(ls, 1)
        if b and a:
            ram_pair = f"{fmt(ram_pct(b), 1)}% → {fmt(ram_pct(a), 1)}%"
            v0_pair = f"{fmt_int(vram(b, 0))} → {fmt_int(vram(a, 0))}"
            v1_pair = f"{fmt_int(vram(b, 1))} → {fmt_int(vram(a, 1))}"
        else:
            ram_pair = v0_pair = v1_pair = "—"
        core0 = f"{fmt(g0.get('util_pct_avg'), 1)} / {fmt(g0.get('util_pct_max'), 0)}" if g0 else "—"
        core1 = f"{fmt(g1.get('util_pct_avg'), 1)} / {fmt(g1.get('util_pct_max'), 0)}" if g1 else "—"
        cpu = f"{fmt(ls.get('cpu_pct_avg'), 1)} / {fmt(ls.get('cpu_pct_max'), 1)}" if ls else "—"
        add(f"| {model} | {quant} | {ctx} | {mode} | {fmt(r.get('load_s'), 2)} | {ram_pair} | {v0_pair} | {core0} | {v1_pair} | {core1} | {cpu} | {disk_txt(b, 'P:\\')} | {disk_txt(b, 'C:\\')} |")
    add()
    add("---")
    add()
    add("## 5. " + ("Test-phase resources (load excluded)" if en else "テスト実行時リソース（ロードを除く）"))
    add()
    if en:
        add("| Model | Quant | Ctx | Mode | Test time (s) | GPU0 VRAM avg/peak MiB | GPU0 Core avg/peak % | GPU1 VRAM avg/peak MiB | GPU1 Core avg/peak % | RAM avg/peak % | CPU avg/peak % |")
    else:
        add("| モデル | 量子化 | Ctx | モード | テスト時間(s) | GPU0 VRAM 平均/最大 MiB | GPU0 Core 平均/最大 % | GPU1 VRAM 平均/最大 MiB | GPU1 Core 平均/最大 % | RAM 平均/最大 % | CPU 平均/最大 % |")
    add("|---|---|---:|---|---:|---|---|---|---|---|---|")
    for r in runs:
        model, quant, ctx, mode = run_label(r)
        ts = r.get("test_sampler") or {}
        g0 = gpu_from_sampler(ts, 0); g1 = gpu_from_sampler(ts, 1)
        if ts:
            v0 = f"{fmt_int(g0.get('vram_used_mib_avg'))} / {fmt_int(g0.get('vram_used_mib_max'))}" if g0 else "—"
            c0 = f"{fmt(g0.get('util_pct_avg'), 1)} / {fmt(g0.get('util_pct_max'), 0)}" if g0 else "—"
            v1 = f"{fmt_int(g1.get('vram_used_mib_avg'))} / {fmt_int(g1.get('vram_used_mib_max'))}" if g1 else "—"
            c1 = f"{fmt(g1.get('util_pct_avg'), 1)} / {fmt(g1.get('util_pct_max'), 0)}" if g1 else "—"
            ram = f"{fmt(ts.get('ram_pct_avg'), 1)} / {fmt(ts.get('ram_pct_max'), 1)}"
            cpu = f"{fmt(ts.get('cpu_pct_avg'), 1)} / {fmt(ts.get('cpu_pct_max'), 1)}"
        else:
            v0 = c0 = v1 = c1 = ram = cpu = "—"
        add(f"| {model} | {quant} | {ctx} | {mode} | {fmt(r.get('total_test_s'), 2)} | {v0} | {c0} | {v1} | {c1} | {ram} | {cpu} |")
    add()
    add("---")
    add()
    add("## 6. " + ("Per-prompt results — decode tok/s (elapsed time)" if en else "プロンプト別結果 — decode tok/s（所要時間）"))
    add()
    if en:
        add("| Model | Quant | Ctx | Mode | text_en | text_jp | text_code | image_shapes | image_screenshot |")
    else:
        add("| モデル | 量子化 | Ctx | モード | text_en | text_jp | text_code | image_shapes | image_screenshot |")
    add("|---|---|---:|---|---|---|---|---|---|")
    for r in runs:
        model, quant, ctx, mode = run_label(r)
        add(f"| {model} | {quant} | {ctx} | {mode} | {req_speed(r, 'text_en')} | {req_speed(r, 'text_jp')} | "
            f"{req_speed(r, 'text_code')} | {req_speed(r, 'image_shapes')} | {req_speed(r, 'image_screenshot')} |")
    add()
    if en:
        add("`—` = not run (non-vision configuration). `ERR` = request failed. Detailed token counts, prefill/decode tok/s, "
            "response previews, and full resource snapshots are in `results/tui_test_2026-12-27/` (and `summary.json`).")
    else:
        add("`—` = 非対応構成のため未実行、`ERR` = リクエスト失敗。トークン数・prefill/decode tok/s・応答プレビュー・"
            "全リソーススナップショットは `results/tui_test_2026-12-27/`（および `summary.json`）にあります。")
    add()
    add("---")
    add()
    add("## 7. " + ("Artifacts / reproduction" if en else "成果物・再現方法"))
    add()
    if en:
        add("- Harness: `scripts/tui_test_matrix.py` (uses the TUI sidecar on ports 8787/8788/8789).")
        add("- Raw results: `results/tui_test_2026-12-27/summary.json` and one JSON per run.")
        add("- Test images: `tests/tui_test_image.png` (synthetic shapes/text) and `docs/gui.png` (screenshot).")
        add("- Re-run: `.venv\\Scripts\\python.exe scripts\\tui_test_matrix.py`")
    else:
        add("- テストスクリプト: `scripts/tui_test_matrix.py`（TUIサイドカーを 8787/8788/8789 で使用）。")
        add("- 生データ: `results/tui_test_2026-12-27/summary.json` と構成ごとのJSON。")
        add("- テスト画像: `tests/tui_test_image.png`（図形・文字の合成画像）、`docs/gui.png`（スクリーンショット）。")
        add("- 再実行: `.venv\\Scripts\\python.exe scripts\\tui_test_matrix.py`")
    add()
    # Observations inserted manually from an optional notes file.
    notes_path = out_path.parent / ("TEST_RESULTS_NOTES_EN.md" if en else "TEST_RESULTS_NOTES_JP.md")
    if notes_path.exists():
        add("---")
        add()
        add("## 8. " + ("Observations" if en else "所見"))
        add()
        add(notes_path.read_text(encoding="utf-8").strip())
        add()
    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--out-dir", default=str(ROOT.parent / "HIKARI-K"))
    args = ap.parse_args()
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    write_markdown(summary, "en", out_dir / "TEST_RESULTS.md")
    write_markdown(summary, "jp", out_dir / "TEST_RESULTS_JP.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
