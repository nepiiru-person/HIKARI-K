#!/usr/bin/env python3
"""Render docs/v1/*.md and docs/v1/all.md from v1 benchmark result JSON."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "v1_20261231"
DEFAULT_OUT = ROOT / "docs" / "v1"

GROUP_FILES = {
    "Qwen4": "Qwen4.md",
    "Qwen3.5": "Qwen3.5.md",
    "Gemma4-12B": "Gemma4-12B.md",
    "Gemma4-26B": "Gemma4-26B.md",
    "Ornith-1.5-9B": "Ornith-1.5-9B.md",
}
GROUP_ORDER = ["Qwen4", "Qwen3.5", "Gemma4-12B", "Gemma4-26B", "Ornith-1.5-9B"]

ENV_NOTE = (
    "環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16.88GB、Windows native。"
    "計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。"
)


def _fmt(v, nd=2):
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _int(v):
    if v is None:
        return "—"
    try:
        return f"{int(round(float(v))):,}"
    except (TypeError, ValueError):
        return str(v)


def _triple(run):
    avg = run.get("decode_tok_s_avg")
    if avg is None:
        return "—"
    return (f"{_fmt(avg)} (min {_fmt(run.get('decode_tok_s_min'))}, "
            f"max {_fmt(run.get('decode_tok_s_max'))})")


def _vram_text(run: dict) -> str:
    peaks: dict[int, int] = {}
    for key in ("after_load", "after_test"):
        snap = run.get(key) or {}
        for g in snap.get("gpus") or []:
            try:
                idx = int(g.get("index"))
                peaks[idx] = max(peaks.get(idx, 0), int(g.get("used_mib") or 0))
            except (TypeError, ValueError):
                continue
    for key in ("load_sampler", "test_sampler"):
        for g in (run.get(key) or {}).get("gpus") or []:
            try:
                idx = int(g.get("index"))
                v = int(g.get("vram_used_mib_max") or 0)
                peaks[idx] = max(peaks.get(idx, 0), v)
            except (TypeError, ValueError):
                continue
    if not peaks:
        return "—"
    return " / ".join(f"GPU{idx} {_int(val)} MiB" for idx, val in sorted(peaks.items()))


def _ram_text(run: dict) -> str:
    vals = []
    for key in ("load_sampler", "test_sampler"):
        v = (run.get(key) or {}).get("ram_used_gb_max")
        if isinstance(v, (int, float)):
            vals.append(float(v))
    if not vals:
        snap = run.get("after_test") or run.get("after_load") or {}
        ram = snap.get("ram") or {}
        if isinstance(ram.get("used_gb"), (int, float)):
            vals.append(float(ram["used_gb"]))
    return f"{max(vals):.2f} GB" if vals else "—"


def _options_text(run: dict) -> str:
    st = run.get("server_status") or {}
    opts = st.get("options") or {}
    if not opts:
        return "—"
    parts = []
    if opts.get("tuning_source"):
        parts.append(f"source={opts.get('tuning_source')}")
    for k in ("cache_mib", "batch", "ubatch", "threads", "device", "mmproj_device"):
        if k in opts and opts.get(k) not in (None, ""):
            parts.append(f"{k}={opts.get(k)}")
    for k in ("trim_mode", "trim_above_mb", "warmup"):
        if k in opts:
            parts.append(f"{k}={opts.get(k)}")
    return ", ".join(parts) if parts else "—"


def _config_table(run: dict) -> list[str]:
    lines = ["| 項目 | 値 |", "|---|---|"]
    lines.append(f"| モデル | {run.get('title')} ({run.get('model_id')}) |")
    lines.append(f"| 量子化 | {run.get('quant')} |")
    if run.get("loop") is not None:
        lines.append(f"| loop | {run.get('loop')} |")
    lines.append(f"| ctx | {_int(run.get('ctx'))} |")
    lines.append(f"| Vision | {'ON' if run.get('vision') else 'OFF'} |")
    lines.append(f"| ロード | {_fmt(run.get('load_s'))} s |")
    lines.append(f"| 解決設定 | {_options_text(run)} |")
    lines.append(f"| VRAMピーク | {_vram_text(run)} |")
    lines.append(f"| システムRAMピーク | {_ram_text(run)} |")
    lines.append(f"| テスト合計時間 | {_fmt(run.get('total_test_s'))} s |")
    ram = (run.get("before") or {}).get("ram") or {}
    if ram:
        lines.append(
            f"| 計測前システムRAM | used {_fmt(ram.get('used_gb'))} / "
            f"{_fmt(ram.get('total_gb'))} GB（空き {_fmt(ram.get('available_gb'))} GB） |"
        )
    lines.append("")
    return lines


def _prompt_table(run: dict) -> list[str]:
    reqs = run.get("requests") or []
    if not reqs:
        return ["（リクエストなし）", ""]
    lines = [
        "| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reqs:
        lines.append(
            f"| {r.get('kind', '—')} | {r.get('id', '—')} | {r.get('status', '—')} | "
            f"{_int(r.get('prompt_tokens'))} | {_int(r.get('completion_tokens'))} | "
            f"{_fmt(r.get('prefill_tok_s'))} | {_fmt(r.get('decode_tok_s'))} | "
            f"{_fmt(r.get('elapsed_s'))} |"
        )
    lines.append("")
    return lines


def _summary_lines(run: dict) -> list[str]:
    lines = []
    if run.get("status") != "ok":
        lines.append(f"- 状態: **{run.get('status')}** — {run.get('skipped_reason') or run.get('error') or '—'}")
    else:
        lines.append(
            f"- decode: 全体平均 **{_fmt(run.get('decode_tok_s_avg'))} tok/s** "
            f"(min {_fmt(run.get('decode_tok_s_min'))}, max {_fmt(run.get('decode_tok_s_max'))}) / "
            f"テキスト平均 {_fmt(run.get('text_decode_tok_s_avg'))} / "
            f"画像平均 {_fmt(run.get('image_decode_tok_s_avg'))}"
        )
        lines.append(
            f"- prefill: 全体平均 {_fmt(run.get('prefill_tok_s_avg'))} tok/s / "
            f"テキスト平均 {_fmt(run.get('text_prefill_tok_s_avg'))} / "
            f"画像平均 {_fmt(run.get('image_prefill_tok_s_avg'))}"
        )
        if run.get("partial_errors"):
            lines.append(f"- 一部エラー: {run.get('partial_errors')}")
    lines.append(f"- 生データ: `results/v1_20261231/{run.get('id')}.json`")
    lines.append("")
    return lines


def _detail_section(run: dict, level: int = 3) -> list[str]:
    h = "#" * level
    lines = [f"{h} {run.get('label') or run.get('id')}", ""]
    lines.extend(_config_table(run))
    lines.extend(_summary_lines(run))
    lines.extend(_prompt_table(run))
    return lines


def _summary_row(run: dict, link: str) -> str:
    vision = "ON" if run.get("vision") else "OFF"
    loop = run.get("loop") if run.get("loop") is not None else "—"
    name = f"{run.get('title')} {run.get('quant')}"
    status = run.get("status")
    if status == "ok":
        text_avg = _fmt(run.get("text_decode_tok_s_avg"))
        img_avg = _fmt(run.get("image_decode_tok_s_avg"))
        overall = _triple(run)
        load = _fmt(run.get("load_s"))
        vram = _vram_text(run)
    else:
        text_avg = img_avg = overall = load = vram = "—"
    note = "" if status == "ok" else f"スキップ: {run.get('skipped_reason') or run.get('error') or status}"
    return (
        f"| [{name}]({link}) | {loop} | {_int(run.get('ctx'))} | {vision} | "
        f"{text_avg} | {img_avg} | {overall} | {load} | {vram} | {status} | {note} |"
    )


def render(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict) and data.get("id"):
            runs.append(data)
    by_group: dict[str, list[dict]] = {}
    for run in runs:
        by_group.setdefault(str(run.get("group") or ""), []).append(run)
    quant_order = {"IQ2_XXS": 0, "IQ1_S": 1}
    for group, items in by_group.items():
        items.sort(key=lambda r: (quant_order.get(str(r.get("quant")), 9),
                                  str(r.get("quant")),
                                  int(r.get("loop") or 0),
                                  int(r.get("ctx") or 0), bool(r.get("vision"))))
    generated = time.strftime("%Y-%m-%d %H:%M:%S")

    # Per-model docs
    for group, filename in GROUP_FILES.items():
        items = by_group.get(group, [])
        lines = [
            f"# {group} v1 再計測",
            "",
            f"生成: {generated}",
            "",
            ENV_NOTE,
            "",
            "## 計測方法",
            "",
            "- 実運用と同じ API サイドカー経由（隔離ポート 8787/8788/8789）でモデルをロード。",
            "- テキスト3プロンプト（max 96 tokens）＋ Vision ON のみ画像2プロンプト（max 64 tokens）、"
            "temperature 0、`enable_thinking=False`。",
            "- `152k(?)` は Qwen4 / Ornith の最大 ctx **163,840** として計測"
            "（プロンプトは長文詰め込みではなく、上記5種の短文）。",
            "- 極端に遅い場合（最初の応答 decode < 2.0 tok/s、またはタイムアウト）は残りをスキップ。",
            "- 単位は decode/prefill tok/s。Qwen4 の IQ2_XXS は loop1、IQ1_S は loop2。",
            "- **Qwen4 は CPU MoE + システムRAMキャッシュ依存のため、他アプリのメモリ使用量に敏感**。"
            "各構成の「計測前システムRAM」を併記した。`docs/36` の平均62〜64 tok/s は別日の実測であり、"
            "実行環境・ページキャッシュ状態で変動するため単純比較には注意。",
            "- Qwen4 の IQ2_XXS 131k Vision ON はローカル `tuning.json` の手動プロファイル"
            "（GPU1 mmproj/cache4608 等）が適用される。他構成はポータブル基準値。",
            "",
        ]
        if not items:
            lines += ["計測結果がありません。", ""]
        else:
            lines += [
                "## 結果一覧",
                "",
                "| 構成 | loop | ctx | Vision | text decode avg | image decode avg | 全体 decode avg (min–max) | load s | VRAM peak | status | 備考 |",
                "|---|---:|---:|---|---:|---:|---|---:|---|---|---|",
            ]
            for run in items:
                lines.append(_summary_row(run, f"../../results/v1_20261231/{run['id']}.json"))
            lines.append("")
            lines += ["## 詳細", ""]
            for run in items:
                lines.extend(_detail_section(run, level=3))
        (out_dir / filename).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    # all.md
    lines = [
        "# v1 再計測 全モデルまとめ",
        "",
        f"生成: {generated}",
        "",
        ENV_NOTE,
        "",
        "## 計測方法",
        "",
        "- 実運用と同じ API サイドカー経由（隔離ポート 8787/8788/8789）で各モデルをロード。",
        "- テキスト3プロンプト（max 96）＋ Vision ON のみ画像2プロンプト（max 64）、temperature 0、"
        "`enable_thinking=False`。プロンプトは `scripts/tui_test_matrix.py` と同一。",
        "- 要求コンテキスト: Qwen4 131k / 163,840（152k(?) は最大 ctx として扱う）、Qwen3.5 262k、"
        "Gemma4 12B 64k、Gemma4 26B-A4B 131k、Ornith-1.5 9B 163,840（152k(?)、最大 ctx）。",
        "- Qwen4 は IQ2_XXS=loop1、IQ1_S=loop2。Vision ON/OFF の両方を計測。",
        "- 極端に遅い場合はスキップ（最初の応答 decode < 2.0 tok/s、またはタイムアウト）。",
        "- 「全体 decode avg」は Vision ON ではテキスト3＋画像2の平均、Vision OFF ではテキスト3の平均。",
        "- **Qwen4 は CPU MoE + システムRAMキャッシュ依存**。各構成の計測前 RAM 使用量を併記した。"
        "`docs/36` の平均62〜64 tok/s は別日の実測であり、実行環境・ページキャッシュ状態で変動する。"
        "Qwen4 の IQ2_XXS 131k Vision ON のみローカル `tuning.json` の手動プロファイルが適用される。",
        "",
        "## モデル別ドキュメント",
        "",
        "| モデル | ファイル | 計測数 | 成功 | スキップ/エラー |",
        "|---|---|---:|---:|---:|",
    ]
    for group in GROUP_ORDER:
        items = by_group.get(group, [])
        ok = sum(1 for r in items if r.get("status") == "ok")
        bad = len(items) - ok
        lines.append(f"| {group} | [{GROUP_FILES[group]}]({GROUP_FILES[group]}) | {len(items)} | {ok} | {bad} |")
    lines += [
        "",
        "## 全結果一覧",
        "",
        "| 構成 | loop | ctx | Vision | text decode avg | image decode avg | 全体 decode avg (min–max) | load s | VRAM peak | status | 備考 |",
        "|---|---:|---:|---|---:|---:|---|---:|---|---|---|",
    ]
    ordered_runs: list[dict] = []
    for group in GROUP_ORDER:
        ordered_runs.extend(by_group.get(group, []))
    for run in ordered_runs:
        link = f"{GROUP_FILES.get(str(run.get('group') or ''), 'all.md')}"
        lines.append(_summary_row(run, link))
    skipped = [r for r in ordered_runs if r.get("status") != "ok"]
    lines += ["", "## スキップ・失敗", ""]
    if skipped:
        for r in skipped:
            lines.append(
                f"- **{r.get('label') or r.get('id')}** ({r.get('status')}): "
                f"{r.get('skipped_reason') or r.get('error') or '—'}"
            )
    else:
        lines.append("- なし（全構成で計測完了）")
    ok_runs = [
        r for r in ordered_runs
        if r.get("status") == "ok" and isinstance(r.get("decode_tok_s_avg"), (int, float))
    ]
    if ok_runs:
        slowest = min(ok_runs, key=lambda r: float(r.get("decode_tok_s_avg") or 0))
        lines.append(
            f"- 最も遅い構成: **{slowest.get('label') or slowest.get('id')}** = "
            f"{_fmt(slowest.get('decode_tok_s_avg'))} tok/s（完走。スキップ条件には該当せず）"
        )
    lines += [
        "",
        "## 注意",
        "",
        "- ローカル実測のみ。Web検索は使用していない。",
        "- VRAM/RAM 使用量は他アプリ・ページキャッシュ・Windows の状態で変動する。",
        "- プロンプトは短文（5種）であり、長文詰め込み時の prefill 速度や最大コンテキスト限界の検証ではない。",
        f"- 生データ: `results/v1_20261231/`（{len(ordered_runs)} ファイル）",
        "",
    ]
    (out_dir / "all.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"rendered {len(runs)} runs -> {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    render(Path(args.results), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
