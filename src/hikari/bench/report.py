"""Generate docs/04_RESULTS.md from results/*.json."""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..config import RESULTS_DIR, ROOT


def load(name: str) -> dict | None:
    p = RESULTS_DIR / f"{name}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    needle = load("needle")
    he = load("humaneval_v2") or load("humaneval")
    mbpp = load("mbpp")
    gsm = load("gsm8k")
    agentic = load("agentic_final") or load("agentic_final2") or load("agentic")
    hima = load("hima_1m")

    lines = [
        "# Benchmark results (measured)",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "All numbers are measured on this machine, not quoted from model cards.",
        "Model: Qwen3.5-4B Q4_K_M (Apache-2.0), llama.cpp b13023.",
        "",
        "- Long-context profile: 262,144 ctx, Q4_0 KV, flash attention, `--ubatch-size 128`.",
        "- Capability profile: 16,384 ctx, Q8_0 KV, one slot (HumanEval/MBPP/GSM8K/agentic).",
        "- Capability scores therefore do not use the 262k KV quantization.",
        "",
        "## Hardware",
        "",
        "- RTX 2080 SUPER 8GB (CUDA0; desktop uses ~1GB), GTX 1650 4GB unused",
        "- Intel i3-12100F (4C/8T), 15.7GB RAM, Windows",
        "",
        "## Summary",
        "",
        "| Suite | Metric | Result | Wall time |",
        "|---|---|---|---|",
    ]

    if needle:
        s = needle.get("summary", {})
        peak = max((r.get("peak_vram_mib", 0) for r in needle.get("runs", [])), default=0)
        lines.append(f"| Needle | exact match @ {s.get('runs', 0)} settings | "
                     f"{s.get('hits', 0)}/{s.get('runs', 0)} ({s.get('accuracy', 0):.0%}) | "
                     f"peak {peak} MiB |")
    else:
        lines.append("| Needle | exact match | pending | |")

    for label, data, key in (("HumanEval", he, "pass@1"), ("MBPP", mbpp, "pass@1"), ("GSM8K", gsm, "accuracy")):
        if data:
            s = data.get("summary", {})
            total = s.get("total", 0)
            passed = s.get("passed", 0)
            lines.append(f"| {label} | {key} | {passed}/{total} ({s.get(key, 0):.1%}) | {s.get('elapsed_s', 0)}s |")
        else:
            lines.append(f"| {label} | {key} | pending | |")

    if agentic:
        s = agentic.get("summary", {})
        lines.append(f"| Agentic (repo repair) | resolved | {s.get('resolved', 0)}/{s.get('tasks', 0)} "
                     f"({s.get('resolve_rate', 0):.0%}) | avg {s.get('avg_steps', 0)} steps |")
    else:
        lines.append("| Agentic (repo repair) | resolved | pending | |")

    if hima:
        lines.append(f"| HIMA >262k (retrieval) | exact | {'yes' if hima.get('exact_match') else 'no'} "
                     f"({hima.get('doc_tokens_estimate', 0):,} tokens, {hima.get('chunks', 0)} chunks) | "
                     f"{hima.get('elapsed_s', 0)}s |")
    else:
        lines.append("| HIMA >262k (retrieval) | exact | pending | |")

    lines += ["", "## Needle-in-a-Haystack detail", ""]
    if needle:
        lines += ["| target tokens | depth | prompt tokens | exact | answer | prefill tok/s | peak VRAM MiB |",
                  "|---:|---:|---:|:---:|---|---:|---:|"]
        for r in needle.get("runs", []):
            ans = (r.get("answer") or "").replace("|", "/")[:40]
            lines.append(f"| {r['target_tokens']} | {r['depth']} | {r['prompt_tokens']} | "
                         f"{'yes' if r['exact_match'] else 'no'} | {ans} | {r['prefill_tok_s']} | {r['peak_vram_mib']} |")
    else:
        lines.append("_pending_")

    lines += ["", "## HumanEval detail", ""]
    if he:
        s = he["summary"]
        lines.append(f"- Dataset: {s.get('dataset')}; prompt: {s.get('prompt_style')}")
        fails = [r for r in he.get("problems", []) if not r.get("passed")]
        lines.append(f"- Failures: {len(fails)} / {s['total']}")
        lines.append("")
        lines.append("| task | passed | note |")
        lines.append("|---|---|---|")
        for r in fails[:30]:
            note = (r.get("error") or "").replace("|", "/").replace("\n", " ")[-160:]
            lines.append(f"| {r['task_id']} | no | {note} |")
    else:
        lines.append("_pending_")

    lines += ["", "## Agentic tasks", ""]
    if agentic:
        lines += ["| task | resolved | steps | agent claimed success |", "|---|---:|---:|---:|"]
        for r in agentic.get("tasks", []):
            lines.append(f"| {r['task']} | {'yes' if r.get('resolved') else 'no'} | {r.get('steps')} | "
                         f"{'yes' if r.get('agent_success') else 'no'} |")
    else:
        lines.append("_pending_")

    lines += ["", "## HIMA beyond 262k (retrieval, not attention)", ""]
    if hima:
        lines += [
            f"- Document: ~{hima.get('doc_tokens_estimate', 0):,} tokens in {hima.get('chunks', 0)} chunks",
            f"- Retrieved evidence: {hima.get('prompt_tokens', 0):,} prompt tokens",
            f"- Exact match: {'yes' if hima.get('exact_match') else 'no'}; {hima.get('elapsed_s', 0)}s; "
            f"peak {hima.get('peak_vram_mib', 0)} MiB",
            "- This is BM25 retrieval + reading selected chunks. The model never attends over 1M tokens.",
        ]
    else:
        lines.append("_pending_")

    lines += [
        "",
        "## Comparison caveat (important)",
        "",
        "The December 2026 leaderboards rank **Claude Fable 5.2** first (BenchLM 93.2,",
        "BenchLeader 83.8; 1M context). Those are composite scores over public *and",
        "proprietary* benchmarks, produced by closed models that cannot be executed in",
        "this environment. The table above is a different, narrower protocol (zero-shot,",
        "4-bit weights, Q4/Q8 KV, 4B parameters). It must not be presented as a head-to-head",
        "win or loss against Claude Fable 5.2. See `docs/01_FEASIBILITY.md`.",
        "",
        "For reference only (not measured here): Qwen3.5-4B's own card reports",
        "MMLU-Pro 79.1 and LongBench-v2 50.0, with 262k native context (Apache-2.0).",
    ]

    out = ROOT / "docs" / "04_RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
