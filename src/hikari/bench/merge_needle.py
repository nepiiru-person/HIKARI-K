"""Merge cold-cache needle runs from separate invocations into one result file."""
from __future__ import annotations

import argparse
import json

from ..config import RESULTS_DIR


def load(path: str) -> dict:
    return json.loads((RESULTS_DIR / path).read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="needle")
    args = ap.parse_args()
    runs = []
    env = None
    for name in args.inputs:
        d = load(name)
        env = env or d.get("env")
        runs.extend(d.get("runs", []))
    # Keep one run per (target, depth), preferring the later cold run.
    seen: dict[tuple, dict] = {}
    for r in runs:
        seen[(r["target_tokens"], r["depth"])] = r
    runs = [seen[k] for k in sorted(seen)]
    hits = sum(1 for r in runs if r.get("exact_match"))
    payload = {
        "name": args.out,
        "env": env,
        "ctx_size": 262144,
        "note": "Cold-cache runs (per-run nonce). Single RTX 2080 SUPER 8GB, desktop included in VRAM.",
        "runs": runs,
        "summary": {"runs": len(runs), "hits": hits, "accuracy": hits / len(runs) if runs else 0.0},
    }
    (RESULTS_DIR / f"{args.out}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"]))
    for r in runs:
        print(r["target_tokens"], r["prompt_tokens"], r["elapsed_s"], r["prefill_tok_s"], r["peak_vram_mib"], r["exact_match"])


if __name__ == "__main__":
    main()
