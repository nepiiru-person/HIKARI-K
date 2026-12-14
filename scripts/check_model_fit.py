"""Preflight memory check for a model profile.

Example:
  python scripts/check_model_fit.py --profile qwen4-35b-a3b-q4 --ram 4 --vram 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hikari.profiles import get_profile  # noqa: E402

BYTES_PER_ELEM = {"q4_0": 0.5625, "q8_0": 1.0, "f16": 2.0}


def kv_gb(p, ctx: int) -> float:
    if not (p.kv_layers and p.kv_heads and p.head_dim):
        return 0.0
    return 2 * p.kv_layers * p.kv_heads * p.head_dim * ctx * BYTES_PER_ELEM.get(p.kv, 0.5625) / 1e9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--ram", type=float, default=4.0, help="usable system RAM in GB")
    ap.add_argument("--vram", type=float, default=8.0)
    ap.add_argument("--desktop", type=float, default=1.0, help="VRAM used by the desktop")
    ap.add_argument("--overhead", type=float, default=1.8, help="compute/runtime overhead GB")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    p = get_profile(args.profile)
    ctx = args.ctx or p.ctx
    shards = sorted(p.gguf.parent.glob("*.gguf")) if p.gguf.parent.exists() else []
    if shards:
        weights = sum(f.stat().st_size for f in shards) / 1e9
    else:
        weights = p.weights_gb
    kv = kv_gb(p, ctx)
    required = weights + kv + args.overhead
    budget = (args.vram - args.desktop) + args.ram
    fits = required <= budget
    row = {
        "profile": p.name,
        "quant": p.quant,
        "model": str(p.gguf),
        "present_on_disk": p.gguf.exists(),
        "context": ctx,
        "weights_gb": round(weights, 2),
        "kv_gb": round(kv, 2),
        "overhead_gb": args.overhead,
        "required_gb": round(required, 2),
        "budget_gb": round(budget, 2),
        "deficit_gb": round(max(0.0, required - budget), 2),
        "fits": fits,
        "license": p.license,
    }
    print(json.dumps(row, indent=2))
    if args.out:
        (ROOT / "results" / args.out).write_text(json.dumps(row, indent=2), encoding="utf-8")
    if not fits:
        print(
            f"INFEASIBLE: {p.name} needs ~{required:.1f}GB resident; "
            f"budget is {budget:.1f}GB (VRAM {args.vram}-{args.desktop} + RAM {args.ram}).",
            file=sys.stderr,
        )
    return 0 if fits else 1


if __name__ == "__main__":
    raise SystemExit(main())
