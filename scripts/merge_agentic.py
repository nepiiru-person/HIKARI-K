"""Merge agentic result files (e.g. 6-task run + separate CSV run) into one."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="agentic_final")
    args = ap.parse_args()
    tasks: dict[str, dict] = {}
    env = None
    for name in args.inputs:
        d = json.loads((RES / name).read_text(encoding="utf-8"))
        env = env or d.get("env")
        for t in d.get("tasks", []):
            tasks[t["task"]] = t
    ordered = [tasks[k] for k in sorted(tasks)]
    resolved = sum(1 for t in ordered if t.get("resolved"))
    payload = {
        "name": args.out,
        "env": env,
        "config": {"merged_from": args.inputs},
        "tasks": ordered,
        "summary": {
            "tasks": len(ordered), "resolved": resolved,
            "resolve_rate": round(resolved / len(ordered), 4) if ordered else 0.0,
            "avg_steps": round(sum(t.get("steps", 0) for t in ordered) / max(1, len(ordered)), 2),
        },
    }
    (RES / f"{args.out}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"]))
    for t in ordered:
        print(t["task"], t.get("resolved"), t.get("steps"), t.get("server_peak_mb"), t.get("harness_peak_mb"))


if __name__ == "__main__":
    main()
