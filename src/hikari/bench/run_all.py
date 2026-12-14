"""Run benchmark suites in sequence and keep a machine-readable index."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from ..config import RESULTS_DIR

SUITES = {
    "needle": ["-m", "hikari.bench.needle"],
    "humaneval": ["-m", "hikari.bench.humaneval"],
    "mbpp": ["-m", "hikari.bench.mbpp"],
    "gsm8k": ["-m", "hikari.bench.gsm8k"],
    "agentic": ["-m", "hikari.bench.agentic"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="needle,humaneval")
    ap.add_argument("--extra", default="", help="extra args passed to each suite")
    args = ap.parse_args()
    names = [s.strip() for s in args.suite.split(",") if s.strip()]
    index = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": []}
    for name in names:
        cmd = [sys.executable, *SUITES[name]] + (args.extra.split() if args.extra else [])
        print("RUN", " ".join(cmd), flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=Path.cwd())
        row = {"suite": name, "returncode": proc.returncode, "elapsed_s": round(time.time() - t0, 1)}
        result_file = RESULTS_DIR / f"{name}.json"
        if result_file.exists():
            row["result"] = json.loads(result_file.read_text(encoding="utf-8")).get("summary")
        index["runs"].append(row)
        (RESULTS_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        print("DONE", name, row, flush=True)
    index["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
