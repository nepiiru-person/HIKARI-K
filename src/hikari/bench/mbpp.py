"""MBPP (CC-BY-4.0) pass@1 harness. Evaluation only; attribution in docs/LICENSES.md."""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..client import LlamaClient
from ..sandbox import run_python_file, temp_workspace
from .common import env_info, save_result

SYSTEM = ("You are an expert Python programmer. Output only valid Python code, no markdown fences, "
          "no explanation. Include every import and helper the function needs.")
PRELUDE = (
    "from typing import *\n"
    "import math, collections, itertools, re, heapq, bisect, functools, string\n\n"
)


def extract_code(text: str) -> str:
    text = text.replace("\r\n", "\n")
    if "```" in text:
        blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text, re.S | re.I)
        if blocks:
            text = max(blocks, key=len).strip("\n")
    else:
        text = text.lstrip("\n")
    cut = len(text)
    for marker in ("\nif __name__", "\n# Test", "\nprint(", "\nassert "):
        i = text.find(marker)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].rstrip() + "\n"


def _restore_body_indent(code: str) -> str:
    lines = code.splitlines()
    if not lines or not lines[0] or lines[0][0].isspace():
        return code
    rest = [ln for ln in lines[1:] if ln.strip()]
    if rest and rest[0][:1].isspace():
        lines[0] = "    " + lines[0]
    else:
        lines = [("    " + ln) if ln.strip() else ln for ln in lines]
    return "\n".join(lines)


def run_problem(row: dict, max_tokens: int) -> dict:
    client = LlamaClient(timeout=300)
    tests = "\n".join(row.get("test_list") or [])
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            "Write a Python function for this task. Include all needed imports.\n\n"
            f"Task: {row['text']}\n\nIt must pass these assertions:\n{tests}\n\nReturn only code."
        )},
    ]
    t0 = time.time()
    try:
        res = client.chat(messages, temperature=0.0, max_tokens=max_tokens, enable_thinking=False,
                          stop=["\n\nclass ", "\n\nif __name__", "\n\nprint("], timeout=900)
    except Exception as exc:  # noqa: BLE001
        return {"task_id": row["task_id"], "passed": False, "error": f"model: {exc}"}
    code = extract_code(res.content)
    if not code.lstrip().startswith(("def ", "class ", "from ", "import ")):
        code = _restore_body_indent(code)
    code = PRELUDE + code
    setup = row.get("test_setup_code") or ""
    test_code = setup + "\n" + tests + "\n"
    work = temp_workspace("mbpp_")
    path = work / "solution.py"
    path.write_text(code + "\n\n" + test_code, encoding="utf-8")
    result = run_python_file(path, timeout=15, workdir=work)
    return {
        "task_id": row["task_id"],
        "passed": result.ok,
        "error": "" if result.ok else result.output[-2000:],
        "completion": res.content[:4000],
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", default="mbpp")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", split="test")
    rows = list(ds)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.limit]
    print(f"MBPP problems: {len(rows)} (seed={args.seed})", flush=True)

    payload = {"env": env_info(), "config": vars(args), "problems": []}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_problem, r, args.max_tokens): r for r in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = {"task_id": futures[fut]["task_id"], "passed": False, "error": f"harness: {exc}"}
            payload["problems"].append(row)
            done = sum(1 for r in payload["problems"] if r.get("passed"))
            print(f"[{i}/{len(rows)}] {row['task_id']} passed={row.get('passed')} total_pass={done}", flush=True)
            if i % 10 == 0:
                payload["summary"] = {
                    "partial": True, "total": i, "passed": done,
                    "pass@1": round(done / i, 4) if i else 0.0,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                save_result(args.out, payload)

    total = len(payload["problems"])
    passed = sum(1 for r in payload["problems"] if r.get("passed"))
    payload["summary"] = {
        "total": total, "passed": passed,
        "pass@1": round(passed / total, 4) if total else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "prompt_style": "zero-shot with visible tests, temp=0",
        "dataset": "google-research-datasets/mbpp (CC-BY-4.0, eval only)",
        "subset_seed": args.seed,
    }
    save_result(args.out, payload)
    print("SUMMARY", json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
