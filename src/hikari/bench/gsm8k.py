"""GSM8K (MIT) exact-match harness for reasoning measurement."""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..client import LlamaClient
from .common import env_info, save_result

SYSTEM = "You are a careful mathematician. Show brief step-by-step reasoning, then the final line must be: #### <number>"


def extract_answer(text: str) -> str:
    matches = re.findall(r"####\s*([-+]?[0-9][0-9,\.]*)", text)
    if not matches:
        matches = re.findall(r"(?:answer is|answer:)\s*([-+]?[0-9][0-9,\.]*)", text, re.I)
    if not matches:
        return ""
    return matches[-1].replace(",", "").strip().rstrip(".")


def normalize(x: str) -> str:
    try:
        return str(float(x))
    except Exception:  # noqa: BLE001
        return x.strip()


def run_problem(row: dict, max_tokens: int) -> dict:
    client = LlamaClient(timeout=300)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
    t0 = time.time()
    try:
        res = client.chat(messages, temperature=0.0, max_tokens=max_tokens, enable_thinking=False, timeout=1200)
    except Exception as exc:  # noqa: BLE001
        return {"question": row["question"][:200], "passed": False, "error": str(exc)}
    pred = extract_answer(res.content)
    gold = extract_answer(row["answer"])
    return {
        "question": row["question"][:300],
        "pred": pred, "gold": gold,
        "passed": normalize(pred) == normalize(gold) and pred != "",
        "completion": res.content[-2000:],
        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out", default="gsm8k")
    args = ap.parse_args()
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = list(ds)[: args.limit]
    print(f"GSM8K problems: {len(rows)}", flush=True)
    payload = {"env": env_info(), "config": vars(args), "problems": []}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_problem, r, args.max_tokens): r for r in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = {"passed": False, "error": f"harness: {exc}"}
            payload["problems"].append(row)
            done = sum(1 for r in payload["problems"] if r.get("passed"))
            print(f"[{i}/{len(rows)}] passed={row.get('passed')} total={done}", flush=True)
            if i % 10 == 0:
                payload["summary"] = {
                    "partial": True, "total": i, "passed": done,
                    "accuracy": round(done / i, 4) if i else 0.0,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                save_result(args.out, payload)
    total = len(payload["problems"])
    passed = sum(1 for r in payload["problems"] if r.get("passed"))
    payload["summary"] = {
        "total": total, "passed": passed, "accuracy": round(passed / total, 4) if total else 0.0,
        "elapsed_s": round(time.time() - t0, 1), "dataset": "openai/gsm8k (MIT), test subset",
    }
    save_result(args.out, payload)
    print("SUMMARY", json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
