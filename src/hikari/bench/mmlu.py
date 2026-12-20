"""MMLU (MIT) fixed-subset multiple-choice harness.

Local quick benchmark: by default samples 2 test questions per subject
(57 subjects -> 114 questions), seed 0, zero-shot, greedy letter answer.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

from ..client import LlamaClient
from .common import env_info, save_result

LETTER_GRAMMAR = 'root ::= "A" | "B" | "C" | "D"'

SYSTEM = (
    "You are a knowledgeable expert. Choose the best answer to the "
    "multiple-choice question. Answer with a single letter A, B, C, or D."
)
LETTERS = "ABCD"


def extract_choice(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    # Prefer explicit "Answer: X" / "answer is X" forms.
    m = re.search(r"(?i)answer\s*(?:is|:)?\s*\**\s*([A-D])\b", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"^\s*\**\s*([A-D])\b", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", text)
    return m.group(1).upper() if m else ""


def run_problem(row: dict, max_tokens: int) -> dict:
    choices = list(row["choices"])
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices[:4]))
    user = f"{row['question']}\n\n{opts}\n\nAnswer with a single letter (A, B, C, or D)."
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    client = LlamaClient(timeout=300)
    t0 = time.time()
    payload = {
        "model": client.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1,
        "stream": False,
        "grammar": LETTER_GRAMMAR,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        r = client.session.post(f"{client.base_url}/v1/chat/completions", json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or choice.get("text") or ""
        usage = data.get("usage") or {}
    except Exception as exc:  # noqa: BLE001
        return {"subject": row["subject"], "gold": LETTERS[row["answer"]],
                "pred": "", "passed": False, "error": str(exc)}
    pred = extract_choice(content)
    if not pred and content:
        m = re.search(r"[A-D]", content.upper())
        pred = m.group(0) if m else ""
    gold = LETTERS[row["answer"]]
    return {
        "subject": row["subject"],
        "question": row["question"][:240],
        "gold": gold,
        "pred": pred,
        "passed": pred == gold,
        "completion": content[:200],
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-subject", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="optional cap after sampling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--out", default="mmlu_subset")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for row in ds:
        by_subject[row["subject"]].append(dict(row))
    rng = random.Random(args.seed)
    rows: list[dict] = []
    for subject in sorted(by_subject):
        items = by_subject[subject]
        idx = list(range(len(items)))
        rng.shuffle(idx)
        for i in idx[: args.per_subject]:
            rows.append(items[i])
    if args.limit:
        rows = rows[: args.limit]
    print(f"MMLU questions: {len(rows)} ({len(by_subject)} subjects, per_subject={args.per_subject}, seed={args.seed})", flush=True)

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
            print(f"[{i}/{len(rows)}] {row.get('subject','')} passed={row.get('passed')} total={done}", flush=True)
            if i % 20 == 0:
                payload["summary"] = {
                    "partial": True, "total": i, "passed": done,
                    "accuracy": round(done / i, 4) if i else 0.0,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                save_result(args.out, payload)

    total = len(payload["problems"])
    passed = sum(1 for r in payload["problems"] if r.get("passed"))
    payload["summary"] = {
        "total": total, "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "prompt_style": "zero-shot, greedy grammar-constrained single letter (A/B/C/D)",
        "dataset": "cais/mmlu (MIT), fixed stratified subset",
    }
    save_result(args.out, payload)
    print("SUMMARY", json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
