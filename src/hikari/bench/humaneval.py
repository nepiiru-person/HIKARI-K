"""HumanEval (MIT) pass@1 harness with sandboxed execution."""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..client import LlamaClient
from ..sandbox import run_python_file, temp_workspace
from .common import env_info, save_result

SYSTEM = ("You are an expert Python programmer. Output only valid Python code, no markdown fences, "
          "no explanation. The code must be self-contained: include every import and every helper function.")


def extract_code(text: str) -> str:
    text = text.replace("\r\n", "\n")
    if "```" in text:
        blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text, re.S | re.I)
        if blocks:
            text = max(blocks, key=len).strip("\n")
    else:
        text = text.lstrip("\n")
    # Drop obvious trailing prose / example harness.
    cut = len(text)
    for marker in ("\nif __name__", "\n# Test", "\nprint(", "\nassert "):
        i = text.find(marker)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].rstrip() + "\n"


def _restore_body_indent(code: str) -> str:
    """The server trims leading whitespace from the first content line.

    For a body continuation, restore the 4-space function indentation. If the
    whole body is flush-left, indent every line.
    """
    lines = code.splitlines()
    if not lines or not lines[0] or lines[0][0].isspace():
        return code
    rest = [ln for ln in lines[1:] if ln.strip()]
    if rest and rest[0][:1].isspace():
        lines[0] = "    " + lines[0]
    else:
        lines = [("    " + ln) if ln.strip() else ln for ln in lines]
    return "\n".join(lines)


PRELUDE = (
    "from typing import *\n"
    "import math, collections, itertools, re, heapq, bisect, functools, string\n\n"
)


def _defines(code: str, name: str) -> bool:
    return re.search(rf"^\s*def\s+{re.escape(name)}\s*\(", code, re.M) is not None


def build_solution(problem: dict, completion: str) -> str:
    code = extract_code(completion)
    stripped = code.lstrip()
    entry = problem["entry_point"]
    imports = "\n".join(
        line for line in problem["prompt"].splitlines()
        if line.startswith(("import ", "from "))
    )
    # A helper-only continuation (e.g. "def is_prime..." then the body) must be
    # nested inside the original function, not treated as a standalone file.
    if stripped.startswith(("def ", "class ")) and not _defines(code, entry):
        import textwrap
        nested = textwrap.indent(code, "    ")
        return PRELUDE + problem["prompt"].rstrip("\n") + "\n" + nested
    if stripped.startswith(("def ", "class ", "from ", "import ")):
        if stripped.startswith(("def ", "class ")) and imports:
            return PRELUDE + imports + "\n\n" + code
        return PRELUDE + code
    return PRELUDE + problem["prompt"].rstrip("\n") + "\n" + _restore_body_indent(code)


def make_parsable(code: str) -> str:
    """Drop trailing prose until the code parses."""
    import ast
    try:
        ast.parse(code)
        return code
    except SyntaxError:
        pass
    lines = code.splitlines()
    for cut in range(len(lines) - 1, 0, -1):
        candidate = "\n".join(lines[:cut])
        try:
            ast.parse(candidate)
            return candidate + "\n"
        except SyntaxError:
            continue
    return code


def run_problem(problem: dict, max_tokens: int, temperature: float) -> dict:
    client = LlamaClient(timeout=900)
    prompt = problem["prompt"]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Complete the following Python function. Continue after the docstring.\n\n" + prompt},
    ]
    t0 = time.time()
    try:
        res = client.chat(
            messages, temperature=temperature, max_tokens=max_tokens, enable_thinking=False,
            stop=["\n\nclass ", "\n\nif __name__", "\n\n# Test", "\n\nprint("], timeout=900,
        )
        completion = res.content
    except Exception as exc:  # noqa: BLE001
        return {"task_id": problem["task_id"], "passed": False, "error": f"model: {exc}", "elapsed_s": time.time() - t0}
    solution = build_solution(problem, completion)
    solution = make_parsable(solution)
    work = temp_workspace("he_")
    test_code = problem["test"] + f"\ncheck({problem['entry_point']})\n"
    path = work / "solution.py"
    path.write_text(solution + "\n\n" + test_code, encoding="utf-8")
    result = run_python_file(path, timeout=15, workdir=work)
    return {
        "task_id": problem["task_id"],
        "passed": result.ok,
        "returncode": result.returncode,
        "error": "" if result.ok else result.output[-2000:],
        "completion": completion[:4000],
        "solution": solution[:8000],
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "elapsed_s": round(time.time() - t0, 2),
        "run_s": round(result.elapsed_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0, help="0-based first problem index")
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="humaneval")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    problems = list(ds)
    if args.start:
        problems = problems[args.start:]
    if args.limit:
        problems = problems[: args.limit]
    print(f"HumanEval problems: {len(problems)} (start={args.start})", flush=True)

    payload = {"env": env_info(), "config": vars(args), "problems": []}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_problem, p, args.max_tokens, args.temperature): p for p in problems}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                p = futures[fut]
                row = {"task_id": p["task_id"], "passed": False, "error": f"harness: {exc}"}
            payload["problems"].append(row)
            done = sum(1 for r in payload["problems"] if r.get("passed"))
            print(f"[{i}/{len(problems)}] {row['task_id']} passed={row.get('passed')} total_pass={done}", flush=True)

    total = len(payload["problems"])
    passed = sum(1 for r in payload["problems"] if r.get("passed"))
    payload["summary"] = {
        "total": total, "passed": passed,
        "pass@1": round(passed / total, 4) if total else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "prompt_style": "zero-shot, continue after docstring, temp=" + str(args.temperature),
        "dataset": "openai/openai_humaneval (MIT)",
    }
    save_result(args.out, payload)
    print("SUMMARY", json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
