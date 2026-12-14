"""HIKARI command line."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .agent import HikariAgent
from .client import LlamaClient
from .config import CTX_SIZE, LLAMA_SERVER, LOGS_DIR, MODEL_GGUF, ROOT
from .sandbox import Workspace


def doctor() -> None:
    c = LlamaClient()
    print("root:", ROOT)
    print("model:", MODEL_GGUF, MODEL_GGUF.exists())
    print("llama-server:", LLAMA_SERVER, LLAMA_SERVER.exists())
    print("server health:", c.health())
    if c.health():
        props = c.props()
        print("ctx:", props.get("default_generation_settings", {}).get("n_ctx"))
        print("slots:", props.get("total_slots"))
        print("modalities:", props.get("modalities"))
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        print(out)
    except Exception as exc:  # noqa: BLE001
        print("nvidia-smi failed:", exc)


def ask(text: str, stream: bool = False) -> None:
    c = LlamaClient()
    res = c.chat([{"role": "user", "content": text}], max_tokens=1024, temperature=0.2)
    print(res.content)
    print(f"\n[{res.prompt_tokens} prompt + {res.completion_tokens} completion, {res.elapsed_s:.1f}s]", file=sys.stderr)


def agent(repo: str, task: str) -> None:
    root = Path(repo).resolve()
    ws = Workspace(root)
    result = HikariAgent(LlamaClient(timeout=1800), ws, verbose=True).run(task)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


def read_long(path: str, question: str) -> None:
    from .memory import HikariMemory
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    mem = HikariMemory(LlamaClient(timeout=1800))
    mem.ingest(text, title=Path(path).name)
    out = mem.answer(question)
    print(out["answer"])
    print(json.dumps({k: v for k, v in out.items() if k != "answer"}, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="hikari")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("ask")
    p.add_argument("text")
    p = sub.add_parser("agent")
    p.add_argument("--repo", required=True)
    p.add_argument("--task", required=True)
    p = sub.add_parser("read")
    p.add_argument("--file", required=True)
    p.add_argument("--question", required=True)
    args = ap.parse_args()
    if args.cmd == "doctor":
        doctor()
    elif args.cmd == "ask":
        ask(args.text)
    elif args.cmd == "agent":
        agent(args.repo, args.task)
    elif args.cmd == "read":
        read_long(args.file, args.question)


if __name__ == "__main__":
    main()
