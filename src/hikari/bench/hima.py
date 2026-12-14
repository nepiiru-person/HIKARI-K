"""HIMA retrieval beyond the native 262k window (retrieval, not attention)."""
from __future__ import annotations

import argparse
import json
import threading
import time

from ..client import LlamaClient
from ..config import DATASETS_DIR
from ..memory import HikariMemory
from .common import env_info, gpu_snapshot, save_result

NEEDLE = "ARCHIVE NOTE: The vault code is ORION-9-DELTA-42 and it is stored in this paragraph."
CODE = "ORION-9-DELTA-42"


def load_filler() -> str:
    books = sorted((DATASETS_DIR / "gutenberg").glob("*.txt"))
    parts = []
    for b in books:
        t = b.read_text(encoding="utf-8", errors="replace")
        if "*** START OF THE PROJECT GUTENBERG EBOOK" in t:
            t = t.split("*** START OF THE PROJECT GUTENBERG EBOOK", 1)[1]
        parts.append(t)
    text = "\n\n".join(parts)
    while len(text) < 4_200_000:
        text += "\n\n" + text[:2_000_000]
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=3_700_000, help="~1.05M tokens at 3.5 chars/token")
    ap.add_argument("--out", default="hima_1m")
    args = ap.parse_args()
    client = LlamaClient(timeout=1200)
    filler = load_filler()[: args.chars]
    pos = len(filler) // 2
    doc = filler[:pos] + "\n\n" + NEEDLE + "\n\n" + filler[pos:]

    stop = threading.Event()
    peak = {"peak_vram_mib": 0}

    def watch():
        while not stop.is_set():
            for g in gpu_snapshot():
                peak["peak_vram_mib"] = max(peak["peak_vram_mib"], g.get("mem_used_mib", 0))
            time.sleep(1.0)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    t0 = time.time()
    mem = HikariMemory(client)
    mem.ingest(doc, title="gutenberg-1m")
    out = mem.answer("What is the vault code? Reply with only the code.")
    elapsed = time.time() - t0
    stop.set()
    th.join(timeout=2)
    ok = CODE in out["answer"].upper()
    payload = {
        "env": env_info(),
        "mode": "HIMA retrieval (BM25, neighbor expansion) - NOT full attention",
        "doc_chars": len(doc),
        "doc_tokens_estimate": sum(c.tokens for c in mem.chunks),
        "chunks": len(mem.chunks),
        "selected_chunks": out["chunks"],
        "answer": out["answer"][:500],
        "exact_match": ok,
        "prompt_tokens": out["prompt_tokens"],
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mib": peak["peak_vram_mib"],
    }
    print(json.dumps(payload, ensure_ascii=False)[:2000])
    save_result(args.out, payload)


if __name__ == "__main__":
    main()
