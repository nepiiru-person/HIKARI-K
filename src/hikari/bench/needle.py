"""Needle-in-a-haystack at long context, including the native 262,144-token limit."""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from ..client import LlamaClient
from ..config import CTX_SIZE, DATASETS_DIR
from .common import env_info, gpu_snapshot, save_result

NEEDLE = "IMPORTANT MEMO: The secret passcode is K7-ALPHA-391. This code must be quoted exactly."
QUESTION = "What is the secret passcode? Reply with only the passcode, nothing else."
PASSCODE = "K7-ALPHA-391"


def load_filler() -> str:
    books = sorted((DATASETS_DIR / "gutenberg").glob("*.txt"))
    if not books:
        raise SystemExit("No Gutenberg text found in datasets/gutenberg")
    chunks = []
    for b in books:
        t = b.read_text(encoding="utf-8", errors="replace")
        # Drop the Project Gutenberg header/footer when present.
        for marker in ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** END OF THE PROJECT GUTENBERG EBOOK"):
            if marker in t:
                t = t.split(marker, 1)[1] if "START" in marker else t.split(marker, 1)[0]
        chunks.append(t.strip())
    text = "\n\n".join(chunks)
    # Repeat if the corpus is smaller than the largest target.
    while len(text) < 3_000_000:
        text += "\n\n" + text[:1_500_000]
    return text


def build_document(client: LlamaClient, target_tokens: int, depth: float, filler_tokens: list[int]) -> tuple[str, int]:
    needle_tokens = client.tokenize(NEEDLE)
    # Reserve room for the chat template, system prompt, question, and output.
    max_doc = max(1024, CTX_SIZE - 512)
    budget = max(1024, min(target_tokens, max_doc) - len(needle_tokens))
    body = filler_tokens[:budget]
    pos = int(len(body) * depth)
    tokens = body[:pos] + needle_tokens + body[pos:]
    return client.detokenize(tokens), len(tokens)


def run_one(client, filler_tokens, target_tokens: int, depth: float, max_tokens: int = 64) -> dict:
    import uuid
    nonce = uuid.uuid4().hex[:12]  # defeats llama.cpp prompt-cache reuse; keeps timing honest
    doc, doc_tokens = build_document(client, target_tokens, depth, filler_tokens)
    messages = [
        {"role": "system", "content": f"Session nonce {nonce}. You are a meticulous retrieval assistant. Answer only from the document."},
        {"role": "user", "content": doc + "\n\n--- END OF DOCUMENT ---\n\n" + QUESTION},
    ]
    stop = threading.Event()
    peak = {"peak_vram_mib": 0}

    def watch():
        while not stop.is_set():
            for g in gpu_snapshot():
                peak["peak_vram_mib"] = max(peak["peak_vram_mib"], g.get("mem_used_mib", 0))
            time.sleep(1.5)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    t0 = time.time()
    try:
        res = client.chat(
            messages, temperature=0.0, max_tokens=max_tokens, enable_thinking=False,
            timeout=7200,
        )
        err = ""
    except Exception as exc:  # noqa: BLE001
        res, err = None, str(exc)
    elapsed = time.time() - t0
    stop.set()
    th.join(timeout=3)
    answer = (res.content if res else "").strip()
    norm = "".join(ch for ch in answer.upper() if ch.isalnum())
    ok = "K7ALPHA391" in norm
    out = {
        "target_tokens": target_tokens,
        "document_tokens": doc_tokens,
        "depth": depth,
        "nonce": nonce,
        "prompt_tokens": res.prompt_tokens if res else 0,
        "completion_tokens": res.completion_tokens if res else 0,
        "elapsed_s": round(elapsed, 2),
        "prefill_tok_s": round((res.prompt_tokens if res else 0) / elapsed, 2) if elapsed else 0,
        "peak_vram_mib": peak["peak_vram_mib"],
        "answer": answer[:500],
        "exact_match": ok,
        "error": err,
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="8192,32768,131072,262144")
    ap.add_argument("--depths", default="0.5")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default="needle")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",")]
    depths = [float(x) for x in args.depths.split(",")]
    client = LlamaClient(timeout=7200)
    if not client.health():
        raise SystemExit("llama-server is not running")
    props = client.props()
    print("ctx:", props.get("default_generation_settings", {}).get("n_ctx"), flush=True)

    filler_text = load_filler()
    filler_tokens = client.tokenize(filler_text)
    print(f"filler tokens: {len(filler_tokens)}", flush=True)

    payload = {
        "env": env_info(),
        "ctx_size": CTX_SIZE,
        "props": {"ctx": props.get("default_generation_settings", {}).get("n_ctx")},
        "runs": [],
    }
    for n in lengths:
        for d in depths:
            if n > CTX_SIZE:
                continue
            run = run_one(client, filler_tokens, n, d, args.max_tokens)
            payload["runs"].append(run)
            save_result(args.out, payload)

    hits = sum(1 for r in payload["runs"] if r["exact_match"])
    payload["summary"] = {
        "runs": len(payload["runs"]),
        "hits": hits,
        "accuracy": hits / len(payload["runs"]) if payload["runs"] else 0.0,
    }
    save_result(args.out, payload)
    print("SUMMARY", json.dumps(payload["summary"]))


if __name__ == "__main__":
    main()
