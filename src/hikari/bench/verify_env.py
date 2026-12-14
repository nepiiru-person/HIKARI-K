"""Capture verifiable environment facts (config, hashes, VRAM) into results/env.json."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from ..client import LlamaClient
from ..config import LLAMA_SERVER, MODEL_GGUF, RESULTS_DIR
from .common import env_info, gpu_snapshot


def gguf_config(path: Path) -> dict:
    f = open(path, "rb")
    try:
        assert f.read(4) == b"GGUF"
        version = struct.unpack("<I", f.read(4))[0]
        ntensors = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]

        def rdstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rdval(t):
            if t == 0:
                return f.read(1)[0]
            if t == 1:
                return struct.unpack("<b", f.read(1))[0]
            if t == 2:
                return struct.unpack("<H", f.read(2))[0]
            if t == 3:
                return struct.unpack("<h", f.read(2))[0]
            if t == 4:
                return struct.unpack("<I", f.read(4))[0]
            if t == 5:
                return struct.unpack("<i", f.read(4))[0]
            if t == 6:
                return struct.unpack("<f", f.read(4))[0]
            if t == 7:
                return f.read(1)[0] == 1
            if t == 8:
                return rdstr()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                return [rdval(et) for _ in range(n)]
            if t == 10:
                return struct.unpack("<q", f.read(8))[0]
            if t == 11:
                return struct.unpack("<d", f.read(8))[0]
            if t == 12:
                return f.read(struct.unpack("<Q", f.read(8))[0])
            raise ValueError(t)

        out = {"gguf_version": version, "tensors": ntensors}
        for _ in range(nkv):
            k = rdstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = rdval(t)
            if isinstance(v, bytes):
                v = f"<{len(v)} bytes>"
            if k.startswith("qwen35.") or k.startswith("general."):
                out[k] = v
        return out
    finally:
        f.close()


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def main() -> None:
    c = LlamaClient()
    props = c.props() if c.health() else {}
    payload = {
        "env": env_info(),
        "gpu_now": gpu_snapshot(),
        "model_path": str(MODEL_GGUF),
        "model_bytes": MODEL_GGUF.stat().st_size if MODEL_GGUF.exists() else None,
        "model_sha256": sha256(MODEL_GGUF) if MODEL_GGUF.exists() else None,
        "gguf": gguf_config(MODEL_GGUF) if MODEL_GGUF.exists() else {},
        "llama_server": str(LLAMA_SERVER),
        "llama_server_sha256": sha256(LLAMA_SERVER) if LLAMA_SERVER.exists() else None,
        "server_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
        "server_slots": props.get("total_slots"),
        "server_build": props.get("build_info"),
        "server_args": {
            "ctx": 262144, "ngl": 99, "device": "CUDA0", "flash_attn": "on",
            "cache_k": "q4_0", "cache_v": "q4_0", "batch": 2048, "ubatch": 512,
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "env.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("server_ctx", "model_bytes", "model_sha256")}, indent=2))


if __name__ == "__main__":
    main()
