"""Model profiles for the 8GB target.

Add a profile here, then start it with scripts/serve.ps1 (or the profile's
dedicated script) and select it for benchmarks with HIKARI_PROFILE.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelProfile:
    name: str
    gguf: Path
    ctx: int
    kv: str = "q8_0"
    batch: int = 1024
    ubatch: int = 256
    parallel: int = 1
    load_mode: str = "none"
    checkpoints: int = 0
    cache_ram: int = 0
    license: str = ""
    note: str = ""
    quant: str = ""
    weights_gb: float = 0.0
    url: str = ""
    kv_layers: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    extra: tuple[str, ...] = ()
    ngl: str = "all"


PROFILES: dict[str, ModelProfile] = {
    "qwen35-4b": ModelProfile(
        name="qwen35-4b",
        gguf=ROOT / "models" / "qwen35-4b" / "Qwen3.5-4B-Q4_K_M.gguf",
        ctx=262144,
        kv="q4_0",
        batch=512,
        ubatch=128,
        license="Apache-2.0",
        note="262k native; 24 GDN + 8 full-attention layers",
        quant="Q4_K_M",
        weights_gb=2.55,
        kv_layers=8,
        kv_heads=4,
        head_dim=256,
    ),
    "ornith-15-9b": ModelProfile(
        name="ornith-15-9b",
        gguf=ROOT / "models" / "ornith-15-9b" / "Ornith-1.5-9B-Q4_K_M.gguf",
        ctx=131072,
        kv="q4_0",
        batch=256,
        ubatch=64,
        license="MIT",
        note="131k profile for 8GB VRAM; 9B dense, Qwen3.5 hybrid architecture",
        quant="Q4_K_M",
        weights_gb=5.38,
        kv_layers=8,
        kv_heads=4,
        head_dim=256,
    ),
    "gemma4-12b": ModelProfile(
        name="gemma4-12b",
        gguf=ROOT / "models" / "gemma4-12b" / "gemma-4-12b-it-qat-q4_0.gguf",
        ctx=262144,
        kv="q4_0",
        batch=512,
        ubatch=128,
        license="Apache-2.0",
        note="Gemma 4 12B QAT Q4_0; 262k native, sliding-window + global attention",
        quant="Q4_0",
        weights_gb=6.5,
        kv_layers=8,
        kv_heads=8,
        head_dim=256,
        ngl="auto",
    ),
    "gemma4-26b-a4b": ModelProfile(
        name="gemma4-26b-a4b",
        gguf=ROOT / "models" / "gemma4-26b-a4b" / "gemma-4-26B_q4_0-it.gguf",
        ctx=131072,
        kv="q4_0",
        batch=256,
        ubatch=64,
        license="Apache-2.0",
        note="Gemma 4 26B-A4B QAT Q4_0; 3.8B active, 131k profile",
        quant="Q4_0",
        weights_gb=13.45,
        kv_layers=5,
        kv_heads=8,
        head_dim=256,
        ngl="auto",
    ),
    "deepseek-r1-8b": ModelProfile(
        name="deepseek-r1-8b",
        gguf=ROOT / "models" / "deepseek-r1-0528-qwen3-8b" / "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
        ctx=131072,
        kv="q4_0",
        batch=512,
        ubatch=128,
        license="MIT",
        note="DeepSeek-R1-0528-Qwen3-8B; 8B dense, 128k target",
        quant="Q4_K_M",
        weights_gb=4.68,
        kv_layers=36,
        kv_heads=8,
        head_dim=128,
        ngl="auto",
    ),
    "phi4-mini": ModelProfile(
        name="phi4-mini",
        gguf=ROOT / "models" / "phi-4-mini" / "Phi-4-mini-instruct-Q4_K_M.gguf",
        ctx=131072,
        kv="q4_0",
        batch=512,
        ubatch=128,
        license="MIT",
        note="Phi-4-mini-instruct; 3.8B dense, 128k target",
        quant="Q4_K_M",
        weights_gb=2.32,
        kv_layers=32,
        kv_heads=8,
        head_dim=128,
        ngl="auto",
    ),
    "qwen38-27b-q3": ModelProfile(
        name="qwen38-27b-q3",
        gguf=ROOT / "models" / "qwen3.8-27b" / "Qwen3.8-27B-UD-Q3_K_XL.gguf",
        ctx=131072,
        kv="q4_0",
        batch=128,
        ubatch=32,
        load_mode="mmap",
        license="Apache-2.0",
        note="Qwen3.8-27B dense, Q3_K_XL ~13.1GB; 131k",
        quant="Q3_K_XL",
        weights_gb=13.1,
        kv_layers=16,
        kv_heads=4,
        head_dim=256,
        ngl="auto",
    ),
    "ornith-35b-a3b-q4": ModelProfile(
        name="ornith-35b-a3b-q4",
        gguf=ROOT / "models" / "ornith-15-35b-a3b" / "Ornith-1.5-35B-Q4_K_M.gguf",
        ctx=163840,
        kv="q4_0",
        batch=128,
        ubatch=32,
        load_mode="mmap",
        license="MIT",
        note="Ornith 1.5 35B-A3B Q4_K_M ~20.2GB; 163k",
        quant="Q4_K_M",
        weights_gb=20.22,
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
        ngl="auto",
    ),
    "ornith-15-9b-163k": ModelProfile(
        name="ornith-15-9b-163k",
        gguf=ROOT / "models" / "ornith-15-9b" / "Ornith-1.5-9B-Q4_K_M.gguf",
        ctx=163840,
        kv="q4_0",
        batch=256,
        ubatch=64,
        license="MIT",
        note="163k practical maximum on 8GB; measured 30.3 tok/s decode",
        quant="Q4_K_M",
        weights_gb=5.78,
        kv_layers=8,
        kv_heads=4,
        head_dim=256,
        ngl="all",
    ),
    "qwen4-35b-a3b-131k": ModelProfile(
        name="qwen4-35b-a3b-131k",
        gguf=ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ1_S" / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        ctx=131072,
        kv="q4_0",
        batch=256,
        ubatch=64,
        load_mode="",  # mmap/lazy: the 10.7GB n-gram shard is streamed from SSD
        license="Apache-2.0",
        note="Qwen4 35B-A3B IQ1_S (19.8GB on disk); routed experts on CPU, 131k. "
             "Requires ~10GB+ system RAM; cannot meet a 4GB RAM budget.",
        quant="IQ1_S",
        weights_gb=19.8,
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
        extra=("-ot", r"\.ffn_.*_exps\.=CPU"),
    ),
    "qwen4-35b-a3b-q4-xl": ModelProfile(
        name="qwen4-35b-a3b-q4-xl",
        gguf=ROOT / "models" / "qwen4-35b-a3b" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        ctx=131072,
        kv="q4_0",
        batch=4096,
        ubatch=4096,
        load_mode="mmap",
        license="Apache-2.0",
        note="Qwen4-35B-A3B UD-Q4_K_XL: weights 24.72GB + Engram 11.52GB on SSD; experts CPU, 512MiB GPU MoE cache; 64k/128k test",
        quant="Q4_K_XL",
        weights_gb=24.72,
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
        ngl="all",
        extra=(
            "--ple", str(ROOT / "models" / "qwen4-35b-a3b" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            "--cpu-moe", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
            "--fit", "off", "--moe-cache-mib", "512",
        ),
    ),
    "qwen4-35b-a3b-q2-xl": ModelProfile(
        name="qwen4-35b-a3b-q2-xl",
        gguf=ROOT / "models" / "qwen4-35b-a3b" / "UD-Q2_K_XL" / "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
        ctx=131072,
        kv="q4_0",
        batch=4096,
        ubatch=4096,
        load_mode="mmap",
        license="Apache-2.0",
        note="Qwen4-35B-A3B UD-Q2_K_XL: weights 16.16GB + shared Engram 11.52GB on SSD; 100k speed test (use --moe-cache-mib 3072)",
        quant="Q2_K_XL",
        weights_gb=16.16,
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
        ngl="all",
        extra=(
            "--ple", str(ROOT / "models" / "qwen4-35b-a3b" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            "--cpu-moe", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
            "--fit", "off", "--moe-cache-mib", "512",
        ),
    ),
    "qwen4-35b-a3b-iq2-xxs": ModelProfile(
        name="qwen4-35b-a3b-iq2-xxs",
        gguf=ROOT / "models" / "qwen4-35b-a3b" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        ctx=131072,
        kv="q4_0",
        batch=4096,
        ubatch=4096,
        load_mode="mmap",
        license="Apache-2.0",
        note="Qwen4-35B-A3B UD-IQ2_XXS: weights 11.88GB + shared Engram 11.52GB on SSD; 100k speed test (use --moe-cache-mib 3072)",
        quant="IQ2_XXS",
        weights_gb=11.88,
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
        ngl="all",
        extra=(
            "--ple", str(ROOT / "models" / "qwen4-35b-a3b" / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
            "--cpu-moe", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
            "--fit", "off", "--moe-cache-mib", "512",
        ),
    ),
    "bonsai-25-27b-q2": ModelProfile(
        name="bonsai-25-27b-q2",
        gguf=ROOT / "models" / "bonsai-25-27b" / "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        ctx=131072,
        kv="q4_0",
        batch=256,
        ubatch=64,
        load_mode="mmap",
        license="Apache-2.0",
        note="Ternary Bonsai 2.5 27B Q2_0 (upstream llama.cpp); Q4 KV; 131k test",
        quant="Q2_0 (ternary)",
        weights_gb=7.67,
        kv_layers=16,
        kv_heads=4,
        head_dim=256,
        ngl="auto",
        extra=("--min-p", "0"),
    ),
    "bonsai-25-27b-ptq": ModelProfile(
        name="bonsai-25-27b-ptq",
        gguf=ROOT / "models" / "bonsai-25-27b" / "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        ctx=131072,
        kv="q4_0",
        batch=256,
        ubatch=64,
        load_mode="mmap",
        license="Apache-2.0",
        note="Ternary Bonsai 2.5 27B PTQ1_0 (5.99GB, PrismML fork); Q4 KV; 131k test",
        quant="PTQ1_0 (ternary)",
        weights_gb=5.99,
        kv_layers=16,
        kv_heads=4,
        head_dim=256,
        ngl="auto",
        extra=("--min-p", "0"),
    ),
    "qwen4-35b-a3b-q4": ModelProfile(
        name="qwen4-35b-a3b-q4",
        gguf=ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Q4_K_M.gguf",
        ctx=131072,
        kv="q4_0",
        batch=128,
        ubatch=32,
        load_mode="mmap",
        license="Apache-2.0",
        note="35B-A3B MoE; Q4_K_M ~35.5GB, needs ~38GB resident",
        quant="Q4_K_M",
        weights_gb=35.5,
        url="https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF",
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
    ),
    "qwen4-35b-a3b-q3": ModelProfile(
        name="qwen4-35b-a3b-q3",
        gguf=ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Q3_K_M.gguf",
        ctx=131072,
        kv="q4_0",
        batch=128,
        ubatch=32,
        load_mode="mmap",
        license="Apache-2.0",
        note="35B-A3B MoE; Q3_K_M ~28.5GB, needs ~31GB resident",
        quant="Q3_K_M",
        weights_gb=28.5,
        url="https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF",
        kv_layers=10,
        kv_heads=2,
        head_dim=256,
    ),
}


def get_profile(name: str | None) -> ModelProfile:
    key = name or "qwen35-4b"
    if key not in PROFILES:
        raise KeyError(f"unknown profile {key!r}; choices: {sorted(PROFILES)}")
    return PROFILES[key]
