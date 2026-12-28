"""Shared local tuning for Qwen4 IQ2_XXS loop1 / long-context Vision.

Measured on the local RTX 2080 SUPER 8GB + GTX 1650 4GB / i3-12100F / 16GB RAM
machine with ``vendor/llama-qwen4-loop/llama-server.exe`` (CUDA sm75):

* GPU1 mmproj + MoE cache 4608 MiB + batch 4096 + ubatch 2048 + layer-major env
* RSS trim threshold 7500 MB (avoid repeated working-set trims during inference)
* Short generic warmup after load (14 prompts x 64 tokens, about 26 s)

The warmup prompts are intentionally generic and differ from the TUI test
matrix prompts so benchmark numbers are not inflated by warming exact prompts.
"""
from __future__ import annotations

IQ2_LOOP1_VISION_LONG_CACHE_MIB = 4608
IQ2_LOOP1_VISION_LONG_BATCH = 4096
IQ2_LOOP1_VISION_LONG_UBATCH = 2048
IQ2_LOOP1_VISION_LONG_THREADS = 8
IQ2_LOOP1_VISION_LONG_MMPROJ_DEVICE = "CUDA1"
# One-shot post-load trim threshold (RSS above this at load completion triggers it).
IQ2_LOOP1_VISION_LONG_TRIM_ABOVE_MB = 7500.0
# Continuous watchdog during inference is avoided (it evicts hot pages and hurts
# decode speed); keep an emergency-only guard with a cooldown instead.
IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_ABOVE_MB = 10000.0
IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_INTERVAL = 2.0
IQ2_LOOP1_VISION_LONG_TRIM_EMERGENCY_COOLDOWN = 30.0

IQ2_LOOP1_VISION_LONG_ENV: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "0,1",
    "LLAMA_QSA_COMPACT_INDEXER": "1",
    "GGML_CUDA_KV_RESIDENT_GATHER": "1",
    "LLAMA_LM_HOST_FAST": "1",
    "GGML_CUDA_HC_PROMPT_FUSE": "1",
    "LLAMA_MOE_LAYER_MAJOR_SERVER": "1",
    "LLAMA_MOE_LAYER_MAJOR": "1",
}

IQ2_LOOP1_VISION_LONG_WARMUP_MAX_TOKENS = 64
IQ2_LOOP1_VISION_LONG_WARMUP_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer in the user's language."
)
IQ2_LOOP1_VISION_LONG_WARMUP_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "warm_en",
        "Explain in three concise bullet points why local LLM inference benefits "
        "from quantized model weights.",
    ),
    (
        "warm_jp",
        "ローカルLLMの応答速度を安定させるためのメモリ管理の注意点を3つ、"
        "簡潔に箇条書きで説明してください。",
    ),
    (
        "warm_code",
        "Write a Python function `gcd(a, b)` that returns the greatest common "
        "divisor iteratively. Include a concise docstring and two assert "
        "examples. Output only the code.",
    ),
    (
        "warm_code_class",
        "Write a Python class `BankAccount` with deposit and withdraw methods. "
        "Include type hints, a short docstring, and one usage example. "
        "Output only the code.",
    ),
    ("warm_science", "Summarize how photosynthesis works in three sentences."),
    ("warm_history", "List four key events of World War II in chronological order."),
    ("warm_json", "Write a JSON object describing a book with title, author, year, and tags."),
    ("warm_recipe", "Give a short recipe for a simple tomato pasta."),
    ("warm_water", "Explain the water cycle in four short steps."),
    ("warm_python", "Compare Python lists and tuples in three concise bullet points."),
    ("warm_haiku", "Write a haiku about autumn in Japanese."),
    ("warm_space", "Describe the difference between a comet and an asteroid in two sentences."),
    (
        "warm_sql",
        "Explain the difference between SQL INNER JOIN and LEFT JOIN with a short "
        "example, in about 100 words.",
    ),
    (
        "warm_https",
        "Explain how HTTPS keeps a web connection secure in four concise bullet points.",
    ),
)
