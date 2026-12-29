"""Generic warmup prompts shared by Qwen4 launchers and the background tuner.

The prompts are deliberately generic and differ from the TUI benchmark prompts
so benchmark numbers are not inflated by warming the exact evaluation prompt.
Machine-specific warmup enablement/thresholds live in ``tuning.json``.
"""
from __future__ import annotations

WARMUP_MAX_TOKENS = 64
WARMUP_SYSTEM_PROMPT = "You are a helpful assistant. Answer in the user's language."
WARMUP_PROMPTS: tuple[tuple[str, str], ...] = (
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
