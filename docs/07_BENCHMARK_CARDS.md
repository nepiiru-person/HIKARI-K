# Benchmark cards

Exactly what was run, so the numbers can be interpreted (and criticized) fairly.

## Needle-in-a-haystack

- Filler: six public-domain Project Gutenberg books, concatenated and repeated.
- Needle: `IMPORTANT MEMO: The secret passcode is K7-ALPHA-391...`
- Depth: 0.5 (middle). Target lengths: 8,192 / 32,768 / 131,072 / 262,144.
- Question: "What is the secret passcode? Reply with only the passcode."
- Metric: normalized exact match containing `K7ALPHA391`.
- Cache control: a random nonce in the system prompt forces a cold prefill.
- The 262,144 request uses a 261,632-token document plus template/question/output,
  totaling 261,701 prompt tokens.
- Server: 262k profile (Q4_0 KV, `--ubatch-size 128`, `--parallel 1`).
- This tests **retrieval**, not multi-hop reasoning over 262k.

## HumanEval

- Dataset: `openai/openai_humaneval`, test split, 164 problems (MIT).
- Prompt: system "expert Python programmer, code only"; user "Complete the
  following function. Continue after the docstring" + the dataset prompt.
- Decoding: greedy (temperature 0), max 384 tokens, thinking disabled.
- Extraction: code fences unwrapped; trailing prose/harness removed; if the model
  returns a bare body, the function signature/docstring from the prompt is
  prepended and the 4-space body indentation is restored.
- Execution: generated file + official `check(entry_point)` in a subprocess,
  15s timeout, isolated Python (`-I`).
- One sample. This is **pass@1**, not pass@k.
- Caveat: HumanEval is public and likely in pretraining data.

## MBPP

- Dataset: `google-research-datasets/mbpp`, test split (CC-BY-4.0; evaluation only).
- Subset: 100 problems, shuffled with seed 0 (time-bounded subset; labeled in JSON).
- Prompt includes the task text and the visible assertions (zero-shot).
- Extraction/execution as HumanEval; tests come from `test_list`.
- One sample, greedy, 384 tokens.
- Caveat: visible tests in the prompt make this easier than a blind benchmark.

## GSM8K

- Dataset: `openai/gsm8k` main, test split (MIT), first 100 items.
- Prompt: "Show brief step-by-step reasoning, then `#### <number>`."
- Greedy, max 768 tokens, thinking disabled.
- Metric: numeric exact match against the gold `####` value.

## Agentic repo repair

- Five original repositories under `benchmarks/agentic/` (MIT), plus two larger
  ones (`bigrepo`, `multifile`); 7 tasks total. Each has a real bug and visible
  tests. CSV is a known hard failure; the other six resolve.
- The agent sees `task.md` and the repo (not the hidden tests).
- Tools: list/read/write/edit, run allowed commands, finish. Max 24 steps.
- After the agent exits, the harness copies `hidden/` tests into the workspace and
  runs them with its own Python. A task counts as resolved only if hidden tests
  pass, regardless of what the agent claimed.
- This is small (5 tasks) but **uncontaminated**, unlike HumanEval/MBPP.
