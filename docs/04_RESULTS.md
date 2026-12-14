# Benchmark results (measured)

Generated: 2026-12-06 14:16:33

All numbers are measured on this machine, not quoted from model cards.
Model: Qwen3.5-4B Q4_K_M (Apache-2.0), llama.cpp b13023.

- Long-context profile: 262,144 ctx, Q4_0 KV, flash attention, `--ubatch-size 128`.
- Capability profile: 16,384 ctx, Q8_0 KV, one slot (HumanEval/MBPP/GSM8K/agentic).
- Capability scores therefore do not use the 262k KV quantization.

## Hardware

- RTX 2080 SUPER 8GB (CUDA0; desktop uses ~1GB), GTX 1650 4GB unused
- Intel i3-12100F (4C/8T), 15.7GB RAM, Windows

## Summary

| Suite | Metric | Result | Wall time |
|---|---|---|---|
| Needle | exact match @ 4 settings | 4/4 (100%) | peak 7361 MiB |
| HumanEval | pass@1 | 125/164 (76.2%) | 281.2s |
| MBPP | pass@1 | 57/100 (57.0%) | 143.4s |
| GSM8K | accuracy | 94/100 (94.0%) | 292.2s |
| Agentic (repo repair) | resolved | 6/7 (86%) | avg 16.43 steps |
| HIMA >262k (retrieval) | exact | yes (1,141,965 tokens, 1001 chunks) | 6.55s |

## Needle-in-a-Haystack detail

| target tokens | depth | prompt tokens | exact | answer | prefill tok/s | peak VRAM MiB |
|---:|---:|---:|:---:|---|---:|---:|
| 8192 | 0.5 | 8260 | yes | K7-ALPHA-391 | 1934.6 | 7286 |
| 32768 | 0.5 | 32837 | yes | K7-ALPHA-391 | 1971.78 | 7286 |
| 131072 | 0.5 | 131139 | yes | K7-ALPHA-391 | 1099.36 | 7286 |
| 262144 | 0.5 | 261701 | yes | K7-ALPHA-391 | 694.04 | 7361 |

## HumanEval detail

- Dataset: openai/openai_humaneval (MIT); prompt: zero-shot, continue after docstring, temp=0.0
- Failures: 39 / 164

| task | passed | note |
|---|---|---|
| HumanEval/8 | no | e "P:\AI Program\AI\results\tmp\he_ztyq5viq\solution.py", line 26, in check     assert candidate([]) == (0, 1)            ^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/12 | no | results\tmp\he_fw8x_9tp\solution.py", line 29, in check     assert candidate(['x', 'y', 'z']) == 'x'            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/14 | no | s)   File "P:\AI Program\AI\results\tmp\he_movrv9zy\solution.py", line 26, in check     assert candidate('') == []            ^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/25 | no | e)   File "P:\AI Program\AI\results\tmp\he_25vqtwvt\solution.py", line 29, in check     assert candidate(2) == [2]            ^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/26 | no | solution.py", line 32, in check     assert candidate([1, 2, 3, 2, 4, 3, 5]) == [1, 4, 5]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/32 | no |  poly     return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])                         ^^^^^^^^^^^^^^ TypeError: must be real number, not NoneType |
| HumanEval/38 | no | 27, in check     encoded_str = encode_cyclic(str)                   ^^^^^^^^^^^^^ NameError: name 'encode_cyclic' is not defined. Did you mean: 'decode_cyclic'? |
| HumanEval/50 | no | ine 24, in check     encoded_str = encode_shift(str)                   ^^^^^^^^^^^^ NameError: name 'encode_shift' is not defined. Did you mean: 'decode_shift'? |
| HumanEval/54 | no | line 30, in check     assert candidate('eabcdzzzz', 'dddzzzzzzzddeddabc') == True            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/59 | no | tor)   File "P:\AI Program\AI\results\tmp\he_6szonapn\solution.py", line 27, in check     assert candidate(27) == 3            ^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/64 | no | am\AI\results\tmp\he_gb4vtm20\solution.py", line 37, in check     assert candidate("keY") == 2, "Test 5"            ^^^^^^^^^^^^^^^^^^^^^ AssertionError: Test 5 |
| HumanEval/74 | no |  candidate(['hi', 'admin'], ['hI', 'hi', 'hii']) == ['hi', 'admin']            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/81 | no | sert candidate([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/83 | no | _ends)   File "P:\AI Program\AI\results\tmp\he__xm_a2jx\solution.py", line 25, in check     assert candidate(1) == 1            ^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/88 | no | 5, in check     assert candidate([21, 14, 23, 11]) == [23, 21, 14, 11], "Error"            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: Error |
| HumanEval/91 | no | y. I will be productive. will kill It") == 2, "Test 5"            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: Test 5 |
| HumanEval/93 | no | ts if this assert fails 1 (good for debugging!)"            ^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: This prints if this assert fails 1 (good for debugging!) |
| HumanEval/94 | no | ing!)"            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: This prints if this assert fails 1 (good for debugging!) |
| HumanEval/95 | no |  error: " + str(candidate({"p":"pineapple", "b":"banana"}))            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: First test error: None |
| HumanEval/102 | no | e "P:\AI Program\AI\results\tmp\he_rdvd0knu\solution.py", line 34, in check     assert candidate(12, 15) == 14            ^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/103 | no | :\AI Program\AI\results\tmp\he_tbv5c70u\solution.py", line 21, in check     assert candidate(1, 5) == "0b11"            ^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/108 | no | n5fh33q\solution.py", line 36, in check     assert candidate([12, 23, 34, -45, -56, 0]) == 5            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/120 | no | _jjngwclt\solution.py", line 37, in check     assert candidate([-3, -4, 5], 3) == [-4, -3, 5]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/124 | no | \AI\results\tmp\he_7sbpxp0f\solution.py", line 39, in check     assert candidate('03-11-2000') == True            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/125 | no | e "P:\AI Program\AI\results\tmp\he_ld9qi7l4\solution.py", line 34, in check     assert candidate("aaabb") == 2            ^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/126 | no |  assert fails 7 (good for debugging!)"            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: This prints if this assert fails 7 (good for debugging!) |
| HumanEval/127 | no | results\tmp\he__qi6v7ty\solution.py", line 44, in check     assert candidate((1, 2), (2, 3)) == "NO"            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError |
| HumanEval/129 | no | \tmp\he_aghxks41\solution.py", line 42, in dfs     if path < min_val:        ^^^^^^^^^^^^^^ TypeError: '<' not supported between instances of 'list' and 'float' |
| HumanEval/130 | no | olution.py", line 31, in tri     next_val = prev + prev_prev + result[i + 1]                                   ~~~~~~^^^^^^^ IndexError: list index out of range |
| HumanEval/132 | no | ints if this assert fails 1 (good for debugging!)"            ^^^^^^^^^^^^^^^^^^^^^^^^^ AssertionError: This prints if this assert fails 1 (good for debugging!) |

## Agentic tasks

| task | resolved | steps | agent claimed success |
|---|---:|---:|---:|
| bigrepo | yes | 9 | yes |
| csv | no | 14 | no |
| intervals | yes | 13 | yes |
| lru | yes | 20 | yes |
| multifile | yes | 10 | yes |
| ratelimit | yes | 25 | no |
| slugify | yes | 24 | no |

## HIMA beyond 262k (retrieval, not attention)

- Document: ~1,141,965 tokens in 1001 chunks
- Retrieved evidence: 15,677 prompt tokens
- Exact match: yes; 6.55s; peak 5211 MiB
- This is BM25 retrieval + reading selected chunks. The model never attends over 1M tokens.

## Comparison caveat (important)

The December 2026 leaderboards rank **Claude Fable 5.2** first (BenchLM 93.2,
BenchLeader 83.8; 1M context). Those are composite scores over public *and
proprietary* benchmarks, produced by closed models that cannot be executed in
this environment. The table above is a different, narrower protocol (zero-shot,
4-bit weights, Q4/Q8 KV, 4B parameters). It must not be presented as a head-to-head
win or loss against Claude Fable 5.2. See `docs/01_FEASIBILITY.md`.

For reference only (not measured here): Qwen3.5-4B's own card reports
MMLU-Pro 79.1 and LongBench-v2 50.0, with 262k native context (Apache-2.0).
