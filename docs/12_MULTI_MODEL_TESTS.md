# Multi-model test: Qwen3.8, Ornith 1.5, Gemma 4, Phi-4, DeepSeek

Hardware: RTX 2080 SUPER 8GB (desktop ~1GB), i3-12100F 4C/8T, 15.72GB RAM.
All runs: Q4/Q3 GGUF, `llama-server`, Q4_0 KV, flash-attention, `-ngl auto`
(`--fit on`), mmap, one slot, `--ctx-checkpoints 0 --cache-ram 0`.

> **Important:** if the previous 4GB system-RAM limit is still in force, **every
> model below fails**. The smallest measured server RSS is Phi-4-mini at 4.3GB
> (13k context); the larger models are 7.5–11GB before context. A 4GB budget
> cannot even hold the 6.5GB Gemma 12B Q4 file, let alone run it.

## Measured points (not yet the full target context for every model)

| Model | Quant | Context used | Prefill | Decode (64 tok) | Server RSS | VRAM peak | Target | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| Qwen3.8-27B | UD-Q3_K_XL 12.2GB | 28,074 | 32.9 t/s | **1.64 t/s** | 10.9 GB | 7.25 GB | 131k / 10+ | **fail** |
| Ornith-1.5-35B-A3B | Q4_K_M 20.2GB | 3,456 (aborted) | **13.8 t/s** | — | 7.19 GB | 7.18 GB | 163k / 15+ | **fail** |
| Gemma4-12B | QAT Q4_0 6.5GB | 24,956 | 506.8 t/s | **20.2 t/s** | ~7.3 GB | 7.66 GB | 262k / 25+ | **fail** |
| Gemma4-12B | QAT Q4_0 6.5GB | 59,659 | 305.2 t/s | **13.45 t/s** | ~7.4 GB | 7.38 GB | 262k / 25+ | fail |
| Gemma4-12B | QAT Q4_0 6.5GB | **127,498** | **160.6 t/s** | **4.41 t/s** | **7.93 GB** | **6.46 GB** | 131k / 25+ | 131kは動作、25+は不可 |
| Gemma4-26B-A4B | QAT Q4_0 13.45GB | 27,285 | 104.9 t/s | **22.28 t/s** | 8.3 GB | 7.22 GB | 131k / 15+ | 30k passes, 131k too slow |
| Phi-4-mini | Q4_K_M 2.32GB | 12,833 | 1,129 t/s | **26.7 t/s** | 4.3 GB | 7.32 GB | 131k Q4 | 13k ok |
| Phi-4-mini | Q4_K_M 2.32GB | 118,616 | 429.7 t/s | **6.37 t/s** | 8.4 GB | 7.31 GB | 131k Q4 | 128k slow |
| DeepSeek-R1-0528-Qwen3-8B | Q4_K_M 4.68GB | 27,808 | 378.5 t/s | **7.65 t/s** | ~8.5 GB | 7.30 GB | 131k Q4 | fail at 131k |

## Target verdicts

| Requested target | Result |
|---|---|
| Qwen3.8-27B, 131k, 10+ t/s, Q3/Q4 | **Not achievable.** 28k already 1.64 t/s; 131k would offload more layers and be slower. |
| Ornith-1.5 35B-A3B, 163k, 15+ t/s, Q4 | Pending measurement; 20.2GB weights + 163k KV cannot be resident in 8GB VRAM + 15.7GB RAM without CPU/SSD offload, so 15+ is very unlikely. |
| Gemma4-12B, 262k, 25+ t/s, Q4 | **Not achievable.** 32k = 20.2 t/s; 64k = 13.45 t/s; **131k = 4.41 t/s** (127,498 tokens, 13.5 min prefill, host RSS 7.93GB, VRAM 6.46GB). 262k is worse. |
| Gemma4-26B-A4B, 131k, 15+ t/s, Q3/Q4 | **Not achievable at 131k.** 30k = 22.3 t/s, but a 131k run dropped to 23 t/s prefill (paging) and was aborted; the 4-core CPU cannot prefill 3.8B active experts over 131k in reasonable time. |

## Why

- **Capacity:** Q4 Gemma12 6.5GB + 262k KV ≈ 11.2GB > 8GB; Qwen27 Q3 12.2GB +
  KV ≈ 14.6GB; Gemma26 Q4 13.45GB + KV ≈ 15GB; Ornith35 Q4 20.2GB + KV ≈ 21GB.
- **CPU offload:** the i3-12100F has 4 cores. Once layers/experts move to CPU,
  prefill and decode are limited by CPU AVX math + system RAM bandwidth, not by
  the 2080 SUPER.
- **Swap:** loading 10–20GB models with 15.7GB RAM causes paging; the 131k
  Gemma26 test fell to 23 t/s prefill and would take >1 hour.
- **KV cache:** hybrid attention helps, but does not remove the weight-capacity
  problem. Ornith 35B and Qwen27 simply do not fit.

## What would meet the targets

| Target | Suggested hardware |
|---|---|
| Qwen3.8-27B Q3/Q4, 131k, 10+ | 24GB GPU (Q3) / 32GB (Q4) |
| Ornith35-A3B Q4, 163k, 15+ | 24–32GB GPU with MoE CPU offload, or 48GB resident |
| Gemma4-12B Q4, 262k, 25+ | 16GB GPU (Q4 weights + Q4 KV) |
| Gemma4-26B-A4B Q4, 131k, 15+ | 24GB GPU (Q4 + KV) |
| Phi-4-mini Q4, 131k | 12GB GPU for 25+; 8GB gives ~6 t/s at 128k |
| DeepSeek-R1-8B Q4, 131k | 16GB GPU; 8GB gives ~7 t/s at 28k |

The 8GB 2080 SUPER is a good 4B/9B long-context card (Qwen3.5-4B 262k, Ornith
9B 131k). It is not a 12–35B long-context card.
