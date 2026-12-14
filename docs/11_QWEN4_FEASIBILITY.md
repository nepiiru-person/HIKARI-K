# Qwen4-35B-A3B on 8GB + 4GB RAM: feasibility

## Verified facts (2026-12-13)

- `Qwen/Qwen4-35B-A3B` is **Apache-2.0**, 35B total / **3B active** MoE,
  40 layers (10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention) + MoE),
  1,048,576-token native context.
- The checkpoint also contains a **20B n-gram embedding table** and a 2B MTP head.
- GGUF sizes (bartowski / unsloth, verified):
  - **Q4_K_M ~35.5 GB**
  - **Q3_K_M ~28.5 GB**
  - Q2_K ~24.7 GB, IQ2_XXS ~21.2 GB, IQ1_S ~19.2 GB
- KV for 131k: 10 full-attention layers × 2 KV heads × head_dim 256 × 2 (K+V),
  Q4_0 ≈ **0.75 GB** (FP16 ≈ 2.68 GB).

## Why Q4/Q3 cannot run here

Usable budget: **8GB VRAM − 1GB desktop + 4GB RAM = 11GB** (12GB if the desktop
is moved to the GTX 1650).

| Build | Weights | KV 131k | Overhead | Required | vs 11GB |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 35.5 | 0.75 | 1.8 | **38.1 GB** | **−27.1 GB** |
| Q3_K_M | 28.5 | 0.75 | 1.8 | **31.1 GB** | **−20.1 GB** |
| IQ1_S | 21.3 | 0.75 | 1.8 | **23.8 GB** | −12.8 GB |

The 3B "active" figure reduces **compute**, not **capacity**: every routed expert
must be resident or streamed. Even Q2 (24.7GB) does not fit 11GB.

## Why 15 tok/s is not reachable with SSD streaming

At Q3/Q4, 3B active parameters per token is roughly **1.3–1.7 GB of weights read
per token**. 15 tok/s therefore needs **~20–25 GB/s** of sustained effective
bandwidth. A 4GB RAM cache plus a typical SSD cannot provide that, and every miss
adds latency. The 2080 SUPER's 496GB/s VRAM bandwidth would be enough only if the
weights fit in 8GB, which they do not.

At Q4/Q3, the realistic result on 8GB + 4GB is **out-of-memory**, not a slow run.

## What is implemented

- Profiles in `src/hikari/profiles.py`:
  - `qwen4-35b-a3b-q4` (Q4_K_M, 131k)
  - `qwen4-35b-a3b-q3` (Q3_K_M, 131k)
  - `qwen4-35b-a3b-131k` (IQ1_S 19.8GB, experimental)
- `scripts/check_model_fit.py` performs the preflight memory calculation.
- `scripts/serve_qwen4.ps1 -Quant Q4|Q3` refuses to start when the fit check
  fails (use `-Force` only if you have changed the hardware profile).
- No 35GB download was performed, because it cannot run in this configuration.

## What would make it run

| Target | Minimum resident | Suggested hardware |
|---|---:|---|
| Q4_K_M, 131k | ~38 GB | 48GB GPU (or 32GB GPU + n-gram table on CPU/SSD) |
| Q3_K_M, 131k | ~31 GB | 32GB GPU, table offloaded |
| IQ1_S, 131k | ~22 GB | 24GB GPU, table on SSD; quality/perf degraded |

For **15 tok/s** with Q4, use a 48GB-class GPU or a 32GB GPU with the n-gram table
offloaded; the 8GB 2080 SUPER is not sufficient. If the RAM budget is the hard
constraint, the honest choice is to stay with Ornith 9B at 131k (MIT) or Qwen3.5-4B
at 262k, both of which are already measured in this repository.
