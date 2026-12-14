# Feasibility: what can and cannot be achieved on this machine

This document separates **verified facts** (with sources), **arithmetic**, and
**my opinion**. The short version: a locally trained model that beats Claude
Fable 5.2 on its benchmarks is not achievable here. A real 262,144-token,
8GB-VRAM agent **is** achievable, and this project implements and measures it.

## 1. Verified facts (as of 2026-12-06)

| Fact | Source |
|---|---|
| The top overall model in December 2026 is **Claude Fable 5.2** (closed, 1M context, BenchLM score 93.2; BenchLeader Index 83.8). | benchlm.ai, benchleader.com (search results, 2026-12) |
| **Qwen3.5-4B** is Apache-2.0, 262,144-token native context, hybrid Gated DeltaNet + periodic full attention. | huggingface.co/Qwen/Qwen3.5-4B; HF API `cardData.license=apache-2.0` |
| Qwen3.5 uses **8 full-attention layers out of 32** (`full_attention_interval=4`), 4 KV heads, head dim 256. | GGUF metadata of `Qwen3.5-4B-Q4_K_M.gguf`, read with a custom GGUF parser |
| HumanEval is MIT; GSM8K is MIT; IFEval is Apache-2.0; MBPP is CC-BY-4.0 (attribution). | Hugging Face dataset card metadata, 2026-12-06 |
| llama.cpp is MIT. | github.com/ggml-org/llama.cpp |

## 2. Why naive 262k on 8GB fails (arithmetic)

For a conventional full-attention 4B model (36 layers, 8 KV heads, head dim 128):

```
KV elements / token = 36 layers x 8 heads x 128 dim x 2 (K and V) = 73,728
FP16                  = 147,456 bytes/token  (~144 KB)
262,144 tokens        = 38.7 GB
4-bit KV (~0.56 B)    = 10.8 GB  -> still does not fit with weights
```

For **Qwen3.5-4B** (8 full-attention layers, 4 KV heads, head dim 256):

```
KV elements / token = 8 x 4 x 256 x 2 = 16,384
FP16               = 32 KB/token -> 8.4 GB at 262k  (too much)
Q4_0 KV            = ~9.2 KB/token -> ~2.4 GB      (fits with 2.55 GB weights)
```

The Gated DeltaNet layers keep a constant-size recurrent state, so they add no
per-token KV. This is why the 262k goal is possible at all on an 8GB card.

**Measured on this machine** (RTX 2080 SUPER 8GB, 15.7GB RAM): the server holds
262,144 tokens at Q4_0 KV + flash attention; peak observed total VRAM during
long-context inference is ~7.66GB **including the desktop's ~1GB**. See
`results/needle.json`.

## 3. Why "beat Claude Fable 5.2" is not achievable here (opinion, with arithmetic)

- **Compute.** Training a 4B model on 1T tokens needs roughly `6 x 4e9 x 1e12 =
  2.4e22` FLOPs. Even generously assuming 6 effective TFLOPS on this GPU, that is
  `~4e9` seconds, i.e. **>100 years**. Frontier training runs use thousands of
  accelerators for weeks or months.
- **Data and evaluation.** The leaderboard composite mixes public and proprietary
  benchmarks. Claude Fable 5.2 is closed and cannot be run locally, so a
  same-protocol head-to-head is impossible on this machine.
- **Memory.** A 1M-token, frontier-quality model cannot be trained or served on
  8GB; the system here serves a 4B open-weight model with 262k native context.
- **Conclusion.** Any claim of "全面超越" (comprehensive superiority) would be
  false. The honest deliverable is a strong, transparent local system with
  measured numbers and a clear gap analysis.

## 4. What this project does achieve

1. **262,144-token native context in 8GB VRAM** (Qwen3.5-4B, Q4_K_M, Q4 KV,
   flash attention), verified with needle retrieval and VRAM telemetry.
2. **Autonomous coding agent** (plan -> inspect -> patch -> run tests -> finish)
   with workspace confinement, command allow-list, timeouts, and hidden-test
   verification.
3. **Reproducible benchmarks**: HumanEval, MBPP (subset), GSM8K (subset),
   Needle, and 5 end-to-end repo-repair tasks with hidden tests.
4. **License ledger** for every model/dataset used.
5. **Gap analysis** and a concrete roadmap.

## 5. Roadmap to close the gap (not implemented here)

- Distill a 4B model with verifier-guided rejection sampling on permissive data.
- Add speculative decoding (draft model) for 2-3x latency.
- Train a 200M-1B "Hikari-Mini" with the same hybrid memory layout to study
  long-context data recipes at small scale (this machine can do ~100M tokens/day).
- Use the 262k context for repository-scale RAG and agent memory, where a 4B
  model can outperform larger models on narrow, tool-grounded tasks.
