# Result files

| File | Contents |
|---|---|
| `env.json` | GGUF config, model SHA-256, llama.cpp build, server context, GPU state |
| `needle.json` | cold-cache needle runs at 8k / 32k / 131k / 262k, peak VRAM, answers |
| `needle_small.json` | raw 8k/32k/131k invocation used to build `needle.json` |
| `needle_262k_test.json` | raw 262k invocation |
| `humaneval.json` | first full run (pre-harness-fix); kept for audit |
| `humaneval_v2.json` | final HumanEval run with self-contained prompt + import prelude |
| `mbpp.json` | MBPP 100-item subset |
| `gsm8k.json` | GSM8K 100-item subset |
| `agentic.json` | five repo-repair tasks with hidden-test verification |
| `agentic_v2.json` | seven-task run with the upgraded agent (search + test gate) |
| `agentic_v3.json` | seven-task run after malformed-tool-call hardening |
| `agentic_final2.json` | final seven-task run with reviewer pass and flat-memory server |
| `memory_*.json` | host RAM / VRAM measurements for mmap vs `--load-mode none` |
| `needle_ornith_131k.json` | Ornith 1.5 9B needle at 131k (130,630 tokens, exact) |
| `memory_ornith_131k_*.json` | Ornith 9B host RAM / VRAM at 13k/109k/127k tokens |
| `memory_ornith9b_163k.json` | Ornith 9B 163k: 161,971 tokens, 30.3 tok/s, 7.9GB VRAM |
| `memory_ornith9b_262k_30k.json` | Ornith 9B 262k auto-fit: 28k, 12.5 tok/s, 6.95GB VRAM |
| `memory_ornith35_q2_16k.json` | Ornith 1.5 35B-A3B Q2_K 16k full input: 15,163 tokens, decode 18.54 tok/s |
| `memory_ornith35_q2_16k_warm.json` | Same, repeat warm: 15,164 tokens, prefill 577.83 / decode 18.96 tok/s |
| `memory_ornith35_q2_128k.json` | Ornith 1.5 35B-A3B Q2_K 128k full input: 128,235 tokens, decode 13.10 tok/s (target missed at 128k) |
| `memory_ornith35_q3_short128k.json` | Ornith 35B Q3_K_M, 128k config short prompt: decode 15.08 tok/s (<18; file deleted) |
| `memory_ornith35_q4_short128k.json` / `memory_ornith35_q4_short16k.json` | Ornith 35B Q4_K_M short prompt: 12.59 / 14.64 tok/s (<18; file deleted) |
| `memory_qwen4_q4_64k.json` | Qwen4-35B-A3B UD-Q4_K_XL at 64k (prefill 46.45 / decode 1.80 tok/s) |
| `memory_qwen4_iq2xxs_100k.json` | Qwen4-35B-A3B UD-IQ2_XXS + b13435 + MoE cache 3072MiB at 100k (prefill 672.34 / decode 22.48 tok/s) |
| `memory_qwen4_q2_100k.json` | Qwen4-35B-A3B UD-Q2_K_XL + b13435 + MoE cache 3072MiB at 100k: 100,440 tokens, prefill 577.12 / decode 15.62 tok/s |
| `memory_qwen4_*_vision_2k/64k/full128k.json` | Qwen4 Vision対応後（mmproj+cache2048）の短文/63k/130,449 tokens満杯の速度実測（`docs/21_QWEN4_SPEED_VISION.md`） |
| `memory_qwen4_iq2xxs_dual_*.json` | Qwen4 IQ2_XXS + mmprojをGTX1650へオフロードした2GPU検証（満杯decode 14.45 tok/s、改善なし） |
| `memory_qwen4_iq2xxs_directio_full128k.json` | DirectIO env + mmap/no-host 満杯検証: RSS 7.67GB/system 15.88GBで削減効果なし |
| `memory_qwen4_iq2xxs_q8kv_full128k.json` | Q8_0 KV フル130k: decode 14.78 tok/s（Q4_0 14.69とほぼ同等） |
| `memory_qwen4_iq2xxs_dflash2_short.json` | DFlash2 Q4_K_M ショート（散文）: acceptance 37.3%、decode 18.81 tok/s |
| `memory_bonsai_*.json` | Bonsai 2.5 27B Q2_0/PTQ1_0 at 8k/32k/131k |
| `agentic_ornith_smoke.json` | Ornith 9B agent smoke (bigrepo, csv, lru: 3/3) |
| `fit_qwen4-*.json` | Qwen4-35B-A3B Q4/Q3 memory preflight (both infeasible on 8+4GB) |
| `memory_gemma12_*.json` | Gemma4-12B Q4 at 32k/64k/262k-config |
| `memory_gemma26_*.json` | Gemma4-26B-A4B Q4 at 30k (131k aborted) |
| `memory_qwen38_30k.json` | Qwen3.8-27B Q3 at 28k |
| `memory_phi4mini_*.json` | Phi-4-mini Q4 at 13k/119k |
| `memory_deepseek8_30k.json` | DeepSeek-R1-8B Q4 at 28k |
| `hima_1m.json` | 1M-token retrieval via HIMA (if run) |
| `history/` | timestamped copies of every intermediate save |
| `tmp/` | disposable sandboxes used while scoring generated code |

Every JSON includes the per-item outputs/errors, so a score can be recomputed or
audited without re-running the model. `docs/04_RESULTS.md` is generated from these
files by `python -m hikari.bench.report`.
