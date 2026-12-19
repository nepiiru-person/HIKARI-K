# License ledger

All licenses below were read from the Hugging Face API / model cards on
2026-12-06. The project does **not** train on any dataset; datasets marked
"evaluation only" are used solely to score the model.

## Models

| Artifact | License | Use | Notes |
|---|---|---|---|
| Qwen3.5-4B (`unsloth/Qwen3.5-4B-GGUF`, Q4_K_M) | **Apache-2.0** | inference | upstream `Qwen/Qwen3.5-4B` also Apache-2.0 |
| Ornith-1.5-9B (`ornith-ai/Ornith-1.5-9B-GGUF`, Q4_K_M) | **MIT** | inference | 9B dense, Qwen3.5 hybrid architecture, 131k profile; vision `mmproj` not loaded |
| Qwen4-35B-A3B GGUF (`bartowski/Qwen4-35B-A3B-GGUF`, Q4_K_M / Q3_K_M) | **Apache-2.0** | configuration only | 35B-A3B MoE; ~35.5GB / ~28.5GB; does not fit 8GB VRAM + 4GB RAM, so not downloaded/run |
| Qwen4-35B-A3B GGUF (`unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ2_XXS / UD-Q2_K_XL / UD-Q4_K_XL) | **Apache-2.0** | inference / experiments | 35B-A3B MoE, 1M native context; shared Engram shard 11.52GB; Q4_K_XL/MTP removed in 2026-12-19 cleanup, re-downloadable via model manager |
| Ternary Bonsai 2.5 27B (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, Q2_0 / PTQ1_0) | **Apache-2.0** | evaluation | ternary 27B; Q2_0 uses upstream llama.cpp, PTQ1_0 uses PrismML fork |
| Qwen3.8-27B (`unsloth/Qwen3.8-27B-GGUF`, UD-Q3_K_XL) | **Apache-2.0** | evaluation | 27B dense, 262k native, Q3 file 12.2GB |
| Ornith-1.5-35B-A3B (`ornith-ai/Ornith-1.5-35B-A3B-GGUF` Q4_K_M / `bartowski/Ornith-1.5-35B-A3B-GGUF` Q2_K, Q3_K_M) | **MIT** | evaluation | 35B-A3B MoE; Q2_K 13.09GB retained (16k 18.96 tok/s warm); Q3_K_M/Q4_K_M tested <18 tok/s and deleted (re-downloadable) |
| Gemma4-12B QAT (`google/gemma-4-12B-it-qat-q4_0-gguf`) | **Apache-2.0** | evaluation | official QAT Q4_0, 6.5GB |
| Gemma4-26B-A4B QAT (`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`) | **Apache-2.0** | evaluation | official QAT Q4_0, 13.45GB |
| Phi-4-mini-instruct (`unsloth/Phi-4-mini-instruct-GGUF`, Q4_K_M) | **MIT** | evaluation | 3.8B dense, 128k |
| DeepSeek-R1-0528-Qwen3-8B (`unsloth/...-GGUF`, Q4_K_M) | **MIT** | evaluation | 8B dense, 128k |
| BAAI/bge-small-en-v1.5 (optional embedder for HIMA) | **MIT** | retrieval | not required for native 262k |

## Evaluation datasets

| Dataset | License | Use | Notes |
|---|---|---|---|
| openai/openai_humaneval | **MIT** | evaluation | 164 problems |
| google-research-datasets/mbpp | **CC-BY-4.0** | evaluation | attribution required; 200-problem subset |
| openai/gsm8k | **MIT** | evaluation | 200-problem subset |
| google/IFEval | **Apache-2.0** | optional evaluation | not run by default |
| Project Gutenberg texts (Pride and Prejudice, Frankenstein, Moby Dick, Sherlock Holmes, A Tale of Two Cities, War and Peace) | **Public domain** | needle filler | downloaded from gutenberg.org |

## Tools

| Artifact | License |
|---|---|
| llama.cpp (b13023, Windows CUDA 12.4) | **MIT** |
| PyTorch | BSD-3-Clause |
| transformers / datasets / huggingface_hub | Apache-2.0 |
| pytest | MIT |

## Datasets deliberately **not** used

| Dataset | License | Reason |
|---|---|---|
| roneneldan/TinyStories | CDLA-Sharing-1.0 | not Apache/MIT |
| HuggingFaceTB/smollm-corpus | ODC-By | attribution/share-alike terms; excluded to keep the ledger strict |
| teknium/OpenHermes-2.5 | (no license in card metadata) | unverifiable |
| bigcode/the-stack-smol | (no license field) | per-file licenses need separate audit |
| Open-Orca/OpenOrca | MIT | allowed, but not needed since no training is performed |
| AI-MO/NuminaMath-CoT | Apache-2.0 | allowed, but not needed since no training is performed |

## Generated benchmark repositories

`benchmarks/agentic/*` are original works authored for this project and are
released under the repository's MIT license.
