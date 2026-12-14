# Limitations and next steps

## Measurement limitations

- **4-bit weights and 4-bit KV.** The model runs as Q4_K_M with Q4_0 KV. This is
  what fits 8GB, but it is not the same numerical regime as the model card's
  BF16 evaluation. Scores should be read as "this deployment", not "the model".
- **One sample (pass@1).** No self-consistency, no verifier reranking, no
  best-of-N. A verifier-guided loop is the cheapest next improvement.
- **Subsets.** MBPP and GSM8K results use fixed random/first-200 subsets and are
  labeled in the JSON. They are not directly comparable to full-test numbers.
- **Contamination.** HumanEval and MBPP are public and very likely present in
  modern pretraining corpora. High scores may reflect memorization, not
  generalization. The original agentic repos are the cleanest signal here, but
  there are only seven of them, and the CSV parser still fails.
- **Hardware sharing.** The RTX 2080 also drives the desktop (~1GB VRAM), so the
  model's usable budget is closer to 7GB than 8GB.
- **262k test input.** The request uses a 261.6k-token document plus question and
  answer budget; 262,144 is the server's context size. The 0.2% shortfall is the
  chat template + output reserve, not a different context window.
- **Single machine, single run.** No error bars. A second run could move
  HumanEval by a few problems.
- **Sandbox.** Workspace confinement and an allow-list reduce accidents; they are
  not a hardened security boundary. Do not run untrusted tasks with host secrets.

## Why there is no head-to-head with Claude Fable 5.2

Claude Fable 5.2 is a closed model. The December 2026 leaderboards report a
composite over public and proprietary benchmarks, with undisclosed harnesses and
sampling settings. It cannot be executed here, and the composite cannot be
reproduced from this machine. Any "we beat it" claim would therefore be
unfounded. See `docs/01_FEASIBILITY.md` for the compute arithmetic.

## Highest-value next steps

1. **Verifier-guided decoding** for HumanEval/MBPP: generate k candidates, run
   the visible tests, keep the first passing one. Cheap on this hardware and
   usually worth several points.
2. **Speculative decoding** with a 0.5B draft model to raise interactive speed.
3. **A real 262k multi-needle suite** at multiple depths, plus RULER-style tasks,
   to separate "retrieval at 262k" from "reasoning over 262k".
4. **SWE-bench Lite** with Docker, once the environment supports it, for a
   recognized agentic score.
5. **Fine-tune with permissive data only** (e.g. NuminaMath-CoT Apache-2.0,
   OpenOrca MIT) using LoRA, then re-run the same suites. This is the only
   realistic route to closing part of the capability gap on this hardware.
6. **HIMA improvements**: embeddings + cross-encoder rerank, hierarchical
   summaries, and citation-aware answer verification for >262k inputs.
