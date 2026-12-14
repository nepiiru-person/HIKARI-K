# Architecture

HIKARI is a **system**, not a single neural network trained here. It combines an
Apache-2.0 4B open-weight model, a long-context inference configuration, a
bounded coding-agent loop, and a reproducible evaluation harness.

```
                    +-------------------------------+
  user task  ---->  |  HIKARI Agent (agent.py)      |
                    |  plan -> tool -> observe      |
                    +------+---------------+--------+
                           |               |
              OpenAI-compatible API        | workspace tools
                           |               v
                    +------+------+   +----+-------------------+
                    | llama-server|   | sandbox.py            |
                    | 262,144 ctx |   | read/write/edit      |
                    | Q4_K_M + Q4 |   | run python/pytest    |
                    | KV, FA      |   | allow-list + timeout |
                    +------+------+   +-----------------------+
                           |
                    Qwen3.5-4B (Apache-2.0)
                    32 layers: 24 GDN + 8 full attention
```

## 1. Long context

- Native context: **262,144 tokens** (`qwen35.context_length` in GGUF).
- Only 8/32 layers keep a KV cache; 24 Gated DeltaNet layers keep a constant
  recurrent state. KV is quantized to Q4_0 and flash attention is enabled.
- `--load-mode none` is the default: it lowers peak host RSS from **3.43 GB**
  (mmap) to **1.28 GB** at 262k, with identical VRAM and speed. See
  `docs/09_MEMORY.md`.
- `--device CUDA0` prevents llama.cpp from splitting across the 4GB GTX 1650.
- A large `--ubatch-size` (512) exhausted VRAM during the 164k prefill because the
  attention workspace grows with the KV length. The stable configuration uses
  `--ubatch-size 128`, `--batch-size 512`, and `--parallel 1`; this lowers VRAM
  from ~7.58GB to ~7.28GB and keeps prefill alive at 262k.
- Measured peak VRAM (including desktop) is recorded in `results/needle.json`.
- The needle harness injects a per-run nonce into the system prompt. Without it,
  llama.cpp's prompt cache turns repeated long prompts into sub-second "prefill",
  which would be dishonest; all reported prefill speeds are cold-cache.
- The 262k needle uses a 261.6k-token document, reserving 512 tokens for the chat
  template, question, and answer, so the full request fits the 262,144 window.
- For inputs beyond 262k, `memory.py` (HIMA) is the extension point: chunk,
  summarize hierarchically, retrieve with BM25 + embeddings. It is explicitly
  retrieval, not full attention, and must be reported as such.

## 2. Agent loop

- Protocol: OpenAI-style `tools` -> `tool_calls`; a JSON-in-text fallback parser
  is used if the chat template emits text calls.
- Tools: `list_files`, `read_file`, `search_text`, `write_file`, `edit_file`,
  `run_command`, `run_tests`, `run_python`, `finish`.
- Guardrails: every path is resolved and checked against the workspace root;
  shell chaining/redirection is rejected; only an allow-list of executables is
  permitted; every command has a timeout; Python always runs through the project
  venv.
- **Test gate**: `finish` is rejected unless `pytest` has passed *after* the last
  edit. This prevents the "I fixed it" false positive.
- **Reviewer pass**: before finishing, a strict second prompt compares the task
  statement with the changed files and returns either `LGTM` or concrete missed
  requirements. The agent must fix those and re-run tests (max 2 reviews).
- **Repetition / malformed-call guards**: identical calls are blocked after two
  attempts; a truncated tool-call JSON disables `run_python` for that task and
  forces `edit_file` or a scratch file.
- The loop stops after `max_steps` (default 24) or three consecutive turns with
  no tool call.
- The benchmark harness independently runs hidden tests after the agent exits, so
  a false "success" is not counted as resolved.

## 3. Evaluation protocol

Two server profiles are used, and results record which one:

| Profile | Context | KV | Slots | Use |
|---|---|---:|---:|---|
| `serve.ps1` | 262,144 | Q4_0 | 1 | long-context proof only |
| `serve_eval.ps1` | 32,768 | Q8_0 | 1 | HumanEval / MBPP / GSM8K / agent |

`--parallel 2` reliably crashed the Qwen3.5 hybrid model during request
processing in our tests, so the eval profile uses one slot. Multiple clients are
queued, not run concurrently.

| Suite | Data | Metric | Notes |
|---|---|---|---|
| Needle | Gutenberg public-domain filler | exact passcode match | 8k, 32k, 131k, 262k; peak VRAM logged |
| HumanEval | 164 MIT problems | pass@1, temp 0 | code extracted, run in subprocess with 15s timeout |
| MBPP | 100-problem random subset (seed 0) | pass@1, temp 0 | CC-BY-4.0, evaluation only |
| GSM8K | first 100 test items | exact match | `####` extraction |
| Agentic | 5 original repo-repair tasks | resolved rate | hidden tests unseen by agent |

Known limitations:

- One sample per problem (pass@1); no self-consistency or verifier reranking.
- The model is 4-bit; KV is 4-bit. Scores are expected to be below FP16.
- The 262k prefill runs on a consumer GPU; latency is measured, not assumed.
- MBPP/GSM8K are subsets and are labeled as such in every result file.
- The sandbox is not a security boundary against a determined adversary.

## 4. Reproducibility

- `scripts/bootstrap.ps1` downloads llama.cpp and the GGUF into `vendor/` and
  `models/` under the project root.
- `scripts/serve.ps1` starts the exact server configuration.
- Every benchmark writes a timestamped JSON with environment, config, per-item
  outputs, and summary under `results/`.
- `results/index.json` aggregates suite outcomes.
