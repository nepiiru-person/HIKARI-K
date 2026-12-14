# Reproduction

Everything is confined to `P:\AI Program\AI`.

## 1. Install

```powershell
powershell -File scripts\bootstrap.ps1
```

This creates `.venv`, installs PyTorch CUDA + benchmark deps, downloads
llama.cpp b13023 (CUDA 12.4) and Qwen3.5-4B Q4_K_M into `vendor/` and `models/`.

## 2. Start the 262k server

```powershell
powershell -File scripts\serve.ps1
```

Key flags (do not change casually):

```
--ctx-size 262144 --device CUDA0 --flash-attn on
--cache-type-k q4_0 --cache-type-v q4_0
--batch-size 512 --ubatch-size 128 --parallel 1
```

`--device CUDA0` is required: splitting across the 4GB GTX 1650 causes OOM.
`--ubatch-size 128` is required: 512 exhausted VRAM around 164k prefill.

## 3. Verify

```powershell
.\.venv\Scripts\python.exe -m hikari.cli doctor
.\.venv\Scripts\python.exe -m hikari.bench.verify_env
```

`results/env.json` records the GGUF config, model SHA-256, llama.cpp build,
server context, and GPU state.

## 4. Evaluate

```powershell
powershell -File scripts\eval_all.ps1 -Suite needle
powershell -File scripts\eval_all.ps1 -Suite humaneval
powershell -File scripts\eval_all.ps1 -Suite mbpp,gsm8k,agentic
```

Results land in `results/*.json` with per-item records, environment, and summary.

## 5. Regenerate the report

```powershell
$env:PYTHONPATH = "P:\AI Program\AI\src"
.\.venv\Scripts\python.exe -m hikari.bench.report
```

## 6. Stop

```powershell
powershell -File scripts\stop.ps1
```
