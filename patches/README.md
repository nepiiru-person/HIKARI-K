# Qwen4 Looped native engine patches

## `qwen4-mix-ed41b12-loop.patch`

Native Windows / Linux source patch used by `scripts/build_qwen4_loop.ps1`.

- Base: `ggml-org/llama.cpp` tag `b13171`, commit
  `88405c1afe4557e6e90e078650d94d61a3a568aa`.
- Content: Unsloth mix `b13171-mix-ed41b12` (232 pinned PR commits, SETHASH
  `ed41b12`) + Looped-Qwen4 loop patch + these integration fixes:
  - `src/models/qwen4exp.cpp`: skip `post_arch_tensors()` sharing when
    `loop_passes <= 1` (prevents a modulo-by-zero crash on `--loop 1`).
  - `src/llama-context.cpp`: keep Unsloth's `n_copies > 1` selective-copy
    guard; do not disable the copy path for `shares_layer_weights()` now that
    `llama_model_shared_host_views()` gives each loop visit its own host view.
- Apply:
  ```powershell
  git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git src
  git -C src apply --quiet --whitespace=nowarn ..\patches\qwen4-mix-ed41b12-loop.patch
  ```
- SHA-256: `790DD8338D472F1A814A77EDF9350F4D02B203B857C510A142EE9304E4E1E3DA`

## `qwen4-dflash2-adaptive-skip.patch`

Additional patch applied by `scripts/build_qwen4_loop.ps1` after the combined
patch above.

- Content (`common/speculative.cpp`): DFlash2 adaptive draft length can drop
  to `n = 0` (skip the draft block entirely) when the measured mean accepted
  tokens per round is below `LLAMA_DFLASH2_ADAPT_MIN_ACC` (default 1.0).
  - `LLAMA_DFLASH2_ADAPT_SKIP=0` restores the previous score-only adaptive
    length behavior.
  - `LLAMA_DFLASH2_ADAPT_DWELL` (default 8) sets the measurement window in
    rounds; `LLAMA_DFLASH2_ADAPT_MIN_ACC` sets the keep-drafting threshold.
  - Works with `--spec-draft-n-max 2` (`--spec-draft-adaptive`), so prose can
    run non-speculative while code / structured image prompts keep DFlash2.
- Apply (after `qwen4-mix-ed41b12-loop.patch`):
  ```powershell
  git -C src apply --quiet --whitespace=nowarn ..\patches\qwen4-dflash2-adaptive-skip.patch
  ```
- SHA-256: `3DFB996A26369C0D93AD9A8D20D6FB2A9EA1C5669B6D156D288A9BCC995AE643`

## `qwen4-moe-cache-iq4xs-partial-materialize.patch`

Additional patch applied by `scripts/build_qwen4_loop.ps1` after the two
patches above. IQ4_XS (20.5GB) is used when the expert weights (16.6GB) do not
fit in system RAM: it adds partial host-RAM materialization and cache tuning to
the MoE cache (`src/llama-moe-cache.cpp`).

- Content:
  - `LLAMA_MOE_CACHE_MATERIALIZE_MB=N`: greedy partial copy of memory-mapped
    host expert tensors into RAM (pageable or pinned), clamped by available
    memory minus `LLAMA_MOE_CACHE_MATERIALIZE_RESERVE_MB` (default 1536).
  - `LLAMA_MOE_CACHE_MATERIALIZE_PIN_MB=N`: copy the first N MiB into CUDA
    pinned host memory (`ggml_backend_dev_host_buffer_type`) for faster H2D,
    rest into pageable memory (fallback to pageable if pinning fails; 7GB max
    on the tested RTX 2080 SUPER/WDDM).
  - `LLAMA_MOE_CACHE_MATERIALIZE_ORDER=0,1,...`: priority order of layers for
    materialization (e.g. layers with the most cache misses first).
  - `LLAMA_MOE_CACHE_LRU=1`: pure LRU victim selection instead of the CRF
    class-LRU (better on the IQ4_XS prompt mix; default remains class-LRU).
  - `LLAMA_MOE_CACHE_TIME=1`: periodic timing diagnostics (`time@N`).
  - Trace records for prefill seed events (`layer = -1`) for offline cache
    simulation.
  - Also runs partial materialization in host-lookup contexts (CPU share /
    trace / device lookup disabled) where `init_device_lookup` is skipped.
- Apply (after the two patches above):
  ```powershell
  git -C src apply --quiet --whitespace=nowarn ..\patches\qwen4-moe-cache-iq4xs-partial-materialize.patch
  ```
- SHA-256: `30496BE4EC42E48262BE43C41EC6A89E827D77BDF1A4F8BF5FF6B47F477991CC`

## `looped-qwen4-upstream.patch`

Reference copy of the upstream Looped-Qwen4 `qwen4exp-loop.patch` (CRLF
normalized to LF) from `internet-projects/looped-qwen4`. The build script uses
the combined patch above, not this file.

- SHA-256: `D325AE4274BB436B5E4901DAF6321EE9147FC4073E61C325768DD56664BBF1EF`
