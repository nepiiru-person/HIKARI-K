# Model profiles (8GB VRAM)

HIKARI supports more than one open-weight model through `src/hikari/profiles.py`.
Both profiles use `--load-mode none`, `--ctx-checkpoints 0`, `--cache-ram 0`,
one parallel slot, and Q4_0 KV.

| Profile | Model | License | Context | Weights | Measured host RSS | Measured VRAM |
|---|---|---|---:|---|---:|---:|
| `qwen35-4b` | Qwen3.5-4B Q4_K_M | Apache-2.0 | 262,144 | 2.55 GB | **1.28 GB** | **7.32 GB** |
| `ornith-15-9b` | Ornith-1.5-9B Q4_K_M | MIT | 131,072 | 5.38 GB | **1.21 GB** | **7.73 GB** |

## Ornith 1.5 9B

- 9B dense, Qwen3.5 architecture: 32 layers = 24 Gated DeltaNet + 8 full attention.
- Native context 262,144; this 8GB profile uses **131,072** to leave room for the
  5.38GB of weights plus KV.
- Measured: **126,980 prompt tokens** processed in **155.8s** (cold prefill),
  host RSS 1.21GB, VRAM 7,729 MiB / 8,192 MiB (desktop included).
- Needle at 131k: **130,630 prompt tokens, exact match**, 162.5s (803.8 tok/s).
- **163,840 context**: 161,971 prompt tokens, prefill **706 tok/s** (232s),
  decode **30.3 tok/s** (64 tokens), host RSS 1.33GB, VRAM **7,907 MiB**
  (285 MiB headroom). Practical maximum for 8GB.
- **262k**: all-GPU is OOM (5.38GiB weights + 2.42GB Q4 KV). `-ngl auto` loads,
  but a 28k test was already 12.5 tok/s (VRAM 6.95GB, RSS 4.0GB); full 262k is
  ~8-10 tok/s and a long prefill. Not a 15+ tok/s configuration.
- Agent smoke (32k profile): **bigrepo, csv, lru all resolved (3/3)** in 21 steps
  average. The 4B profile fails CSV; the 9B solves it.
- License: **MIT** (`ornith-ai/Ornith-1.5-9B`).

## Start Ornith

```powershell
powershell -File scripts\serve_ornith.ps1
# Agent / short-context mode (more VRAM headroom):
powershell -File scripts\serve_ornith.ps1 -Ctx 32768 -Batch 512 -Ubatch 128
```

## Run benchmarks against Ornith

```powershell
$env:HIKARI_PROFILE = "ornith-15-9b"
$env:HIKARI_CTX = "131072"
.\.venv\Scripts\python.exe scripts\run_suite.py needle --lengths 131072 --out needle_ornith_131k
```

For short-context agent runs, override the server context to 32k to save VRAM:

```powershell
$env:HIKARI_PROFILE = "ornith-15-9b"
$env:HIKARI_SUITE_CTX = "32768"
$env:HIKARI_SUITE_BATCH = "512"
$env:HIKARI_SUITE_UBATCH = "128"
.\.venv\Scripts\python.exe scripts\run_suite.py agentic --max-steps 24 --max-tokens-step 900 --out agentic_ornith
```

## Speed at maximum context

Server-log measurements after a **cold prefill** (10 generated tokens):

| Model | Context used | Prefill | Decode |
|---|---:|---:|---:|
| Qwen3.5-4B | 261,701 | **695 tok/s** | **24.2 tok/s** |
| Qwen3.5-4B | 131,139 | 1,103 tok/s | 43.2 tok/s |
| Ornith-1.5-9B | 130,630 | **806 tok/s** | **29.5 tok/s** |

The 262k prefill takes ~376s; the 131k Ornith prefill takes ~162s. Decode is
measured over 10 tokens, so treat it as a short-sample estimate.

## GPU selection (2080 SUPER vs 1650)

- All launch paths set `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
  `CUDA_VISIBLE_DEVICES=0`, and `--device CUDA0`.
  `llama-server --list-devices` under these variables shows **only the RTX 2080
  SUPER**; the GTX 1650 is not used for inference.
- **Display output is currently on the 2080 SUPER**:
  `nvidia-smi` shows `display_active=Enabled` and ~1,003 MiB on GPU0, while the
  1650 is `Disabled` with 0 MiB.
- To actually delegate the display to the 1650, connect the monitor to the
  1650's output and make it the primary display in Windows. Software cannot move
  the physical display link. After that, re-check:
  `nvidia-smi --query-gpu=index,name,display_active,memory.used --format=csv`.
  You want GPU0 (2080S) `Disabled` and GPU1 (1650) `Enabled`.
- Even with the display on the 1650, Windows apps with hardware acceleration
  (Chrome, Edge, video playback) may still use the 2080S. Set per-app graphics
  preference to the 1650 if you need the full 8GB for inference.
- Moving the desktop off the 2080S frees about 1GB of VRAM, which gives the
  Ornith 131k profile more headroom (currently 7.73GB peak including desktop).

## 8GB context ladder (Ornith 9B Q4)

| Context | Measured prompt | Prefill | Decode | VRAM | Host RSS | Verdict |
|---:|---:|---:|---:|---:|---:|---|
| 131k | 130,630 | 804 tok/s | 29.5 tok/s | 7,728 MiB | 1.21 GB | works |
| **163k** | **161,971** | **706 tok/s** | **30.3 tok/s** | **7,907 MiB** | **1.33 GB** | **practical max** |
| 262k (all GPU) | — | — | — | >8,192 MiB | — | OOM (5.78 + 2.42GB KV) |
| 262k (auto-fit) | 28,082 tested | 296 tok/s | 12.5 tok/s | 6,950 MiB | 4.01 GB | loads; full context slow |

The 262k auto-fit run loads by offloading layers, but its 28k test already
dropped to 12.5 tok/s (vs 30.3 at 163k). At the full 262k window, expect roughly
8–10 tok/s and a very long prefill; it does not meet a 15+ tok/s target.

## Qwen4-35B-A3B

Qwen4-35B-A3B Q4 (35.5GB) / Q3 (28.5GB) **cannot fit** 8GB VRAM + 4GB RAM.
Profiles and a preflight check exist, but `scripts\serve_qwen4.ps1` refuses on this
machine. See `docs/11_QWEN4_FEASIBILITY.md`.

## Caveats

- At 131k the VRAM headroom is only ~460MB. Do not use `--parallel 2`, and close
  other GPU-heavy apps.
- Q4_K_M is the only practical 4-bit GGUF in the official Ornith repo (5.38GB).
  If you need more headroom, requantize or use a shorter context.
- The vision `mmproj` is not loaded (`vision: false`); this profile is text-only.
- The 9B is slower per token than the 4B; long prefill takes ~2.5 minutes at 130k.
