# Memory usage (measured)

Target machine: 15.72 GB RAM, RTX 2080 SUPER 8 GB (desktop uses ~1 GB VRAM).

## Baseline (before HIKARI)

- System RAM used: **~6.4 GB** (browser, VS Code, OpenCode, Defender, etc.)
- Free RAM: **9.3 GB**
- VRAM used: **1,016 MiB** (desktop)

## HIKARI server memory

| Loading mode | Context | Prompt | Peak process RSS | Peak VRAM | System used |
|---|---|---:|---:|---:|---:|
| `mmap` (default) | 262,144 | 13,064 tokens | **3,427.9 MB** | 7,212 MiB | 10.35 GB |
| `--load-mode none` | 262,144 | 13,065 tokens | **1,220.5 MB** | 7,212 MiB | 8.29 GB |
| `--load-mode none` | 262,144 | 260,166 tokens | **1,276.9 MB** | 7,323 MiB | 8.27 GB |

The final configuration uses **`--load-mode none`**. It uploads the weights to
VRAM and releases the host mapping, so the resident host set is ~1.28 GB instead
of ~3.43 GB, with identical VRAM and speed.

**Important:** Task Manager / `PrivateMemorySize64` reports ~8.1 GB of *committed
virtual address space*. That is reservation, not physical RAM. The physical
resident set (`WorkingSet64` / `psutil.rss`) is **1.28 GB**, and system "in use"
rises by only ~1.2 GB.

## At 262k context

- Prompt tokens: **260,166**
- Peak host RSS: **1,276.9 MB**
- Peak VRAM: **7,323 MiB / 8,192 MiB**
- System RAM in use during the run: **8.27 GB** (including desktop)
- Free RAM: ~7.4 GB
- Cold prefill: 374.5 s

The host footprint is essentially **flat from 13k to 260k context**; the context
lives in the GPU KV cache. This is the main benefit of the Gated DeltaNet hybrid
(only 8/32 layers keep KV) plus Q4 KV.

## Agent-run memory

With `--ctx-checkpoints 0 --cache-ram 0` and the lightweight harness
(`common.py` no longer imports torch), a 7-task agent run is flat:

| Component | Peak |
|---|---:|
| llama-server (16k eval profile) | **1,168.5 MB** |
| Agent/harness process | **36 MB** |
| System used (desktop included) | ~8.43 GB |

Before the fix, llama-server grew by ~1.1 GB per task (2.17 → 9.21 GB over 7
tasks) because context checkpoints accumulated. Disabling the checkpoint cache
removed the growth entirely.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts\measure_memory.py --mode mmap --ctx 262144 --prompt-chars 56000
.\.venv\Scripts\python.exe scripts\measure_memory.py --mode no-mmap --ctx 262144 --prompt-chars 1050000 --out memory_262k_full_no-mmap.json
```

Raw data: `results/memory_mmap.json`, `results/memory_no-mmap.json`,
`results/memory_262k_no-mmap.json`, `results/memory_262k_full_no-mmap.json`.
