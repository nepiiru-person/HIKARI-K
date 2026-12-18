# 実験ログ: Qwen4-35B-A3B (64k/128k) と Bonsai 2.5 27B (131k, Q4 KV)

> 追記（2026-12-18）: 64k Q4_K_XL は遅すぎたため、`docs/16_QWEN4_100K_SPEED.md` で
> NTFS圧縮解除・b13435・Q2/IQ2量子化・MoEキャッシュ最適化を実施。
> IQ2_XXS + cache3072 で 100k（100,439 tokens）decode 22.48 tok/s を達成（ただしRAM15.6GB使用）。

日付: 2026-12-18 / 機材: RTX 2080 SUPER 8GB + i3-12100F + 15.72GB RAM
（注: 本来の目標はシステムRAM 6GB。このマシンは15.7GBあるため、6GB制限は
プロセスRSSで近似する。RSSが6GBを超えた計測は「6GB制限では未達」と扱う）

## 1. Bonsai 2.5 27B — upstream Q2_0 (7.67GB) + Q4_0 KV

`prism-ml/Ternary-Bonsai-2.5-27B-GGUF / Ternary-Bonsai-2.5-27B-Q2_0.gguf`
llama.cpp b13023、`-ngl auto`（fit on）、`--cache-type-k/v q4_0`、mmap、`--min-p 0`。

| ctx設定 | 実入力 | Prefill | Decode (64tok) | VRAM peak | RSS peak |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 5,699 | 138.9 tok/s | 6.60 tok/s | 6,806 MiB | 6.52 GB |
| 32,768 | 30,507 | 61.5 tok/s | 5.61 tok/s | 7,929 MiB | 8.46 GB |
| 131,072 | 未実施（下記PTQ1_0で実施） | — | — | — | — |

観測:
- 8k/32k は動作。32kではすでに RSS 8.46GB で 6GB 制限を超過し、
  システム空きRAM 0.08GBまで追い込まれた（auto-fitで層をCPUへ逃がしているため）。
- Q2_0 は上流 llama.cpp で動くが、6GB RAM + 8GB VRAM で 131k Q4 KV を狙うには
  PTQ1_0 (5.93GB, PrismML fork) の方が有利。

## 1.5 Bonsai 2.5 27B — PTQ1_0 (5.99GB) + PrismML fork + Q4_0 KV

`prism-b12368` Windows CUDA build、`-ngl auto`（fit on）、`--cache-type-k/v q4_0`、mmap、`--min-p 0`。

| ctx設定 | 実入力 | Prefill | Decode (64tok) | VRAM peak | RSS peak | 備考 |
|---:|---:|---:|---:|---:|---:|---|
| 8,192 | 5,702 | 498.2 tok/s | 46.91 tok/s | 6,053 MiB | 6.40 GB | 快適 |
| **131,072** | **130,821** | **128.95 tok/s** | **1.14 tok/s** | **6,409 MiB** | **7.08 GB** | **完走**（prefill 約17分） |

- **131k Q4 KV は完走**。Q4 KVは約2.25GiB。
- ただし131kではKVの一部/層がCPU側に回り、decodeは **1.14 tok/s**。
  8kでは46.9 tok/sなので、131kは「動くが対話向きではない」。
- RSS 7.08GB は6GB制限を超過（mmapページ含む）。`--fit-target` を下げて
  GPUへ寄せれば減らせる可能性はあるが、VRAM 6.4GB使用で残りは約1.7GB。
- 6GB RAMで131kを快適に使うには、KVをVRAMに置ける16GB級GPUが必要。

## 2. Qwen4-35B-A3B — UD-Q4_K_XL (weights 24.72GB + Engram 11.52GB)

構成: `-m shard1 --ple shard2 --cpu-moe --lazy-mode on -ot per_layer_token_embd=CPU
--fit off -ngl all -ctk q4_0 -ctv q4_0 -fa on`、mmap。
最終設定は `-ub 4096 -b 4096 --moe-cache-mib 512`。

ubatch最適化（同一プロンプト、エキスパートはSSDから読み出し）:

| ubatch | prefill (定常) | 備考 |
|---:|---:|---|
| 256 | 約 9.5 tok/s | 512 tokenごとに約40秒。SSD律速 |
| 1024 | 19〜22 tok/s | cache 1024MiB |
| 2048 | 約 29 tok/s | cache 1024MiB。2048 tokenを48.8秒 |
| **4096** | **約 50 tok/s** | cache 512MiB。1バッチあたりのエキスパート読み出しを償却 |

- 4096 token時点で 60.7秒（67.5 tok/s）、その後 50〜52 tok/s で安定。
- **64k 実測（ctx 65,536 / 実入力 56,484 tokens）**:
  - prefill **46.45 tok/s**（1,215.9秒 / 約20.3分）、decode **1.80 tok/s**（64 tokens、35.1秒）
  - 合計 1,251.3秒、VRAM peak 5,530 MiB、RSS peak **11.47 GB**（ロード直後 4.94 GB）、
    private peak 7.42 GB、システム使用 16.81 GB。
  - 6GB制限は大幅超過。decodeは64kではSSDからのエキスパート読み出しのため1.8 tok/sまで低下。
- 128k（ctx 131,072）は同じ設定・プロンプト540,000文字で実測中（結果は追記）。

## 3. 現時点の結論

- Qwen4 UD-Q4_K_XL は **64k（実入力56,484）で完走**。8GB VRAMには収まる（5.53GB）が、
  prefill 46.45 tok/s・decode 1.80 tok/s、RSS 11.47GB。6GB RAMでは未達。
  128kは測定中（結果次第で追記）。
- Bonsai 2.5 27B（PTQ1_0 + Q4 KV）は **131k（実入力130,821）で完走**。
  prefill 128.95 tok/s（約17分）、decode 1.14 tok/s、VRAM 6,409 MiB、RSS 7.08GB。
  6GB RAMでは未達で、131kは実用速度ではない。
- Qwen4 Q2/Q3 など軽い量子化や、Bonsai の fit 調整なしでは6GB制限は厳しい。
  6GB RAMで長文を快適に使うには、より大容量のVRAM（KVをGPUに置ける）が現実的。
