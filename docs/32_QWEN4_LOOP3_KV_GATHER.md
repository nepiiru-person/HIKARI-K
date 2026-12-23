# Looped-Qwen4 loop3 150k 追加高速化（KV-resident GPU gather）

作成: 2026-12-22

対象: `vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、native Windows）。
条件: IQ2_XXS / IQ1_S、loop3（`--loop-cd 0`）、ctx 163,840、`LLAMA_QSA_COMPACT_INDEXER=1`、`--no-mmproj`、Q4_0 KV、`--load-mode auto`、max 128生成、RSS 5,000MB超でEmptyWorkingSetトリム。
確認はローカルソースとローカル実測のみで、Web検索は使用していない。

## 0. 結論（ローカル実測・150kフル）

`GGML_CUDA_KV_RESIDENT_GATHER=1` を有効にし、両モデルを `--moe-cache-mib 3584 --ubatch-size 4096 --kv-resident 8192` に統一した。

| モデル | 段階 | Prefill tok/s | Decode tok/s | 合計s | VRAM peak | RSS peak | MoE hit率 |
|---|---|---:|---:|---:|---:|---:|---:|
| **IQ2_XXS** | 初期（c2048、u4096、kvresなし） | 408.29 | 16.49 | 377.96 | 7,810 MiB | 4,842.2 MB | 94.1% |
| | 前回チューニング（c3584、kvres8192） | 410.74 | 18.91 | 374.77 | 7,940 MiB | 4,609.0 MB | 97.9% |
| | **今回（c3584、kvres8192、GATHER=1）** | **437.62** | **23.84** | **350.90** | **7,919 MiB** | 4,860.0 MB | **97.9%** |
| **IQ1_S** | 初期（c2048、u4096、kvresなし） | 521.68 | 23.46 | 295.23 | 7,608 MiB | 4,987.3 MB | 95.2% |
| | 前回チューニング（c2304、kvresなし） | 530.30 | 25.41 | 290.04 | 7,819 MiB | 4,888.4 MB | 96.3% |
| | **今回（c3584、kvres8192、GATHER=1）** | **566.35** | **29.41** | **271.15** | **7,719 MiB** | 5,000.0 MB | **98.3%** |

- 初期設定比: **IQ2_XXS decode +44.6% / prefill +7.2% / 合計時間 -7.2%**。
  **IQ1_S decode +25.4% / prefill +8.6% / 合計時間 -8.2%**。
- IQ2: prompt 151,121 tokens、128生成、upload 1.61GB、trim 1回、
  system RAM before 8.36GB → peak 16.54GB（他アプリ込み）。
- IQ1_S: prompt 151,120 tokens、123生成（EOSで終了）、upload 1.03GB、trim 1回、
  system RAM before 8.53GB → peak 16.28GB。
- 両モデルとも正常な英文・HTTP 200・非有限ロジットなし。
- VRAM余裕: IQ2 約273MiB、IQ1_S 約473MiB。

## 1. 何が効いたか

ソース確認（`ggml/src/ggml-cuda/fattn.cu`）:
- `--kv-resident N` は QSA attention のKVセルのうち直近NセルだけをVRAMに置き、残りをピン留めホストメモリへ置く。
- 環境変数 `GGML_CUDA_KV_RESIDENT_GATHER=1` を付けると、
  `ggml_cuda_fattn_kv_resident_gather_dispatch()` が有効になる。
  これは attention が読むKVセルを重複排除し、GPUカーネル（`fattn_kv_resident_gather_rows`）で
  必要な行だけをVRAMのステージング領域へまとめてコピーしてから FlashAttention を実行する経路。
- 既定（未設定）ではこの gather dispatch が無効だった。150kではQSAが広いコンテキストから
  セルを選ぶため、GATHER=1 により decode が大きく改善し、prefill も向上した（ローカル実測）。

### 試して不採用にしたもの
- `GGML_CUDA_MOE_COMPACT_FETCH=1`（blocks=16）: 約7.6k tokensで decode 27.58 tok/s
  （ベース 28.33 tok/s）とやや低下。
- `--kv-resident 16384`（GATHER=1、約2万トークン）: decode 25.87 vs 25.50 tok/s（+1.5%）だが
  VRAM +72MiB。150kのVRAM余裕を優先して8192を採用。
- `--ubatch-size 2048`: 短い入力では良いが150k prefillが約30%低下（`docs/30`）。
- `--moe-cache-cpu-share 0.2`、`--threads 6`、`LLAMA_MOE_CACHE_SEED=0`、`PREFER_IN_GRAPH=0`:
  改善せず（`docs/30`）。

## 2. 更新した既定設定

- `scripts/qwen4_loop.py`:
  - IQ2 / IQ1 ともテキスト用は `cache=3584`, `kv_resident=8192`, `kv_gather_text=True`, `ubatch=4096`,
    `--load-mode auto`。起動時に `GGML_CUDA_KV_RESIDENT_GATHER=1` を設定。
  - Vision使用時はVRAM保護のため `cache=1792`, `kv_resident=8192`, gatherなし（`docs/31`）。
- GUIプロファイル（`src/hikari/profiles.py`）:
  - `qwen4-35b-a3b-iq2-xxs-loop`: cache3584 / kv-resident8192 / GATHER=1
  - `qwen4-35b-a3b-iq1s-loop`: cache3584 / kv-resident8192 / GATHER=1
  - Visionプロファイル2種は cache1792 / kv-resident8192 / GATHERなしを維持。
- 起動例:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2
  powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1
  ```

## 3. 再現用の計測コマンド（IQ2 150k）

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
$env:GGML_CUDA_KV_RESIDENT_GATHER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 --no-mmproj `
  --prompt-chars 619000 --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--moe-cache-mib 3584 --ubatch-size 4096 --kv-resident 8192 --loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf --loop 3 --loop-cd 0" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_native_loop_iq2xxs_loop3_c3584_u4096_kvres8192_gather_full150k.json
```

IQ1は `--profile qwen4-35b-a3b-131k` にする。2026-12-23以降のIQ1既定はloop2
（`--loop 2`、テキスト33.33 / 画像31.32 tok/s、`docs/34_QWEN4_IQ1_30TPS.md`）。

## 4. 注意・未検証

- 品質ベンチマーク（`docs/29`）は旧キャッシュ設定で取得済み。今回のGATHER/キャッシュ変更後の
  品質再実行は未実施（MoEキャッシュ・KV配置・gatherは計算式を変えない設計だが厳密な同一出力再検証はなし）。
- VisionプロファイルはGATHERなしのまま（画像入力時のVRAM余裕が約220MiBと小さいため）。
  → 更新: `docs/33_QWEN4_LOOP_VISION_SPEED.md` でVisionに `GATHER=1` を適用し、
  画像用プロファイルは `*-loop-vision` 1つ（ctx<65536/>=65536で設定を自動切替）に統合した。
- 速度は他アプリのRAM/GPU使用量・ページキャッシュ状態で変動する。今回の150k実測も
  system RAMピークは16GB機の上限付近（他アプリ込み）だった。
- IQ2のVRAM余裕は約273MiB。他GPUアプリ併用時はOOMリスクがあるため、必要なら `--moe-cache-mib 3072` 等に下げる。
