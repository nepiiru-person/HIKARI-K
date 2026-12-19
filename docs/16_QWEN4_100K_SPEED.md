# Qwen4-35B-A3B 100k コンテキスト高速化実験（2026-12-18）

条件: RTX 2080 SUPER 8GB（画面出力は GTX 1650）、i3-12100F 4C/8T、RAM 15.72GB。
目標: 100k コンテキストで decode 20 tok/s を狙い、最低 10 tok/s。
（前回の 64k 実測は `docs/15_QWEN4_BONSAI_EXPERIMENTS.md`。Q4_K_XL + 旧b13023では
prefill 46.45 / decode 1.80 tok/s で実用外だった）

> **追記（2026-12-19）**: Qwen4 に vision（mmproj-F16.gguf, 0.90GB）を追加した。
> mmproj を GPU に載せるため、Qwen4 プロファイルの MoE キャッシュは 3072→2048MiB に変更している
> （ctx=131,072 で VRAM 約7.8〜8.0GB）。以下の 100k 計測値は vision 追加前（cache3072）のもの。
> 詳細は `docs/20_QWEN4_VISION.md`。

> 本ファイルの数値はすべて **このマシンでのローカル実測**。Web情報ではない。
> モデル仕様・量子化精度など外部情報は末尾の出典を参照。

## 1. 64k が遅かった原因（切り分け）

1. **モデルフォルダが NTFS 圧縮されていた**
   - `models/qwen4-35b-a3b` 配下の GGUF が `Compressed` 属性だった。
   - 非圧縮の新規ファイルは 3.85〜6.5 GB/s だが、圧縮GGUFは 0.5〜1.1 GB/s（場所により）
     しか出なかった。圧縮による節約は 24.72GB 中 0.03GB とほぼ無意味。
   - `compact /u /s:"...\models\qwen4-35b-a3b" /i /f` で非圧縮化。
     読み出しは 1.5〜2.4 GB/s に改善した。
2. **llama.cpp が古かった（b13023）**
   - 最新の Windows CUDA 12.4 ビルド **b13435** に更新（`--moe-cache-fit` 追加、
     8GB GPU での MoE キャッシュ挙動が改善）。配置: `vendor/llama-b13435/`。
3. **Q4_K_XL は 24.72GB で SSD 律速**
   - 64k の decode 1.80 tok/s は実質 SSD の読み出し帯域律速。
   - 8GB VRAM + 15.7GB RAM に収まる軽い量子化へ変更する必要があった。

## 2. 変更した手法

- 量子化: `UD-Q4_K_XL` (24.72GB) → `UD-Q2_K_XL` (16.16GB) → `UD-IQ2_XXS` (11.88GB)
  - Unsloth の2シャード目（Engram 11.52GB）は Q2/IQ2/Q4 で **同一SHA256**
    (`419b9385...c4b4`)。Q4で落としたシャード2を `--ple` で共有し、追加DLを削減。
- 実行: llama.cpp b13435、`--cpu-moe --lazy-mode on -ot per_layer_token_embd=CPU
  --fit off -ngl all -ctk q4_0 -ctv q4_0 -fa on`
- 実行設定: `--batch-size 4096 --ubatch-size 4096 --threads 4`
  - `--threads 8` は decode が 12.87→9.42 tok/s に低下したため4のまま。
- GPU MoEキャッシュ: `--moe-cache-mib 3072`（VRAM 7,460〜7,783 MiB使用）
  - ubatch 2048 + cache 3584 は VRAM 7,670 MiB で decode 10.4 tok/s（Q2 2k）と伸びず、
    ubatch 4096 + cache 3072 を採用。
- KV: Q4_0。ctx 131,072 を確保（100k超のプロンプトを投入）
- MTP（別ファイル `mtp-Qwen4-35B-A3B-Q4_0.gguf` 1.09GB）も試したが、
  VRAM/RAM圧迫で decode 20.41 tok/s（キャッシュ2048）と伸びず不採用。
  内蔵MTP（`--spec-type draft-mtp --spec-draft-n-max 2`）は 2.57 tok/s と大幅悪化。

## 3. 実測結果（すべて ctx 131,072、Q4_0 KV、b13435）

| モデル / 条件 | 実入力 | Prefill | Decode | VRAM peak | RSS peak | 備考 |
|---|---:|---:|---:|---:|---:|---|
| Q4_K_XL cache512, 約2k | 1,958 | 16.41 | 4.09 | 5,600 MiB | 4.17 GB | 非圧縮化・初回 |
| Q2_K_XL cache512, 約2k | 1,959 | 36.51 | 8.87 | 5,212 MiB | 3.80 GB | 初回（ページキャッシュ冷） |
| Q2_K_XL cache2560, 約2k | 1,958 | 331.47 | 12.87 | 7,260 MiB | 3.55 GB | 2回目以降（warm） |
| Q2_K_XL cache3072, 約2k | 1,957 | 305.77 | 12.28 | 7,772 MiB | 3.55 GB | warm |
| IQ2_XXS cache3072, 約2k | 1,958 | 36.11 | 17.84 | 7,456 MiB | 3.47 GB | 初回（ページキャッシュ冷） |
| IQ2_XXS cache3072, 約2k | 1,957 | 414.57 | 22.32 | 7,456 MiB | 3.24 GB | warm, 145 tokens生成 |
| **IQ2_XXS cache3072, 100k** | **100,439** | **672.34** | **22.48** | **7,460 MiB** | **6.81 GB** | **warm, 128 tokens生成** |
| **Q2_K_XL cache3072, 100k** | **100,440** | **577.12** | **15.62** | **7,783 MiB** | **7.12 GB** | **warm, 128 tokens生成** |

100k 実行の内訳:
- IQ2_XXS: prefill 149.39秒 / 100,439 tokens = **672.34 tok/s**、decode 5.65秒 / 128 tokens = **22.48 tok/s**、
  合計 155.14秒、VRAM peak 7,460 MiB、private peak 9.77GB、システム使用RAM peak 15.64GB。
- Q2_K_XL: prefill 174.04秒 / 100,440 tokens = **577.12 tok/s**、decode 8.13秒 / 128 tokens = **15.62 tok/s**、
  合計 182.29秒、VRAM peak 7,783 MiB、private peak 10.09GB、システム使用RAM peak 16.32GB。

### 速度と品質の選択

| 量子化 | 100k decode | 100k prefill | Unsloth公表精度 (BF16=95.3%) | コメント |
|---|---:|---:|---:|---|
| **UD-IQ2_XXS** | **22.48 tok/s** | 672.34 tok/s | 93.6% | 20 tok/s超え。速度最優先 |
| **UD-Q2_K_XL** | **15.62 tok/s** | 577.12 tok/s | 94.8% | 10 tok/s超え。品質とのバランス良好 |
| UD-Q4_K_XL (参考: 64k) | 1.80 tok/s | 46.45 tok/s | 95.0% | この構成では実用外 |

まずは **UD-Q2_K_XL (100kで15.62 tok/s)** が推奨。20 tok/sを優先するなら
**UD-IQ2_XXS (22.48 tok/s)** だが、精度は Q2_K_XL より1.2pt程度低い。

## 4. 重要な注意点（6GB RAM制約）

- この速度は **OS のページキャッシュ（16GB RAM）と GPU MoEキャッシュ 3GB に強く依存**する。
  - 初回（キャッシュ冷）の IQ2_XXS 2k は prefill 36.11 / decode 17.84 tok/s。
  - 2回目以降はモデルのエキスパートページがRAMに残り、prefill 414〜672 tok/s に跳ね上がる。
  - 100k 実行時点で **システム使用RAM 15.64GB（IQ2）/ 16.32GB（Q2）** まで使った。
- プロセスRSSは2k時3.2〜3.8GBだが、100k時は **IQ2 6.81GB / Q2 7.12GB** で6GBを超過。
  private memory は約9.8〜10.1GB。**「システムRAM 6GB」の制約下ではこの22.48 / 15.62 tok/sは再現しない**
  （ページキャッシュがほぼ使えず、SSD律速で10 tok/sを下回る可能性が高い）。
- 初回（キャッシュ冷）は IQ2_XXS 2k で prefill 36.11 / decode 17.84 tok/s、
  Q2_K_XL cache512 2k で prefill 36.51 / decode 8.87 tok/s だった。
  prefillは初回に全エキスパートをSSDから読むため遅いが、decodeは冷状態でもIQ2が17.84 tok/s。
- 6GB RAMを守るなら、より小さい量子化（IQ1_S等）や外部GPUのVRAM増設が必要。
  ただしIQ1_Sは精度低下が大きい（Unsloth公表でBF16比 -5.8pt）。
- 量子化精度（Unsloth公表値、Web確認）:
  BF16 95.3% / UD-Q4_K_XL 95.0% / **UD-Q2_K_XL 94.8%** / **UD-IQ2_XXS 93.6%**。
  IQ2_XXS は速度は出るが Q2_K_XL より精度が低い。速度優先か品質優先かで選択。
- 測定はデスクトップ常駐アプリ（RAM約8〜9GB使用）と共有。数値は参考値で、
  実行ごとに±10〜20%程度変動しうる。

## 5. 再現コマンド

```powershell
cd "P:\AI Program\AI"
$env:HIKARI_LLAMA_SERVER="P:\AI Program\AI\vendor\llama-b13435\llama-server.exe"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 131072 --mode mmap `
  --prompt-chars 423000 --max-tokens 128 --timeout 3600 --load-timeout 300 `
  --out memory_qwen4_iq2xxs_100k.json
```

（`--moe-cache-mib 3072` はプロファイル `qwen4-35b-a3b-iq2-xxs` に設定済み）

モデル配置:
- `models/qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
- Engram共有: `models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf`
- `models/qwen4-35b-a3b/UD-Q2_K_XL/...00001...gguf`（Q2_K_XL用）
- `vendor/llama-b13435/llama-server.exe`（b13435, CUDA 12.4）
- 2026-12-19 に Q4_K_XL本体とMTPファイルは削除。必要な場合はGUI/CLIから再ダウンロード可能
  （`docs/17_MODEL_MANAGEMENT.md`）。

## 6. 出典（Web確認）

- Hugging Face API: `unsloth/Qwen4-35B-A3B-GGUF` ファイル一覧・サイズ・SHA256（2026-12-18取得）
- Unsloth Qwen4 ドキュメント（量子化精度・サイズ・MTP注記）: https://unsloth.ai/docs/models/qwen4
- llama.cpp Discussion #34502（in-graph MoE cache / cpu-share 0 の効果）
- llama.cpp Discussion #33910（MTPを別ファイル -md にすると draft experts が GPU に残る）
- lowvramlab: `--moe-cache-fit` と 8GB VRAM での Qwen4 設定（2026-12-17）
