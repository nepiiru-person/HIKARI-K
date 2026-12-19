# Qwen4 実行速度レポート（Vision対応・コンテキスト満杯まで）2026-12-19

Qwen4-35B-A3B の現行構成（画像入力対応 mmproj 込み）で、短文から
**プロファイル上限 ctx=131,072 を満杯近くまで埋めた状態**までの速度を実測した。

> すべてこのマシンでのローカル実測。Web情報ではない。

## 1. 計測条件

- GPU: RTX 2080 SUPER 8GB（画面出力は GTX 1650）
- CPU: Intel Core i3-12100F 4C/8T、RAM 15.72GB
- llama.cpp: **b13435**（CUDA 12.4）
- プロファイル: `qwen4-35b-a3b-iq2-xxs` / `qwen4-35b-a3b-q2-xl`
  - 重み: IQ2_XXS 11.88GB / Q2_K_XL 16.16GB
  - 共有 Engram 11.52GB、Vision mmproj-F16 0.90GB をロード
  - `--cpu-moe --fit off -ngl all --moe-cache-mib 2048`
  - `-ctk q4_0 -ctv q4_0 --flash-attn on`, batch 4096, ubatch 4096, threads 4, mmap
- ポート: 8795（専用）、GUI/他モデルは停止して GPU/RAM を空けた状態
- モデルファイルは NTFS 非圧縮化済み
- 満杯テスト: prompt-chars 538,500 → **130,449 tokens / 131,072**（99.5%）。
  549,000文字では 133,138 tokens となり 131,072 を超過して 400 になったため調整した。

## 2. 実測結果（すべて実測）

### 2.1 UD-IQ2_XXS（速度優先・2bit）

| 入力 tokens | コンテキスト使用率 | Prefill | Decode | 合計時間 | VRAM peak | RSS peak | private peak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,958 | 1.5% | 323.14 tok/s | **22.53 tok/s** | 11.70秒 | 7,553 MiB | 3.26 GB | 10.05 GB |
| 63,219 | 48.2% | 673.38 tok/s | **19.90 tok/s** | 100.32秒 | 7,498 MiB | 5.78 GB | 10.06 GB |
| **130,449** | **99.5%** | **646.55 tok/s** | **14.69 tok/s** | **206.15秒** | **7,549 MiB** | **7.67 GB** | **10.07 GB** |

- 満杯時の内訳: prefill 約201.8秒 + decode 64 tokens 約4.4秒 = 206.15秒
- 短文→満杯で decode は 22.53 → 14.69 tok/s（約65%）。prefill は 646 tok/s を維持。
- 満杯時システムRAM使用 peak **15.95GB**。

### 2.2 UD-Q2_K_XL（品質バランス）

| 入力 tokens | コンテキスト使用率 | Prefill | Decode | 合計時間 | VRAM peak | RSS peak | private peak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,959 | 1.5% | 298.20 tok/s | **16.95 tok/s** | 14.09秒 | 7,869 MiB | 3.57 GB | 10.38 GB |
| 63,220 | 48.2% | 565.50 tok/s | **13.96 tok/s** | 120.94秒 | 7,812 MiB | 6.09 GB | 10.38 GB |
| **130,449** | **99.5%** | **569.67 tok/s** | **11.43 tok/s** | **234.61秒** | **7,812 MiB** | **7.86 GB** | **10.40 GB** |

- 満杯時の内訳: prefill 約228.9秒 + decode 64 tokens 約5.6秒 = 234.61秒
- 短文→満杯で decode は 16.95 → 11.43 tok/s（約67%）。
- 満杯時システムRAM使用 peak **15.47GB**。

## 3. 比較・考察

- **速度優先なら IQ2_XXS**、満杯時も 14.69 tok/s で Q2_K_XL（11.43 tok/s）より約29%速い。
- 短文（約2k）の prefill が 300〜320 tok/s と低めなのは初回バッチの影響。
  長い入力では 570〜670 tok/s で安定する。
- コンテキストを満杯にすると decode は短文比で約33〜35%低下する
  （full attention 10層の attention コスト増加）。
- VRAM は両モデルとも 7.5〜7.9GB で 8GB に収まる。
- **以前の vision 追加前（cache3072MiB）の 100k 計測**では IQ2 22.48 / Q2 15.62 tok/s だった。
  今回の値は **vision mmproj を載せるため MoE キャッシュを 2048MiB に減らし**、
  さらに 130k までコンテキストを伸ばした条件のため、単純比較はできない。
- RSS peak は満杯時 7.7〜7.9GB、private peak は約10GB、システムRAM使用は約15.5〜16GB。
  **「システムRAM 6GB」制約ではこの速度は再現しない**（mmapページ・ページキャッシュ依存）。
- ここでの「コンテキスト満杯」はプロファイル上限の **131,072（128k）**。
  Qwen4 native の 1,048,576（1M）は今回の8GB構成では未計測。

## 4. 再現コマンド

```powershell
cd "P:\AI Program\AI"
$env:HIKARI_LLAMA_SERVER="P:\AI Program\AI\vendor\llama-b13435\llama-server.exe"

# IQ2_XXS 満杯（130,449 tokens / ctx 131,072）
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 131072 --mode mmap --port 8795 `
  --prompt-chars 538500 --max-tokens 64 --timeout 1800 --load-timeout 300 `
  --out memory_qwen4_iq2xxs_vision_full128k.json

# Q2_K_XL 満杯
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-q2-xl --ctx 131072 --mode mmap --port 8795 `
  --prompt-chars 538500 --max-tokens 64 --timeout 1800 --load-timeout 300 `
  --out memory_qwen4_q2_vision_full128k.json
```

※ プロファイルに mmproj と `--moe-cache-mib 2048` が設定済みのため、追加フラグ不要。

## 5. ピーク時システムメモリ

物理RAM合計: **16.875 GB**（15.72 GiB）。計測前のシステム使用は 7.6〜9.3GB、
空き 7.6〜9.3GB だった（他常駐アプリ込み）。

| モデル | 入力 tokens | システム使用 peak | プロセスRSS peak | private peak |
|---|---:|---:|---:|---:|
| IQ2_XXS | 1,958 (短文) | 12.15 GB | 3.26 GB | 10.05 GB |
| IQ2_XXS | 63,219 (64k) | 13.50 GB | 5.78 GB | 10.06 GB |
| **IQ2_XXS** | **130,449 (満杯)** | **15.95 GB** | **7.67 GB** | **10.07 GB** |
| Q2_K_XL | 1,959 (短文) | 12.84 GB | 3.57 GB | 10.38 GB |
| Q2_K_XL | 63,220 (64k) | 13.82 GB | 6.09 GB | 10.38 GB |
| **Q2_K_XL** | **130,449 (満杯)** | **15.47 GB** | **7.86 GB** | **10.40 GB** |

- 満杯時は物理16.875GBのうち **15.5〜16.0GB使用** で、ほぼ上限まで使われる。
- 一方プロセスRSSは 7.7〜7.9GB、private（コミット）は 10.0〜10.4GB。
  6GB RAM制約はどの条件でも超過している。
- 内訳は mmapされたモデル/Engramページ（RSSに算入）＋OSページキャッシュ＋
  常駐アプリ。ページキャッシュは再利用可能だが、ピーク時は空きRAMがほぼ無くなる。

## 6. GTX1650（VRAM 2GB枠）活用検証

`--device CUDA0,CUDA1 --split-mode none --mmproj-device CUDA1` で、Vision mmproj を
GTX1650へオフロードできることを確認した（`measure_memory.py --devices CUDA0,CUDA1`）。

- GTX1650使用量: 画面出力等の常駐分 約1,150MiB + モデル分（mmproj）**約1.15〜1.18GB**
  → 合計 2,302〜2,327MiB / 4,096MiB。
  （追加使用量は約1.15GBで2GB枠内。ただし常駐分込みの合計は2GBを少し超える）
- 2080 SUPER側は mmproj 分（約1.16GB）が空き、MoEキャッシュを 2048→3328MiB に増やせる
  （GPU0 7,670MiB、GPU1 2,327MiB）。
- 速度（IQ2_XXS, ctx=131,072）:

| 条件 | 入力 tokens | Prefill | Decode | VRAM GPU0 / GPU1 |
|---|---:|---:|---:|---:|
| 単体GPU cache2048（現行） | 1,958 | 323.14 | 22.53 | 7,553 / 1,150 MiB |
| 2GPU mmproj GPU1, cache2048 | 1,960 | 334.36 | 22.77 | 6,392 / 2,302 MiB |
| 2GPU cache3072 | 1,958 | 376.51 | 22.26 | 7,416 / 2,302 MiB |
| 2GPU cache3328 | 1,958 | 379.20 | **23.53** | 7,672 / 2,302 MiB |
| **2GPU cache3328・満杯** | **130,445** | **645.19** | **14.45** | **7,670 / 2,327 MiB** |
| 単体GPU cache2048・満杯（比較） | 130,449 | 646.55 | 14.69 | 7,549 / 1,150 MiB |

- **満杯時のdecodeは 14.45 vs 14.69 tok/s で有意な改善なし**（誤差範囲、むしろ微減）。
  ショートプロンプトでは cache3328 で 23.53 tok/s とわずかに向上。
  満杯時はattention/CPU側が律速で、GTX1650でキャッシュを増やしても効かない。
- システムメモリ（満杯）: 2GPU構成では **16.38GB使用**、RSS 7.71GB、private **11.56GB**。
  単体GPU（15.95GB / private 10.07GB）より private が約1.5GB増え、システムRAM peakは下がらない。
- Q2_K_XL の2GPU cache3072は初回リクエストでGPU0 OOM（空きVRAM不足）になった。
- 結論: GTX1650は **mmproj置き場として2GB枠内で使える**が、満杯時速度の改善はなく、
  システムRAM peakも減らないため、Qwen4プロファイルは単体GPU構成のままにしている。
  2080 SUPERのVRAMに余裕を持たせたい場合の選択肢として `--devices CUDA0,CUDA1
  --split-mode none --mmproj-device CUDA1` が利用可能。

## 7. 結果ファイル

- `results/memory_qwen4_iq2xxs_vision_2k.json`
- `results/memory_qwen4_iq2xxs_vision_64k.json`
- `results/memory_qwen4_iq2xxs_vision_full128k.json`
- `results/memory_qwen4_q2_vision_2k.json`
- `results/memory_qwen4_q2_vision_64k.json`
- `results/memory_qwen4_q2_vision_full128k.json`
- `results/memory_qwen4_iq2xxs_dual_2k_cache2048.json`
- `results/memory_qwen4_iq2xxs_dual_2k_cache3328.json`
- `results/memory_qwen4_iq2xxs_dual_full128k.json`
