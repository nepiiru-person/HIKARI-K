# Qwen4 35B-A3B 単一GPU 8GB VRAM 検証（64k / 128k、System RAM 無制限 / 8GB以下）

作成: 2026-12-31

対象: Qwen4 35B-A3B / IQ2_XXS / loop1 / Vision ON / ctx 65,536（64k）・131,072（128k）。
環境: RTX 2080 SUPER 8GB（GPU0、display接続・WDDMベースライン約800 MiB）、
GTX 1650 は `nvidia-smi -L` に表示されず未使用、Core i3-12100F、RAM 16.88GB、Windows 10 Pro 22H2。
計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 0. 目的と合格条件

- **正真正銘の8GB VRAM**: GPU0 の実使用量（デスクトップ表示込みの `nvidia-smi` memory.used）の
  ピークが **8,192 MiB 以下**。
- **GTX 1650 を使わない**: `CUDA_VISIBLE_DEVICES=0`、`--device CUDA0`、`mmproj` は `CPU` または
  `CUDA0` のみ。`CUDA1` を使う設定・引数は使用しない。
- System RAM は次の2モードを検証:
  - **無制限**: 速度を優先し、System RAM は記録のみ。
  - **8GB以下**: Windows 全体の used（`psutil.virtual_memory().used`、0.05秒間隔）のピークが
    **8.00GB 以下**。
- 計測は前回 v1 と同じ5プロンプト（テキスト3本 max96 + 画像2本 max64）、
  `temperature=0`、`thinking` 無効。`ServerManager.start(..., tuning_name=...)` で起動し、
  `/v1/chat/completions` へ直接リクエストした。
- 64k/128k は「設定コンテキスト」であり、長文を満杯に詰めた prefill の stress test ではない。

## 1. 結果一覧（最終4プロファイル）

| 名前付きチューニング | ctx | System RAM | 主な設定 | decode 平均（3回平均 / 中央値） | 3回の範囲 | プロンプト別 min–max | load | GPU0 ピーク | System RAM ピーク | RSS ピーク |
|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|
| **8GBVRAM_64k_高速** | 65,536 | 無制限 | CPU mmproj, cache4096, b4096/u2048, t8, layer_major + fast env | **65.86** / 65.94 tok/s | 65.59–66.06 | 61.11–69.21 | 20.13 s | **7,819 MiB** | 16.08 GB | 11.40 GB |
| **8GBVRAM_64k_省メモリ8GB** | 65,536 | ≤8GB | CUDA0 mmproj, cache2816, b4096/u2048, t8, layer_major + fast env + memory env + trim500 | **30.99** / 33.31 tok/s | 25.88–33.77 | 14.97–39.37 | 7.85 s | **7,621 MiB** | **5.84 GB** | 1.05 GB |
| **8GBVRAM_131k_高速** | 131,072 | 無制限 | CPU mmproj, cache4096, b4096/u2048, t8, layer_major + fast env | **64.64** / 64.75 tok/s | 64.35–64.83 | 59.84–67.83 | 19.79 s | **7,907 MiB** | 16.19 GB | 11.39 GB |
| **8GBVRAM_131k_省メモリ8GB** | 131,072 | ≤8GB | CUDA0 mmproj, cache2816, b4096/u2048, t8, layer_major + fast env + memory env + trim500 | **29.24** / 30.10 tok/s | 25.08–32.54 | 14.94–38.48 | 9.51 s | **7,815 MiB** | **6.22 GB** | 1.05 GB |

- 合格判定:
  - GPU0 ピーク ≤ 8,192 MiB: 4プロファイルすべて合格（最小余裕 131k 高速の **285 MiB**）。
  - System RAM ピーク ≤ 8.00GB: 省メモリ2プロファイルとも合格（64k 余裕 **2.16GB**、131k 余裕 **1.78GB**）。
- GPU1 は `nvidia-smi -L` に存在せず、全実行で GPU は GPU0 のみ。`CUDA_VISIBLE_DEVICES=0`、
  `--device CUDA0` を引数・config で固定した。
- 全実行で5プロンプトが HTTP 200 で完了。画像プロンプトも正常に応答した。

### GPU0 ピークの内訳について

`nvidia-smi` の GPU0 used はデスクトップ表示用の約800 MiBを含む。
たとえば 131k 高速のピーク 7,907 MiB は「表示約800 MiB + モデル約7,100 MiB」であり、
モデル単体で 8,192 MiB を超えていないだけでなく、**カード全体の使用量も 8,192 MiB 以下**である。
デスクトップアプリを増やすとベースラインが増え、その分余裕が減る。

## 2. 代表実行のプロンプト別結果

### 8GBVRAM_64k_高速（`final_64k_u_cpu_r3`、decode 平均 66.06）

| 種別 | ID | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|
| text | text_en | 42 | 96 | 73.50 | 66.11 | 2.030 |
| text | text_jp | 51 | 96 | 188.42 | 69.14 | 1.663 |
| text | text_code | 46 | 63 | 155.47 | 62.26 | 1.313 |
| image | image_shapes | 297 | 59 | 73.00 | 66.38 | 4.963 |
| image | image_screenshot | 1,396 | 64 | 47.64 | 66.39 | 30.316 |

### 8GBVRAM_131k_高速（`final_131k_u_cpu_r3`、decode 平均 64.83）

| 種別 | ID | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|
| text | text_en | 42 | 96 | 68.83 | 64.72 | 2.106 |
| text | text_jp | 51 | 96 | 175.27 | 67.45 | 1.724 |
| text | text_code | 46 | 63 | 142.39 | 60.42 | 1.352 |
| image | image_shapes | 297 | 59 | 71.32 | 65.43 | 5.084 |
| image | image_screenshot | 1,396 | 64 | 47.61 | 66.11 | 30.339 |

### 8GBVRAM_64k_省メモリ8GB（`final_64k_ram_gpu0_r3`、decode 平均 33.77）

| 種別 | ID | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|
| text | text_en | 42 | 96 | 23.29 | 36.83 | 4.407 |
| text | text_jp | 51 | 96 | 52.41 | 39.37 | 3.437 |
| text | text_code | 46 | 63 | 30.87 | 20.97 | 4.461 |
| image | image_shapes | 297 | 59 | 86.07 | 34.30 | 5.152 |
| image | image_screenshot | 1,396 | 64 | 234.26 | 37.38 | 7.720 |

### 8GBVRAM_131k_省メモリ8GB（`final_131k_ram_gpu0_r3`、decode 平均 32.54）

| 種別 | ID | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|
| text | text_en | 42 | 96 | 20.85 | 34.74 | 4.771 |
| text | text_jp | 51 | 96 | 51.89 | 38.48 | 3.492 |
| text | text_code | 46 | 63 | 27.82 | 18.86 | 4.973 |
| image | image_shapes | 297 | 59 | 66.02 | 33.54 | 6.240 |
| image | image_screenshot | 1,396 | 64 | 226.75 | 37.07 | 7.906 |

## 3. 探索で分かったこと

### 3.1 単一GPUで速度を出す設定

- `base`（cache3584, batch4096, ubatch4096, CPU mmproj, threads8, layer_majorなし）:
  - 64k: decode 平均 42.70、GPU0 ピーク 7,734 MiB
  - 131k: decode 平均 43.49、GPU0 ピーク 7,895 MiB
- `ubatch=2048` + `layer_major=true` + `LLAMA_LM_HOST_FAST=1` / `GGML_CUDA_HC_PROMPT_FUSE=1`
  で decode が **約64–65 tok/s** まで上昇。
- CPU mmproj のまま cache を増やすと、cache 3840 で 65.38（64k）/63.88（131k）、
  cache 4096 で **65.59–66.06（64k）/64.35–64.83（131k）** が最良。
  cache 4352（64k）は VRAM ピーク 7,907 MiB で収まるが decode 53.66 に低下したため不採用。
  cache 4096 が「8GB VRAM 内で decode 最大」の実用上限だった。
- threads 4 は decode はほぼ同じだが画像 prefill が遅く（例: 64k で prefill 平均 97 vs 102）、
  threads 8 を採用。
- warmup 14×64 は decode 平均を大きく上げず（64k 64.83 vs 64.54、131k 63.61 vs 63.52）、
  ロード時間だけ +22秒程度増えたため、RAM無制限の最終構成では無効にした。

### 3.2 GPU0 mmproj のトレードオフ（RAM無制限の参考結果）

GPU1 が使えないため、`mmproj` を GPU0 に置くには MoE cache を 2816 MiB 程度に下げる必要がある。
一方で画像 prefill は大幅に速くなる。

| 構成 | ctx | decode 平均（2回平均） | prefill 平均 | 5プロンプト合計時間 | GPU0 ピーク | System RAM ピーク |
|---|---:|---:|---:|---:|---:|---:|
| CPU mmproj, cache4096（最終・高速） | 64k | 65.86 | 約105 tok/s | 約40.6 s | 7,819 MiB | 16.08 GB |
| CUDA0 mmproj, cache2816（参考） | 64k | 61.65 | 約280 tok/s | **約10.3 s** | 7,717 MiB | 14.77 GB |
| CPU mmproj, cache4096（最終・高速） | 131k | 64.64 | 約101 tok/s | 約40.7 s | 7,907 MiB | 16.19 GB |
| CUDA0 mmproj, cache2816（参考） | 131k | 60.41 | 約270 tok/s | **約10.6 s** | 7,901 MiB | 14.90 GB |

- GPU0 mmproj は 64k で decode が約4 tok/s 下がる代わりに、
  `image_screenshot` の prefill が約47 → 約750 tok/s、時間が約30秒 → 約3秒になる。
- 最終4プロファイルの「高速」は decode 平均最大化を優先して CPU mmproj を採用した。
  画像入力を重視する場合は、GPU0 mmproj 構成（`mmproj_device=CUDA0`, `cache_mib=2816`）が
  別候補として有効。生データは `results/single_gpu_8gb_20261231/raw/s1_*gpu0_c2816.json` /
  `final_*_u_gpu0_r2.json` に残している。

### 3.3 System RAM ≤8GB の設定

- **`LLAMA_MOE_CACHE_MATERIALIZE=0` + `LLAMA_MOE_CACHE_DEVICE=0`** が効いた。
  ロード後 RAM が約15GB台 → 約5GB台、RSS が約10GB → 約0.2–0.4GB に低下。
- **`trim.mode=continuous`, `above_mb=500`** を併用。閾値比較（GPU0 mmproj, cache2816）:

| ctx | trim閾値 | decode 平均（1回） | System RAM ピーク | GPU0 ピーク | load |
|---:|---:|---:|---:|---:|---:|
| 64k | 500 MB | 33.31 | **5.72 GB** | 7,617 MiB | 6.68 s |
| 64k | 750 MB | 32.38 | 6.25 GB | 7,617 MiB | 9.19 s |
| 64k | 1,000 MB | 33.23 | 6.34 GB | 7,617 MiB | 8.66 s |
| 131k | 500 MB | 30.10 | **6.22 GB** | 7,805 MiB | 10.46 s |
| 131k | 750 MB | 30.20 | 6.68 GB | 7,809 MiB | 8.56 s |
| 131k | 1,000 MB | 23.07 | 6.91 GB | 7,809 MiB | 11.84 s |

- 500 MB は最も低い RAM ピークで、速度も実用的だったため採用。3回反復では 500 MB 構成で
  64k 5.72–5.84GB、131k 5.98–6.22GB を確認した。
- CPU mmproj で同じ RAM 設定にすると、64k decode 28.70 / RAM 6.33GB / 合計73.5秒、
  131k decode 30.54 / RAM 6.77GB / 合計65.7秒だった。
  131k は decode だけなら CPU mmproj がわずかに高いが、合計時間・RSS・RAM ピークでは
  GPU0 mmproj が優位なため、省メモリ最終構成は GPU0 mmproj を採用した。

### 3.4 warmup ON の比較（RAM ≤8GB）

RAM 節約環境でも warmup を有効にすると初回応答が安定し decode 平均が上がるが、ロードが長くなる。

| ctx | warmup | decode 平均 | load | GPU0 ピーク | System RAM ピーク |
|---:|---|---:|---:|---:|---:|
| 64k | OFF（最終） | 33.31（3回中央値） | 7.85 s | 7,621 MiB | 5.84 GB |
| 64k | ON（参考） | **38.27** | 56.11 s | 7,641 MiB | 5.97 GB |
| 131k | OFF（最終） | 30.10（3回中央値） | 9.51 s | 7,815 MiB | 6.22 GB |
| 131k | ON（参考） | **35.54** | 67.81 s | 7,829 MiB | 6.64 GB |

- 最終プロファイルは前回同様「ロードを短く、RAM を低く」優先して warmup OFF を採用。
- **warmup OFF の注意**: RAM 節約モードでは初回プロンプトが OS ページキャッシュ／ホスト専門家の
  コールドリードの影響を受け、遅い実行が出ることがある。3回反復では
  64k が 25.88 / 33.31 / 33.77（中央値 33.31）、131k が 25.08 / 30.10 / 32.54（中央値 30.10）で、
  遅い回は `text_en` の prefill が約4.5 tok/s まで落ちた。2回目以降やページキャッシュが温まった実行では
  32–34 tok/s 台に戻る。初回から安定速度が必要なら warmup ON（上表）を選ぶか、
  `warmup.enabled=true` に変更するとよい。

## 4. 保存した名前付きチューニング

ローカル `tuning.json`（gitignored）に以下の4件を追加保存した。既存の manual プロファイル、
`高速decode`、`省メモリ8GB` は残している（既存2件は GTX 1650 を含む CUDA0,CUDA1 設定なので、
現在の単一GPU環境では新しく追加した `8GBVRAM_*` を選ぶこと）。

| 名前 | ctx | mmproj | cache | env | trim | warmup |
|---|---:|---|---:|---|---|---|
| `8GBVRAM_64k_高速` | 65,536 | CPU | 4096 | QSA/GATHER/CUDA_VISIBLE_DEVICES=0/LM_HOST_FAST/HC_PROMPT_FUSE/LAYER_MAJOR×2 | off | off |
| `8GBVRAM_64k_省メモリ8GB` | 65,536 | CUDA0 | 2816 | 上記 + `LLAMA_MOE_CACHE_MATERIALIZE=0`, `LLAMA_MOE_CACHE_DEVICE=0` | continuous 500 | off |
| `8GBVRAM_131k_高速` | 131,072 | CPU | 4096 | 上記 | off | off |
| `8GBVRAM_131k_省メモリ8GB` | 131,072 | CUDA0 | 2816 | 上記 + memory env | continuous 500 | off |

共通: `device=CUDA0`, `batch=4096`, `ubatch=2048`, `threads=8`, `layer_major=true`,
`kv_resident=8192`。TUI のモデルロード時「モデルをロード」ダイアログから選択できる。
`tuning.json` の SHA-256 は保存後 `A8B4B7DE4D92601EFDFF0EBABD1EF810030EB77251881A6D1127B1379086A134`。

## 5. 前回構成との比較（参考）

| 構成 | ctx | GPU 使用 | decode 平均 | GPU0 ピーク | System RAM ピーク |
|---|---:|---|---:|---:|---:|
| 前回 `高速decode`（GTX1650併用, cache4608） | 131k | CUDA0,CUDA1（mmproj CUDA1） | 63.75（v1 1回） | 7,665 MiB + GPU1 2,202 MiB | 15.66 GB |
| 前回 `省メモリ8GB`（GTX1650併用, mmproj CUDA1） | 131k | CUDA0,CUDA1 | 32.28（v1 相当 1回） | 7,621 MiB + GPU1 2,192 MiB | 7.35 GB |
| 今回 `8GBVRAM_131k_高速` | 131k | CUDA0のみ（mmproj CPU） | **64.64**（3回平均） | **7,907 MiB**（表示込み） | 16.19 GB |
| 今回 `8GBVRAM_131k_省メモリ8GB` | 131k | CUDA0のみ（mmproj CUDA0） | 29.24（3回平均, 中央値 30.10） | **7,815 MiB**（表示込み） | **6.22 GB** |
| 今回 `8GBVRAM_64k_高速` | 64k | CUDA0のみ（mmproj CPU） | **65.86**（3回平均） | **7,819 MiB**（表示込み） | 16.08 GB |
| 今回 `8GBVRAM_64k_省メモリ8GB` | 64k | CUDA0のみ（mmproj CUDA0） | 30.99（3回平均, 中央値 33.31） | **7,621 MiB**（表示込み） | **5.84 GB** |

- 前回の高速構成は GPU1 に mmproj を置いていたため GPU 合計が約9.9GBだった。
  今回は GPU1 を完全に使わず、GPU0 合計（表示込み）で 8,192 MiB 以下を達成した。
- 省メモリ構成は前回 7.35GB（GPU1 使用）から、今回は 6.22GB（131k）/5.84GB（64k）かつ
  GPU0 のみ（7,815/7,621 MiB）に改善した。ただし warmup OFF のため初回の遅い回があり、
  平均値は中央値より低めに出る点に注意。

## 6. 制限・注意

- 5プロンプトは短〜中程度（テキスト max96、画像 max64）で、64k/128k を満杯にした
  長文 prefill の検証ではない。コンテキストを長文で埋めた場合の VRAM/RAM は別途検証が必要。
- System RAM は「Windows 全体の使用量」で、計測時のベースラインは 3.6〜4.3GB だった。
  他アプリを増やすとその分ピークが上がる。TUI と sidecar の Python オーバーヘッドは
  別プロセス計測のため含まれておらず、TUI 経由ではこれより数百MB程度増える可能性がある
  （それでも 8GB に対して 1.7GB 以上の余裕がある）。
- GPU0 はデスクトップ表示込みで計測した。表示アプリやウィンドウを増やすと GPU0 の
  ベースライン（約800 MiB）が増え、VRAM の余裕（最小 285 MiB）が減る。
- RAM 節約モードは `LLAMA_MOE_CACHE_MATERIALIZE=0` / `LLAMA_MOE_CACHE_DEVICE=0` と
  500 MB 連続 Working Set トリムに依存する。将来のエンジン更新で挙動が変わる可能性がある。
- 計測はローカル実測のみ。**Web検索は使用していない**。

## 7. 成果物

- 集計 JSON: `results/single_gpu_8gb_20261231/summary.json`
- 生 JSON: `results/single_gpu_8gb_20261231/raw/`（探索候補・反復・warmup/閾値比較を含む46件）
- 計測スクリプト: `scripts/single_gpu_bench.py`（`ServerManager.start` +
  `/v1/chat/completions`、RAM 0.05秒・GPU 並列サンプリング）
- バックアップ: `backups/tuning_before_single_gpu_8gb_20261231-174114.json`
