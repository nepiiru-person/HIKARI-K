# Qwen4 35B-A3B 単一GPU 8GB VRAM 高速decode検証（131k / Vision ON、70〜80+ tok/s 目標）

作成: 2027-01-01

対象: Qwen4 35B-A3B / loop1 / Vision ON / ctx 131,072（128k）。
環境: RTX 2080 SUPER 8GB（GPU0、display接続・WDDMベースライン約530〜610 MiBを実測）、
GTX 1650 は `nvidia-smi -L` に表示されず未使用、Core i3-12100F、RAM 16.88GB、Windows 10 Pro 22H2。
計測・検証はローカル実測とローカルソースのみで、**Web検索は使用していない**。
（DFlash2 ドラフトと CUDA ツールキットは Hugging Face / PyPI / NVIDIA 公式 URL から直接取得した。）

## 0. 結論（ローカル実測）

5プロンプト（テキスト3本 max96 + 画像2本 max64、temperature 0、thinking 無効）の decode tok/s 平均。

| 名前付きチューニング | quant | 3回平均 / 中央値 (tok/s) | 3回の範囲 | プロンプト別 平均 (en / jp / code / shapes / screenshot) | GPU0 ピーク最大 |
|---|---|---:|---:|---|---:|
| **IQ1S_131k_DFlash80** | IQ1_S | **87.24 / 87.55** | 86.20–87.96 | 68.70 / 73.02 / **109.04** / **101.52** / **83.91** | **7,952 MiB** |
| **IQ1S_131k_高速安定** | IQ1_S | **74.72 / 74.43** | 74.16–75.56 | 71.88 / 76.15 / 72.85 / 76.59 / 76.12 | **7,948 MiB** |
| **8GBVRAM_131k_DFlash** | IQ2_XXS | **70.67 / 71.15** | 67.34–73.53 | 60.45 / 58.53 / 88.81 / 85.50 / 60.07 | **7,963 MiB** |
| （参考）IQ2_XXS baseline | IQ2_XXS | 61.45 / 61.45（2回） | 60.40–62.49 | 61.92 / 64.66 / 57.12 / 62.72 / 60.80 | 7,708 MiB |

- **80 tok/s 平均**は **IQ1_S（高速・軽量 quant）+ DFlash2 アダプティブ** で達成:
  **平均 87.24 tok/s（中央値 87.55、3回 86.20–87.96）**。code 109.04、image_shapes 101.52、
  image_screenshot 83.91。text_en 68.70 / text_jp 73.02 は 70 前後〜70 超。
- **最低70 tok/s 平均**は **IQ2_XXS（現行の高品質 quant）+ DFlash2** でも到達:
  平均 **70.67 tok/s**（中央値 71.15）だが、プロンプト別では text_en 60.45 / text_jp 58.53 /
  image_screenshot 60.07 と低く、VRAM 余裕が小さいため実行ごとの振れが大きい（67.34–73.53）。
- DFlash2 を使わない **IQ1_S** でも **平均 74.72 tok/s**、全プロンプト 71.1–77.6 tok/s と
  70 tok/s 以上で安定。IQ2_XXS の DFlash 無しは平均 61.45 tok/s にとどまる。
- GPU0 実使用量ピーク（display込み）は全プロファイル・全実行で **8,192 MiB 以下**
  （最大 7,963 MiB、余裕 229 MiB）。

## 1. なぜ IQ1_S と `--kv-resident 0` が効くか（ローカルソース根拠）

Qwen4 35B-A3B は 40 MoE レイヤの expert 重みをホスト RAM に置き、`--moe-cache-mib` の
VRAM キャッシュ（ヒット率 94–96%）で decode する。従来の `--kv-resident 8192` では
KV window の一部が pinned host memory（約560 MiB）を使い、さらに CUDA host lookup 用の
pinned 登録可能量の上限（実測 約7.2–7.3GB）を消費していた。

- **IQ1_S**（9.75GB、「高速・軽量」quant）は host expert 総量が **7,056 MiB** と小さく、
  `--kv-resident 0`（KV 720MiB を全て VRAM に置き、pinned host KV を 0 にする）にすると
  **全40レイヤの host expert を CUDA device lookup 用に登録できる**。
  8GBVRAM 用に cache 4352 MiB を確保しても 7,900 MiB 前後で収まり、
  decode は 61→75 tok/s 級に伸びる。
- **IQ2_XXS**（11.88GB、現行の高品質 quant）は host expert 総量が **8,880 MiB** と
  pinned 上限を超えるため、全レイヤは登録できず 32/40 レイヤまで。kv-resident を切ると
  KV が VRAM を +560 MiB 使うため cache を減らす必要があり、baseline 速度は 61–62 tok/s のまま。
- DFlash2 ドラフト（Q4_K_M 240MB）は既定のままでは1ラウンドのドラフト計算が重く、
  投機が外れやすい文章プロンプトを中心に大きく減速する。次の環境変数でドラフト側を高速化した:
  - `LLAMA_DFLASH2_HEAD_VIEW=1`: 高頻度 98,304 語彙に絞った draft head view（日本語などは
    自動で full head にフォールバック）
  - `LLAMA_DFLASH2_CONV_FUSE=1`: DFlash2 conv の融合カーネル
  - `-ctkd q8_0 -ctvd q8_0`: draft KV を q8_0 化
- さらにエンジンへ **DFlash2 アダプティブ停止** を追加した（`patches/qwen4-dflash2-adaptive-skip.patch`）:
  - `--spec-draft-adaptive` を `n_max=2` でも有効にし、既定の `LLAMA_DFLASH2_ADAPT_SKIP=1` で
    直近 `LLAMA_DFLASH2_ADAPT_DWELL=4` ラウンドの平均受理数が `LLAMA_DFLASH2_ADAPT_MIN_ACC=1.0`
    未満になると **そのリクエストのドラフトを完全に停止**（`n=0`、ドラフト計算も行わない）。
  - これにより文章プロンプトはほぼ通常 decode 速度に戻り、code / 画像構造化プロンプトだけが
    投機の恩恵を受ける。
  - DFlash2 無しの再ビルド前後の同一設定比較では、IQ1_S baseline が 72.63→72.61 tok/s と同じ。

## 2. 最終プロファイル詳細

### IQ1S_131k_DFlash80（推奨・平均80超）

- 設定: `cache_mib=3584`, `batch=2048`, `ubatch=1024`, `threads=8`, `device=CUDA0`,
  `mmproj_device=CPU`, `layer_major=true`, `kv_resident=0`, `trim=off`, `warmup=off`
- env: `CUDA_VISIBLE_DEVICES=0`, `LLAMA_QSA_COMPACT_INDEXER=1`,
  `GGML_CUDA_KV_RESIDENT_GATHER=1`, `LLAMA_LM_HOST_FAST=1`, `GGML_CUDA_HC_PROMPT_FUSE=1`,
  `LLAMA_DFLASH2_HEAD_VIEW=1`, `LLAMA_DFLASH2_CONV_FUSE=1`,
  `LLAMA_DFLASH2_ADAPT_SKIP=1`, `LLAMA_DFLASH2_ADAPT_MIN_ACC=1.0`, `LLAMA_DFLASH2_ADAPT_DWELL=4`
- extra_args:
  `--spec-type draft-dflash2 -md models/qwen4-35b-a3b/mtp/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 2 --spec-draft-p-min 0.40 --spec-draft-n-ubatch 8 --spec-draft-ngl all -ctkd q8_0 -ctvd q8_0 --spec-draft-adaptive`
- 実測 (3回): load 平均 17.95s、System RAM ピーク 最大 13.87GB、RSS ピーク 最大 9.76GB、
  5プロンプト合計 41.61–42.06s、MoE cache hit 92.67%、draft 受理率 73.33%、GPU0 ピーク 7,952 MiB
  （モデル増分 7,345 MiB、ベースライン 607 MiB）。
- 内訳 (3回平均): text_en 68.70 / text_jp 73.02 / text_code 109.04 /
  image_shapes 101.52 / image_screenshot 83.91 tok/s。
- 注意: DFlash2 ドラフトファイル（下記）と、追加パッチを適用してビルドした llama-server が必要。
- さらに VRAM 余裕を増やしたい場合: `cache_mib=3328` + `batch=2048/ubatch=1024` の同一設定で
  1回計測 平均 85.01 tok/s（増分 7,103 MiB、ピーク 7,710 MiB）。表示用 GPU アプリが多い環境ではこちら。

### IQ1S_131k_高速安定（DFlashなし・全プロンプト70超）

- 設定: `cache_mib=4352`, `batch=4096`, `ubatch=2048`, `threads=8`, `device=CUDA0`,
  `mmproj_device=CPU`, `layer_major=true`, `kv_resident=0`, `trim=off`, `warmup=off`,
  env は上記 fast env のみ（DFlash なし）。
- 実測 (3回): 平均 74.72 / 中央値 74.43、範囲 74.16–75.56 tok/s、load 平均 17.21s、
  System RAM ピーク 最大 14.37GB、RSS ピーク 最大 9.94GB、GPU0 ピーク 最大 7,948 MiB
  （増分 7,341–7,405 MiB）、MoE cache hit 94.96%。
- 内訳 (3回平均): 71.88 / 76.15 / 72.85 / 76.59 / 76.12 tok/s。

### 8GBVRAM_131k_DFlash（IQ2_XXS・平均70超）

- 設定: `cache_mib=4096`, `batch=4096`, `ubatch=2048`, `threads=8`, `device=CUDA0`,
  `mmproj_device=CPU`, `layer_major=true`, `kv_resident=8192`, `trim=off`, `warmup=off`
- env: fast env + `LLAMA_DFLASH2_HEAD_VIEW=1`, `LLAMA_DFLASH2_CONV_FUSE=1`
- extra_args:
  `--spec-type draft-dflash2 -md models/qwen4-35b-a3b/mtp/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-n-max 3 --spec-draft-p-min 0.30 --spec-draft-n-ubatch 8 --spec-draft-ngl all`
- 実測 (3回): 平均 70.67 / 中央値 71.15、範囲 67.34–73.53 tok/s、load 平均 21.24s、
  System RAM ピーク 最大 16.66GB、RSS ピーク 最大 11.86GB、GPU0 ピーク 最大 7,963 MiB
  （増分 7,349–7,367 MiB）、MoE cache hit 90.42%、draft 受理率 53.94%。
- 内訳 (3回平均): 60.45 / 58.53 / 88.81 / 85.50 / 60.07 tok/s。
- 注意: IQ2_XXS はホスト pinned 上限の関係で VRAM 余裕が IQ1_S より小さく、
  display 側の使用量が増えると 7,950 MiB 前後でスピル（計算バッファのフォールバック）が起き、
  同一設定でも 67–74 tok/s 程度にぶれる。**IQ2_XXS で平均80は現行エンジン・8GBでは未達**。
  試したアダプティブ停止版（n=3, p=0.30, q8 KV, dwell=4）は IQ2_XXS では
  text_en を baseline 付近まで戻せず、かえって 60–70 tok/s 台に落ちた。

### 参考: IQ2_XXS baseline（DFlashなし）

- 設定: `cache_mib=4096`, `batch=4096`, `ubatch=2048`, `threads=8`, `device=CUDA0`,
  `mmproj_device=CPU`, `layer_major=true`, `kv_resident=8192`, env は fast env のみ（DFlash なし）。
- 実測 (2回): 平均 61.45 tok/s (60.40–62.49)、GPU0 ピーク 7,685–7,708 MiB、増分 7,105 MiB。
- 既存 `8GBVRAM_131k_高速`（64.64 tok/s 平均, 2026-12-31）と同じ構成だが、
  当日のバックグラウンド負荷・display 使用量で 60–62 tok/s 台まで下がることがある。

## 3. DFlash2 ドラフトファイル

- 取得元: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` の
  `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`（240,357,440 bytes）
- SHA-256: `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`
- 配置先: `models/qwen4-35b-a3b/mtp/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`
- なしで DFlash プロファイルを起動すると失敗する。DFlash を使わない `IQ1S_131k_高速安定` は不要。

## 4. 再現方法

- 計測: `scripts/single_gpu_bench.py`（単一 GPU / 単一 llama-server、`ServerManager` 経由、5プロンプト、
  0.05–0.2s 周期で nvidia-smi / RAM / RSS を記録）。生データ:
  `results/single_gpu_8gb_20270101/raw/`（11件）、集計: `results/single_gpu_8gb_20270101/summary.json`。
- エンジン: `scripts/build_qwen4_loop.ps1` が
  `patches/qwen4-mix-ed41b12-loop.patch` に続けて `patches/qwen4-dflash2-adaptive-skip.patch` を適用してビルドする。
  今回のビルドは CUDA Toolkit 13.5.79（nvcc 13.5.79、sm_75、MSVC 19.51）で実施。
- 名前付きチューニング: ローカル `tuning.json` に `IQ1S_131k_高速安定`, `IQ1S_131k_DFlash80`,
  `8GBVRAM_131k_DFlash` を追加（既存の 6 件と manual は維持）。

## 5. 制約・注意

- 131,072 は設定コンテキストであり、131k を満杯に埋めた長文 stress test の decode 速度ではない
  （docs/39 と同じ 5プロンプト）。短いコンテキストでの比較。
- 画像2本は CPU mmproj のため image_screenshot の prefill が約33秒かかる（decode 速度とは別）。
- 8GB VRAM 判定は display 込みの `nvidia-smi memory.used` ピーク。今回の実測ベースラインは約530–610 MiB。
  GPU を使う常駐アプリを増やすと余裕が減るため、重い場合は `IQ1S_131k_DFlash80` の cache を 3328 に下げるか、
  display 側アプリを閉じる。
- IQ1_S は IQ2_XXS より低ビットの「高速・軽量」量子化（9.75GB vs 11.88GB）であり、
  IQ2_XXS と回答品質は同一ではない。速度優先の目標用。
- Web 検索は不使用。ローカル実測とローカルソース、および HF / PyPI / NVIDIA 公式 URL の直接取得のみ。
