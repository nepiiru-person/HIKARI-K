# Qwen4 v1 再計測

生成: 2026-12-31 14:36:58

環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16.88GB、Windows native。計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 計測方法

- 実運用と同じ API サイドカー経由（隔離ポート 8787/8788/8789）でモデルをロード。
- テキスト3プロンプト（max 96 tokens）＋ Vision ON のみ画像2プロンプト（max 64 tokens）、temperature 0、`enable_thinking=False`。
- `152k(?)` は Qwen4 / Ornith の最大 ctx **163,840** として計測（プロンプトは長文詰め込みではなく、上記5種の短文）。
- 極端に遅い場合（最初の応答 decode < 2.0 tok/s、またはタイムアウト）は残りをスキップ。
- 単位は decode/prefill tok/s。Qwen4 の IQ2_XXS は loop1、IQ1_S は loop2。
- **Qwen4 は CPU MoE + システムRAMキャッシュ依存のため、他アプリのメモリ使用量に敏感**。各構成の「計測前システムRAM」を併記した。`docs/36` の平均62〜64 tok/s は別日の実測であり、実行環境・ページキャッシュ状態で変動するため単純比較には注意。
- Qwen4 の IQ2_XXS 131k Vision ON はローカル `tuning.json` の手動プロファイル（GPU1 mmproj/cache4608 等）が適用される。他構成はポータブル基準値。

## 結果一覧

| 構成 | loop | ctx | Vision | text decode avg | image decode avg | 全体 decode avg (min–max) | load s | VRAM peak | status | 備考 |
|---|---:|---:|---|---:|---:|---|---:|---|---|---|
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261231/qwen4_iq2_xxs_loop1_ctx131072_text.json) | 1 | 131,072 | OFF | 33.89 | — | 33.89 (min 26.37, max 46.82) | 15.86 | GPU0 6,999 MiB / GPU1 975 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261231/qwen4_iq2_xxs_loop1_ctx131072_vision.json) | 1 | 131,072 | ON | 62.76 | 65.25 | 63.75 (min 57.65, max 67.04) | 51.20 | GPU0 7,665 MiB / GPU1 2,202 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261231/qwen4_iq2_xxs_loop1_ctx163840_text.json) | 1 | 163,840 | OFF | 33.84 | — | 33.84 (min 27.19, max 46.83) | 15.95 | GPU0 7,053 MiB / GPU1 969 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261231/qwen4_iq2_xxs_loop1_ctx163840_vision.json) | 1 | 163,840 | ON | 29.23 | 46.89 | 36.30 (min 21.51, max 53.99) | 19.21 | GPU0 7,053 MiB / GPU1 969 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261231/qwen4_iq1_s_loop2_ctx131072_text.json) | 2 | 131,072 | OFF | 27.41 | — | 27.41 (min 21.01, max 32.37) | 10.85 | GPU0 7,153 MiB / GPU1 969 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261231/qwen4_iq1_s_loop2_ctx131072_vision.json) | 2 | 131,072 | ON | 27.65 | 48.82 | 36.12 (min 21.39, max 52.67) | 9.23 | GPU0 7,665 MiB / GPU1 960 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261231/qwen4_iq1_s_loop2_ctx163840_text.json) | 2 | 163,840 | OFF | 29.98 | — | 29.98 (min 20.88, max 34.93) | 10.53 | GPU0 7,217 MiB / GPU1 960 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261231/qwen4_iq1_s_loop2_ctx163840_vision.json) | 2 | 163,840 | ON | 26.74 | 47.12 | 34.89 (min 20.80, max 50.96) | 10.08 | GPU0 7,729 MiB / GPU1 960 MiB | ok |  |

## 詳細

### Qwen4 IQ2_XXS loop1 131k Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 131,072 |
| Vision | OFF |
| ロード | 15.86 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 6,999 MiB / GPU1 975 MiB |
| システムRAMピーク | 15.21 GB |
| テスト合計時間 | 14.19 s |
| 計測前システムRAM | used 5.21 / 16.88 GB（空き 11.67 GB） |

- decode: 全体平均 **33.89 tok/s** (min 26.37, max 46.82) / テキスト平均 33.89 / 画像平均 —
- prefill: 全体平均 125.21 tok/s / テキスト平均 125.21 / 画像平均 —
- 生データ: `results/v1_20261231/qwen4_iq2_xxs_loop1_ctx131072_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 47.60 | 26.37 | 7.57 |
| text | text_jp | 200 | 193 | 96 | 167.94 | 46.82 | 3.23 |
| text | text_code | 200 | 188 | 63 | 160.09 | 28.47 | 3.39 |

### Qwen4 IQ2_XXS loop1 131k Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 131,072 |
| Vision | ON |
| ロード | 51.20 s |
| 解決設定 | source=manual, cache_mib=4608, batch=4096, ubatch=2048, threads=8, device=CUDA0,CUDA1, mmproj_device=CUDA1, trim_mode=after_load, trim_above_mb=7500.0, warmup=True |
| VRAMピーク | GPU0 7,665 MiB / GPU1 2,202 MiB |
| システムRAMピーク | 15.66 GB |
| テスト合計時間 | 33.89 s |
| 計測前システムRAM | used 4.82 / 16.88 GB（空き 12.06 GB） |

- decode: 全体平均 **63.75 tok/s** (min 57.65, max 67.04) / テキスト平均 62.76 / 画像平均 65.25
- prefill: 全体平均 282.26 tok/s / テキスト平均 413.85 / 画像平均 84.88
- 生データ: `results/v1_20261231/qwen4_iq2_xxs_loop1_ctx131072_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 434.47 | 65.14 | 1.94 |
| text | text_jp | 200 | 193 | 96 | 420.11 | 65.48 | 1.96 |
| text | text_code | 200 | 188 | 63 | 386.98 | 57.65 | 1.62 |
| image | image_shapes | 200 | 439 | 64 | 99.40 | 63.46 | 5.46 |
| image | image_screenshot | 200 | 1,538 | 64 | 70.36 | 67.04 | 22.90 |

### Qwen4 IQ2_XXS loop1 163840(152k?) Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 163,840 |
| Vision | OFF |
| ロード | 15.95 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,053 MiB / GPU1 969 MiB |
| システムRAMピーク | 15.44 GB |
| テスト合計時間 | 14.16 s |
| 計測前システムRAM | used 4.90 / 16.88 GB（空き 11.98 GB） |

- decode: 全体平均 **33.84 tok/s** (min 27.19, max 46.83) / テキスト平均 33.84 / 画像平均 —
- prefill: 全体平均 123.30 tok/s / テキスト平均 123.30 / 画像平均 —
- 生データ: `results/v1_20261231/qwen4_iq2_xxs_loop1_ctx163840_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 48.13 | 27.19 | 7.41 |
| text | text_jp | 200 | 193 | 96 | 165.92 | 46.83 | 3.27 |
| text | text_code | 200 | 188 | 63 | 155.85 | 27.51 | 3.48 |

### Qwen4 IQ2_XXS loop1 163840(152k?) Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 163,840 |
| Vision | ON |
| ロード | 19.21 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=8, device=CUDA0, mmproj_device=CPU, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,053 MiB / GPU1 969 MiB |
| システムRAMピーク | 15.63 GB |
| テスト合計時間 | 60.29 s |
| 計測前システムRAM | used 4.75 / 16.88 GB（空き 12.12 GB） |

- decode: 全体平均 **36.30 tok/s** (min 21.51, max 53.99) / テキスト平均 29.23 / 画像平均 46.89
- prefill: 全体平均 80.42 tok/s / テキスト平均 98.47 / 画像平均 53.34
- 生データ: `results/v1_20261231/qwen4_iq2_xxs_loop1_ctx163840_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 42.49 | 21.51 | 8.98 |
| text | text_jp | 200 | 193 | 96 | 108.27 | 39.97 | 4.26 |
| text | text_code | 200 | 188 | 63 | 144.65 | 26.22 | 3.70 |
| image | image_shapes | 200 | 439 | 64 | 60.32 | 53.99 | 8.49 |
| image | image_screenshot | 200 | 1,538 | 64 | 46.37 | 39.80 | 34.86 |

### Qwen4 IQ1_S loop2 131k Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 131,072 |
| Vision | OFF |
| ロード | 10.85 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,153 MiB / GPU1 969 MiB |
| システムRAMピーク | 11.77 GB |
| テスト合計時間 | 20.15 s |
| 計測前システムRAM | used 5.14 / 16.88 GB（空き 11.74 GB） |

- decode: 全体平均 **27.41 tok/s** (min 21.01, max 32.37) / テキスト平均 27.41 / 画像平均 —
- prefill: 全体平均 102.20 tok/s / テキスト平均 102.20 / 画像平均 —
- 生データ: `results/v1_20261231/qwen4_iq1_s_loop2_ctx131072_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 20.80 | 28.85 | 12.17 |
| text | text_jp | 200 | 193 | 96 | 184.34 | 32.37 | 4.04 |
| text | text_code | 200 | 188 | 44 | 101.46 | 21.01 | 3.95 |

### Qwen4 IQ1_S loop2 131k Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 131,072 |
| Vision | ON |
| ロード | 9.23 s |
| 解決設定 | source=baseline, cache_mib=4096, batch=4096, ubatch=4096, threads=8, device=CUDA0, mmproj_device=CPU, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,665 MiB / GPU1 960 MiB |
| システムRAMピーク | 13.49 GB |
| テスト合計時間 | 60.21 s |
| 計測前システムRAM | used 4.89 / 16.88 GB（空き 11.99 GB） |

- decode: 全体平均 **36.12 tok/s** (min 21.39, max 52.67) / テキスト平均 27.65 / 画像平均 48.82
- prefill: 全体平均 86.49 tok/s / テキスト平均 108.03 / 画像平均 54.19
- 生データ: `results/v1_20261231/qwen4_iq1_s_loop2_ctx131072_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 22.56 | 28.51 | 11.50 |
| text | text_jp | 200 | 193 | 96 | 190.75 | 33.04 | 3.95 |
| text | text_code | 200 | 188 | 44 | 110.77 | 21.39 | 3.72 |
| image | image_shapes | 200 | 439 | 60 | 58.59 | 44.97 | 8.87 |
| image | image_screenshot | 200 | 1,538 | 64 | 49.78 | 52.67 | 32.17 |

### Qwen4 IQ1_S loop2 163840(152k?) Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 163,840 |
| Vision | OFF |
| ロード | 10.53 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,217 MiB / GPU1 960 MiB |
| システムRAMピーク | 12.06 GB |
| テスト合計時間 | 18.48 s |
| 計測前システムRAM | used 4.87 / 16.88 GB（空き 12.00 GB） |

- decode: 全体平均 **29.98 tok/s** (min 20.88, max 34.93) / テキスト平均 29.98 / 画像平均 —
- prefill: 全体平均 112.26 tok/s / テキスト平均 112.26 / 画像平均 —
- 生データ: `results/v1_20261231/qwen4_iq1_s_loop2_ctx163840_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 22.81 | 34.14 | 10.86 |
| text | text_jp | 200 | 193 | 96 | 213.95 | 34.93 | 3.68 |
| text | text_code | 200 | 188 | 44 | 100.02 | 20.88 | 3.95 |

### Qwen4 IQ1_S loop2 163840(152k?) Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 163,840 |
| Vision | ON |
| ロード | 10.08 s |
| 解決設定 | source=baseline, cache_mib=4096, batch=4096, ubatch=4096, threads=8, device=CUDA0, mmproj_device=CPU, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,729 MiB / GPU1 960 MiB |
| システムRAMピーク | 14.15 GB |
| テスト合計時間 | 62.57 s |
| 計測前システムRAM | used 4.85 / 16.88 GB（空き 12.03 GB） |

- decode: 全体平均 **34.89 tok/s** (min 20.80, max 50.96) / テキスト平均 26.74 / 画像平均 47.12
- prefill: 全体平均 82.89 tok/s / テキスト平均 104.04 / 画像平均 51.17
- 生データ: `results/v1_20261231/qwen4_iq1_s_loop2_ctx163840_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 20.59 | 27.55 | 12.43 |
| text | text_jp | 200 | 193 | 96 | 185.36 | 31.86 | 4.09 |
| text | text_code | 200 | 188 | 44 | 106.17 | 20.80 | 3.86 |
| image | image_shapes | 200 | 439 | 60 | 53.02 | 43.29 | 9.68 |
| image | image_screenshot | 200 | 1,538 | 64 | 49.32 | 50.96 | 32.51 |
