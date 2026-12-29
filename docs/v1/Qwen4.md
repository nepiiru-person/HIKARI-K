# Qwen4 v1 再計測

生成: 2026-12-29 22:04:39

環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16.88GB、Windows native。計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 計測方法

- 実運用と同じ API サイドカー経由（隔離ポート 8787/8788/8789）でモデルをロード。
- テキスト3プロンプト（max 96 tokens）＋ Vision ON のみ画像2プロンプト（max 64 tokens）、temperature 0、`enable_thinking=False`。
- `152k(?)` は Qwen4 / Ornith の最大 ctx **163,840** として計測（プロンプトは長文詰め込みではなく、上記5種の短文）。
- 極端に遅い場合（最初の応答 decode < 2.0 tok/s、またはタイムアウト）は残りをスキップ。
- 単位は decode/prefill tok/s。Qwen4 の IQ2_XXS は loop1、IQ1_S は loop2。
- **Qwen4 は CPU MoE + システムRAMキャッシュ依存のため、他アプリのメモリ使用量に敏感**。各構成の「計測前システムRAM」を併記した。`docs/36` の 62〜64 tok/s は計測前 RAM 使用 5.84GB 時。今回の再計測は実行中に他アプリが動作しており（計測前 6.3〜9.6GB 使用）、エンジンの mmap/materialize 挙動が変わり低速化した構成があるため、単純比較には注意。

## 結果一覧

| 構成 | loop | ctx | Vision | text decode avg | image decode avg | 全体 decode avg (min–max) | load s | VRAM peak | status | 備考 |
|---|---:|---:|---|---:|---:|---|---:|---|---|---|
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261229/qwen4_iq2_xxs_loop1_ctx131072_text.json) | 1 | 131,072 | OFF | 24.50 | — | 24.50 (min 16.73, max 30.94) | 12.49 | GPU0 6,999 MiB / GPU1 1,122 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261229/qwen4_iq2_xxs_loop1_ctx131072_vision.json) | 1 | 131,072 | ON | 42.52 | 46.36 | 44.05 (min 32.34, max 52.65) | 64.61 | GPU0 7,631 MiB / GPU1 2,419 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261229/qwen4_iq2_xxs_loop1_ctx163840_text.json) | 1 | 163,840 | OFF | 24.92 | — | 24.92 (min 16.47, max 31.89) | 8.87 | GPU0 7,053 MiB / GPU1 1,056 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](../../results/v1_20261229/qwen4_iq2_xxs_loop1_ctx163840_vision.json) | 1 | 163,840 | ON | 24.33 | 31.55 | 27.22 (min 16.10, max 34.38) | 10.69 | GPU0 7,053 MiB / GPU1 1,135 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261229/qwen4_iq1_s_loop2_ctx131072_text.json) | 2 | 131,072 | OFF | 31.38 | — | 31.38 (min 21.79, max 37.37) | 9.64 | GPU0 7,153 MiB / GPU1 1,196 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261229/qwen4_iq1_s_loop2_ctx131072_vision.json) | 2 | 131,072 | ON | 34.04 | 38.38 | 35.77 (min 25.18, max 42.16) | 9.42 | GPU0 7,665 MiB / GPU1 1,103 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261229/qwen4_iq1_s_loop2_ctx163840_text.json) | 2 | 163,840 | OFF | 31.75 | — | 31.75 (min 21.89, max 38.87) | 8.73 | GPU0 7,217 MiB / GPU1 1,107 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](../../results/v1_20261229/qwen4_iq1_s_loop2_ctx163840_vision.json) | 2 | 163,840 | ON | 34.03 | 37.22 | 35.31 (min 25.96, max 40.70) | 11.84 | GPU0 7,729 MiB / GPU1 1,173 MiB | ok |  |

## 詳細

### Qwen4 IQ2_XXS loop1 131k Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 131,072 |
| Vision | OFF |
| ロード | 12.49 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 6,999 MiB / GPU1 1,122 MiB |
| システムRAMピーク | 13.41 GB |
| テスト合計時間 | 18.85 s |
| 計測前システムRAM | used 9.60 / 16.88 GB（空き 7.27 GB） |

- decode: 全体平均 **24.50 tok/s** (min 16.73, max 30.94) / テキスト平均 24.50 / 画像平均 —
- prefill: 全体平均 69.77 tok/s / テキスト平均 69.77 / 画像平均 —
- 生データ: `results/v1_20261229/qwen4_iq2_xxs_loop1_ctx131072_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 55.40 | 25.83 | 7.01 |
| text | text_jp | 200 | 193 | 96 | 80.10 | 30.94 | 5.53 |
| text | text_code | 200 | 188 | 63 | 73.80 | 16.73 | 6.31 |

### Qwen4 IQ2_XXS loop1 131k Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 131,072 |
| Vision | ON |
| ロード | 64.61 s |
| 解決設定 | source=manual, cache_mib=4608, batch=4096, ubatch=2048, threads=8, device=CUDA0,CUDA1, mmproj_device=CUDA1, trim_mode=after_load, trim_above_mb=7500.0, warmup=True |
| VRAMピーク | GPU0 7,631 MiB / GPU1 2,419 MiB |
| システムRAMピーク | 14.65 GB |
| テスト合計時間 | 46.72 s |
| 計測前システムRAM | used 6.32 / 16.88 GB（空き 10.55 GB） |

- decode: 全体平均 **44.05 tok/s** (min 32.34, max 52.65) / テキスト平均 42.52 / 画像平均 46.36
- prefill: 全体平均 113.36 tok/s / テキスト平均 147.96 / 画像平均 61.47
- 生データ: `results/v1_20261229/qwen4_iq2_xxs_loop1_ctx131072_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 162.12 | 44.95 | 3.29 |
| text | text_jp | 200 | 193 | 96 | 146.51 | 50.27 | 3.23 |
| text | text_code | 200 | 188 | 63 | 135.25 | 32.34 | 3.33 |
| image | image_shapes | 200 | 439 | 64 | 66.80 | 40.06 | 8.19 |
| image | image_screenshot | 200 | 1,538 | 64 | 56.14 | 52.65 | 28.68 |

### Qwen4 IQ2_XXS loop1 163840(152k?) Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 163,840 |
| Vision | OFF |
| ロード | 8.87 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,053 MiB / GPU1 1,056 MiB |
| システムRAMピーク | 13.42 GB |
| テスト合計時間 | 18.74 s |
| 計測前システムRAM | used 9.39 / 16.88 GB（空き 7.48 GB） |

- decode: 全体平均 **24.92 tok/s** (min 16.47, max 31.89) / テキスト平均 24.92 / 画像平均 —
- prefill: 全体平均 69.46 tok/s / テキスト平均 69.46 / 画像平均 —
- 生データ: `results/v1_20261229/qwen4_iq2_xxs_loop1_ctx163840_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 54.79 | 26.39 | 6.97 |
| text | text_jp | 200 | 193 | 96 | 80.01 | 31.89 | 5.42 |
| text | text_code | 200 | 188 | 63 | 73.57 | 16.47 | 6.35 |

### Qwen4 IQ2_XXS loop1 163840(152k?) Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ2_XXS |
| loop | 1 |
| ctx | 163,840 |
| Vision | ON |
| ロード | 10.69 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=8, device=CUDA0, mmproj_device=CPU, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,053 MiB / GPU1 1,135 MiB |
| システムRAMピーク | 15.06 GB |
| テスト合計時間 | 72.64 s |
| 計測前システムRAM | used 9.32 / 16.88 GB（空き 7.56 GB） |

- decode: 全体平均 **27.22 tok/s** (min 16.10, max 34.38) / テキスト平均 24.33 / 画像平均 31.55
- prefill: 全体平均 58.14 tok/s / テキスト平均 68.59 / 画像平均 42.48
- 生データ: `results/v1_20261229/qwen4_iq2_xxs_loop1_ctx163840_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 52.86 | 25.34 | 7.25 |
| text | text_jp | 200 | 193 | 96 | 79.67 | 31.55 | 5.46 |
| text | text_code | 200 | 188 | 63 | 73.23 | 16.10 | 6.44 |
| image | image_shapes | 200 | 439 | 64 | 46.35 | 34.38 | 11.34 |
| image | image_screenshot | 200 | 1,538 | 64 | 38.60 | 28.71 | 42.14 |

### Qwen4 IQ1_S loop2 131k Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 131,072 |
| Vision | OFF |
| ロード | 9.64 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,153 MiB / GPU1 1,196 MiB |
| システムRAMピーク | 12.76 GB |
| テスト合計時間 | 15.72 s |
| 計測前システムRAM | used 9.45 / 16.88 GB（空き 7.42 GB） |

- decode: 全体平均 **31.38 tok/s** (min 21.79, max 37.37) / テキスト平均 31.38 / 画像平均 —
- prefill: 全体平均 74.29 tok/s / テキスト平均 74.29 / 画像平均 —
- 生データ: `results/v1_20261229/qwen4_iq1_s_loop2_ctx131072_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 47.81 | 34.98 | 6.61 |
| text | text_jp | 200 | 193 | 96 | 104.20 | 37.37 | 4.44 |
| text | text_code | 200 | 188 | 44 | 70.87 | 21.79 | 4.67 |

### Qwen4 IQ1_S loop2 131k Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 131,072 |
| Vision | ON |
| ロード | 9.42 s |
| 解決設定 | source=baseline, cache_mib=4096, batch=4096, ubatch=4096, threads=8, device=CUDA0, mmproj_device=CPU, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,665 MiB / GPU1 1,103 MiB |
| システムRAMピーク | 14.04 GB |
| テスト合計時間 | 61.87 s |
| 計測前システムRAM | used 8.71 / 16.88 GB（空き 8.16 GB） |

- decode: 全体平均 **35.77 tok/s** (min 25.18, max 42.16) / テキスト平均 34.04 / 画像平均 38.38
- prefill: 全体平均 70.08 tok/s / テキスト平均 85.88 / 画像平均 46.38
- 生データ: `results/v1_20261229/qwen4_iq1_s_loop2_ctx131072_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 51.20 | 36.67 | 6.25 |
| text | text_jp | 200 | 193 | 96 | 117.17 | 40.26 | 4.05 |
| text | text_code | 200 | 188 | 44 | 89.28 | 25.18 | 3.84 |
| image | image_shapes | 200 | 439 | 60 | 49.50 | 34.60 | 10.60 |
| image | image_screenshot | 200 | 1,538 | 64 | 43.25 | 42.16 | 37.13 |

### Qwen4 IQ1_S loop2 163840(152k?) Vision OFF

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 163,840 |
| Vision | OFF |
| ロード | 8.73 s |
| 解決設定 | source=baseline, cache_mib=3584, batch=4096, ubatch=4096, threads=4, device=CUDA0, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,217 MiB / GPU1 1,107 MiB |
| システムRAMピーク | 13.16 GB |
| テスト合計時間 | 15.38 s |
| 計測前システムRAM | used 8.80 / 16.88 GB（空き 8.08 GB） |

- decode: 全体平均 **31.75 tok/s** (min 21.89, max 38.87) / テキスト平均 31.75 / 画像平均 —
- prefill: 全体平均 75.27 tok/s / テキスト平均 75.27 / 画像平均 —
- 生データ: `results/v1_20261229/qwen4_iq1_s_loop2_ctx163840_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 51.53 | 34.50 | 6.38 |
| text | text_jp | 200 | 193 | 96 | 102.81 | 38.87 | 4.36 |
| text | text_code | 200 | 188 | 44 | 71.48 | 21.89 | 4.64 |

### Qwen4 IQ1_S loop2 163840(152k?) Vision ON

| 項目 | 値 |
|---|---|
| モデル | Qwen4 35B-A3B (qwen4-35b-a3b) |
| 量子化 | IQ1_S |
| loop | 2 |
| ctx | 163,840 |
| Vision | ON |
| ロード | 11.84 s |
| 解決設定 | source=baseline, cache_mib=4096, batch=4096, ubatch=4096, threads=8, device=CUDA0, mmproj_device=CPU, trim_mode=continuous, trim_above_mb=5000.0, warmup=False |
| VRAMピーク | GPU0 7,729 MiB / GPU1 1,173 MiB |
| システムRAMピーク | 14.62 GB |
| テスト合計時間 | 62.89 s |
| 計測前システムRAM | used 8.86 / 16.88 GB（空き 8.02 GB） |

- decode: 全体平均 **35.31 tok/s** (min 25.96, max 40.70) / テキスト平均 34.03 / 画像平均 37.22
- prefill: 全体平均 69.78 tok/s / テキスト平均 85.35 / 画像平均 46.42
- 生データ: `results/v1_20261229/qwen4_iq1_s_loop2_ctx163840_vision.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 184 | 96 | 50.42 | 35.43 | 6.36 |
| text | text_jp | 200 | 193 | 96 | 115.36 | 40.70 | 4.03 |
| text | text_code | 200 | 188 | 44 | 90.26 | 25.96 | 3.77 |
| image | image_shapes | 200 | 439 | 60 | 50.91 | 35.40 | 10.36 |
| image | image_screenshot | 200 | 1,538 | 64 | 41.94 | 39.04 | 38.37 |
