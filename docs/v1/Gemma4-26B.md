# Gemma4-26B v1 再計測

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
| [Gemma4 26B-A4B QAT Q4_0](../../results/v1_20261229/gemma4_26b_a4b_ctx131072_text.json) | — | 131,072 | OFF | 29.07 | — | 29.07 (min 27.22, max 31.87) | 39.49 | GPU0 6,139 MiB / GPU1 1,065 MiB | ok |  |

## 詳細

### Gemma4 26B-A4B Q4_0 ctx131072

| 項目 | 値 |
|---|---|
| モデル | Gemma4 26B-A4B QAT (gemma4-26b-a4b) |
| 量子化 | Q4_0 |
| ctx | 131,072 |
| Vision | OFF |
| ロード | 39.49 s |
| 解決設定 | source=baseline, batch=256, ubatch=64, threads=4 |
| VRAMピーク | GPU0 6,139 MiB / GPU1 1,065 MiB |
| システムRAMピーク | 16.87 GB |
| テスト合計時間 | 19.35 s |
| 計測前システムRAM | used 8.86 / 16.88 GB（空き 8.01 GB） |

- decode: 全体平均 **29.07 tok/s** (min 27.22, max 31.87) / テキスト平均 29.07 / 画像平均 —
- prefill: 全体平均 76.52 tok/s / テキスト平均 76.52 / 画像平均 —
- 生データ: `results/v1_20261229/gemma4_26b_a4b_ctx131072_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 172 | 96 | 27.42 | 28.12 | 9.80 |
| text | text_jp | 200 | 182 | 96 | 112.98 | 31.87 | 4.63 |
| text | text_code | 200 | 178 | 79 | 89.16 | 27.22 | 4.91 |
