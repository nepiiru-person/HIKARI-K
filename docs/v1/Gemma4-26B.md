# Gemma4-26B v1 再計測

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
| [Gemma4 26B-A4B QAT Q4_0](../../results/v1_20261231/gemma4_26b_a4b_ctx131072_text.json) | — | 131,072 | OFF | 32.80 | — | 32.80 (min 31.71, max 33.62) | 34.59 | GPU0 6,139 MiB / GPU1 960 MiB | ok |  |

## 詳細

### Gemma4 26B-A4B Q4_0 ctx131072

| 項目 | 値 |
|---|---|
| モデル | Gemma4 26B-A4B QAT (gemma4-26b-a4b) |
| 量子化 | Q4_0 |
| ctx | 131,072 |
| Vision | OFF |
| ロード | 34.59 s |
| 解決設定 | source=baseline, batch=256, ubatch=64, threads=4 |
| VRAMピーク | GPU0 6,139 MiB / GPU1 960 MiB |
| システムRAMピーク | 15.85 GB |
| テスト合計時間 | 13.10 s |
| 計測前システムRAM | used 5.06 / 16.88 GB（空き 11.82 GB） |

- decode: 全体平均 **32.80 tok/s** (min 31.71, max 33.62) / テキスト平均 32.80 / 画像平均 —
- prefill: 全体平均 112.68 tok/s / テキスト平均 112.68 / 画像平均 —
- 生データ: `results/v1_20261231/gemma4_26b_a4b_ctx131072_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 172 | 96 | 88.98 | 31.71 | 4.97 |
| text | text_jp | 200 | 182 | 96 | 130.75 | 33.06 | 4.30 |
| text | text_code | 200 | 178 | 79 | 118.31 | 33.62 | 3.83 |
