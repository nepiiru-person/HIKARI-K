# Gemma4-12B v1 再計測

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
| [Gemma4 12B QAT Q4_0](../../results/v1_20261231/gemma4_12b_ctx65536_text.json) | — | 65,536 | OFF | 16.27 | — | 16.27 (min 15.80, max 16.51) | 18.00 | GPU0 6,153 MiB / GPU1 960 MiB | ok |  |

## 詳細

### Gemma4 12B Q4_0 ctx65536

| 項目 | 値 |
|---|---|
| モデル | Gemma4 12B QAT (gemma4-12b) |
| 量子化 | Q4_0 |
| ctx | 65,536 |
| Vision | OFF |
| ロード | 18.00 s |
| 解決設定 | source=baseline, batch=512, ubatch=128, threads=4 |
| VRAMピーク | GPU0 6,153 MiB / GPU1 960 MiB |
| システムRAMピーク | 7.99 GB |
| テスト合計時間 | 17.92 s |
| 計測前システムRAM | used 5.01 / 16.88 GB（空き 11.87 GB） |

- decode: 全体平均 **16.27 tok/s** (min 15.80, max 16.51) / テキスト平均 16.27 / 画像平均 —
- prefill: 全体平均 410.74 tok/s / テキスト平均 410.74 / 画像平均 —
- 生データ: `results/v1_20261231/gemma4_12b_ctx65536_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 172 | 96 | 318.33 | 16.49 | 6.33 |
| text | text_jp | 200 | 182 | 96 | 458.62 | 15.80 | 6.44 |
| text | text_code | 200 | 178 | 79 | 455.27 | 16.51 | 5.15 |
