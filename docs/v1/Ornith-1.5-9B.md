# Ornith-1.5-9B v1 再計測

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
| [Ornith-1.5 9B Q4_K_M](../../results/v1_20261231/ornith_15_9b_ctx163840_text.json) | — | 163,840 | OFF | 72.59 | — | 72.59 (min 72.38, max 72.83) | 10.31 | GPU0 7,107 MiB / GPU1 960 MiB | ok |  |

## 詳細

### Ornith-1.5 9B Q4_K_M ctx163840(152k?)

| 項目 | 値 |
|---|---|
| モデル | Ornith-1.5 9B (ornith-1.5-9b) |
| 量子化 | Q4_K_M |
| ctx | 163,840 |
| Vision | OFF |
| ロード | 10.31 s |
| 解決設定 | source=baseline, batch=256, ubatch=64, threads=4 |
| VRAMピーク | GPU0 7,107 MiB / GPU1 960 MiB |
| システムRAMピーク | 6.56 GB |
| テスト合計時間 | 4.11 s |
| 計測前システムRAM | used 4.65 / 16.88 GB（空き 12.22 GB） |

- decode: 全体平均 **72.59 tok/s** (min 72.38, max 72.83) / テキスト平均 72.59 / 画像平均 —
- prefill: 全体平均 1181.68 tok/s / テキスト平均 1181.68 / 画像平均 —
- 生データ: `results/v1_20261231/ornith_15_9b_ctx163840_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 173 | 96 | 505.05 | 72.38 | 1.68 |
| text | text_jp | 200 | 182 | 96 | 1549.54 | 72.83 | 1.43 |
| text | text_code | 200 | 177 | 65 | 1490.44 | 72.55 | 1.01 |
