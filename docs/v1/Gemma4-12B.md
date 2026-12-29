# Gemma4-12B v1 再計測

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
| [Gemma4 12B QAT Q4_0](../../results/v1_20261229/gemma4_12b_ctx65536_text.json) | — | 65,536 | OFF | 14.87 | — | 14.87 (min 14.58, max 15.03) | 23.87 | GPU0 6,153 MiB / GPU1 1,222 MiB | ok |  |

## 詳細

### Gemma4 12B Q4_0 ctx65536

| 項目 | 値 |
|---|---|
| モデル | Gemma4 12B QAT (gemma4-12b) |
| 量子化 | Q4_0 |
| ctx | 65,536 |
| Vision | OFF |
| ロード | 23.87 s |
| 解決設定 | source=baseline, batch=512, ubatch=128, threads=4 |
| VRAMピーク | GPU0 6,153 MiB / GPU1 1,222 MiB |
| システムRAMピーク | 12.67 GB |
| テスト合計時間 | 19.57 s |
| 計測前システムRAM | used 8.76 / 16.88 GB（空き 8.11 GB） |

- decode: 全体平均 **14.87 tok/s** (min 14.58, max 15.03) / テキスト平均 14.87 / 画像平均 —
- prefill: 全体平均 389.05 tok/s / テキスト平均 389.05 / 画像平均 —
- 生データ: `results/v1_20261229/gemma4_12b_ctx65536_text.json`

| 種別 | ID | status | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|---:|
| text | text_en | 200 | 172 | 96 | 302.19 | 14.58 | 7.14 |
| text | text_jp | 200 | 182 | 96 | 409.06 | 15.03 | 6.82 |
| text | text_code | 200 | 178 | 79 | 455.89 | 15.01 | 5.62 |
