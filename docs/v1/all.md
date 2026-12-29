# v1 再計測 全モデルまとめ

生成: 2026-12-29 22:04:39

環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16.88GB、Windows native。計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 計測方法

- 実運用と同じ API サイドカー経由（隔離ポート 8787/8788/8789）で各モデルをロード。
- テキスト3プロンプト（max 96）＋ Vision ON のみ画像2プロンプト（max 64）、temperature 0、`enable_thinking=False`。プロンプトは `scripts/tui_test_matrix.py` と同一。
- 要求コンテキスト: Qwen4 131k / 163,840（152k(?) は最大 ctx として扱う）、Qwen3.5 262k、Gemma4 12B 64k、Gemma4 26B-A4B 131k、Ornith-1.5 9B 163,840（152k(?)、最大 ctx）。
- Qwen4 は IQ2_XXS=loop1、IQ1_S=loop2。Vision ON/OFF の両方を計測。
- 極端に遅い場合はスキップ（最初の応答 decode < 2.0 tok/s、またはタイムアウト）。
- 「全体 decode avg」は Vision ON ではテキスト3＋画像2の平均、Vision OFF ではテキスト3の平均。
- **Qwen4 は CPU MoE + システムRAMキャッシュ依存**。実行時に他アプリが動作しており、計測前 RAM 使用量が構成ごとに 5.5〜9.6GB と変動した。Qwen4 の結果は `docs/36` の計測前 5.84GB 時の値（平均62〜64 tok/s）より低く出ている構成がある（mmap/materialize の影響）。

## モデル別ドキュメント

| モデル | ファイル | 計測数 | 成功 | スキップ/エラー |
|---|---|---:|---:|---:|
| Qwen4 | [Qwen4.md](Qwen4.md) | 8 | 8 | 0 |
| Qwen3.5 | [Qwen3.5.md](Qwen3.5.md) | 1 | 1 | 0 |
| Gemma4-12B | [Gemma4-12B.md](Gemma4-12B.md) | 1 | 1 | 0 |
| Gemma4-26B | [Gemma4-26B.md](Gemma4-26B.md) | 1 | 1 | 0 |
| Ornith-1.5-9B | [Ornith-1.5-9B.md](Ornith-1.5-9B.md) | 1 | 1 | 0 |

## 全結果一覧

| 構成 | loop | ctx | Vision | text decode avg | image decode avg | 全体 decode avg (min–max) | load s | VRAM peak | status | 備考 |
|---|---:|---:|---|---:|---:|---|---:|---|---|---|
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 131,072 | OFF | 24.50 | — | 24.50 (min 16.73, max 30.94) | 12.49 | GPU0 6,999 MiB / GPU1 1,122 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 131,072 | ON | 42.52 | 46.36 | 44.05 (min 32.34, max 52.65) | 64.61 | GPU0 7,631 MiB / GPU1 2,419 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 163,840 | OFF | 24.92 | — | 24.92 (min 16.47, max 31.89) | 8.87 | GPU0 7,053 MiB / GPU1 1,056 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 163,840 | ON | 24.33 | 31.55 | 27.22 (min 16.10, max 34.38) | 10.69 | GPU0 7,053 MiB / GPU1 1,135 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 131,072 | OFF | 31.38 | — | 31.38 (min 21.79, max 37.37) | 9.64 | GPU0 7,153 MiB / GPU1 1,196 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 131,072 | ON | 34.04 | 38.38 | 35.77 (min 25.18, max 42.16) | 9.42 | GPU0 7,665 MiB / GPU1 1,103 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 163,840 | OFF | 31.75 | — | 31.75 (min 21.89, max 38.87) | 8.73 | GPU0 7,217 MiB / GPU1 1,107 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 163,840 | ON | 34.03 | 37.22 | 35.31 (min 25.96, max 40.70) | 11.84 | GPU0 7,729 MiB / GPU1 1,173 MiB | ok |  |
| [Qwen3.5 4B Q4_K_M](Qwen3.5.md) | — | 262,144 | OFF | 108.29 | — | 108.29 (min 98.04, max 113.48) | 10.12 | GPU0 6,203 MiB / GPU1 1,100 MiB | ok |  |
| [Gemma4 12B QAT Q4_0](Gemma4-12B.md) | — | 65,536 | OFF | 14.87 | — | 14.87 (min 14.58, max 15.03) | 23.87 | GPU0 6,153 MiB / GPU1 1,222 MiB | ok |  |
| [Gemma4 26B-A4B QAT Q4_0](Gemma4-26B.md) | — | 131,072 | OFF | 29.07 | — | 29.07 (min 27.22, max 31.87) | 39.49 | GPU0 6,139 MiB / GPU1 1,065 MiB | ok |  |
| [Ornith-1.5 9B Q4_K_M](Ornith-1.5-9B.md) | — | 163,840 | OFF | 72.47 | — | 72.47 (min 71.92, max 72.81) | 11.40 | GPU0 7,107 MiB / GPU1 1,043 MiB | ok |  |

## スキップ・失敗

- なし（全構成で計測完了）

## 注意

- ローカル実測のみ。Web検索は使用していない。
- VRAM/RAM 使用量は他アプリ・ページキャッシュ・Windows の状態で変動する。
- プロンプトは短文（5種）であり、長文詰め込み時の prefill 速度や最大コンテキスト限界の検証ではない。
- 生データ: `results/v1_20261229/`（12 ファイル）
