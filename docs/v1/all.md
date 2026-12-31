# v1 再計測 全モデルまとめ

生成: 2026-12-31 14:36:58

環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16.88GB、Windows native。計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 計測方法

- 実運用と同じ API サイドカー経由（隔離ポート 8787/8788/8789）で各モデルをロード。
- テキスト3プロンプト（max 96）＋ Vision ON のみ画像2プロンプト（max 64）、temperature 0、`enable_thinking=False`。プロンプトは `scripts/tui_test_matrix.py` と同一。
- 要求コンテキスト: Qwen4 131k / 163,840（152k(?) は最大 ctx として扱う）、Qwen3.5 262k、Gemma4 12B 64k、Gemma4 26B-A4B 131k、Ornith-1.5 9B 163,840（152k(?)、最大 ctx）。
- Qwen4 は IQ2_XXS=loop1、IQ1_S=loop2。Vision ON/OFF の両方を計測。
- 極端に遅い場合はスキップ（最初の応答 decode < 2.0 tok/s、またはタイムアウト）。
- 「全体 decode avg」は Vision ON ではテキスト3＋画像2の平均、Vision OFF ではテキスト3の平均。
- **Qwen4 は CPU MoE + システムRAMキャッシュ依存**。各構成の計測前 RAM 使用量を併記した。`docs/36` の平均62〜64 tok/s は別日の実測であり、実行環境・ページキャッシュ状態で変動する。Qwen4 の IQ2_XXS 131k Vision ON のみローカル `tuning.json` の手動プロファイルが適用される。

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
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 131,072 | OFF | 33.89 | — | 33.89 (min 26.37, max 46.82) | 15.86 | GPU0 6,999 MiB / GPU1 975 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 131,072 | ON | 62.76 | 65.25 | 63.75 (min 57.65, max 67.04) | 51.20 | GPU0 7,665 MiB / GPU1 2,202 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 163,840 | OFF | 33.84 | — | 33.84 (min 27.19, max 46.83) | 15.95 | GPU0 7,053 MiB / GPU1 969 MiB | ok |  |
| [Qwen4 35B-A3B IQ2_XXS](Qwen4.md) | 1 | 163,840 | ON | 29.23 | 46.89 | 36.30 (min 21.51, max 53.99) | 19.21 | GPU0 7,053 MiB / GPU1 969 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 131,072 | OFF | 27.41 | — | 27.41 (min 21.01, max 32.37) | 10.85 | GPU0 7,153 MiB / GPU1 969 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 131,072 | ON | 27.65 | 48.82 | 36.12 (min 21.39, max 52.67) | 9.23 | GPU0 7,665 MiB / GPU1 960 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 163,840 | OFF | 29.98 | — | 29.98 (min 20.88, max 34.93) | 10.53 | GPU0 7,217 MiB / GPU1 960 MiB | ok |  |
| [Qwen4 35B-A3B IQ1_S](Qwen4.md) | 2 | 163,840 | ON | 26.74 | 47.12 | 34.89 (min 20.80, max 50.96) | 10.08 | GPU0 7,729 MiB / GPU1 960 MiB | ok |  |
| [Qwen3.5 4B Q4_K_M](Qwen3.5.md) | — | 262,144 | OFF | 112.45 | — | 112.45 (min 106.05, max 115.66) | 8.67 | GPU0 6,203 MiB / GPU1 960 MiB | ok |  |
| [Gemma4 12B QAT Q4_0](Gemma4-12B.md) | — | 65,536 | OFF | 16.27 | — | 16.27 (min 15.80, max 16.51) | 18.00 | GPU0 6,153 MiB / GPU1 960 MiB | ok |  |
| [Gemma4 26B-A4B QAT Q4_0](Gemma4-26B.md) | — | 131,072 | OFF | 32.80 | — | 32.80 (min 31.71, max 33.62) | 34.59 | GPU0 6,139 MiB / GPU1 960 MiB | ok |  |
| [Ornith-1.5 9B Q4_K_M](Ornith-1.5-9B.md) | — | 163,840 | OFF | 72.59 | — | 72.59 (min 72.38, max 72.83) | 10.31 | GPU0 7,107 MiB / GPU1 960 MiB | ok |  |

## スキップ・失敗

- なし（全構成で計測完了）
- 最も遅い構成: **Gemma4 12B Q4_0 ctx65536** = 16.27 tok/s（完走。スキップ条件には該当せず）

## 注意

- ローカル実測のみ。Web検索は使用していない。
- VRAM/RAM 使用量は他アプリ・ページキャッシュ・Windows の状態で変動する。
- プロンプトは短文（5種）であり、長文詰め込み時の prefill 速度や最大コンテキスト限界の検証ではない。
- 生データ: `results/v1_20261231/`（12 ファイル）
