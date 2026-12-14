# 結論 (Verdict)

## 1. 達成したこと (このマシンで実測)

- **8GB VRAM で 262,144 token のコンテキストを動作**。
  - 実リクエスト: 261,701 prompt tokens、正解を exact match。
  - コールド prefill: 377.1 秒 (694 token/s)。
  - ピーク VRAM: 7,361 MiB / 8,192 MiB (デスクトップの約 1GB を含む)。
  - 方式: Qwen3.5-4B の 32 層のうち 24 層が Gated DeltaNet (定数 state)、
    8 層だけ full attention。KV を Q4_0 に量子化し、ubatch を 128 に制限。
- **自律コーディングエージェント**を実装。
  - 計画 → ファイル閲覧 → パッチ → pytest → 修正 → 完了。
  - ワークスペース外アクセス禁止、コマンド許可リスト、タイムアウト。
  - 隠しテストによる独立検証 (エージェントの「成功」申告を信用しない)。
- **再現可能な評価**: HumanEval 164 問、MBPP 100 問、GSM8K 100 問、
  Needle 4 長、自作 agentic 7 タスク。すべて JSON に生データを保存。
- **ライセンス台帳**: モデルは Apache-2.0、評価データは MIT / CC-BY-4.0 /
  Apache-2.0 / パブリックドメイン。**学習は行っていない**ため、学習データの
  ライセンスリスクはない。

## 2. 達成できなかったこと

- **Claude Fable 5.2 を同一ベンチマークで全面的に超えること**。
  これは達成していないし、この環境では達成不可能である。
- frontier 級の汎用能力、1M コンテキストの full attention、エージェントの
  長距離タスク成功率。

## 3. なぜ不可能か (要約)

1. **計算量**: 4B モデルを 1T token で学習するには約 2.4e22 FLOPs。
   この GPU の実効 6 TFLOPS では 100 年以上。frontier は数千基の GPU を
   数週間〜数か月動かしている。
2. **メモリ**: full attention の 4B モデルは 262k で KV だけで約 38.7GB。
   ハイブリッド attention + Q4 KV で初めて 8GB に収まる。
3. **評価**: Claude Fable 5.2 は closed。leaderboard の複合スコアは
   独自ハーネス・非公開ベンチマークを含み、このマシンでは再現できない。
   したがって「同じベンチマークで勝った」と主張することは不可能。
4. **データ**: 学習に使えるのは Apache/MIT 等の許諾データのみ。
   frontier の学習データ規模・質・RL には届かない。

## 4. 実測スコア

| ベンチマーク | 結果 | 条件 |
|---|---:|---|
| Needle 262k | **1/1 (exact)** | 261,701 token、cold prefill 377s、peak 7361 MiB |
| HumanEval | **125/164 = 76.2%** | zero-shot、greedy、4-bit、harness 修正後 |
| MBPP (100) | **57/100 = 57.0%** | zero-shot、可視テスト付き、4-bit |
| GSM8K (100) | **94/100 = 94.0%** | zero-shot、greedy、4-bit |
| Agentic repo repair (7) | **6/7 = 85.7%** | 隠しテストで独立検証、avg 16.4 steps。CSV のみ失敗 |
| HIMA 1.14M (retrieval) | **exact** | BM25 + 近傍展開。full attention ではない |

`docs/04_RESULTS.md` を参照。すべて 4-bit 重み・Q4/Q8 KV・greedy・1 sample の
条件であり、モデルカードの BF16 スコアとは直接比較できない。

## 5. このプロジェクトの位置づけ

「8GB の消費者向け GPU で、実用的な長文コンテキストと自律エージェントを
どこまで動かせるか」の、再現可能な実測記録である。
フロンティアモデルの代替ではなく、**ローカル・プライベート・低コスト**という
別の軸での最適化である。

## 6. メモリ (262k / エージェント)

- 262k サーバ: **システムRAM 1.28GB**、**VRAM 7.32GB / 8GB**。
- Ornith 1.5 9B (131k): **システムRAM 1.21GB**、**VRAM 7.73GB / 8GB**、
  130,630 token の needle に exact、162.5秒。
- Qwen4-35B-A3B Q4/Q3 は 8GB+4GB では **不可**（38.1GB/31.1GB必要）。
- Qwen3.8-27B / Ornith35-A3B / Gemma4 12B・26B-A4B の長文ターゲットも
  8GB VRAM では未達。詳細は `docs/12_MULTI_MODEL_TESTS.md`。
- エージェント実行: サーバ **1.16GB** + harness **36MB**、デスクトップ込みで 8.3GB。
- `mmap` の 3.43GB から `--load-mode none` で削減。context checkpoint の
  リーク (タスクごと +1.1GB) も `--ctx-checkpoints 0 --cache-ram 0` で解消。
- 詳細: `docs/09_MEMORY.md`

## 7. 次にやるなら

1. 検証器付き best-of-N (HumanEval/MBPP で数点改善)
2. speculative decoding で対話速度 2-3x
3. SWE-bench Lite (Docker) で agentic の標準指標を取る
4. 許諾データ (NuminaMath-CoT Apache-2.0, OpenOrca MIT) で LoRA 微調整
5. HIMA に embedding + cross-encoder を追加し、262k 超の検索精度を上げる
