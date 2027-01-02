# HIKARI — Progress Log

> このファイルは作業の進行度・決定・検証結果を時系列で残す。
> 事実 (検証済み) / 推測 / 意見 を区別して書く。

## 0. プロジェクト定義

- 名称: **HIKARI 262K**（光 + 8GBでの262k到達点）
- 目的: 8GB VRAM 環境で 262,144 token のコンテキストを実用的に扱い、
  コーディングエージェントとして動作する AI システムを、このディレクトリ内で構築・評価する。
- 成果物:
  1. `hikari` 推論・エージェント・長文メモリ・評価の実装
  2. 262k コンテキストの実測 (VRAM, 検索精度, 速度)
  3. HumanEval / MBPP などの実測スコア
  4. ライセンス台帳と再現手順
  5. 現行最強モデルとの比較に関する、根拠のある現実的評価

## 1. 重要な現実確認 (2026-12-06)

### 検証済みの事実 (Web)
- BenchLM の 2026-12 時点の総合 1 位は **Claude Fable 5.2** (score 93.2, 1M context, closed)。
  2 位 Gemini 4 Neon 92.3、3 位 GPT-6.2 Astra 91.4。
  出典: https://benchlm.ai/ (2026-12 時点の検索結果)
- BenchLeader でも 1 位 Claude Fable 5.2 (Index 83.8)、2 位 Gemini 4 Neon (83.6)。
  出典: https://www.benchleader.com/
- Qwen3.5-4B は **Apache-2.0**、**262,144 token native context**、
  Gated DeltaNet (linear attention) + 周期的 full attention のハイブリッド。
  出典: https://huggingface.co/Qwen/Qwen3.5-4B 、HF API (`cardData.license == apache-2.0`)
- HumanEval は MIT、GSM8K は MIT、IFEval は Apache-2.0。
  MBPP は CC-BY-4.0 (表示義務あり。評価利用のみ)。
  出典: Hugging Face API の dataset card metadata (2026-12-06 取得)

### 私の計算 (未検証の算術。構成は GGUF metadata で後日確認)
- 通常の full-attention 4B (例: 36 layers, 8 KV heads, head_dim 128) の KV cache は
  1 token あたり 36 × 8 × 128 × 2 (K,V) × 2 byte = 147 KB。
  262,144 token では **約 38.6 GB**。8GB VRAM には物理的に載らない。
- したがって「8GB VRAM + 262k」は、full attention の KV をそのまま持つ設計では不可能。
  Qwen3.5 の Gated DeltaNet のように、ほとんどの層を定数サイズの recurrent state にし、
  一部の層だけ full attention にする設計が必要。
- 4B モデルをゼロから学習して frontier に並ぶことは、この計算資源では不可能。
  参考: 6·N·D FLOPs の学習則で N=4e9, D=1e12 とすると 2.4e22 FLOPs。
  2080 (FP16 peak 約 26 TFLOPS、実効 20% として 5 TFLOPS) では約 150 年。
  (私の概算。厳密な比較ではない)

### 結論 (意見)
- 「Claude Fable 5.2 を同一ベンチマークで全面的に超える」は、このハードウェアと
  学習データ・計算予算の下では達成不可能。誇張せず、達成可能な範囲を最大化する。
- 達成可能な目標:
  - 8GB VRAM で **本物の 262k コンテキスト**を動かす (Qwen3.5-4B のハイブリッド attention を利用)
  - 自律コーディングエージェント (ツール、サンドボックス、自己検証) を実装
  - HumanEval / MBPP / GSM8K / Needle を実測し、再現可能な形で公開
  - 262k 超 (例: 1M) のための階層メモリ (HIMA) を自作
  - 限界を定量化し、改善ロードマップを提示

## 2. 環境 (検証済み)

- CPU: Intel Core i3-12100F (4C/8T)
- RAM: 15.7 GB
- GPU0: RTX 2080 (8GB, Turing, 既に約 1.0GB 使用中)
- GPU1: GTX 1650 (4GB)
- Python 3.12.15 (project venv), PyTorch 2.7.1+cu126, CUDA available
- llama.cpp b13023 (Windows CUDA 12.4 build) を vendor/ に配置予定
- ネットワーク: Hugging Face / GitHub 到達可能

## 3. 実装ログ

- [x] 環境調査、VRAM/RAM/ライセンス確認
- [x] venv + PyTorch (CUDA) 導入
- [x] llama.cpp 取得 (b13023, CUDA 12.4)
- [x] Qwen3.5-4B Q4_K_M 取得 (2.55GB, Apache-2.0)
- [x] llama-server を 262k 設定で起動、VRAM 実測
- [x] Needle 8k / 32k / 131k / **262k 成功**
- [x] エージェント実装、1 タスクで動作確認
- [x] HumanEval / MBPP / GSM8K 実測
- [x] Agentic 7 タスク実測 (6/7)
- [x] HIMA 1.14M retrieval 成功
- [x] Ornith 1.5 9B 131k プロファイル (3/3 agent smoke)
- [ ] Qwen4-35B-A3B Q4/Q3 (8GB+4GBでは不可。プロファイル/事前判定のみ実装)
- [x] 最終レポート (docs/04_RESULTS.md, docs/08_VERDICT.md)

## 3.1 試行錯誤の記録

1. 最初の `llama-server` 起動は GPU 0 と GPU 1 の両方に分割され、
   4GB の GTX 1650 で `cudaMalloc failed: out of memory`。
   → `--device CUDA0` と `CUDA_VISIBLE_DEVICES=0` で 2080 のみに固定。
2. 262k を full attention KV で持つ構成は 38.7GB 必要 (計算)。
   → Qwen3.5 の GDN ハイブリッド (full attention 8/32 層) + Q4 KV を採用。
   → 実測 VRAM はアイドル時 1037MiB、ロード後 7585MiB、長文ピーク 7721MiB。
3. エージェントの初回実行で `python -m pytest` がシステム Python に解決され、
   pytest 不在で失敗。さらに `pip install` を試みたが許可リストで拒否。
   → すべての Python 実行をプロジェクト venv の `sys.executable` に固定。
4. slugify タスクで、可視テストは通ったが隠しテスト (アンダースコアの扱い) が失敗。
   → エージェントのシステムプロンプトに「タスク文のエッジケースを再確認」を追加。
   (それでも限界はある。隠しテストによる独立検証は維持)
5. 262k needle の 1 回目は、プロンプトが 262,198 token でコンテキスト上限を 54 超過。
   → 文書トークンを「ctx - 512」に自動調整。
6. 再実行で 8k/32k/131k が 0.4-1.0 秒になり、不自然な高速化を発見。
   llama.cpp の prompt cache が同一プレフィックスを再利用していた。
   → 各リクエストに nonce を入れ、コールドキャッシュの実測に修正。
7. `--ubatch-size 512` では 164k token 付近でサーバが落ちた (VRAM ワークスペース不足)。
   → `--ubatch-size 128 --batch-size 512 --parallel 1` に変更。
   VRAM 7.28GB で 262k prefill が継続できることを確認。
8. `--parallel 2` は Qwen3.5 ハイブリッドモデルのリクエスト処理で即クラッシュ。
   → 評価は `--parallel 1` 固定。
9. 32k ctx の評価サーバは起動直後に落ちる不安定さを確認。
   → 16k ctx (HumanEval を 328 リクエスト処理した実績) を使用。
10. 長時間起動したサーバがスイート間のアイドル中に消える事象を確認。
   → `scripts/run_suite.py` で「サーバ起動 → 1 スイート実行 → 停止」を
   同一プロセス寿命で行う方式に変更。結果は 10 件ごとに逐次保存。
11. `mmap` ではシステムRAM 3.43GB。`--load-mode none` で **1.28GB** に削減
    (VRAM・速度は同一)。262k でも 1.28GB。
12. 評価サーバがタスクごとに約1.1GBずつ増加 (2.17→9.21GB)。
    原因は context checkpoint の蓄積。`--ctx-checkpoints 0 --cache-ram 0` で
    **1.16GB でフラット**に。
13. エージェントの harness が torch を import して 480MB 使用。
    `importlib.metadata` に置換して **35MB** に。
14. 長い `write_file` の tool call JSON が truncate され 500 エラー。
    malformed tool call を即時失敗にし、`edit_file` 推奨 + `run_python` 追加。
15. エージェントの `python -c "a; b"` が shell 禁止則で拒否され、step を浪費。
    `run_python` ツールで解決。CSV タスクも hidden tests 通過。

## 3.2 実測 (最終)

| 項目 | 結果 |
|---|---|
| 8k needle | 成功 (3.2s, 2542 prompt tok/s) |
| 32k needle | 成功 (14.4s, 2284 prompt tok/s) |
| 131k needle | 成功 (112.0s) |
| 262k needle | **成功** (261,701 prompt tokens, 377.1s, 694 prompt tok/s, exact match) |
| peak VRAM (262k) | **7361 MiB / 8192 MiB** (desktop 込み) |
| 短文生成 | 約 17-105 tok/s (4B Q4, 2080 SUPER、文脈長による) |
| HumanEval (164) | **125/164 = 76.2%** (zero-shot, greedy, harness 修正後) |
| HumanEval (初回) | 115/164 = 70.1% (imports/helper の harness 不備。監査用に保持) |
| MBPP (100) | **57/100 = 57.0%** (zero-shot、可視テスト付き) |
| GSM8K (100) | **94/100 = 94.0%** |
| Agentic (7) | **6/7 = 85.7%** (hidden tests, avg 16.4 steps) |
| HIMA 1.14M (retrieval) | **exact** (15,677 prompt tokens, 6.55s, peak 5211 MiB) |

### メモリ実測 (2026-12-06 追加)

| モード | context | prompt | プロセスRSSピーク | VRAMピーク | システム使用 |
|---|---:|---:|---:|---:|---:|
| `mmap` (既定) | 262,144 | 13,064 | 3,427.9 MB | 7,212 MiB | 10.35 GB |
| `--load-mode none` | 262,144 | 13,065 | 1,220.5 MB | 7,212 MiB | 8.29 GB |
| `--load-mode none` | 262,144 | 260,166 | **1,276.9 MB** | 7,323 MiB | 8.27 GB |

- 既定を `--load-mode none` に変更。ホストRAMは 3.43GB → **1.28GB**。
- `PrivateMemorySize64` は約8.1GBだが、これはコミット済み仮想空間。
  物理RSSは1.28GBで、システムの「使用中」増加も約1.2GB。
- 262k でもホストRAMはほぼ増えない (KVはVRAM)。
- 詳細: `docs/09_MEMORY.md`、生データ: `results/memory_*.json`

### Ornith 1.5 9B (2026-12-13 追加)

- `ornith-ai/Ornith-1.5-9B` (MIT, 9B dense, Qwen3.5 hybrid, 32層 = 24 GDN + 8 full attention)。
- 8GB 向け **131,072 context** プロファイルを追加 (`src/hikari/profiles.py`)。
- GGUF Q4_K_M 5.38GB + Q4 KV。実測:
  - 130,630 prompt tokens の needle: **exact match**、162.5秒、peak **7,728 MiB**。
  - ホストRSS **約1.21GB**（`--load-mode none`、チェックポイント無効）。
  - **163k**: 161,971 tokens、prefill 706 tok/s、decode **30.3 tok/s**、
    VRAM **7,907 MiB**、RSS 1.33GB。8GBでの実用最大。
  - 262k all-GPUはOOM（重み5.78GB + Q4 KV 2.42GB）。`-ngl auto` はロード可だが
    28k時点で12.5 tok/s、RSS 4.0GB。262k全体は8-10 tok/s見込みで15+は不可。
  - エージェント smoke: bigrepo / csv / lru の **3/3 解決** (CSVは4Bが失敗したタスク)。
- 起動: `scripts\serve_ornith.ps1`、評価: `HIKARI_PROFILE=ornith-15-9b`。
- 詳細: `docs/10_MODELS.md`。

### Qwen4-35B-A3B (2026-12-13 追加)

- Apache-2.0、35B total / 3B active MoE、40層、1M native context。
- GGUF: Q4_K_M **35.5GB**、Q3_K_M **28.5GB**、IQ1_S 19.8GB。
- 131k KV (Q4) は約0.75GB。Q4は **38.1GB**、Q3は **31.1GB** の常駐が必要。
- 8GB VRAM + 4GB RAM = **11GB** では Q4/Q3 は物理的に不可。
- `profiles.py` に Q4/Q3 を追加し、`scripts/check_model_fit.py` で起動前に判定。
  `scripts/serve_qwen4.ps1` は不足時に起動を拒否する。
- 35GBのダウンロードは行っていない (実行不能なため)。必要ハードは
  `docs/11_QWEN4_FEASIBILITY.md`。

### マルチモデル検証 (2026-12-13 追加)

8GB VRAM / 15.7GB RAM で、Q4/Q3 の実測を行った。

| モデル | 量子化 / サイズ | 実測 | 判定 |
|---|---|---|---|
| Qwen3.8-27B | UD-Q3_K_XL 12.2GB | 28k: prefill 32.9 / decode 1.64 t/s | 131k 10+ 不可 |
| Gemma4-12B | QAT Q4_0 6.5GB | 32k: 20.2 / 64k: 13.45 / 131k: 4.41 t/s | 262k 25+ 不可 |
| Gemma4-26B-A4B | QAT Q4_0 13.45GB | 30k: 22.28 t/s。131k は prefill 23 t/s で中止 | 131k 15+ 不可 |
| Ornith-1.5-35B-A3B | Q4_K_M 20.2GB | 3.4k: prefill 13.8 t/s。163k は中止 | 163k 15+ 不可 |
| Phi-4-mini | Q4_K_M 2.32GB | 13k: 26.7 / 119k: 6.37 t/s | 13k のみ |
| DeepSeek-R1-0528-Qwen3-8B | Q4_K_M 4.68GB | 28k: 7.65 t/s | 131k 不可 |

- すべて `-ngl auto` (fit on)、Q4 KV、flash attention、mmap。
- **4GBシステムRAM固定なら全モデル不可**（最小Phi-4-miniでもRSS 4.3GB）。
- 必要ハードと全測定は `docs/12_MULTI_MODEL_TESTS.md`。

### コンテキスト容量調査 2026-12-18

- 条件: RTX 2080 SUPER 8GB、RAM 6GB、SSD無制限。
- Qwen4-35B-A3B: Unsloth UD-Q2/Q3/Q4_K_XL の GGUF shard1 ヘッダをRange取得し解析。
  - 非エキスパート: Q2 2.43GB / Q3 2.76GB / Q4 2.76GB
  - エキスパート: 13.72 / 16.59 / 21.94GB、Engram別シャード 11.52GB。
  - Q4 KV (5.625KiB/token) で最大: Q2 約93万、Q3/Q4 約87万（表示を1650へ）。
    埋め込み/出力CPU offloadでQ2は1,048,576、Q3/Q4は約1M（ギリギリ）。
  - 262k/512kは全量子化で容量内。SSDストリーミングの速度は別問題（常用32k〜131k）。
- Ternary Bonsai 2.5 27B: 三値 5.93GB(PTQ1_0)/7.67GB(Q2_0)、KV 64KiB/token FP16。
  - Q4 KVで native上限 **262,144**（KV 4.5GiBをRAMへ）。Q8で約160k、FP16で約80k。
  - 全KVをVRAMに置く高速構成は約4万（表示あり）〜10万（表示なし）。
- 詳細: `docs/14_QWEN4_BONSAI_CONTEXT.md`。

### Qwen4 / Bonsai 実測 2026-12-18 (2)

- Bonsai 2.5 27B:
  - Q2_0 (7.67GB) 8k: prefill 138.9 / decode 6.60 tok/s, RSS 6.52GB。
  - Q2_0 32k: prefill 61.5 / decode 5.61 tok/s, RSS 8.46GB（6GB超過）。
  - **PTQ1_0 (5.99GB, PrismML fork) 131k Q4 KV**: 130,821 tokens、
    prefill **128.95 tok/s**（約17分）、decode **1.14 tok/s**、
    VRAM 6,409 MiB、RSS 7.08GB（6GB超過）。完走。
  - PTQ1_0 8k: prefill 498 / decode 46.9 tok/s。
- Qwen4-35B-A3B UD-Q4_K_XL: 64k（実入力56,484）は完走: prefill 46.45 tok/s、
  decode 1.80 tok/s、VRAM 5,530 MiB、RSS 11.47GB（6GB超過）。128k Q4は長時間のため未実施。
  詳細は `docs/15_QWEN4_BONSAI_EXPERIMENTS.md`。
- Qwen4-35B-A3B 100k 高速化（2026-12-18）:
  NTFS圧縮解除 + llama.cpp b13435 + MoEキャッシュ3072MiB で 100k（約100,440 tokens）を実測。
  - **UD-IQ2_XXS**: prefill 672.34 tok/s / decode **22.48 tok/s**、VRAM 7,460 MiB、RSS peak 6.81GB。
  - **UD-Q2_K_XL**: prefill 577.12 tok/s / decode **15.62 tok/s**、VRAM 7,783 MiB、RSS peak 7.12GB。
  - システムRAM peak 15.64〜16.32GB（16GB機のページキャッシュ依存）。6GB RAM制約では未再現。
  詳細は `docs/16_QWEN4_100K_SPEED.md`。

### Looped-Qwen4 試行（IQ2_XXS / IQ1_S, 2026-12-20）

- internet-projects/looped-qwen4 release `llama-4066b9d-loop5`（win-x64-cuda12, llama.cpp 4066b9d + loop patch）
  と loop file（89.3MB, Jason Titus v2.2）を `vendor/looped-qwen4/` に取得。
- 既存の UD-IQ2_XXS / UD-IQ1_S GGUF を変更せず `--loop-file ... --loop 1|2|3 --loop-cd 0` で動作。
  ログ: `qwen4exp loop: 3 passes over layers [12, 28), LoopCD omega 0.000, 72 cache slots`。
  短文生成は両モデル正常。
- 短文（prompt約350 tokens, 64生成, ctx131072, cache2048, no-mmproj, trim5GB）:
  - IQ1_S: prefill 9.64/20.62/17.20、decode **22.14 → 14.75 → 10.71 tok/s**（loop1/2/3）、VRAM 7221/7955/7939MiB。
  - IQ2_XXS: prefill 27.08/14.09/17.64、decode **17.62 → 5.44 → 5.69 tok/s**（loop2/3はRSS急増+トリムの影響大）、
    VRAM 7383/7953/7949MiB。
  - ロード直後RSSは最大8.76GB（IQ2 loop3）。trim後終了時1.1〜5.0GB。6GB目標は旧ビルドでは未達。
- 旧ベース4066b9dはCPU MoE prefillが10〜27 tok/sと非常に遅く、150kフルは非現実的（1.5〜4時間）。
  Unsloth prebuiltのQSA長文カーネル/compact indexer/MoE cache v2は未搭載。品質ベンチ・thinking有効・画像併用は未実施。
- 詳細: `docs/27_LOOPED_QWEN4_TRIAL.md`、JSON: `results/memory_qwen4_looped_*.json`。

### フルHumanEval＋有名ベンチ（IQ1_S / IQ2_XXS / Q2_K_XL, 2026-12-20）

- フルHumanEval 164問（先頭30問＋残り134問を`--start 30`で統合、zero-shot/temp0/max_tokens384、
  ctx16384, cache3840, no-mmproj, parallel6/trim7GB）:
  - **IQ2_XXS: 147/164 = 89.6%**（先頭28/30、残り119/134、614.8s）
  - **IQ1_S: 144/164 = 87.8%**（先頭29/30、残り115/134、360.9s）
  - **Q2_K_XL: 135/164 = 82.3%**（先頭29/30、残り106/134、2341.6s）
  - Q2は失敗29問中17問がmax_tokens=384上限到達（長文化・停止失敗）。フルでは30問サブセットの順位が反転。
- 追加有名ベンチ（固定サブセット、同一ベンチ設定）:
  - **MMLU 114問**（57科目×2問、文法強制1文字回答）: IQ2_XXS 95/114 (83.3%) > Q2_K_XL 86/114 (75.4%) > IQ1_S 80/114 (70.2%)
  - **MBPP 20問**（seed0）: IQ2_XXS 16/20 (80%) > IQ1_S 14/20 (70%) = Q2_K_XL 14/20 (70%)
  - **GSM8K 10問**（先頭10問、max_tokens512）: 3モデルとも 10/10 (100%・天井)
  - 判別できた3ベンチ（HumanEval/MMLU/MBPP）で **IQ2_XXSが3冠**。
- 新規ハーネス: `src/hikari/bench/mmlu.py`（文法 A/B/C/D）、`humaneval.py --start`。
- 詳細: `docs/26_QWEN4_FULL_BENCHMARKS.md`。

### Q2_K_XL vs IQ2_XXS vs IQ1_S 対決（点数・速度・VRAM/RAM, 2026-12-20）

- HumanEval先頭30問（zero-shot, temp0, max_tokens384, 同一Unslothエンジン/ハーネス、
  ctx16384, cache3840, no-mmproj, compact indexer, trim6.5GB）:
  - **IQ1_S: 29/30 = 96.7点**、elapsed 122.8s（失敗: HumanEval/10）
  - **Q2_K_XL: 29/30 = 96.7点**、elapsed 414.6s（失敗: HumanEval/9）
  - **IQ2_XXS: 28/30 = 93.3点**、elapsed 194.8s（失敗: HumanEval/9,10）
  - 30問サブセットではIQ1_SとQ2が同点・IQ1_Sが最速。フルベンチでの品質確認が必要。
- フル150k（ctx163840, 127/128生成, compact, trim5G）:
  - IQ2_XXS テキスト（cache2816, before 7.37GB）: prefill 1012.54 / decode 36.11 tok/s、
    VRAM 7109MiB、RSSピーク6,286.7MB、hit 92.2%。
  - Q2_K_XL テキスト（cache2816, before 10.85GBの混雑環境）: prefill 609.87 / decode 10.29 tok/s、
    VRAM 7439MiB、RSS rawピーク5,008.0MB、hit 81.5%。
  - IQ2_XXS 画像+150k（cache2048+mmproj, before 7.79GB）: prefill 847.73 / decode 19.68 tok/s、
    VRAM 7543MiB、RSSピーク6,291.8MB、hit 74.3%。（`docs/gui.png` 1440x900、152,376 tokens）
  - Q2_K_XL 画像+150k（cache2048+mmproj, before 10.65GBの混雑環境）: prefill 578.19 / decode 6.32 tok/s、
    VRAM 7847MiB、RSS rawピーク5,031.1MB、hit 68.4%。（152,376 tokens、画像を正しく説明）
  - IQ1_S 画像+150k（cache2048+mmproj, before 11.53GBの混雑環境）: prefill 914.87 / decode 18.56 tok/s、
    VRAM 7343MiB、RSS rawピーク5,069.9MB、hit 79.7%。（152,377 tokens、画像UIを説明）
  - IQ1_S テキストclean値（cache2048, before 7.48GB）: prefill 1229.48 / decode 39.81 tok/s、
    VRAM 6159MiB、RSSピーク6,597.8MB、hit 90.2%。
- 注意: Q2_K_XLとIQ1_S画像の速度/RSSは他アプリ使用中の低RAM環境で計測された参考値。model shardは
  IQ1_S 9.75GB / IQ2_XXS 11.88GB / Q2_K_XL 16.16GB（Engram 11.52GBは共有）。VRAMはIQ1_S < IQ2 < Q2。
- 詳細: `docs/25_QWEN4_Q2XL_VS_IQ2XXS.md`。

### Qwen4 150k 20tok/s 目標達成（Unsloth prebuilt + compact indexer + MoE cache + RSS trim, 2026-12-20）

- `vendor/llama-unsloth-older/llama-server.exe`（b13171-mix-ed41b12, Windows CUDA12-older/sm75）を検証。
- **UD-IQ2_XXS, ctx163840, prompt 151,121 tokens, `--no-mmproj`, `LLAMA_QSA_COMPACT_INDEXER=1`,
  MoEキャッシュ2816MiB, RSS 5000MB超でEmptyWorkingSetトリム**:
  - **prefill 1,012.54 tok/s / decode 36.11 tok/s（128 tokens生成）**
  - **プロセスRSSピーク 6,286.7MB（終了時 4,120.7MB）**、VRAMピーク 7,109MiB、
    MoE hit 92.2%（37,466/40,648）、システムRAMピーク 15.57GB（before 7.37GB）。
  - 応答は正常な英文（"The ocean is a vast, untamed expanse..."）。
- 参考1（RAM優先）: 同条件で MoEキャッシュ2048MiB → prefill 897.58 / decode **27.58 tok/s**、
  RSSピーク 6,065.8MB（終了時 4,842.1MB）、VRAM 6,341MiB、hit 87.7%。
- 参考2（UD-IQ1_S, 1-bit, cache2048）: prefill 1,229.48 / decode **39.81 tok/s**、
  RSSピーク 6,597.8MB、VRAM 6,159MiB、hit 90.2%。品質リスクあり。
- 参考3（trimなし IQ2_XXS cache2048）: prefill 895.29 / decode 21.13 tok/s、RSSピーク 8,583.4MB（RAM超過）。
- **画像入力＋150k満杯（2026-12-20追加）**: IQ2_XXS + mmproj-F16 + cache2048 + compact + trim5G、
  `docs/gui.png`（1440x900）添付、prompt 152,376 tokens →
  - **prefill 847.73 tok/s / decode 19.68 tok/s（128生成）**、合計186.56秒、
    VRAMピーク 7,543MiB、RSSピーク 6,291.8MB、MoE hit 74.3%（upload 9.91GB）。
  - テキスト専用cache2048（prefill 897.58 / decode 27.58）よりdecode約29%減。
    混雑環境（before used 9.32GB, system peak 16.80GB）では decode 13.50 tok/s まで低下。
  - cache2816 + mmproj は短文でもVRAMピーク 7,931MiBのため、Vision併用はcache2048推奨。
- 不採用: 内蔵MTP n-max2（acceptance 43.7%、短文decode 22.1 tok/sへ低下、VRAM 7,795MiB）、
  `--no-repack`（prefill 222）、cache0（decode 16.6）、DEVICE=0/MATERIALIZE=0（prefill 134〜151）、
  Job Object/SetProcessWorkingSetSize/VirtualUnlock（制御不能）。
- 計測注意: WSL2起動中のホストRAM約5GB保持を `wsl --shutdown` で解放。他アプリ使用時は
  ロード時ウォーム量が減り速度低下（before used 11GBでtrim5G runが15.72 tok/sになった例）。
- 詳細: `docs/24_QWEN4_UNSLOTH_150K_20TPS.md`、JSON: `results/memory_qwen4_*_unsloth_*.json`。

### Looped-Qwen4 ネイティブWindowsアーキテクチャ（loop3 150kでIQ2 15+/IQ1 20+達成, 2026-12-20）

- **バックアップ**: ZIP `backups/hikari-pre-loop-arch-20261220-151709.zip`、Gitタグ
  `backup/pre-loop-arch-20261220`（`209f887`、push済み）。
- **ネイティブエンジン**: ggml-org/llama.cpp `b13171` (`88405c1`) + Unsloth mix
  `b13171-mix-ed41b12`（232ピン、SETHASH `ed41b12`）+ Looped-Qwen4 loop patch + 統合修正2点。
  `patches/qwen4-mix-ed41b12-loop.patch`（5.4MB、SHA-256 `790DD833...E3DA`）を
  `scripts/build_qwen4_loop.ps1` で適用。Visual Studio 18 / MSVC 19.51 + CUDA Toolkit 13.5で
  `vendor/llama-qwen4-loop/llama-server.exe` をビルド（CUDA 12.8はVS18非対応で失敗）。
- **修正点**:
  - `src/models/qwen4exp.cpp`: `post_arch_tensors()` を `loop_passes <= 1` で早期return
    （loop1の0除算SIGFPE回避）。
  - `src/llama-context.cpp`: `sched_copy_experts_impl()` のガードを Unsloth の
    `n_copies > 1` のみに戻し、`shares_layer_weights()` による選択的copy無効化を解除
    （Unslothの `llama_model_shared_host_views()` が各loop訪問に別ビューを付与）。
    これでネイティブloop3の短い351-token prefillが 39.04→52.14 tok/s に改善。
- **150kフル実測（ctx 163,840、約151k prompt tokens、128生成、cache 2048、compact indexer、
  RSS 5,000MB超でEmptyWorkingSetトリム、`--no-mmproj`、`--loop 3 --loop-cd 0`）**:
  - **UD-IQ2_XXS**: prefill **408.29** / decode **16.49 tok/s**、377.96秒、
    VRAM peak **7,810 MiB**、RSS peak **4,842.2 MB**（終了時4,455.1MB）、
    MoE hit 94.1%（68,877/4,283）、trim 1回、システムRAM 8.02→14.84GB。
  - **UD-IQ1_S**: prefill **521.68** / decode **23.46 tok/s**、295.23秒、
    VRAM peak **7,608 MiB**、RSS peak **4,987.3 MB**（終了時4,045.8MB）、
    MoE hit 95.2%（69,672/3,488）、trim 1回、システムRAM 7.90→13.96GB。
  - 両モデルとも正常な英文を生成し、**loop3の150kでIQ2≥15 / IQ1≥20 tok/sを達成**。
- **短文（ctx131072、約1,958 tokens、64生成、cache2048、trim5G）**:
  - IQ2_XXS: prefill 226.83 / decode 18.58 tok/s、VRAM 7,373MiB、RSS peak 3,418.3MB。
  - IQ1_S: prefill 335.51 / decode 26.77 tok/s、VRAM 7,169MiB、RSS peak 2,946.5MB。
- **起動・統合**:
  - `scripts/qwen4_loop.py start|stop|status|smoke|logs`（RSSトリム監視プロセス付き）、
    `scripts/serve_qwen4_loop.ps1` / `scripts/stop_qwen4_loop.ps1`。
  - GUIプロファイル `qwen4-35b-a3b-iq2-xxs-loop` / `qwen4-35b-a3b-iq1s-loop` を追加し、
    `ServerManager` がプロファイル別サーバー・環境変数・RSSトリムを実行。
  - OpenAI互換APIは既定 `http://127.0.0.1:8765/v1`。
- **未検証/注意**: loop3+mmproj画像、loop3品質ベンチ、loop2/LoopCD≠0は未計測。
  IQ2はVRAM 7,810/8,192MiBで余裕が小さい。ホストマップは一部失敗したがフォールバックで正常生成。
  WSL内はVM RAM制約でホストマップが失敗し、loop3で非有限ロジットや大幅な速度低下が起きたため
  ネイティブWindowsを採用（WSL版は不採用）。
- 詳細: `docs/28_QWEN4_LOOPED_NATIVE_ARCH.md`、JSON:
  `results/memory_qwen4_native_loop_*.json`。

### Looped-Qwen4 loop3 ベンチマーク（前回loopなし比較, 2026-12-20）

- 同一ハーネス・同一サブセット（HumanEval 164、MMLU 114、MBPP 20、GSM8K 10）、
  ctx16384、cache3840、no-mmproj、parallel6/workers6、trim7000MB、greedy、
  `enable_thinking=False`。HumanEvalは前回同様「先頭30問 parallel1/workers1 + 残り134問 parallel6/workers6」を統合。
- **IQ2_XXS loop3**:
  - HumanEval **149/164 = 90.9%**（loopなし 147/164 = 89.6%、+2問）
  - MMLU **96/114 = 84.2%**（loopなし 95/114 = 83.3%、+1問）
  - MBPP **15/20 = 75.0%**（loopなし 16/20 = 80.0%、-1問）
  - GSM8K **10/10 = 100%**（loopなしと同点・天井）
  - 3ベンチ平均 83.4点（loopなし 84.3点、-0.9点）/ 4ベンチ平均 87.5点（88.2点、-0.7点）
  - HumanEval修正5問（10,50,93,109,129）・悪化3問（32,83,127）。平均生成トークン170.1→165.5、384上限5問で同数。
- **IQ1_S loop3**:
  - HumanEval **144/164 = 87.8%**（loopなしと同点、95修正・132悪化）
  - MMLU **88/114 = 77.2%**（loopなし 80/114 = 70.2%、**+8問/+7.0点**。12問改善・4問悪化）
  - MBPP **14/20 = 70.0%**（loopなしと同点）
  - GSM8K **10/10 = 100%**（loopなしと同点・天井）
  - 3ベンチ平均 78.3点（loopなし 76.0点、+2.3点）/ 4ベンチ平均 83.7点（82.0点、+1.7点）
- 3モデル比較では IQ2_XXS loop3 が HumanEval/MMLU/3ベンチ平均で1位。IQ1_S loop3 は MMLUでQ2_K_XL（75.4）を上回った。
- ベンチ時間はloop3で約1.8〜3倍（HumanEval IQ2 614.8→1689.0s、IQ1 360.9→903.6s）。
- 注意: MMLU 114問・MBPP 20問・GSM8K 10問の固定小サブセット、greedy 1サンプル。MBPPは1問=5点。
  Q2_K_XLのloop3は未計測。モデル/ハーネスエラーは0件。
- 詳細: `docs/29_QWEN4_LOOP3_BENCHMARKS.md`、JSON: `results/loop3_*.json`。

### Looped-Qwen4 loop3 150k 追加速度チューニング（2026-12-22）

- 対象: `vendor/llama-qwen4-loop/llama-server.exe`、loop3、ctx163840、128生成、compact indexer、no-mmproj、trim5G。
- **IQ2_XXS**:
  - 初期 c2048/u4096: prefill 408.29 / decode 16.49 tok/s、377.96s、VRAM 7,810MiB、RSS peak 4,842MB。
  - **採用 c3584/u4096/kv-resident8192**: prefill **410.74** / decode **18.91 tok/s（+14.7%）**、374.77s、
    VRAM 7,940MiB、RSS peak 4,609MB、MoE hit 97.9%、upload 1.65GB（初期4.01GB）。
    system before 11.74GB→peak 16.36GB（他アプリ混雑環境、trim 0）。
  - 不採用: c2816/u2048（prefill 285.08 / decode 20.67、合計536sで悪化）、
    c4096/u2048/kvres4096（prefill313.23 / decode19.82、合計489s）、
    c3840/u4096/kvres4096（prefill107で崩壊）、cpu-share0.2（短い入力decode17.74）、threads6（22.44）等。
- **IQ1_S**:
  - 初期 c2048/u4096: prefill 521.68 / decode 23.46 tok/s、295.23s、VRAM 7,608MiB、RSS peak 4,987MB。
  - **採用 c2304/u4096（kvresなし）**: prefill **530.30** / decode **25.41 tok/s（+8.3%）**、290.04s（126生成）、
    VRAM 7,819MiB、RSS peak 4,888MB、MoE hit 96.3%、upload 2.07GB（初期2.66GB）。
  - c3584/u4096/kvres8192: prefill564.69 / decode23.25、273.19sと合計は速いがdecodeは同等のため不採用。
- 知見: `--ubatch-size 2048` は150k prefillを約30%落とす（短い入力では見えない）。
  `--kv-resident` はVRAMを約1.2GB解放するが、ubatch4096では小さいホットウィンドウでprefillが崩壊するため、
  IQ2はホット8192セルで採用。`--load-mode auto` でないとMoE重みのページロックが無効になる。
- 既定値: `scripts/qwen4_loop.py` の IQ2=cache3584/kvres8192、IQ1=cache2304、両方 `--load-mode auto`・ubatch4096。
  Vision使用時は cache2048・kvresなしへフォールバック。GUIプロファイルも同設定。
- 未検証: 新キャッシュ設定での品質ベンチ再実行（`docs/29`は旧キャッシュ設定、計算式は変えない設計）。
- 詳細: `docs/30_QWEN4_LOOP3_SPEED_TUNING.md`、JSON:
  `results/memory_qwen4_native_loop_iq2xxs_loop3_c3584_u4096_kvres8192_full150k.json`,
  `results/memory_qwen4_native_loop_iq1s_loop3_c2304_u4096_full150k.json`。

### Looped-Qwen4 loop3 画像入力（Vision）項目追加（2026-12-22）

- GUIプロファイルを追加: `qwen4-35b-a3b-iq2-xxs-loop-vision` / `qwen4-35b-a3b-iq1s-loop-vision`。
  `mmproj=mmproj-F16.gguf` を設定したため、モデル詳細が「Vision: 対応（画像添付可）」になり、
  WPFの「画像を添付」ボタンが有効になる。テキスト高速用の `-loop` プロファイルはそのまま維持。
- CLI: `scripts\serve_qwen4_loop.ps1 -Vision`（`-Mmproj` も同義）、`qwen4_loop.py --vision` / `--mmproj`。
  Vision使用時はVRAM確保のため `cache1792 + kv-resident8192 + load-mode auto` に自動切替。
- ローカル動作確認（ctx163840、cache1792+kvres8192、mmproj-F16、`docs/gui.png`添付、prompt約1608 tokens）:
  - IQ2_XXS + loop3 + Vision: HTTP 200、VRAM peak 7,967MiB、HIKARI-KのUI画面と説明。
  - IQ1_S + loop3 + Vision: HTTP 200、VRAM peak 7,969MiB、HIKARI-KのチャットUIと説明。
- 注意: VRAM余裕が約220MiBと小さい。150kフル入力＋画像は未検証（ctx163840・短い入力＋画像で確認）。
  OOM時は `-CacheMiB 1024` 等で下げられる。起動中のGUIは再起動しないと新しいプロファイルが表示されない。
- 詳細: `docs/31_QWEN4_LOOP_VISION.md`。

### Looped-Qwen4 loop3 150k 追加高速化（KV-resident GPU gather, 2026-12-22）

- `GGML_CUDA_KV_RESIDENT_GATHER=1` を有効化し、テキスト用プロファイルを両モデル
  `cache3584 + ubatch4096 + kv-resident8192 + GATHER=1 + load-mode auto` に統一。
- **IQ2_XXS 150k**: prefill **437.62** / decode **23.84 tok/s**（初期16.49比 +44.6%）、350.90秒、
  VRAM 7,919MiB、RSS peak 4,860.0MB、MoE hit 97.9%、upload 1.61GB、trim 1回。
- **IQ1_S 150k**: prefill **566.35** / decode **29.41 tok/s**（初期23.46比 +25.4%）、271.15秒（123生成）、
  VRAM 7,719MiB、RSS peak 5,000.0MB、MoE hit 98.3%、upload 1.03GB、trim 1回。
- 不採用: `GGML_CUDA_MOE_COMPACT_FETCH=1`（約7.6kで decode 27.58 vs28.33）、
  `kv-resident 16384`（約2万でdecode +1.5%だがVRAM+72MiBのため8192維持）。
- VisionプロファイルはVRAM余裕優先で `cache1792+kv-resident8192`・GATHERなしを維持。
- 既定ランチャー/GUIプロファイル更新、pytest 10 passed。品質ベンチは旧設定のため新設定での再実行は未実施。
- 詳細: `docs/32_QWEN4_LOOP3_KV_GATHER.md`、JSON:
  `results/memory_qwen4_native_loop_iq2xxs_loop3_c3584_u4096_kvres8192_gather_full150k.json`,
  `results/memory_qwen4_native_loop_iq1s_loop3_c3584_u4096_kvres8192_gather_full150k.json`。

### Looped-Qwen4 画像入力（Vision）高速化（2026-12-22）

- Visionプロファイルに `GGML_CUDA_KV_RESIDENT_GATHER=1` を適用し、用途別2構成に分けた。
  - `*-loop-vision`（GPU0 mmproj、cache1792、kvres8192、GATHER=1、threads4）: 短〜中コンテキスト向け。
    短い画像入力（ctx163840、docs/gui.png、prompt約1607、max64）:
    IQ2 prefill103.91/decode14.17 tok/s・合計19.97秒（GATHERなし48.59/11.22・38.78秒）、VRAM7,233MiB。
    IQ1 prefill137.16/decode13.73・16.37秒（GATHERなし53.62/18.91・33.35秒）、VRAM7,043MiB。
  - `*-loop-vision-150k`（CPU mmproj、cache3584、kvres8192、GATHER=1、threads8、mtmd-batch4096）:
    150k長文＋画像向け。IQ2 152,378 tokens: prefill392.16/decode **15.49 tok/s**・396.97秒、VRAM7,917MiB、hit92.7%
    （GPU0 Vision構成は prefill374.27/decode7.73・423.72秒、hit84.6%）。
    IQ1 152,376 tokens: prefill516.45/decode **24.28 tok/s**・300.45秒、VRAM7,725MiB、hit95.2%。
- CPU mmprojの短い画像入力はthreads8+mtmd4096で42.82秒（threads4は60.09秒）。GPU1（GTX1650）mmprojは
  cache3328で短い入力は35.92秒だったが150kフルでGPU0 OOMのため不採用。
- テキスト用プロファイルの速度は `docs/32` のまま（IQ2 23.84 / IQ1 29.41 tok/s）。
- CLI: `-Vision`（短〜中） / `-VisionLong`（150k用）、`qwen4_loop.py --vision` / `--vision-long`。
- 品質ベンチは旧設定のため新Vision設定での再実行は未実施。150k+画像は1枚・1条件の実測。
- 詳細: `docs/33_QWEN4_LOOP_VISION_SPEED.md`、JSON: `results/memory_qwen4_vision_loop_*.json`。

### 重複プロファイル統合（2026-12-23）

- 25プロファイル中18 GGUFが実体で、重複していたGUI項目を整理。
- Ornith 1.5 9B: `ornith-15-9b`（131k）と `ornith-15-9b-163k` を **`ornith-15-9b`（ctx163840）1つに統合**。
  `scripts/serve_ornith.ps1` の既定ctxも163840に更新。
- Qwen4旧プレーンプロファイル `qwen4-35b-a3b-iq2-xxs` / `qwen4-35b-a3b-131k` は
  ベンチ再現・CLI用にPROFILES/CATALOGへ残しつつ `hidden=True` でGUI一覧から非表示。
- 画像用プロファイル `*-loop-vision` と `*-loop-vision-150k` を **`*-loop-vision` 1つに統合**。
  `ServerManager._args` が選択ctxで自動切替: ctx<65536はGPU0 mmproj+cache1792+GATHER=1、
  ctx>=65536はCPU mmproj+cache3584+GATHER=1+threads8+mtmd4096。
  廃止した `*-loop-vision-150k` のPROFILES/CATALOG項目を削除。
- GUI表示は25→20プロファイル（Qwen4はIQ2/IQ1各2項目、Ornithは1項目）。GGUFの実ファイルは削除なし。
- WPFの表示名にloopテキスト/Visionプロファイルを追加。テスト10 passed。

### Qwen4 IQ1_S テキスト・画像 30 tok/s達成（2026-12-23）

- IQ1_Sの既定をloop3→**loop2**へ変更（ローカルエンジンのヘルプで `2 = recommended` を確認）。
  IQ2_XXSはloop3のまま。
- 150kテキスト（151,121 tokens、128生成）: prefill **725.32** / decode **33.33 tok/s**・212.81秒、
  VRAM 7,269MiB、RSS peak 4,949.6MB、MoE hit 97.4%。
  変更前loop3 cache3584は29.41 tok/s、loop3 cache3840でも29.57 tok/sで30未達だった。
- 150k＋画像（`docs/gui.png`、152,376 tokens、128生成、CPU mmproj + cache4096 + threads8 + mtmd4096）:
  prefill **712.97** / decode **31.32 tok/s**・217.93秒、VRAM 7,785MiB、RSS peak 4,992.8MB、MoE hit 95.0%。
  loop2 cache3584は prefill801.73 / decode29.29 tok/s・194.63秒（30未達）だったため、
  decode 30超を優先してIQ1 Vision長文cacheを4096MiBに増量（合計時間は23.3秒長くなる）。
  変更前loop3 cache3584は prefill516.45 / decode24.28 tok/s・300.45秒。
- 短い画像入力の参考値（IQ1 loop2、GPU0 mmproj + cache1792、1,606 tokens、64生成）:
  prefill 206.70 / decode 22.60 tok/s、合計10.61秒、VRAM 6,601MiB（loop3は16.37秒）。
- 不採用: loop3での `LLAMA_MOE_CACHE_SEED=0` とCPU expert pool（短画像probeで大幅悪化）。
- `qwen4_loop.py` にプロファイル別 `cache_mib_vision_long` を追加（IQ1=4096 / IQ2=3584）、
  IQ1既定loop=2。GUI/WPF表示名をloop2に更新。
- 注意: loop2での品質ベンチマークは未実施。既存品質値はloop3時点（docs/29）。
  150k＋画像は1枚・1条件の実測。
- 追試（同日再計測、IQ1のみ）:
  - テキスト150k: loop2 **35.23 tok/s**（prefill762.08、202.04秒、VRAM7,271MiB、hit97.4%）、
    loop3 **29.30 tok/s**（prefill576.91、266.11秒、VRAM7,721MiB、hit98.0%）。
  - 画像150k（CPU mmproj+cache4096）: loop2 **30.64 tok/s**（prefill710.65、218.73秒、VRAM7,785MiB、hit94.8%）、
    loop3 22.30 tok/s（prefill106.17、1,441.08秒、VRAM7,969MiB、hit96.2%）。
    loop3はhost map OOM警告（7056MiB）が出てprefillが大幅低下し、cache3584より悪化。
  - **loop4は起動不可**: 現行loopファイルに `loop2.*`/`loop3.*` のみで4パス用テンソルなし。
    エラー: `qwen4exp loop: the file has no loop files for 4 passes (run: looped-qwen4 gguf-add-loop)`。
    証跡 `results/loop4_iq1_probe_error.log`。
  - 現行構成で30 tok/s以上を両方満たすのはloop2のみ。loop2既定を維持。
- 参考: IQ2_XXS loopなし（`--loop 1`、loopファイルなし）画像150k（CPU mmproj+cache4096+GATHER=1+threads8、
  152,377 tokens、128生成）: prefill 813.81 / decode **21.93 tok/s**・193.26秒、VRAM 7,613MiB、
  RSS peak 6,971.5MB（ロード直後、リクエスト後3,631.5MB）、system peak 15.74GB、hit 85.6%。
  loop3の15.49 tok/sより速いが30未満。詳細 `docs/35_QWEN4_IQ2_LOOP1_VISION.md`。
- **IQ2_XXS loopなし 画像150k 高速化**: cache4608 + batch8192 + `LLAMA_LM_HOST_FAST=1` +
  `GGML_CUDA_HC_PROMPT_FUSE=1` で prefill **924.14** / decode **26.73 tok/s**・169.90秒、
  VRAM 7,841MiB、hit 88.6%（初期比 decode +21.9%、合計 -12.1%）。
  cache4352/4608(batch4096)はOOM、cache4864はprefill崩壊のため不採用。
  `qwen4_loop.py --profile iq2 --loop 1 --vision-long` の既定に組み込み。
  結果: `results/memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4608_b8192_gather_full150k.json`。

### GUI Qwen4 35B-A3B 動的構成とUI刷新（2026-12-24）

- GUIのQwen4個別プロファイルを **「Qwen4 35B-A3B」1エントリ**へ統合し、GUIから
  **量子化（IQ2_XXS / IQ1_S）・画像（Vision ON/OFF）・コンテキスト長（8k〜163,840）・
  loop回数（1=なし / 2=推奨 / 3=最深）** を選択可能にした。
- `/api/profiles` に `configurable:"qwen4"` の統合エントリ（`variants`/`loops`/`max_ctx`）を返し、
  `/api/server/start` は `{profile:"qwen4-35b-a3b", ctx, quant, vision, loop}` を受けて
  引数・環境変数を動的生成（ServerManager）。
  - テキスト: cache3584 / threads4。
  - 画像ショート（ctx<65536）: GPU0 mmproj / cache1792 / threads4。
  - 画像ロング（ctx>=65536）: CPU mmproj / cache（IQ1 loop3=3584、IQ1 loop1/2=4096、
    IQ2 loop2/3=3584、IQ2 loop1=4608）+ batch8192 + `LLAMA_LM_HOST_FAST`/`GGML_CUDA_HC_PROMPT_FUSE`。
  - 全構成で GATHER=1、kv-resident8192。loop4は現行loopファイルに4パス用テンソルがなくAPIでも拒否。
- GUIデザイン刷新: 左サイドバーのQwen4構成カード、コンテキスト/読み込み/リソースのカード化、
  右パネルのセクションカード化、配色・文字サイズ・余白・チェックボックス/ボタンの改善、
  日本語ラベル、モデル一覧の「設定可」バッジと構成サマリー表示。
- スクリーンショットを `docs/gui.png` 更新。UI AutomationでQwen4選択画面を確認。
- 2026-12-24 追記: Windowsタイトルバーにもモデル名を表示（例: `HIKARI-K — Qwen4 35B-A3B · IQ2_XXS [qwen4-35b-a3b]`）。
  上部ヘッダーに `MODEL` バッジと `ID: <モデルID>` を追加し、モデル名・モデルIDを大きく表示。
  モデル詳細にモデルIDを表示。`/v1/models` の Qwen4 統合IDにも quant/ctx/loop/visionを返す。
- 2026-12-24 追記2: Qwen4の公開モデルIDを **`qwen4-35b-a3b` に完全統一**。内部バリアントID
  (`qwen4-35b-a3b-iq1s-loop-vision` 等) はGUIヘッダー・詳細・`/v1/models`・`/api/profiles`・
  `models.py list` 既定表示から除外。GUIのダウンロード/削除とAPIは
  `{profile:"qwen4-35b-a3b", quant}` で内部プロファイルへ解決する。
- テスト: `tests/test_gui_qwen4_config.py` 追加、`pytest` 17 passed、`dotnet build` 成功。
- 詳細: `docs/34_QWEN4_IQ1_30TPS.md`（セクション7）、結果:
  `results/memory_qwen4_native_loop_iq1s_loop2_c3584_u4096_kvres8192_gather_full150k.json`,
  `results/memory_qwen4_vision_loop_iq1s_loop2_cpu_mmproj_c4096_gather_full150k.json`,
  `results/memory_qwen4_vision_loop_iq1s_loop2_short_gpu0_gather.json`。

### WPF GUI廃止・TUI移行（2026-12-25）

- デスクトップWPF GUI（`desktop/Hikari.Desktop`）を削除し、Python + `rich` の
  **TUI**（`src/hikari/tui.py`）へ移行。`scripts/tui.ps1` を追加し、
  `scripts/gui.ps1` はTUIを起動する互換エイリアスに変更。
- TUIの機能を「モデルロード」「RAM/VRAM/RSS表示（既存 `/api/status`）」
  「システムプロンプト管理」の3つに限定。チャット・エージェント・ベンチUIは廃止。
  - モデル一覧・選択は ↑/↓、ロードは Enter、取り外しは u。
  - Qwen4 35B-A3B は `t` 量子化、`v` 画像、`o` loop、`c` コンテキスト長を変更可能。
  - システムプロンプトは `p` で編集（複数行、Ctrl+S保存/Escキャンセル）。
- サイドカーにシステムプロンプト保存を追加:
  - `logs/gui_settings.json` の `system_prompt` を読み書き。
  - 既定は汎用プロンプト `You are a helpful assistant. Answer in the user's language.`。
    旧WPFのHIKARI-K Agent用プロンプトは削除。
  - `/api/settings/system_prompt` で取得・更新可能。`/api/status` と `/api/settings` にも含む。
  - `/v1/chat/completions` へ設定プロンプトを先頭の単一systemメッセージとして自動注入
    （クライアントのsystemメッセージは結合、空設定で無効化）。
- TUIはサイドカーを自動起動し、旧バージョンのサイドカーが残っている場合は互換性チェックで停止を促す。
  自分が起動した場合のみ終了時に管理サーバーを停止する。
- テスト: `tests/test_tui.py`・`tests/test_gui_system_prompt.py` 追加、`pytest` 26 passed。
- ドキュメント: `docs/13_GUI.md`（TUI仕様）、`docs/18_OPENAI_COMPATIBLE_API.md`、
  `docs/17_MODEL_MANAGEMENT.md`、`docs/20_QWEN4_VISION.md`、README 更新。

### TUI不具合修正・改善（2026-12-25 追記）

- **サイドカー残留プロセス修正**: 終了時の `Popen.terminate()` はWindowsのvenvランチャーのみを
  終了し実体 `hikari.gui` が残っていた（実環境で8770/8765を占有する孤児プロセスを確認）。
  終了時は `taskkill /T /F` でプロセスツリーを停止。`hikari.gui` に `--parent-pid` 監視を追加し、
  ターミナル強制終了時もサイドカーとllama-serverを自動停止する。
- **レイアウト修正**: 従来は固定サイズの右カラムで `80x24` 等ではMODEL CONFIGが潰れ、
  RESOURCES/フッターが折り返して崩れていた。端末サイズに応じたレスポンシブ配置
  （最小76x22、80x24で全パネル表示、高さに応じconfig 4段階切替、1モデル1行＋スクロール）に変更。
- **入力ブロック解消**: `/api/status`・`/api/profiles` をバックグラウンドポーリング化し、
  UIスレッドのHTTP待ちを除去。リサイズ検知・ロード中スピナーも追加。
- **ロード失敗の可視化**: サーバー異常終了時のエラーとログ末尾の原因行をフッターに表示し、
  完了時は「ロード完了」を通知。外部起動サーバーの誤ったEject成功表示も修正。
- **プロンプト編集強化**: カーソル移動（←→↑↓/Home/End/PgUp/PgDn/Delete）、カーソル反転表示、
  長文スクロールに対応。POSIX入力のCtrl+S(XOFF)・バッファ取りこぼし・例外時二重yieldも修正。
- **その他**: 定期的なプロファイル更新で選択モデルを名前で維持、未導入量子化は初期選択から回避、
  TUIの状態文言を「未ロード/ロード中/ロード済み」に統一、`pytest` 設定を `pyproject.toml` に追加。
- テスト: `tests/test_tui.py` を拡張し、全30 passed。孤児プロセス/親監視は実プロセスで検証済み。

### TUIマウス操作・スクロール対応と入力バグ修正（2026-12-25 追記2）

- **システムプロンプトに `H` / `P` が入る不具合を修正**: Windowsの `msvcrt` 版キー入力で
  矢印キーの2バイト目 (`\xe0` + `H`/`P`) を `kbhit()` のタイミング次第で取りこぼし、
  残った `H`/`P` が編集モードで文字として挿入されていた。Windowsは `ReadConsoleInputW` で
  キー/マウスを `INPUT_RECORD` として直接読む方式に変更（msvcrtフォールバックも2バイト目を
  無条件取得に修正）。
- **クリック・ホイール対応**: WindowsはコンソールモードでQuickEditを無効化し
  `ENABLE_MOUSE_INPUT` を有効化、POSIXはSGRマウスレポートを有効化。
  - モデル行クリックで選択、ダブルクリックでロード、ホイールで選択移動
  - MODEL CONFIGの量子化/画像/loop/ctxクリックで切替
  - システムプロンプト本文クリックで編集開始・クリック位置へカーソル移動、ホイールでスクロール
  - フッターのキー説明クリックで実行
- **スクロール対応**: 長いシステムプロンプトを通常表示でもホイール・`PgUp/PgDn`・`Home/End`で
  スクロールし、タイトルに表示行範囲を表示。編集中のホイールはカーソルを動かさず表示のみ移動。
- **テスト**: SGRマウス/エスケープ解析、Windows `INPUT_RECORD` 変換（矢印でH/Pを出さない）、
  クリック/ホイール/ダブルクリック/プロンプトスクロールを追加し、全34 passed。

### TUI JSONモデル管理・設定画面・API管理画面（2026-12-26）

- **モデル定義を `models.json` へ完全移行**: `profiles.py` / `model_store.py` / `tui.py` から
  モデル一覧・ダウンロード元・表示名のハードコードを削除。`src/hikari/model_registry.py` が
  `models.json`（`HIKARI_MODELS_JSON` で変更可）を読み、`PROFILES` / `CATALOG` / GUIペイロードを生成。
  Qwen4 loopエンジン用プロファイル（`scripts/qwen4_loop.py`）も `models.json` の `loop_profiles` を参照。
- **TUI機能追加**:
  - 全モデル共通: コンテキスト長をポップアップのテキスト入力で設定（`c`/クリック、範囲検証）。
  - 画像対応モデル: メイン設定・設定画面の両方で `● ON / ○ OFF` ラジオ切替（JSONへ保存）。
  - 全モデル: 量子化一覧から選択可能。未導入量子化はダウンロード確認→`/api/models/download`。
  - モデルID・表示名・HF URL・お気に入り・量子化選択をJSONへ保存（モデルID変更可）。
  - Hugging Face URLからモデル追加（`.gguf`量子化・mmprojをHF APIで自動検出、共有mmproj付きDL）。
  - 量子化の再取得（Hugging Faceから追加量子化をマージ）。
  - ローカル削除（非共有ファイル/分割シャード削除、JSONには残す）とJSON削除（ローカルは残す）を分離。
  - `models/` に残ったJSON外GGUFを local-only モデルとして検出・一覧表示・削除可能。
- **画面切替/ポップアップ**: ヘッダータブ `1 Main / 2 Models / 3 API`、`Settings` 画面、
  共通テキスト入力モーダル（カーソル/Home/End/Delete/エラー表示、クリックボタン）、確認モーダル。
  マウスホイール/クリックも各画面・モーダルに対応。
- **API機能**:
  - モデル管理API: `GET /api/models/json`, `POST /api/models/json/add|update|delete`,
    `POST /api/models/quantizations/refresh`, 既存 `download/delete` をモデルID+量子化へ拡張。
  - `POST /api/server/start` が任意モデルの量子化・画像ON/OFFを解決（mmprojをvision OFFで省略）。
  - `3 API` 画面でOpenAI互換API URL/状態/ポートを確認・変更（`/api/settings/openai_port`）、
    エンドポイント一覧を表示（スクロール対応）。
- **テスト**: `tests/test_model_registry.py` 追加、TUI設定/画面/API/JSON操作テスト追加、全39 passed。

### Qwen4 150k/20tok/s/6GB RAM 徹底調査 (2026-12-19)

- 調査レポート `docs/23_QWEN4_150K_20TPS_RESEARCH.md` を作成。Web/GitHub/HF APIで
  Qwen4 QSA sparse attention、Engramページキャッシュ、ClassLRU/適応専門家キャッシュ、
  DFlash2/MTP、KV/FAカーネル、ik_llama.cpp/Strata/qwen4-turing-lab等を調査。
- 主な知見:
  - Qwen4は10層のQSA（top-k 2048=512プール）で本来attentionは疎だが、indexer/mask処理がcontext長で重い。
    Unsloth/ik_llamaには長文QSA最適化（141Kで2.5〜3.1倍、PP+15%@128k等）の未マージ/別実装がある。
  - Engramは16行/token、4KiBページで128k時3.55GBにページ到達（mmap lazyがRSS増の主因）。
    direct PLE読み（ik_llama `-dple`/`--defer-ple`、Strata `--ple-io direct`同期）が有効。
  - 専門家キャッシュは強い偏り（10%で50%超ヒット）。ClassLRU/per-layer化で大幅改善の報告。
    Turing向けik_llama+ClassLRU構成はGTX1660S 6GB VRAMで128K 37.9〜39.3 tok/s（ただし約20GB RAM）。
  - DFlash2/MTPはGPU常駐時1.3〜1.6倍（PR#33695でcode 210→434 tok/s）。CPU/SSDオフロード時は
    受入率低下・verify batchで専門家読み増のため効果減。b13435は#33695修正を含む。
- ローカル追試:
  - **Q8_0 KV フル130k**: decode 14.78 tok/s（Q4_0 14.69とほぼ同等、VRAM+0.7GiB）。
  - **DFlash2 Q4_K_M ショート（散文1959tok）**: acceptance 37.3%、decode 18.81 tok/s（通常より低下）。
- 結論: 現行b13435の延長では20 tok/s@150k/6GBは無理。既存エンジンの組合せ
  （direct Engram + ClassLRU + QSA最適化 + DFlash2 + 最小OS/cgroup）なら可能性はあるが未実証。
  次はDFlash2フル150k、ik_llama/Strataの低RAM検証を推奨。

### 低RAMアーキテクチャ設計 (2026-12-19)

- 予算確定: **モデル＋サーバーで目標6GB・最大7GB**、**150kコンテキスト（ctx 163,840）**を目標に
  設計書 `docs/22_LOW_RAM_ARCHITECTURE.md` を改訂（初版は5〜7GB/128k目標）。
  - 150k KV Q4_0 = 約0.9GiB（ctx163,840）。プロンプト約619,000文字。
  - モデル＋サーバー目標: 通常2.5〜4GB、ピーク≤6GB、最大7GB。OS/常駐は専用最小環境で1〜1.5GB。
  - 150k・RAM≤6GBでの性能目標: decode ≥10 tok/s（できれば13〜15+）、prefill ≥250〜300 tok/s（概算）。
  - 現状: Qwen4満杯時 system 15.5〜16.0GB、RSS 7.7〜7.9GB。ロード前からOS/常駐アプリで7.6〜9.3GB。
  - 追加検証: `--no-repack`・`LLAMA_MOE_CACHE_DIRECT_IO=1 + --load-mode mmap --no-host` は
    RAM削減効果なし（DirectIO満杯: RSS 7.67GB / system 15.88GB / decode 14.89）。
  - 提案「HIKARI-LR」: 最小Linux＋cgroup/Job Object 7GB上限、モデル/Engramをmmapせず
    NVMe Direct I/Oの固定ステージング(64〜256MB)＋Engram行キャッシュ(0.5〜1GB)で処理。
    OS 1.2〜2GB＋プロセス1.5〜3GBで合計5〜6.5GBを狙う。VRAMは単体2080S 8GBに集約し、
    mmprojは画像時のみ動的ロード。128k KV Q4はVRAM。1Mは別設計。
  - フォールバック: Ornith-1.5 35B-A3B Q2_K（Engramなし）で低RAM化難易度を下げる案も併記。

### Qwen4 速度実測（Vision対応・満杯コンテキスト）(2026-12-19)

- 現行構成（mmproj-F16 + MoE cache2048MiB、ctx=131,072、b13435）で短文/約63k/満杯を実測。
  - **IQ2_XXS**: 1,958 tok: prefill 323.14 / decode 22.53 → 63,219: 673.38 / 19.90 →
    **130,449（満杯99.5%）: prefill 646.55 / decode 14.69 tok/s**（206.15秒、VRAM 7,549MiB）。
  - **Q2_K_XL**: 1,959: 298.20 / 16.95 → 63,220: 565.50 / 13.96 →
    **130,449: prefill 569.67 / decode 11.43 tok/s**（234.61秒、VRAM 7,812MiB）。
- 満杯時 RSS peak 7.67〜7.86GB、private 約10.0〜10.4GB、システムRAM 15.47〜15.95GB。
- 満杯では短文比で decode が約33〜35%低下。128kプロファイル上限を満杯にした結果であり、
  native 1Mは未計測。詳細: `docs/21_QWEN4_SPEED_VISION.md`。
- GTX1650（VRAM2GB枠）に mmproj をオフロードする検証も実施: 追加使用約1.15GBで成功し
  2080 SUPERのVRAMを約1.16GB空けられるが、満杯decodeは 14.45 tok/s（単体14.69）で
  改善せず、private memoryは約11.56GBへ増加。プロファイルは単体GPUのまま。

### Qwen4 画像入力（Vision）対応 (2026-12-19)

- `unsloth/Qwen4-35B-A3B-GGUF` の `mmproj-F16.gguf`（0.90GB, SHA256検証済み）を
  `models/qwen4-35b-a3b/mmproj/` に追加。Qwen4プロファイルで llama-server に `--mmproj` を自動付与。
- WPF GUI チャット欄に **「画像を添付」**（PNG/JPEG/WebP/GIF/BMP, 最大32MB, data URL送信）を追加。
  Qwen4 ビジョン対応モデル選択時のみ有効。Model details に `Vision: 対応` 表示。
- OpenAI互換ゲートウェイ（`/v1/chat/completions` の `image_url`）とサイドカー `/api/chat` で画像入力対応。
  body上限を64MBへ拡大。
- 実測: Qwen4 IQ2_XXS + mmproj で青画像→「A solid blue square...」応答（HTTP 200、
  画像込み7.57秒、VRAM 7,969MiB: ctx16k/cache3072）。サイドカー経由でも "Blue" 応答。
- VRAM 8GBに収めるため Qwen4 Q2/IQ2 の MoEキャッシュを 2048MiB に変更
  （ctx131072で Q2 VRAM 7,796MiB / IQ2 7,969MiB）。
- 詳細: `docs/20_QWEN4_VISION.md`。

### Ornith-1.5 35B-A3B 高速化 (2026-12-19)

- Q4_K_M / Q3_K_M を b13435 + CPU MoE + GPU MoEキャッシュで実測。
  - Q3_K_M: 最良 **15.08 tok/s**（128k設定・cache3584MiB・threads8）、16k設定 13.81 tok/s。
  - Q4_K_M: 最良 **14.64 tok/s**（16k設定・cache5120MiB）、128k設定 12.59 tok/s。
  - いずれも 18 tok/s 未達。MTP内蔵は 4.88 tok/s と悪化。
- 代替手法 **Q2_K**:
  - 16kフル入力（15,163〜15,164 tokens）: prefill 550〜578 / **decode 18.54〜18.96 tok/s**（達成）。
  - 128kフル入力（128,235 tokens）: prefill 464.11 / decode **13.10 tok/s**（未達）。
- 判断: 16k + Q2_K で目標達成。Q3/Q4のモデルファイルは削除し、Q2_K（13.09GB）のみ残した
  （P: 空き 66.43GB）。プロファイル `ornith-35b-a3b-q2` を ctx16384/cache5120 に最適化。
- 詳細: `docs/19_ORNITH35_SPEED.md`。

### OpenAI互換APIゲートウェイ (2026-12-19)

- WPF GUI に OpenAI互換ゲートウェイ（既定 `127.0.0.1:8765`、`/v1/*`）を追加。
  GUIの Settings からポート変更・即時再バインド・`logs/gui_settings.json` へ保存。
  内部llama-serverは既定8766、GUI制御APIは8770。起動引数/環境変数でも指定可能。
- `/v1/models` は未ロードでも200でローカルモデル一覧を返す。モデル未ロード時の
  推論リクエストと未ロードモデル指定は502（`code: model_not_loaded`）。
  `/v1/chat/completions` は通常JSONとSSEストリーミングに対応。
- 使い方: `docs/18_OPENAI_COMPATIBLE_API.md`、設計: `docs/13_GUI.md`。

- ポート指定対応 (2026-12-19):
  - GUI API sidecar（既定8770）と llama-server（既定8765）を指定可能に。
    `gui.ps1 -Port 8780 -LlamaPort 8766`、exe の `--gui-port`/`--port`・`--llama-port`、
    環境変数 `HIKARI_GUI_PORT`・`HIKARI_LLAMA_PORT`、`hikari.gui --port --llama-port`。
  - `serve*.ps1` に `-Port`、`measure_memory.py` に `--port`、`run_suite.py` は
    `HIKARI_LLAMA_PORT`/`HIKARI_BASE_URL` に対応。CLI クライアントは `HIKARI_BASE_URL`。
  - 詳細: `docs/13_GUI.md`。

### モデル管理・整理 (2026-12-19)

- Qwen4 の Q4_K_XL 本体（24.72GB, 64k実測用で低速）と MTP（1.09GB, 不採用）を削除し、
  共有 Engram（11.52GB）を `models/qwen4-35b-a3b/engram/` へ移動。
  `models/` 115.19GB → 89.39GB、P: 空き 37.67GB → 79.07GB。
- GUI/CLI にモデル管理を追加:
  - missing プロファイルを選択して **Download**（`hf_hub_download`、進捗バー、ディスク空き確認）
  - local プロファイルを **Delete local file**（確認ダイアログ、ロード中は不可）
  - CLI: `scripts/models.py list|download|delete`
  - 全17プロファイルに Hugging Face のダウンロード元を定義（`src/hikari/model_store.py`）。
    Qwen4 は共有 Engram を自動で一緒にDL/再利用。
  - GUI sidecar は b13435 を優先使用。Q2_K_XL/IQ2_XXS の既定 MoE キャッシュを 3072MiB に更新。
- 詳細: `docs/17_MODEL_MANAGEMENT.md`、`docs/13_GUI.md`。

### GUI v0.4 WPF (2026-12-15 追加)

- HTMLベースのGUIを廃止し、**WPF (.NET 8 / net8.0-windows)** のネイティブGUIへ移行。
- `desktop/Hikari.Desktop/` に XAML + C#。LM Studio風の3ペイン:
  - 左: モデル一覧・検索・コンテキスト選択・Load/Eject・RAM/VRAM/GPU/RSS
  - 中央: Chat / Agent（ツールログ）/ Bench
  - 右: System Prompt / Temperature / Top P / Max Tokens / モデル詳細
- `src/hikari/gui.py` は WPF が自動起動する **APIサイドカー専用**（HTML配信を削除）。
- `scripts/gui.ps1` は `dotnet build` 後に WPF exe を起動。
- 実機確認: WPFから Qwen3.5-4B 262k を Load → チャット送信
  （`Hello, I am HIKARI-K.`、12.4 tok/s）→ Eject まで動作。
- スクリーンショット: `docs/gui.png`。

### GUI v0.3 (2026-12-14、v0.4でWPFに置換)

- 初版は Python標準ライブラリのみのローカルWeb UI（`127.0.0.1:8770`）。
- 機能: モデル/コンテキスト選択、llama-server起動・停止、チャット、
  エージェントのツールログ実行、ベンチマーク閲覧、RAM/VRAM監視。
- API: `/api/status`, `/api/profiles`, `/api/server/start|stop`,
  `/api/chat`, `/api/agent/start|<id>`, `/api/benchmarks`, `/api/logs`。
- 起動: `scripts\gui.ps1`。スクリーンショット: `docs/gui.png`。
- 動作確認: Qwen3.5-4B 32k をGUIから起動→チャット→停止、エージェントの
  stepストリーミングまで実測。

### 最終的な結論

- 8GB VRAM + 262k context (Qwen3.5-4B) は **実現・実測済み**。
- Ornith 1.5 9B でも **131k context** を 8GB で実現・実測済み。
- 自律コーディングエージェントは **6/7** (Qwen3.5-4B、隠しテスト)、
  Ornith 1.5 9B の smoke では **3/3**。
- Claude Fable 5.2 の全面超越は **未達成かつこの環境では不可能**。
  理由と計算は `docs/01_FEASIBILITY.md`、最終見解は `docs/08_VERDICT.md`。


注: 8k/32k/131k/262k はすべてコールドキャッシュ (nonce 付き) の実測。
262k は 261,632 token の文書 + テンプレート/質問/出力で 261,701 token。
Q4 KV のため、モデルカードの BF16 評価とは数値が異なる。


## 4. 決定事項

- モデル: Qwen3.5-4B (Apache-2.0, 262k native, hybrid attention) と
  Ornith-1.5-9B (MIT, 131k profile, hybrid attention) の 2 プロファイル。
  ライセンス要件 (Apache/MIT) を満たす。
- 推論: llama.cpp (MIT)。GGUF Q4_K_M + KV cache 量子化 + flash attention。
- 評価データ: HumanEval (MIT), GSM8K (MIT), IFEval (Apache-2.0), MBPP (CC-BY-4.0, 評価のみ)。
- 学習は行わない (zero-from-scratch の frontier 学習は不可能)。
  代わりに、エージェント・メモリ・評価・安全性の実装に投資する。
- すべての生成物・ログ・モデルは `P:\AI Program\AI` 以下に置く。

## 5. 未解決 / リスク

- 262k prefill は 377 秒 (694 tok/s)。i3 + 2080 ではこの程度かかる。
- llama.cpp b13023 で Qwen3.5 は動作するが、`--parallel 2` と 32k プロファイルは
  不安定。評価は 16k / `--parallel 1`、長文は 262k / `--parallel 1` に固定。
- 4-bit 重み + Q4/Q8 KV のため、BF16 のモデルカード値とは比較できない。
- MBPP は 100 問の subset、HumanEval は 1 sample。誤差・分散は未評価。
- HumanEval/MBPP は公開データであり、学習汚染の可能性がある。
- 隠しテスト 7 タスクは小規模で、SWE-bench のような標準 agentic 指標ではない。
- サンドボックスはセキュリティ境界ではない (事故防止用)。

## 6. Qwen4 IQ2_XXS loop1 ctx131072 Vision 高速化（2026-12-28）

- 対象: Qwen4 35B-A3B IQ2_XXS、loop1、ctx131072、Vision ON。
- 採用: GPU1 mmproj（`--device CUDA0,CUDA1 --split-mode none --main-gpu 0
  --mmproj-offload --mmproj-device CUDA1`）+ cache4608 + batch4096 + ubatch2048 +
  layer-major env + ロード後1回トリム（緊急時のみ10000MB超・30秒クールダウン）+
  汎用14プロンプト×64トークン自動ウォームアップ。
- 実測（サイドカー経由TUIテスト行列、5プロンプト、max96/64）:
  - run3: 平均64.28 / 最低58.42 / 最高68.91 tok/s、load 48.08秒
  - run4: 平均62.59 / 最低57.43 / 最高67.79 tok/s、load 49.19秒
  - 65+ tok/sは最高値（`text_en`: run3 68.91 / run4 67.79）のみ。5プロンプト平均は64.28 / 62.59で
    65未満（画像プロンプト最高はrun3 `image_shapes` 64.94 / run4 `image_shapes` 64.67）。
- 知見: RSS 5000MB超の連続EmptyWorkingSetは推論中のホットページを追い出し、
  同一設定でも平均50〜58 tok/s程度まで低下した。ロード後1回に限定すると62〜64 tok/s台で安定。
- ローカル実測のみ。Web検索は使用していない。品質ベンチは未再実行。
- 詳細: `docs/36_QWEN4_IQ2_LOOP1_50TPS.md`、JSON:
  `results/tui_test_iq2_loop1_131072_vision_2026-12-28_run3/` /
  `results/tui_test_iq2_loop1_131072_vision_2026-12-28_run4/`。

## 7. ローカルチューニング自動探索・手動プロファイル（2026-12-29）

- バックアップ: Gitタグ `backup/pre-tuning-20261229`、ZIP
  `backups/hikari-pre-tuning-20261229-103556.zip`、PC構成スナップショット
  `backups/pre_tuning_20261229_qwen4_iq2_loop1_vision_ctx131072.json`。
- 方針: PC固有最適値をコードへハードコードしない。自動探索は明示操作からのみ実行。
  結果はローカル gitignored `tuning.json`（`HIKARI_TUNING_JSON` で変更可）へ原子的保存 + `.bak`。
  解決順は `manual → ハードウェア/成果物指紋一致 auto → ポータブル基準値`。
  manual は別HWでも警告付きで適用。auto は同一HW・同一モデル/エンジン成果物・完全一致 ctx のみ適用。
- 実装:
  - `src/hikari/tuning.py` — ストア、キー/検証、指紋、解決、回帰防止付き auto 保存、リセット、候補生成。
  - `src/hikari/tuner.py` — プリセット（Qwen4 IQ2_XXS loop1 Vision ON/OFF、IQ1_S loop3 text-only、
    Qwen3.5 4B Q4_K_M ctx262144）、プリフライト、隔離ポート実行、Stage1 1パス→ファイナリスト2パス、
    quick 8候補/3ファイナリスト、full 36/28候補・4ファイナリスト、OOMスキップ、キャンセル、
    `logs/tuning/last_run.json`。
  - `src/hikari/launch.py` — Qwen4/標準モデルの共通起動引数・env・ポータブル基準値・ターゲット。
  - `scripts/qwen4_loop.py` — 解決順（明示フラグ > manual > auto > 基準値）と CLI 上書きを統一。
  - `src/hikari/gui.py` — `/api/tuning`, `/api/tuning/status|start|cancel|manual|reset`、
    `ServerManager.start` の標準/Qwen4 チューニング解決、ロード中停止確認。
  - `scripts/tune.py` — CLI（`list`/`show`/`start`/`manual`/`reset`/`last`/`status`/`cancel`、`--api`、`--json`）。
  - `src/hikari/tui.py` — `4 Tuning` 画面、`[手動]/[自動]/[基準]/[明示]`、2ペイン+詳細スクロール、
    確認モーダル、手動 JSON エディタ（Ctrl+S）、完了/中止/失敗通知、実行中ファストポーリング。
- PC固有値の移設: 2026-12-28 の Qwen4 IQ2_XXS loop1 ctx131072 Vision ON 設定（cache4608/batch4096/
  ubatch2048/threads8、GPU1 mmproj、layer-major env、after_load trim7500、warmup14×64）を
  `models.json`/コードからローカル `tuning.json` の manual プロファイルへ移設。
  `tuning.json` は 2390 bytes、SHA-256 `972E7B68F08298E5FFF647096255404D059E466BD920F1DAC1AD40E94D6AA55C`。
  スナップショットとの起動引数・env・warmup一致をテストで固定。
- ポータブル基準値: Qwen4 text cache3584/threads4/ubatch4096、vision_short cache1792/threads4、
  vision_long cache3584（IQ1_S loop2 は4096）/threads8/CPU mmproj/trim continuous5000/warmup off、
  kv_resident8192、env QSA+GATHER。標準は batch512/ubatch128/threads4。
- 不具合修正（テストで発見）:
  - `SnapshotPoller` が `threading.Thread._stop` を `Event` で上書きし、終了/join時に
    `TypeError: 'Event' object is not callable` → `_stop_event` に改名。
  - Tuning 実行中の高速更新が `fast_tuning` を条件に含み1秒クランプが効かなかった → 条件から除外。
- 検証: `pytest -q` → **123 passed**。内訳は `test_tuning.py` 27、`test_tuner.py` 23、
  `test_tune_cli.py` 10、`test_gui_tuning.py` 13、`test_tui.py` 20 ほか。
  テスト後も `tuning.json` の SHA-256 は不変。ローカル実測・ローカルソースのみで、Web検索は使用していない。
- 未検証: 実モデルをロードした状態での自動探索ジョブ通し実行（稼働中の TUI/サイドカーを止めないため）。
  新コードの反映には TUI/サイドカーの再起動が必要。このPCの既存速度は manual プロファイルで維持。
- 詳細: `docs/37_TUNING.md`。

## 8. Main `n` チューニングダイアログ + light/medium/full + ctx・量子化探索（2026-12-29）

- バックアップ: Gitタグ `backup/pre-n-tuning-20261229`（`4517704`、push済み）。
- 背景: `4 Tuning` タブは用途が分かりにくいとの要望。Main から `n` で選択中モデルを
  チューニングする導線へ変更。
- TUI:
  - ヘッダーを `1 Main` / `2 Models` / `3 API` の3タブにし、`4 Tuning` タブ・キー `4`・
    旧 Tuning 2ペイン画面・手動 JSON エディタを削除。
  - Main で `n`（または Main の `チューニング [n]: ...` 行 / フッターの `チューニング` クリック）で
    「モデルをチューニング」ダイアログを表示。対象は選択中モデルの現在の quant/loop/Vision/ctx。
  - ダイアログで `light` / `medium` / `full`（既定 medium）と
    `ctx・量子化も探索（速度優先で最適な組み合わせを探索）` のON/OFFを選択。
    `1/2/3`・`←→↑↓`・`v`/`t`/Space・Enter・Esc/`n`、マウスクリック対応。
  - ロード中モデルは停止確認。実行中に `n` を押すと中止確認。ヘッダーは
    `Tuning… <level> <done>/<total>` を表示。完了通知は通常の速度に加え、ctx・量子化探索時は
    `最適: <quant> / ctx<N>` を表示。
  - 手動プロファイルの編集・削除は CLI / API / `tuning.json` 直接編集のみ（バックエンドは維持）。
- バックエンド:
  - `tuner.start_tuning` に mode `light` / `medium` / `quick` / `full`（quick は medium 互換）と
    `search_variants: bool` を追加。light=4候補/2ファイナリスト、medium/quick=8/3、full=36(Qwen4)/28(標準)/4。
  - `search_variants=True` では選択中モデルの量子化一覧 × ctx 候補（現在 ctx 先頭、light 2 /
    medium 3 / full 4 種類。ctx_max/131072/65536/32768 から選択）を生成し、loop/Vision は固定。
    各バリアントの候補をラウンドロビンで合計上限までスクリーニングし、全体上位を
    2パスで再計測。勝者の auto プロファイルのみ保存し、job に `best_key` / `best_target` /
    `variants` / 候補ごとの `target_key` を記録。利用不可バリアントは警告付きでスキップ。
  - `gui.start_tuning_request` が `search_variants`（別名 `find_ctx_quant`）を転送。
  - `scripts/tune.py start --mode light|medium|full`、`--search-variants`（別名 `--find-ctx-quant`）、
    結果に `best target:` 行を追加。
- テスト: `pytest -q` → **126 passed**。TUI ダイアログ/マウス/80x24/確認/中止/エラー/完了通知、
  light/medium/full 上限、バリアント探索の分散・スキップ・勝者保存・CLI/API 転送を追加。
  `tuning.json` の SHA-256 は不変。
- 注意: ctx・量子化探索は速度優先（小さい ctx が勝ちやすい）。長文が必要ならオフで現 ctx を固定。
  実モデルでのバリアント探索通し実行は未実施。ローカルソース・テストのみで Web検索は未使用。
- 詳細: `docs/37_TUNING.md`。

## 9. Main `n` チューニング選択メニュー + 新規追加（2026-12-29）

- 要望: 「nで、チューニングを選択、そこで、新規追加できるようにして」（選択は実行するとき、
  新規追加はチューニング対象）。
- TUI:
  - Main の `n`（/ Main のチューニング行 / フッターの `チューニング`）で
    「チューニングを選択」メニューを表示。選択中モデルの現在設定（`[選択中]`）、プリセット、
    `custom_targets`（`[カスタム]`）、保存済みプロファイル対象を一覧化（`[手動]/[自動]/[基準]`）。
    末尾に `＋ 新規追加（選択中モデルから作成）`。
  - メニューは `↑↓` 選択、`Enter` で対象の実行オプション（light/medium/full + ctx・量子化探索）へ、
    `a`/`+`/新規追加行クリックで新規追加フォーム、`Esc`/`q`/`n` キャンセル。行クリック対応。
  - 新規追加フォーム: 選択中モデルをベースに `量子化`（利用可能な量子化）、`loop`（Qwen4のみ 1/2/3）、
    `画像`（Vision対応時のみ ON/OFF）、`ctx`（コンテキスト候補）を `↑↓`/`←→`/クリックで変更。
    Enter または `追加してチューニング` クリックで `POST /api/tuning/target/add` → 保存後そのまま
    実行オプションへ。失敗時はフォーム内にエラー表示して留まる。Esc で選択メニューへ戻る。
- バックエンド:
  - `tuning.json` に `custom_targets`（キー付き辞書）を追加。`_normalize_store` で検証・警告付きで
    読み込み、`save_store` で非空時のみ保存。`add_custom_target` / `list_custom_targets` /
    `remove_custom_target` を追加。
  - `GET /api/tuning` に `custom_targets` と対応エントリ（解決設定・警告）を含め、
    `POST /api/tuning/target/add` / `POST /api/tuning/target/remove` を追加。
- テスト: `pytest -q` → **131 passed**。カスタム対象の保存/正規化/削除、API/HTTP、TUI の
  選択メニュー・新規追加フォーム（量子化/loop/Vision/ctx、マウス、80x24、エラー、標準モデル）を追加。
  `models.json` と `tuning.json` は変更なし（ハッシュ確認済み。テスト中に `models.json` の
  `selected_quant` が変わっていたのを検出したため HEAD から復元し、全テスト後に不変を確認）。
- 注意: 新規追加のモデルは Main で選択中のモデル固定。実モデルでの通し実行は未実施。
  ローカルソース・テストのみで Web検索は未使用。
- 詳細: `docs/37_TUNING.md`。

## 10. チューニング選択はモデルロード時・新規作成はチューニング開始＋名前付け（2026-12-29）

- ユーザー確認により前項（セクション9）の「n で対象選択メニュー + 新規追加」は意図とずれていたため撤回。
  正しい仕様: **チューニングの選択はモデルロード時**、**新規作成はチューニング開始**、
  **保存するチューニングに名前を付けられる**。
- TUI:
  - Main の `n`（/ チューニング行 / フッター）で「新規チューニング作成」の名前入力モーダルを表示
    （既定値は対象モデルのタイトル、空名・80文字超はエラー）。Enter で実行オプション
    （light/medium/full + ctx・量子化探索）へ進み、開始時に `name` を送信。
  - 完了通知は `自動チューニング完了「<name>」...`。結果は `named_tunings` に名前付き保存。
  - モデルロード（Main の Enter / ダブルクリック / ロード）時、選択中モデルに名前付きチューニングが
    あれば「モデルをロード」選択モーダルを表示: `現在の設定でロード` / 各名前付きチューニング
    （名前・量子化・ctx・decode 指標）/ `＋ 新規作成（チューニング開始）`。
    名前付きを選ぶと target の量子化/loop/Vision/ctx を Main 設定へ反映し、`tuning_name` 付きで
    `/api/server/start` を呼ぶ。無いモデルは従来どおり直接ロード。
  - 前項の custom_targets 選択メニュー・新規追加フォームは削除。
- バックエンド:
  - `tuning.json` に `named_tunings`（リスト。`name`/`model_id`/`target`/`config`/`metrics`/`mode`/
    `job_id`/`created_at`/`hardware_fingerprint`）を追加。同一 `model_id`+`name` は上書き。
    `save_named_tuning` / `list_named_tunings` / `get_named_tuning` / `remove_named_tuning`。
  - `tuner.start_tuning(..., name=...)` が完了時に `save_named_tuning` を実行し、job に
    `name` / `named_saved` / `named_tuning` / `named_error` を記録。
  - `GET /api/tuning` に `named_tunings`、`POST /api/tuning/start` に `name` を追加。
  - `POST /api/server/start` の `tuning_name` を受け、`ServerManager.start` が Qwen4/標準の両方で
    保存済み target + config を `config_override` で明示適用（`tuning_source="named"`、options に
    `tuning_name`）。見つからない場合は `named tuning not found: <name>`。
  - `scripts/tune.py start --name NAME` を追加。
- テスト: `pytest -q` → **133 passed**。名前付き保存/正規化/上書き/削除、tuner の named 保存
  （通常・バリアント探索勝者）、GUI 転送・Qwen4/標準の named 起動（スナップショット引数一致含む）、
  TUI の名前入力検証・ロード時選択モーダル（キー/クリック/80x24/現在設定/名前付き/新規作成）を追加。
  `models.json`・`tuning.json` は不変（ハッシュ確認済み）。
- 注意: 実モデルでの通し実行は未実施。ローカルソース・テストのみで Web検索は未使用。
- 詳細: `docs/37_TUNING.md`。

## 12. Qwen4 IQ2_XXS Vision 131k 省メモリ（システムRAM 8GB以下, 2026-12-31）

- 目的: Qwen4 35B-A3B IQ2_XXS loop1 ctx131072 Vision ON で Windows システムRAM使用量を8GB以下に。
  高速decodeプロファイルは残し、両方をモデルロード時の名前付きチューニングから選択可能にする。
- 名前付きチューニング（ローカル `tuning.json`、gitignoredに2件保存。manualは維持）:
  - **高速decode**: 既存の高速設定（cache4608、GPU1 mmproj、layer-major env、after_load trim7500、
    warmup14×64）。v1再計測 decode平均63.75 (57.65–67.04)、load 51.2s、システムRAMピーク約15.66GB。
  - **省メモリ8GB**: 高速設定 + `LLAMA_MOE_CACHE_MATERIALIZE=0` / `LLAMA_MOE_CACHE_DEVICE=0`、
    `trim.mode=continuous` / `above_mb=500`、`warmup.enabled=false`。
    実測: システムRAMピーク **7.35GB**（ロード中7.02 / テスト中7.35、計測前5.21GB、空き最小9.53GB）、
    プロセスRSSピーク0.79GB、decode平均32.28（min22.37 / max44.18）、prefill平均32.09、
    load 12.6s、VRAM 7621/2192MiB。
- 知見: システムRAM削減の主因は `LLAMA_MOE_CACHE_MATERIALIZE=0` + `LLAMA_MOE_CACHE_DEVICE=0`
  （ロード後システムused 約14→6.7GB、RSS 8.1→1.5GB、private 19.7→12.5GB）。連続トリム閾値は
  500/750/1000MBでピーク7.35/7.51/7.78GB、1500MBで約7.96GB、2000MBで8.5GB超。500MBを採用。
  `--load-mode mmap/dio`、`--no-host`、`--no-repack`、`DIRECT_IO=1`、batch/ubatch縮小、CPU mmproj化は
  省メモリ化に効果なし/不採用。
- 実装: `launch.qwen4_server_args` が `tuning_config.extra_args` / `extra_args` を引数末尾に追加。
  名前付きチューニングは既存の `ServerManager.start(tuning_name=...)` 経由でロード可能
  （TUIのモデルロード選択に「高速decode」「省メモリ8GB」が並ぶ）。
- テスト: `pytest -q` → **135 passed**（名前付き省メモリ設定のenv/trim/warmup/VRAM/args、extra_argsを追加）。
- 詳細: `docs/38_QWEN4_MEMORY_EFFICIENT_8GB.md`。ローカル実測のみ、Web検索は未使用。

## 13. Qwen4 単一GPU 8GB VRAM 検証（64k / 128k、System RAM 無制限 / 8GB以下, 2026-12-31）

- 目的: GTX 1650 を使わず RTX 2080 SUPER 8GB（GPU0、display込み）だけで、Qwen4 35B-A3B
  IQ2_XXS loop1 Vision ON の ctx65536 / ctx131072 を **GPU0 ピーク ≤8,192 MiB** で動かし、
  System RAM 無制限 / ≤8.00GB の2条件で速度とメモリを計測する。
- 環境: `nvidia-smi -L` は RTX 2080 SUPER のみ（GTX 1650 は非表示・未使用）、display が GPU0 に接続し
  ベースライン約800MiB、RAM 16.88GB、i3-12100F、Windows 10 Pro 22H2。全構成で
  `CUDA_VISIBLE_DEVICES=0` / `device=CUDA0` / mmproj は CPU または CUDA0。
- 最終4プロファイル（3回反復、計測は `scripts/single_gpu_bench.py`、5プロンプト）:
  - **8GBVRAM_64k_高速**（無制限）: CPU mmproj, cache4096, b4096/u2048, t8, layer_major + fast env,
    trim off, warmup off。decode 平均 **65.86**（中央値65.94、3回65.59–66.06、プロンプト別61.11–69.21）、
    load 20.13s、GPU0 ピーク **7,819 MiB**、System RAM ピーク16.08GB、RSS 11.40GB。
  - **8GBVRAM_64k_省メモリ8GB**（≤8GB）: CUDA0 mmproj, cache2816, b4096/u2048, t8, layer_major + fast env +
    `LLAMA_MOE_CACHE_MATERIALIZE=0` / `LLAMA_MOE_CACHE_DEVICE=0`, continuous trim 500MB, warmup off。
    decode 平均 **30.99**（中央値33.31、3回25.88–33.77）、load 7.85s、GPU0 **7,621 MiB**、
    System RAM **5.84GB**、RSS 1.05GB。
  - **8GBVRAM_131k_高速**（無制限）: 64k高速と同じ設定で ctx131072。
    decode 平均 **64.64**（中央値64.75、3回64.35–64.83、プロンプト別59.84–67.83）、
    load 19.79s、GPU0 **7,907 MiB**（余裕285MiB）、System RAM 16.19GB、RSS 11.39GB。
  - **8GBVRAM_131k_省メモリ8GB**（≤8GB）: 64k省メモリと同じ設定で ctx131072。
    decode 平均 **29.24**（中央値30.10、3回25.08–32.54）、load 9.51s、GPU0 **7,815 MiB**、
    System RAM **6.22GB**、RSS 1.05GB。
- 知見:
  - baseline（ubatch4096）は decode 42.70/43.49 と遅く、`ubatch=2048` + layer_major/fast env で
    64–65 tok/s に向上。CPU mmproj の cache4096 が8GB VRAM内の decode 上限
    （cache4352は VRAM内だが 64k で decode 53.66 に低下）。threads4 は画像 prefill が遅い。
  - GPU0 mmproj（cache2816）は RAM無制限では decode 61.65/60.41 とやや低いが、
    prefill 約280/270 tok/s・5プロンプト合計約10.3/10.6秒（CPU mmproj は約40.6/40.7秒）と
    画像処理が大幅に速い。decode 最大化を優先し、最終「高速」は CPU mmproj を採用。
  - System RAM ≤8GB は memory env 2種 + continuous trim 500MB が有効。閾値500/750/1000MBの
    System RAM ピークは 64k 5.72/6.25/6.34GB、131k 6.22/6.68/6.91GB で500MBを採用。
    GPU0 mmproj + trim500 は CPU mmproj より低RAM・短時間。warmup ON は decode 38.27/35.54 に
    上がるが load 56.11/67.81s となり、最終は warmup OFF。
  - warmup OFF の RAM 節約モードは初回プロンプトがコールドリードで遅い回があり、64k 25.88、
    131k 25.08 の低い実行を含む（2回目以降は32–34 tok/s台）。初回から安定させたい場合は
    warmup ON が選べる（RAM ピーク 5.97/6.64GB、GPU0 7,641/7,829MiB）。
- 保存: ローカル `tuning.json` に上記4件を `named_tunings` へ追加（既存 manual・高速decode・
  省メモリ8GBは維持。既存2件は GTX1650 前提のため現環境では新4件を選ぶ）。
  保存後 SHA-256 `A8B4B7DE4D92601EFDFF0EBABD1EF810030EB77251881A6D1127B1379086A134`。
- 成果物: `docs/39_QWEN4_SINGLE_GPU_8GB_VRAM.md`、`results/single_gpu_8gb_20261231/summary.json`、
  同 `raw/` 46件、`scripts/single_gpu_bench.py`。ローカル実測のみ、Web検索は未使用。

## 14. Qwen4 単一GPU 8GB 131k Vision ON 高速decode（平均80/最低70挑戦, 2027-01-01）

- 目的: RTX 2080 SUPER 8GB（GPU0、display込み、GTX 1650 未使用）で Qwen4 35B-A3B loop1
  Vision ON ctx131072 の5プロンプト decode 平均 80 tok/s（最低70）を目指す。
- 環境: 前節と同じ。計測は `scripts/single_gpu_bench.py`（1プロセス・1サーバー、5プロンプト、
  temperature 0、thinking無効、`ServerManager.start(tuning_name=...)`）。ログ・ソースはローカルのみ。
- 主な結果（3回反復、生データ `results/single_gpu_8gb_20270101/raw/`）:
  - **IQ1S_131k_DFlash80**（IQ1_S、kv_resident=0, cache3584, b2048/u1024, CPU mmproj,
    layer_major+fast env, DFlash2 n2 p0.40 nub8 ngl all, draft KV q8_0,
    `LLAMA_DFLASH2_HEAD_VIEW=1` / `LLAMA_DFLASH2_CONV_FUSE=1` /
    `LLAMA_DFLASH2_ADAPT_SKIP=1` / `ADAPT_MIN_ACC=1.0` / `ADAPT_DWELL=4`）:
    decode 平均 **87.24**（中央値87.55、3回86.20–87.96、プロンプト別平均 en68.70 / jp73.02 /
    code109.04 / shapes101.52 / screenshot83.91）、load 17.95s、GPU0 ピーク **7,952 MiB**
    （モデル増分7,345MiB）、System RAM 13.87GB、RSS 9.76GB、MoE hit 92.67%、draft受理73.33%。
  - **IQ1S_131k_高速安定**（IQ1_S、kv_resident=0, cache4352, b4096/u2048, fast env, DFlashなし）:
    decode 平均 **74.72**（中央値74.43、3回74.16–75.56、プロンプト別 71.07–77.61）、
    load 17.21s、GPU0 ピーク **7,948 MiB**（増分7,341–7,405MiB）、System RAM 14.37GB、RSS 9.94GB。
    全プロンプトで70 tok/s超。
  - **8GBVRAM_131k_DFlash**（IQ2_XXS、cache4096, b4096/u2048, kv_resident=8192, CPU mmproj,
    DFlash2 n3 p0.30 nub8 ngl all, `HEAD_VIEW=1` / `CONV_FUSE=1`、アダプティブなし）:
    decode 平均 **70.67**（中央値71.15、3回67.34–73.53、プロンプト別平均 en60.45 / jp58.53 /
    code88.81 / shapes85.50 / screenshot60.07）、load 21.24s、GPU0 ピーク **7,963 MiB**
    （増分7,349–7,367MiB）、System RAM 16.66GB、RSS 11.86GB、MoE hit 90.42%、draft受理53.94%。
    VRAM余裕が小さく実行間の振れが大きい（67–74 tok/s）。
  - 参考: IQ2_XXS DFlashなし baseline 平均 **61.45**（2回、60.40–62.49）、GPU0 7,685–7,708 MiB。
- 知見:
  - `--kv-resident 0` で pinned host KV（約560MiB）を無くすと、IQ1_S は host expert 総量
    7,056MiB 全40レイヤを CUDA device lookup 用に登録でき、cache3584〜4352 でも収まる。
    IQ2_XXS は host expert 8,880MiB が pinned 上限（実測約7.2–7.3GB）を超えるため32/40レイヤ止まり。
  - DFlash2 は `HEAD_VIEW=1` + `CONV_FUSE=1` + draft KV q8_0 でドラフトが大幅に軽くなり、
    acceptance が高い code / image_shapes / screenshot で大きく伸びる（IQ1_S hybrid で 100超）。
    文章プロンプトは投機が外れやすく、投機のままだと 55–62 tok/s に落ちる。
  - エンジンへ `patches/qwen4-dflash2-adaptive-skip.patch` を追加（`common/speculative.cpp`）:
    `--spec-draft-adaptive` を n_max=2 でも有効化し、直近 dwell ラウンドの平均受理数が
    `LLAMA_DFLASH2_ADAPT_MIN_ACC` 未満なら `n=0` でドラフト自体を停止する。IQ1_S では文章を
    baseline 近く（en68.7/jp73.0）へ戻しつつ code/shapes/screenshot の利得を維持し、平均87を達成。
    IQ2_XXS では本文の loss が残り、アダプティブ版は 67–69 tok/s 台で非アダプティブ版に劣った。
  - VRAM は 7,950 MiB 前後が崖で、計算バッファのフォールバックにより decode が 26–46 tok/s に
    落ちることがある（IQ2_XXS DFlash で観測）。IQ1_S hybrid は余裕を増やすため cache3328 でも
    1回平均 85.01 tok/s（増分7,103MiB、ピーク7,710MiB）を確認。
  - CUDA 13.5.79 ツールキット（PyPI の nvidia-cuda-nvcc/nvvm/runtime/cccl/cublas/nvml-dev 等）+
    VS18 で `llama-server.exe` を再ビルド（sm_75、127,770,112 bytes）。再ビルド前後で IQ1_S baseline は
    72.63→72.61 tok/s と同等。
- 保存: `tuning.json` に `IQ1S_131k_高速安定`, `IQ1S_131k_DFlash80`, `8GBVRAM_131k_DFlash` を
  named_tunings へ追加（既存6件維持）。DFlash ドラフトは
  `models/qwen4-35b-a3b/mtp/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`（240,357,440 bytes、
  SHA-256 `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`）が必要。
- 成果物: `docs/40_QWEN4_SINGLE_GPU_80TPS.md`、`patches/qwen4-dflash2-adaptive-skip.patch`、
  `scripts/build_qwen4_loop.ps1`（追加パッチ適用）、`results/single_gpu_8gb_20270101/summary.json`・
  `raw/` 11件、再ビルド済み `vendor/llama-qwen4-loop/llama-server.exe`（旧版は
  `llama-server.exe.before_80tps` と `backups/before_80tps_*` に保存）。ローカル実測のみ、Web検索は未使用。

## 15. Qwen4 ??GPU 8GB UD-IQ4_XS 131k Vision ON ???50 tok/s ??, 2027-01-02?
- ??: RTX 2080 SUPER 8GB?GPU0?display????RAM 16.88GB?GTX 1650 ???? Qwen4 35B-A3B
  UD-IQ4_XS loop1 Vision ON ctx131072 ?5????? decode ?? 50 tok/s ?????IQ4_XS ?????????????
- ?????: ????? `scripts/single_gpu_bench.py`?ServerManager ??????????5??????
  temperature 0?thinking ???`--free-mem`?0.05?0.2s ??? GPU/RAM/RSS/??????????
  ?????????????????Web???????
- ???: `models/qwen4-35b-a3b/UD-IQ4_XS/...-00001-of-00002.gguf`?20,516,282,464 bytes?
  SHA-256 `9ac1d6d207656af457571f7acd96896f0af1a71c40cd14ea1c99d2c1d2bd1832`??
  shard2 ? Engram `per_layer_token_embd.weight` ??????? Engram ????? SHA-256 ??
  ?419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4?`--ple` ???????????
- expert ??: 16,640 MiB?40 layers ? 256 experts ? top-8?gate/up IQ4_XS + down Q4_K?1 expert 1.624 MiB??
  dense ?2.33GiB?RAM 16.88GB ?? VRAM 8GB ????????
- ????: `patches/qwen4-moe-cache-iq4xs-partial-materialize.patch` ????`src/llama-moe-cache.cpp`??
  - `LLAMA_MOE_CACHE_MATERIALIZE_MB` / `..._RESERVE_MB` / `..._ORDER`: mmap ? host expert ?
    pageable RAM ???????????RAM-1536MiB ???????????????????
  - `LLAMA_MOE_CACHE_MATERIALIZE_PIN_MB`: ??? CUDA pinned host buffer ?????7168MiB?????
    7424MiB????????pageable?????????
  - `LLAMA_MOE_CACHE_LRU=1`: ?LRU victim????CRF???LRU?????
  - `LLAMA_MOE_CACHE_TIME=1` ????????? seed ???????
  - `scripts/build_qwen4_loop.ps1` ??????`vendor/llama-qwen4-loop/llama-server.exe` ???????
- ?????????3????????????????cache 4224, b2048/u1024, kv_resident 8192?:
  - materialize ?? 16.68 ? pageable 4096 20.67 ? 6144 22.99 ? 8192 25.10 tok/s?
    pageable 9216 ? RAM ??? 22.98 ????direct I/O ???mmap?? 10.4/6.9 ????
  - ?LRU???? 87.07?88.00%?r43 base2 16,269.4MB ? lru 15,486.5MB ? order 13,801.6MB??
    ????????20???? materialize ???0,1,2,3,4,5,8,12,13,14,18,22,23,25,26,29,35,36,38,39??
    direct I/O ??11%??
  - pinned 5632MiB ?? upload tok1 5.119?4.392s??14%??26.76 tok/s?r44??
  - materialize 9216MiB + pinned 6144MiB ????? 30.53?31.42 tok/s?r45/46??
  - DFlash2 (IQ4, c3712, n3 p0.3 nub8, q8 draft KV) ???12.59 tok/s?????+25?30%?????r33??
  - CPU share?Hadamard-folded expert?CPU?????????????????? CPU 20?25 CPU?/req ?
    ????????r43/r45?????????????
  - VRAM cache 4352MiB ? 5?????1? 24.84?4224?27.76????????7,960MiB??
- ????????: ?????????? `IQ4XS_131k_???`?`tuning.json`?:
  cache_mib 4224, batch 2048, ubatch 1024, threads 8, device CUDA0, mmproj_device CPU, layer_major true,
  kv_resident 8192, env = fast env + `LLAMA_MOE_CACHE_LRU=1` + `LLAMA_MOE_CACHE_MATERIALIZE_MB=9216`
  + `_PIN_MB=6144` + `_ORDER=0,1,2,3,4,5,8,12,13,14,18,22,23,25,26,29,35,36,38,39`?
- ??3??5????? full?`results/single_gpu_8gb_20270102/raw/`?:
  - decode ?? **25.53 / 26.44 / 26.52 ? ?? 26.16???? 26.44 tok/s**?50????
  - ????????: text_en 30.63 / text_jp 35.64 / text_code 25.80 / image_shapes 27.14 /
    image_screenshot 11.60????????? 30.69?
  - GPU0 ????? 7,945 MiB?3? 7,937?7,945?8,192???display????
    System RAM ??? 16.88GB?RSS ??? 11.65GB?load ?? 21.97s?MoE hit 85.61%?
  - ???????pm8192 pageable, ClassLRU, ???????????? 1? 20.98 tok/s
    ?text 26.11 / image 13.27?screenshot 4.40?GPU 7,937 MiB??
  - ????????? screenshot 19.96 ??? 27.76 tok/s ????screenshot ????? 3.9?21.6 tok/s ?
    ????????????prefill?CPU mmproj ?60???? upload ? 0.4?1.0?1.2ms/layer ???
    ??pinned 7072MiB????????/??/read????????? docs/41 ?6?
- 50 tok/s ?????????: ???????????? 68.28 tok/s?14.7ms/token??
  VRAM????? 4,224MiB?expert?25%?? hit 85.6%?1?????40 expert???????
  upload ???direct I/O ?1.7GB/s + RAM H2D 6?12GB/s?? 12?24ms/token ????
  ??26?39ms/token?25?38 tok/s??????????50 tok/s?20ms???????????4??1?
  ?????????RAM 16.88GB/VRAM 8GB?????? expert 16.64GB ????????????
- ???: `patches/qwen4-moe-cache-iq4xs-partial-materialize.patch`?SHA-256
  30496BE4EC42E48262BE43C41EC6A89E827D77BDF1A4F8BF5FF6B47F477991CC??
  `docs/41_QWEN4_SINGLE_GPU_IQ4_XS.md`?`results/single_gpu_8gb_20270102/summary.json`?`raw/`?
  `tuning.json`?`models.json`?`scripts/single_gpu_bench.py`????????????
  `scripts/build_qwen4_loop.ps1`?`patches/README.md`??????????Web???????


## 16. Qwen4 ??GPU 8GB UD-IQ2_XXS 131k Vision ON DFlash2 ???????? ??88/??75/??100?2027-01-02?
- ??: RTX 2080 SUPER 8GB?GPU0?display????RAM 16.88GB?GTX 1650 ????Qwen4 35B-A3B UD-IQ2_XXS loop1 Vision ON ctx131072?
- ????????: 5??????text_en/jp/code max96 + image_shapes/screenshot max64?temp 0?thinking???? decode ?3??????88?????75?????100???? **??**?
- ???? `IQ2XXS_131k_DFlash2_Q4KS`: cache 4480MiB, batch 1024, ubatch 512, kv_resident 8192, layer_major, DFlash2 n_max=2 p_min=0.40 n_ubatch=8, ???? `dflash-Qwen4-35B-A3B-Q4_K_S.gguf`?233,861,184 bytes, SHA-256 9b5785789f19ab5fb33f12704f0ebe3bc064df4a3b8d336d6c830808949f9881?Q4_K_M ?? `llama-quantize --allow-requantize Q4_K_S` ????+ fast env?HEAD_VIEW/CONV_FUSE ?????????????????3????????
- ??????????????1??: ?? **83.78 tok/s**?text_en 68.17 / text_jp 71.40 / text_code 98.16 / image_shapes 108.44 / image_screenshot 72.71??? 68.17??? 108.44?GPU0??? 7,933 MiB?8,192????MoE hit 92.10%??????? 73.12%?load 20.16s?prefill 98.02?
- ???????3??????????????GPU??????????? 64.60 / 69.86 / 73.83 ? ?? 69.43 tok/s???49.15???100.44?7,943 MiB????????????? 83.78?64.60 ?????decode 1???? +?8ms?prefill???????
- ??????????: ????? Q4_K_M ????? forward ? 9.16ms/round?Q6_K ??????????? Q4_K_S 1.44ms?text3??? 61.33?79.41?+29%????????? Q4_K_M 1.50ms / Q4_K_S 1.40ms ????79.15 vs 79.41??Q3_K_M ? jp ???????Q2_K ????Q5_K_S ? Q6_K ??? 9.11ms ?????
- n ?????Q4_K_S?: n2 83.78?en68.17/jp71.40/code98.16/shapes108.44/screenshot72.71??adaptive(start4/floor2/dwell2/min_acc1.4) 76.94?n4 76.22?code 115.25 ?? en55.95/jp63.43/shapes94.04/screenshot52.45??n4 ? code ???????prose/shapes/screenshot ????
- p_min?n2, text?: 0.40 ?? 78.02?0.50 73.53?0.60 71.82?0.75 69.45?0.90 67.45?n3 73.65?score-based adaptive 72.43?73.46?promote ? 62.51?65.93?
- ??????: cache 4608/4800?52.28/32.35 ?????CPU expert pool cpu_share 0.25/0.35?72.18/73.91??kv_resident 0/16384/32768?76.12?78.00?ctrl 78.02??in-graph rot bypass + pinned materialize?WDDM?????6.5?7.2GiB?CUDA host buffer ? device-mapped ???? fill unsupported?group0 ????????
- ??: VRAM 8GB ? MoE cache 4480MiB ????16/40?? host lookup???1???????8.6ms?host lookup ???MoE miss H2D?delta-net rollback ?????88? +4.2???75? text_en +6.8?+10%?????
- ???: `docs/42_QWEN4_SINGLE_GPU_IQ2_XXS.md`?`results/single_gpu_8gb_20270102_iq2xxs/summary.json`?`raw/` 41 JSON?`tuning.json` named_tuning `IQ2XXS_131k_DFlash2_Q4KS`?`vendor/llama-qwen4-loop/llama-server.exe` ??????????????
- ???????????????????????**Web???????????**?HF??URL?????????


## 17. TUI ??????????????????????????2027-01-02?
- TUI ??????????????????????? `model_id` ????????target ?????loop?Vision?ctx ???? Main ???????????????????????????`src/hikari/tui.py` ? `_named_tunings_for` / ?? `_named_tuning_matches_target`???: IQ1_S ???? IQ2_XXS ??????????????????????????????????????
- ???: `tests/test_tui.py` ???????????????????????????????? target ???????dev 136 passed / public 125 passed???????: `docs/37_TUNING.md`?README?dev/public?README_JP??
