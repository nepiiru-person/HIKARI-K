# HIKARI-K

**Created by Nepiiru**

**8GB VRAM で 最大262,144 token を扱う、ローカル完結のコーディングエージェント。**

*HIKARI = 光。手元のGPUに、長い文脈と自律性を。*

**Repository:** https://github.com/nepiiru-person/HIKARI-K

HIKARI-K は、Apache-2.0 / MIT のオープンウェイトモデルを切り替えて使う、
長文メモリ・ツール実行・自己検証・ベンチマークをまとめたローカル AI システムです。
このリポジトリは、その構築・実測・限界の記録を含みます。

## 名前の由来

**HIKARI-K** = HIKARI（光） + K（262,144 token）。手元の小さなGPUに、長い文脈と自律性を灯す。
**262K edition** = このプロジェクトが最初に到達した、8GB VRAMでの262,144 token。
モデル名ではなく「8GBでどこまで行けるか」という実験の名前です。

> **8GB で本物の 262k コンテキストを動かすこと**、**自律エージェントとして
> 実測すること**、**限界を定量化すること** を達成します。詳細は `docs/01_FEASIBILITY.md`。

## 作ったもの / 作っていないもの

**作ったもの**

- 262,144 token を 8GB VRAM で扱う推論構成 (ハイブリッド attention、Q4 KV、flash attention)
- ワークスペース封じ込め・コマンド許可リスト・タイムアウト付きの自律コーディングエージェント
- 262k 超のための HIMA (BM25 + 近傍展開の階層メモリ、retrieval)
- Needle / HumanEval / MBPP / GSM8K / 自作 agentic 7 タスクの再現可能な評価
- WPFデスクトップGUIを廃止し、**TUI**（`src/hikari/tui.py`、モデルロード・RAM/VRAM表示・システムプロンプト管理）へ移行（チャットUIは廃止）
- ライセンス台帳、環境ハッシュ、試行錯誤の記録

**作っていないもの**

- 基盤モデルの重み。**学習は一切行っていません。** 重みは Qwen3.5-4B (Apache-2.0) です。
- 262k を超える *attention*。HIMA は retrieval であり、full attention ではありません。


## 構成

| 層 | 内容 |
|---|---|
| モデル | Qwen3.5-4B (Apache-2.0, 262k) / Ornith-1.5-9B (MIT, 163k profile) |
| 推論 | llama.cpp (MIT), GGUF Q4_K_M, KV 量子化, flash attention |
| エージェント | `src/hikari/agent.py` — 計画 → ツール → テスト → 修正 の自律ループ |
| 長文メモリ | `src/hikari/memory.py` — HIMA (階層要約 + ハイブリッド検索) で 262k 超にも対応 |
| 評価 | HumanEval (MIT), MBPP (CC-BY-4.0, 評価のみ), GSM8K (MIT), Needle |
| 安全 | ワークスペース外アクセス禁止、コマンド許可リスト、タイムアウト |

## モデルプロファイル

| プロファイル | モデル | ライセンス | context | 実測RAM / VRAM |
|---|---|---|---:|---:|
| `qwen35-4b` | Qwen3.5-4B Q4_K_M | Apache-2.0 | 262,144 | 1.28 GB / 7.32 GB |
| `ornith-15-9b` | Ornith-1.5-9B Q4_K_M | MIT | 163,840 | 1.33 GB / 7.91 GB |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B Q4_K_M | Apache-2.0 | 131,072 | **不可**（必要 38.1GB / 予算 11GB） |
| `qwen4-35b-a3b-q3` | Qwen4-35B-A3B Q3_K_M | Apache-2.0 | 131,072 | **不可**（必要 31.1GB / 予算 11GB） |

Ornith 1.5 9B は 9B dense・Qwen3.5 ハイブリッド（24 GDN + 8 full attention）。
131k で 126,980 tokens を実測済み。起動は `scripts\serve_ornith.ps1`、
ベンチマークは `HIKARI_PROFILE=ornith-15-9b` で切り替えます。詳細は
`docs/10_MODELS.md`。

### Ornith 9B のコンテキスト特性（実測）

| Context | 入力 tokens | Prefill | Decode | VRAM | ホストRSS | 判定 |
|---:|---:|---:|---:|---:|---:|---|
| 131k | 130,630 | 803.8 tok/s | 29.5 tok/s | 7,728 MiB | 1.21 GB | 快適 |
| **163k** | **161,971** | **706 tok/s** | **30.3 tok/s** | **7,907 MiB** | **1.33 GB** | **8GBの実用最大** |
| 262k / all-GPU | — | — | — | >8,192 MiB | — | OOM（重み5.78 + KV2.42GB） |
| 262k / auto-fit | 28,082（部分） | 296 tok/s | 12.5 tok/s | 6,950 MiB | 4.01 GB | 起動可・低速 |

**163k は 30 tok/s で実用。262k は全層GPUでは載らず、auto-fitでも 8〜10 tok/s 程度**（15+ は不可）。  
**4GBシステムRAM制約でも 163k は RSS 1.33GB で成立**します（VRAMは7.91GBでギリギリ）。

### コンテキスト容量調査 (2026-12-18)

8GB VRAM / システムRAM 6GB / SSD無制限での **Qwen4-35B-A3B (Q2/Q3/Q4)** と
**Ternary Bonsai 2.5 27B** の最大コンテキストを、GGUFヘッダの実サイズとKV式から算出。
Qwen4 は Q2で約93万、Q3/Q4で約87万token（最適化で1M）、BonsaiはQ4 KVでnative上限の
262,144 token。詳細は `docs/14_QWEN4_BONSAI_CONTEXT.md`。

### マルチモデル検証 (2026-12-13)

| モデル | 実測点 | decode | 判定 |
|---|---|---:|---|
| Qwen3.8-27B (Q3) | 28k | 1.64 t/s | 131k/10+ 不可 |
| Gemma4-12B (Q4) | 32k / 64k / 131k | 20.2 / 13.45 / 4.41 t/s | 262k/25+ 不可 |
| Gemma4-26B-A4B (Q4) | 30k | 22.28 t/s | 131k/15+ 不可（prefill崩壊） |
| Ornith-1.5-35B-A3B (Q4) | 3.4k | prefill 13.8 t/s | 163k/15+ 不可（中止） |
| Phi-4-mini (Q4) | 13k / 119k | 26.7 / 6.37 t/s | 13kのみ |
| DeepSeek-R1-8B (Q4) | 28k | 7.65 t/s | 131k 不可 |

`docs/12_MULTI_MODEL_TESTS.md` に全測定と必要ハードを記載。**4GBシステムRAM固定ならすべて不可**（最小のPhi-4-miniでもRSS 4.3GB）。

**Qwen4-35B-A3B (Q4/Q3) は 8GB VRAM + 4GB RAM では動きません。** Q4は約35.5GB、
Q3は約28.5GBの重みが必要で、131k KVを足すと38GB/31GB必要です。プロファイルと
起動前チェックは実装済みですが、この環境では起動を拒否します。詳細と必要ハードは
`docs/11_QWEN4_FEASIBILITY.md`。

## クイックスタート

```powershell
# 1. 依存 (venv は作成済み)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. モデルと llama.cpp は vendor/ models/ に配置済み (scripts/bootstrap.ps1 参照)
#    モデルの一覧・追加DL・削除は GUI の Download / Delete か:
.\.venv\Scripts\python.exe scripts\models.py list
.\.venv\Scripts\python.exe scripts\models.py download <profile>
.\.venv\Scripts\python.exe scripts\models.py delete <profile> --yes

# 3. サーバ起動 (262k context)
powershell -File scripts\serve.ps1

# Ornith 1.5 9B は 163k context（8GBの実用最大、30 tok/s、VRAM 7.91GB）
powershell -File scripts\serve_ornith.ps1

# Looped-Qwen4 v2.2 ネイティブWindowsエンジン（150k）
# IQ2_XXS loop3 decode 23.84 tok/s / IQ1_S loop2 decode 33.33 tok/s（詳細 docs/28, 32, 34）
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1
# 画像入力を有効にする場合（GUIは *-loop-vision プロファイルを選択。ctx<65536とctx>=65536で自動切替）
# 150k＋画像: IQ2 loop3 decode 15.49 tok/s / IQ1 loop2 decode 31.32 tok/s（詳細 docs/33, 34）
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -Vision      # 短〜中コンテキスト向け
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1 -Vision      # 短〜中コンテキスト向け
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -VisionLong  # 150k長文＋画像向け
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1 -VisionLong  # 150k長文＋画像向け
powershell -ExecutionPolicy Bypass -File scripts\stop_qwen4_loop.ps1

# 4. 動作確認
.\.venv\Scripts\python.exe -m hikari.cli ask "Write a Python function that reverses a string."

# 5. ベンチマーク (262k は needle、能力評価は 16k サーバを自動起動)
.\.venv\Scripts\python.exe -m hikari.bench.needle --lengths 262144 --out needle
.\.venv\Scripts\python.exe scripts\run_suite.py humaneval --limit 0 --workers 1
```

## TUI (terminal UI)

```powershell
# TUI起動
# 既定: OpenAI互換API 8765 / 内部llama-server 8766 / TUI制御API 8770
powershell -ExecutionPolicy Bypass -File scripts\tui.ps1
powershell -ExecutionPolicy Bypass -File scripts\tui.ps1 -Port 8780 -OpenAiPort 8775 -LlamaPort 8767
# 旧エントリポイントはTUIのエイリアス
powershell -ExecutionPolicy Bypass -File scripts\gui.ps1

# 単体サーバーのポート変更（既定 8765）
powershell -File scripts\serve.ps1 -Port 8767
# クライアント側は HIKARI_BASE_URL か HIKARI_LLAMA_PORT で接続先を指定
$env:HIKARI_BASE_URL = "http://127.0.0.1:8765"
```

**HIKARI-K TUI** は Python + `rich` のターミナルダッシュボードです（旧WPF GUIは廃止）。
チャットUIは搭載せず、次の機能に絞っています。

- **モデルロード**: 一覧から `↑↓` またはクリックで選択し `Enter` / ダブルクリックでロード、
  `u` で取り外し。ロード完了・失敗（原因ログ付き）をフッターに表示。
- **モデル管理（`models.json` ベース）**: モデル定義はプロジェクト直下の `models.json` が唯一の情報源で、
  Pythonにモデル一覧をハードコードしません。`2 Models` 画面でHugging Face URLからモデル追加、
  お気に入り、ローカルファイル削除（JSONは残す）、JSONから削除（ローカルは残す）が可能。
  ローカルDL済み・お気に入り・JSONにあるモデルのみ表示し、JSON外のローカルGGUFも検出して表示します。
- **モデル設定（`s` / `Settings` 画面）**:
  - 全モデル共通でコンテキスト長をテキスト入力（`c` または項目クリック）
  - 画像対応モデルは `● ON / ○ OFF` のラジオでVision切替
  - 全モデルで量子化を選択可能。未導入の量子化はダウンロード確認後に取得
  - モデルID・表示名・HF URL・お気に入りを編集してJSONへ保存
  - Qwen4はloop回数（1/2/3）と動作モードも設定可能
- **RAM / VRAM / RSS表示**: 既存のシステムモニタをライブ表示。ポーリングはバックグラウンド実行で
  キー入力が固まりません。
- **システムプロンプト**: `p` またはパネルクリックで編集（カーソル移動・スクロール・Delete・
  Home/End対応）、`/v1/chat/completions` に自動注入（空で無効化）。ホイール・`PgUp/PgDn` で
  通常表示もスクロール可能。既定は汎用プロンプトで、HIKARI-K Agent用プロンプトは使用しません。
- **API画面（`3 API`）**: OpenAI互換APIのURL・稼働状態・ポートを確認し、ポートをテキスト入力で
  即時変更（`POST /api/settings/openai_port`）。モデル管理APIの一覧も表示。
- **チューニング（Main で `n`）**: `n`（または Main のチューニング行クリック）で
  「新規チューニング作成」を開始。名前を入力し、`light` / `medium` / `full` の3段階と
  `ctx・量子化も探索（速度優先）` のON/OFFを選択して実行（`1`/`2`/`3`・矢印・`v`・Enter・マウス）。
  完了結果は名前付きチューニングとして `tuning.json` の `named_tunings` に保存され、
  **モデルロード時**に「現在の設定 / 保存済みの名前付きチューニング / ＋ 新規作成」から選択できる
  （名前付きチューニングは現在の量子化・loop・Vision・ctx と互換なものだけ表示）。
  開始後はヘッダーが `Tuning…`（進捗付き）になり、完了時に名前・最適な量子化/ctx・速度を通知。
  実行中の `n` は中止確認。旧 `4 Tuning` タブは廃止。探索結果と手動設定はローカルの
  `tuning.json`（gitignored）へ保存され、自動プロファイルは同じハードウェア・
  モデル/エンジン成果物・完全一致 ctx のときだけ自動適用されます。
  PC固有の最適値はコードにハードコードしません。
  CLI は `scripts/tune.py`（`list`/`show`/`start`/`manual`/`reset`/`status`/`cancel`/`last`）。
  詳細は `docs/37_TUNING.md`。
- **マウス操作**: クリック・ホイール・ダブルクリックに対応（WindowsはRaw Console Input、
  POSIXはSGRマウス）。フッターのキー説明もクリックで実行可能。
- `80x24` 以上の端末にレスポンシブ対応。常設タブ（`1 Main` / `2 Models` / `3 API`）と
  ポップアップ（テキスト入力・確認・ロード時チューニング選択・実行オプション）で画面を切り替えます。
- 終了時はサイドカーをプロセスツリーごと停止し、強制終了時もサイドカー側の親プロセス監視で
  残留プロセスを防ぎます。

**OpenAI互換API**: `http://127.0.0.1:8765/v1` に外部クライアントから接続可能。
`/v1/models` は未ロードでも一覧を返し、モデル未ロード時の推論リクエストは **502** を返します。
**Qwen4は画像入力対応**（APIの `image_url` data URL。TUIでは `v` でVisionを有効化）。
使い方の詳細は `docs/13_GUI.md`・`docs/18_OPENAI_COMPATIBLE_API.md`・`docs/20_QWEN4_VISION.md`、モデル管理は `docs/17_MODEL_MANAGEMENT.md`。

構成:
- `models.json` — モデル定義・Hugging Face URL・量子化・お気に入り・コンテキスト/画像設定
- `src/hikari/model_registry.py` — `models.json` の読み書き、Hugging Face量子化検出、モデルCRUD
- `src/hikari/tui.py` — TUI本体（rich、モデル管理/設定/API画面、チューニングダイアログ、ポップアップ、マウス対応）
- `src/hikari/gui.py` — TUIが自動起動するローカルAPIサイドカー＋OpenAI互換ゲートウェイ
- `src/hikari/tuning.py` / `src/hikari/tuner.py` / `src/hikari/launch.py` — ローカルチューニング
  （`tuning.json` 解決、候補生成、隔離実行、共通起動設定）
- `scripts/tune.py` — チューニングCLI。`scripts/tui.ps1` — TUI起動（`scripts/gui.ps1` は互換エイリアス）
- `tuning.json` — ローカル専用のチューニング保存先（gitignored、`HIKARI_TUNING_JSON` で変更可）

### ローカルチューニング（任意）

```powershell
# 対象・適用中プロファイルの確認
.\.venv\Scripts\python.exe scripts\tune.py list
.\.venv\Scripts\python.exe scripts\tune.py show --preset 1

# 自動探索（明示実行のみ。モデルロード中は停止確認。level: light/medium/full）
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode light
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode medium
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode full

# 最適な ctx・量子化も探索（速度優先）。--name で名前付き保存しモデルロード時に選択可能
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode medium --search-variants --name "My Fast Tune"

# 手動プロファイル保存/削除
.\.venv\Scripts\python.exe scripts\tune.py manual --preset 1 --set cache_mib=4608 --set ubatch=2048
.\.venv\Scripts\python.exe scripts\tune.py reset --preset 1 --which manual
```

- 探索は明示操作（TUI Main の `n` / CLI `start` / `/api/tuning/start`）からのみ開始し、
  結果はローカル `tuning.json` に保存します。レベルは `light` / `medium` / `full`。
  `ctx・量子化も探索` を選ぶと量子化と ctx の候補も比較し、最適な組み合わせを通知します。
  TUI では名前を付けて `named_tunings` に保存し、モデルロード時に選択します（CLI は `--name`）。
  ロード時の候補は現在の Main 設定（量子化/loop/Vision/ctx）と互換な target のものだけに絞られます。
- 自動適用はハードウェア指紋・モデル/エンジン成果物指紋・ctx の完全一致が条件です。
- 手動設定は自動より優先し、別ハードウェアでも警告付きで適用します。
- ポータブルの基準値はコード内にあり、他PCでも同じ既定で起動できます。
- 詳細は `docs/37_TUNING.md`。

詳細は `docs/13_GUI.md`。

## 実測結果

| 項目 | 結果 |
|---|---:|
| Needle 262,144 ctx | **exact match** (261,701 prompt tokens, peak 7,361 MiB) |
| HumanEval (164) | **125/164 = 76.2%** |
| MBPP (100) | **57/100 = 57.0%** |
| GSM8K (100) | **94/100 = 94.0%** |
| Agentic repo repair (7) | **6/7 = 85.7%** (hidden tests, avg 16.4 steps) |
| HIMA 1.14M (retrieval) | **exact** (6.55s, 5.2GB peak) |
| Ornith9B 163k | **30.3 tok/s**, 161,971 tokens, 7.91GB VRAM |
| Ornith9B 262k (auto) | 12.5 tok/s at 28k入力、推定8〜10（15+不可） |
| Ornith 35B-A3B Q2_K 16k | **18.96 tok/s** (warm, 15,164 tokens, VRAM 7.81GB)。128kは13.10 tok/s |
| Ornith 35B-A3B Q3/Q4 | 15.08 / 14.64 tok/s（18未達、モデルファイル削除） |
| Qwen4 IQ2_XXS 130k満杯 | **14.69 tok/s**（prefill 646.55、VRAM 7.55GB、Vision mmproj込み） |
| Qwen4 Q2_K_XL 130k満杯 | **11.43 tok/s**（prefill 569.67、VRAM 7.81GB、Vision mmproj込み） |
| **Qwen4 Looped loop3 IQ2_XXS 150k** | **23.84 tok/s**（prefill 437.62、VRAM 7,919MiB、RSS peak 4.86GB、cache3584+kvres8192+GATHER） |
| **Qwen4 Looped loop2 IQ1_S 150k** | **33.33 tok/s**（prefill 725.32、VRAM 7,269MiB、RSS peak 4.95GB、cache3584+kvres8192+GATHER） |
| **Qwen4 Looped loop2 IQ1_S Vision 150k** | **31.32 tok/s**（prefill 712.97、VRAM 7,785MiB、RSS peak 4.99GB、CPU mmproj+cache4096+GATHER） |
| Qwen4 IQ2_XXS loopなし Vision 150k | **26.73 tok/s**（prefill 924.14、VRAM 7,841MiB、cache4608+batch8192+GATHER、最適化後。初期21.93） |
| **Qwen4 IQ2_XXS loop1 Vision ON 131k** | **5プロンプト平均 64.28 / 62.59 tok/s**（run3/run4、最高 68.91 / 67.79、最低 58.42 / 57.43、load 48〜49秒）。**65+ tok/s は最高値（text_en）のみで、平均は65未満** |
| Qwen4 loop3 IQ2_XXS ベンチ | HumanEval **149/164 (90.9%)**、MMLU **96/114 (84.2%)**、MBPP 15/20、GSM8K 10/10 |
| Qwen4 loop3 IQ1_S ベンチ | HumanEval **144/164 (87.8%)**、MMLU **88/114 (77.2%)**、MBPP 14/20、GSM8K 10/10 |

`results/` に全 JSON、`docs/04_RESULTS.md` に詳細があります。
Qwen4 IQ2_XXS loop1 Vision ON 131k の詳細（5プロンプト構成・採用設定・注意点）は
`docs/36_QWEN4_IQ2_LOOP1_50TPS.md` を参照。65+ tok/s は text_en の最高値であり、平均は65未満です。
これらは 4-bit 重み・greedy・1 sample の実測であり、frontier の複合スコアとは
直接比較できません。**Claude Fable 5.2 の全面超越は未達成**です
(`docs/08_VERDICT.md`)。

## メモリ使用量（長文時）

| 構成 | システムRAM (RSS) | VRAM |
|---|---:|---:|
| Qwen3.5-4B / 262k | **1.28 GB** | **7.32 GB / 8 GB** |
| Ornith9B / 163k | **1.33 GB** | **7.91 GB / 8 GB** |
| Ornith9B / 262k (auto-fit) | 4.01 GB | 6.95 GB |

Qwen3.5-4B の 262k は、260,166 tokens を 374.5秒で prefill（デスクトップ込みのシステム使用 8.27GB）。
`mmap` では 3.43GB でしたが、`--load-mode none` で **1.28GB** に削減しました。
計測方法と生データは `docs/09_MEMORY.md`。

## ライセンス

- 本リポジトリのコード: MIT (`LICENSE`)
- モデル重み: Qwen3.5-4B (Apache-2.0), Ornith-1.5-9B (MIT)
- 評価データ: 各データセットのライセンスに従う (`docs/03_LICENSES.md`)
- 学習は行っていないため、学習データのライセンス問題は発生しない

## 更新履歴

- **2027-01-02**: 単一GPU 8GB（RTX 2080 SUPER、display込み）Qwen4 35B-A3B UD-IQ2_XXS loop1 Vision ON ctx131k で
  DFlash2 高速化を検証。ドラフトを Q4_K_S に再量子化（`dflash-Qwen4-35B-A3B-Q4_K_S.gguf`、233,861,184 bytes）し
  `IQ2XXS_131k_DFlash2_Q4KS`（cache 4480, b1024/u512, kv_resident 8192, n2 p0.40, Q4_K_S draft）でクリーン時
  **フル5プロンプト平均83.78 tok/s**（text_en 68.17 / text_jp 71.40 / text_code 98.16 / image_shapes 108.44 /
  image_screenshot 72.71、最低68.17・最大108.44、GPU0ピーク7,933 MiB）。目標（平均88/最低75/最大100）は未達。
  劣化状態では Q4_K_M ドラフトの forward が 9.1ms→Q4_K_S で 1.4ms になり text 平均 +29%。最終3回反復は
  リモートデスクトップGPU負荷下で平均69.43 tok/s（64.60/69.86/73.83、7,943 MiB）。
  詳細 `docs/42_QWEN4_SINGLE_GPU_IQ2_XXS.md`、集計 `results/single_gpu_8gb_20270102_iq2xxs/summary.json`。
- **2027-01-02**: 単一GPU 8GB（RTX 2080 SUPER、display込み）Qwen4 35B-A3B UD-IQ4_XS（131k Vision ON）で
  5プロンプト平均50 tok/sを目標に検証。`IQ4XS_131k_最適化`（cache 4224, b2048/u1024, materialize 9216MiB
  中6144MiB pinned, 純LRU, ミス上位レイヤ優先materialize, direct I/O）で **平均26.16 tok/s**
  （中央値26.44、3回25.53–26.52、テキストのみ30.69、GPU0ピーク7,945 MiB、RAMピーク16.88GB、
  MoE hit 85.61%）。50 tok/sは未達（アップロード無し下限68.3 tok/s、アップロード約12〜24ms/token、
  expert 16.64GBがRAM/VRAMに収まらないため）。エンジンに
  `patches/qwen4-moe-cache-iq4xs-partial-materialize.patch` を追加し `scripts/build_qwen4_loop.ps1` で適用。
  詳細 `docs/41_QWEN4_SINGLE_GPU_IQ4_XS.md`、集計 `results/single_gpu_8gb_20270102/summary.json`。
- **2027-01-01**: 単一GPU 8GB（RTX 2080 SUPER、display込み）Qwen4 35B-A3B loop1 Vision ON ctx131072 の
  高速decode検証。`IQ1S_131k_DFlash80`（IQ1_S、kv_resident=0, cache3584, b2048/u1024, DFlash2 n2 p0.40 nub8,
  HEAD_VIEW/CONV_FUSE/ADAPT_SKIP）+ 再ビルドエンジンで **平均87.24 tok/s**（3回 86.20–87.96、GPU0ピーク7,952 MiB）。
  `IQ1S_131k_高速安定`（DFlashなし）平均74.72 tok/s（全プロンプト70超）、
  `8GBVRAM_131k_DFlash`（IQ2_XXS、DFlash2 n3 p0.30 nub8, HEAD_VIEW/CONV_FUSE）平均70.67 tok/s（67.34–73.53,
  7,963 MiB）。IQ2_XXS DFlashなし平均61.45 tok/s。エンジンに
  `patches/qwen4-dflash2-adaptive-skip.patch`（受理数が低いリクエストでドラフトを n=0 停止）を追加、
  `scripts/build_qwen4_loop.ps1` で適用。詳細 `docs/40_QWEN4_SINGLE_GPU_80TPS.md`。
- **2026-12-31**: GTX 1650 を使わない単一GPU（RTX 2080 SUPER 8GB、display込み）で Qwen4 35B-A3B
  IQ2_XXS loop1 Vision ON の ctx64k / 128k を検証。GPU0 ピーク ≤8,192 MiB と
  System RAM 無制限 / ≤8.00GB の4プロファイルを名前付きチューニングに追加：
  `8GBVRAM_64k_高速`（65.86 tok/s, 7,819 MiB）、`8GBVRAM_64k_省メモリ8GB`（中央値33.31 tok/s, 5.84GB, 7,621 MiB）、
  `8GBVRAM_131k_高速`（64.64 tok/s, 7,907 MiB）、`8GBVRAM_131k_省メモリ8GB`（中央値30.10 tok/s, 6.22GB, 7,815 MiB）。
  GPU1 不使用、既存の manual / `高速decode` / `省メモリ8GB` は維持。詳細 `docs/39_QWEN4_SINGLE_GPU_8GB_VRAM.md`。
- **2026-12-31**: Qwen4 35B-A3B IQ2_XXS loop1 Vision 131k の**省メモリプロファイル**を追加。
  `LLAMA_MOE_CACHE_MATERIALIZE=0` + `LLAMA_MOE_CACHE_DEVICE=0` + 500MB連続Working Setトリム +
  ウォームアップ無効で、システムRAMピーク **7.35GB**（8GB以下）、decode平均32.28 tok/s、load 12.6s。
  既存の高速decode設定は名前付きチューニング「高速decode」、省メモリ版は「省メモリ8GB」として
  ローカル `tuning.json` に保存し、モデルロード時に選択可能。`launch.qwen4_server_args` は
  `extra_args` に対応。pytest 135 passed。詳細 `docs/38_QWEN4_MEMORY_EFFICIENT_8GB.md`。
- **2026-12-29**: チューニングを「新規作成はチューニング開始・選択はモデルロード時」に整理。
  Main の `n` で名前入力 → 実行オプション（light/medium/full + ctx・量子化探索）→ チューニング開始。
  完了結果は `tuning.json` の `named_tunings` に名前付き保存し、モデルロード時に
  「現在の設定 / 名前付きチューニング / ＋ 新規作成」から選択可能。選択時は `/api/server/start` に
  `tuning_name` を渡し、`ServerManager.start` が保存済み target + config を明示適用
  （`tuning_source="named"`）。`/api/tuning` に `named_tunings`、`/api/tuning/start` に `name`、
  CLI `--name` を追加。pytest 133 passed。詳細 `docs/37_TUNING.md`。
- **2026-12-29**: チューニングUIを刷新。旧 `4 Tuning` タブを廃止し、**Main で `n`** を押すと
  選択中モデルのダイアログが開くようにした。`light` / `medium` / `full` の3段階と
  `ctx・量子化も探索（速度優先）` を選択可能。バックエンドに light/medium モードと
  ctx×量子化バリアント探索（Qwen4 は IQ2_XXS/IQ1_S、ctx 候補をモード別に比較し勝者の auto を保存、
  job に `best_target` を記録）を追加。CLI `--search-variants`/`--find-ctx-quant`、API
  `search_variants` 対応。pytest 126 passed。詳細 `docs/37_TUNING.md`。
- **2026-12-29**: ローカルチューニング（自動探索 + 手動プロファイル）を追加。`tuning.json`
  （gitignored、原子的保存と `.bak`）へ `manual`/`auto` を分離保存し、解決順を
  `manual → 指紋一致する auto → ポータブル基準値` に統一。自動探索は TUI / `scripts/tune.py` /
  `/api/tuning*` から明示実行し、ハードウェア対応候補を隔離ポートで計測（light/medium/full、スクリーニング→
  ファイナリスト再計測、OOMスキップ、回帰防止、キャンセル、`logs/tuning/last_run.json`）。
  Qwen4 IQ2_XXS loop1 Vision ON の従来PC固有値はコードからローカル manual プロファイルへ移設し、
  ポータブル基準値は全PC共通の保守値にした。`SnapshotPoller` の `_stop` 衝突と実行中の過剰ポーリングも修正。
  pytest 123 passed。詳細 `docs/37_TUNING.md`。
- **2026-12-26**: TUIを **`models.json` ベースのモデル管理**へ拡張。Pythonのモデルハードコードを廃止し、
  `src/hikari/model_registry.py` がJSONから実行プロファイル/ダウンロードカタログを生成。
  全モデル共通のコンテキスト長テキスト入力、画像対応モデルのON/OFFラジオ、全モデルの量子化選択と
  必要時ダウンロード、Hugging Face URLからのモデル追加、モデルID/表示名変更、お気に入り、
  ローカル削除（JSONは保持）/JSON削除（ローカルは保持）、ローカル検出モデルに対応。
  設定増加に対応するため `2 Models` / `Settings` / `3 API` の画面切替とポップアップ（入力・確認）を追加し、
  モデル管理API（`/api/models/json/*`, `/api/models/quantizations/refresh`）とAPIポート設定画面を実装。
  詳細 `docs/13_GUI.md`・`docs/17_MODEL_MANAGEMENT.md`。
- **2026-12-25**: デスクトップWPF GUIを廃止し、**TUI**（`src/hikari/tui.py`）へ移行。チャット・エージェント・ベンチUIを削除し、モデルロード、RAM/VRAM使用量表示、システムプロンプト管理に集約。システムプロンプトは `logs/gui_settings.json` に保存し、`/v1/chat/completions` に自動注入（既定は汎用プロンプト、旧HIKARI-K Agentプロンプトは廃止）。`scripts/tui.ps1` 追加、`scripts/gui.ps1` は互換エイリアス化。詳細 `docs/13_GUI.md`。
- **2026-12-23**: Qwen4 IQ1_Sを**loop2**（エンジンヘルプでrecommended）に変更し、150kでテキスト **33.33 tok/s** / 画像 **31.32 tok/s**（30 tok/s超）を達成。IQ1 Vision長文のMoEキャッシュを4096MiBへ増量。IQ2はloop3のまま。詳細 `docs/34_QWEN4_IQ1_30TPS.md`。
- **2026-12-23**: 重複プロファイルを統合。Ornith 9Bの131k/163kを `ornith-15-9b`（163k）に統一、旧Qwen4プレーンプロファイル2件はGUI非表示（ベンチ再現用に保持）、画像の短コンテキスト用/150k用を `*-loop-vision` 1つ（ctx<65536/>=65536で自動切替）に統合。
- **2026-12-22**: Looped-Qwen4 画像入力（Vision）を高速化。Visionに `GGML_CUDA_KV_RESIDENT_GATHER=1` を適用し、短〜中用 `*-loop-vision` と150k長文用 `*-loop-vision-150k`（CPU mmproj + cache3584）を追加。150k＋画像で IQ2_XXS decode 15.49 tok/s、IQ1_S decode 24.28 tok/s。詳細 `docs/33_QWEN4_LOOP_VISION_SPEED.md`。
- **2026-12-22**: Looped-Qwen4 loop3 150kを追加高速化。`GGML_CUDA_KV_RESIDENT_GATHER=1` + cache3584/kv-resident8192で IQ2_XXS **decode 23.84 tok/s**（prefill 437.62）、IQ1_S **decode 29.41 tok/s**（prefill 566.35）。詳細 `docs/32_QWEN4_LOOP3_KV_GATHER.md`。
- **2026-12-22**: Looped-Qwen4 loop3 に画像入力（Vision）項目を追加。GUIプロファイル `qwen4-35b-a3b-iq2-xxs-loop-vision` / `qwen4-35b-a3b-iq1s-loop-vision`、CLI `-Vision` / `--vision`。VRAM確保のため cache1792 + kv-resident8192 に自動切替。`docs/gui.png` の画像説明を両モデルで確認。詳細 `docs/31_QWEN4_LOOP_VISION.md`。
- **2026-12-22**: Looped-Qwen4 loop3 の150k速度チューニング。IQ2_XXS **18.91 tok/s**（prefill 410.74、cache3584+kvres8192）、IQ1_S **25.41 tok/s**（prefill 530.30、cache2304）。既定ランチャー・GUIプロファイル更新。詳細 `docs/30_QWEN4_LOOP3_SPEED_TUNING.md`。
- **2026-12-20**: Looped-Qwen4 loop3 のベンチマーク実測。IQ2_XXS: HumanEval 149/164 (90.9%)・MMLU 96/114 (84.2%)・MBPP 15/20・GSM8K 10/10。IQ1_S: HumanEval 144/164 (87.8%)・MMLU 88/114 (77.2%)・MBPP 14/20・GSM8K 10/10。詳細 `docs/29_QWEN4_LOOP3_BENCHMARKS.md`。
- **2026-12-20**: Looped-Qwen4 v2.2 ネイティブWindowsエンジンを構築。Unsloth mix `b13171-mix-ed41b12` + loop patch、loop3 150kで IQ2_XXS **16.49 tok/s** / IQ1_S **23.46 tok/s**、RSSピーク4.84/4.99GB、VRAM 7.81/7.61GB。GUIプロファイル・起動スクリプト・ビルドスクリプト追加。詳細 `docs/28_QWEN4_LOOPED_NATIVE_ARCH.md`。
- **2026-12-19**: Qwen4 実行速度実測（Vision対応・ctx131,072満杯130,449 tokens）: IQ2_XXS 14.69 tok/s / Q2_K_XL 11.43 tok/s。詳細 `docs/21_QWEN4_SPEED_VISION.md`。
- **2026-12-19**: Qwen4 画像入力（Vision）対応。mmproj-F16 追加、WPF「画像を添付」、OpenAI互換 `image_url` 対応。詳細 `docs/20_QWEN4_VISION.md`。
- **2026-12-19**: OpenAI互換APIゲートウェイ（既定 `:8765`、`/v1/models`、`/v1/chat/completions`、SSE、未ロード時502）、GUI設定画面でのポート変更・保存。詳細 `docs/18_OPENAI_COMPATIBLE_API.md`。
- **2026-12-15**: **v0.4.0 WPF GUI**。HTMLベースのGUIを廃止し、WPF (.NET 8) のLM Studio風ネイティブUIへ移行。左: モデル一覧/検索/コンテキスト/Load・Eject、中央: チャット/エージェント/ベンチマーク、右: System Prompt/Temperature/Top P/Max Tokens。PythonはAPIサイドカーのみ。
- **2026-12-14**: **v0.3.0 GUI 追加**（初版はWeb UI、v0.4.0でWPFに置換）。スクリーンショット `docs/gui.png`。
- **2026-12-14**: プロジェクト名を **HIKARI-K**（262K edition）に正式化。Ornith 9B の 131k / 163k / 262k 特性、マルチモデル検証（Qwen3.8-27B, Gemma4 12B/26B-A4B, Phi-4-mini, DeepSeek-R1-8B）を追記。
- 2026-12-13: Ornith 1.5 9B / 131k、Qwen4 Q4/Q3 の事前判定、メモリ最適化。
