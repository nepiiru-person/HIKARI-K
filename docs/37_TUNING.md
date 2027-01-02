# ローカルチューニング（自動探索 + 手動プロファイル）

作成: 2026-12-29

対象: HIKARI-K の TUI / API サイドカー / CLI ランチャー / `scripts/tune.py`。
この文書はローカルソース・ローカルテスト・ローカル実測のみに基づく。
**Web検索は使用していない。**

## 0. 目的と方針

- マシン固有の最適値をコードへハードコードせず、各PCで計測して選ぶ。
- ただし自動探索は**ユーザーが明示的に開始したときだけ**実行する。
- 計測結果はローカルファイル `tuning.json`（リポジトリ直下、`.gitignore` 済み）へ保存する。
  リポジトリには持ち込まない。`HIKARI_TUNING_JSON` で保存先を変更できる。
- 保存済みプロファイルは、**同じハードウェア指紋・モデル/エンジン成果物指紋・完全一致する ctx** の
  ときだけ自動適用する。別PCへコピーした `tuning.json` の自動値は適用されない。
- 手動プロファイルは常に自動より優先する。別ハードウェアで作られた手動値も警告付きで適用する。
- 解決順は **manual → 指紋一致する auto → ポータブル基準値（コード内）**。
- 2026-12-28 に計測したこのPC向け Qwen4 IQ2_XXS loop1 ctx131072 Vision ON の最適値は、
  コードではなくローカル `tuning.json` の manual プロファイルとして保持する。
  既存の実測性能（run3 平均64.28 / 最低58.42 / 最高68.91 tok/s、run4 平均62.59 / 最低57.43 /
  最高67.79 tok/s、load 48〜49秒。65+は最高値（text_en）のみで平均は65未満。詳細
  `docs/36_QWEN4_IQ2_LOOP1_50TPS.md`）を維持する。

## 1. プロファイルキーと `tuning.json`

キー形式:

```
<model_id>|<quant>|loop<N>|vision-<on|off>|ctx<N>
例: qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072
    qwen3.5-4b|Q4_K_M|loop1|vision-off|ctx262144
```

- `ctx` は完全一致。同じモデルでも ctx が違えば別プロファイル。
- `tuning.json` は `version` と `profiles` を持つ JSON。
  各プロファイルは `target`、`auto`、`manual` を別々に保持できる。
- `auto` には `config`、`metrics`、`mode`、`measured_at`、`hardware`、`hardware_fingerprint`、
  `artifact_fingerprint`、`artifacts` を保存する。
- `named_tunings` には TUI の `n` で名前を付けて開始したチューニング結果を保存する
  （`name`、`model_id`、`target`、`config`、`metrics`、`mode`、`job_id`、`created_at`、
  `hardware_fingerprint`）。同じ `model_id` + `name` は上書き。モデルロード時に選択すると、
  その `target` の量子化/loop/Vision/ctx と `config` を明示的に適用して起動する
  （`tuning_name`、解決元は `named`）。
- `manual` には `config`、`metrics`（任意）、`updated_at`、`hardware`、`hardware_fingerprint` を保存する。
- 書き込みは一時ファイル + `os.replace` の原子的更新。更新前の内容は `tuning.json.bak` に残す。
- 壊れた JSON は `.bak` から復旧を試み、警告を返す。不正なセクションは無視して警告を表示する。
- 起動・解決のたびにディスクから読むため、直接 JSON を編集しても次回の解決 / ポーリング / リロードで反映される。
  TUI は `r` または定期ポーリングで `/api/tuning` を取得する。

### 手動プロファイルの検証

`validate_config` が `batch` / `ubatch` / `threads`、`ubatch <= batch`、Qwen4 の `cache_mib` /
`kv_resident` / `device` / `mmproj_device` / `layer_major`、`env`、`trim`、`warmup`、`extra_args` を検証する。
不正な手動プロファイルは警告を出して auto / 基準値へフォールバックする。
`save_auto_profile` は同一ハードウェア・同一成果物の既存 auto より悪い計測結果では上書きしない
（回帰防止）。manual を変更・削除することはない。

## 2. ポータブル基準値（コード内フォールバック）

マシン固有値を含まない既定値。`tuning.json` が無い／一致プロファイルが無いPCではこれで起動する。

### Qwen4

| モード | cache MiB | batch | ubatch | threads | device | mmproj | trim | warmup |
|---|---:|---:|---:|---:|---|---|---|---|
| text | 3584 | 4096 | 4096 | 4 | CUDA0 | なし | continuous 5000MB | off |
| vision_short (ctx<65536) | 1792 | 4096 | 4096 | 4 | CUDA0 | offloadフラグなし | continuous 5000MB | off |
| vision_long (ctx>=65536) | 3584（IQ1_S loop2 のみ4096） | 4096 | 4096 | 8 | CUDA0 | CPU | continuous 5000MB | off |

- 共通: `kv_resident=8192`、`layer_major=false`、env は
  `LLAMA_QSA_COMPACT_INDEXER=1` と `GGML_CUDA_KV_RESIDENT_GATHER=1` のみ。
- `mmproj_device="CPU"` は `--no-mmproj-offload`、`CUDA*` は `--mmproj-offload --mmproj-device X`、
  空はフラグなし。`device` が複数GPUまたは `mmproj_device` が `""/CPU/CUDA0` 以外なら
  `--split-mode none --main-gpu 0` を付ける。vision_long は `--mtmd-batch-max-tokens 4096`。
- `layer_major=true` のとき env に `LLAMA_MOE_LAYER_MAJOR_SERVER=1` / `LLAMA_MOE_LAYER_MAJOR=1` を追加。
  複数GPUや非0 GPU指定時は `CUDA_VISIBLE_DEVICES` を `device` から導出（明示 env が優先）。

### Qwen3.5 4B Q4_K_M（標準 llama-server）

`batch=512`、`ubatch=128`、`threads=4`。プロファイルの `trim_above_mb` などは従来どおり。

## 3. このPCのローカル manual プロファイル

`tuning.json`（gitignored、2026-12-29 時点で 2390 bytes、SHA-256
`972E7B68F08298E5FFF647096255404D059E466BD920F1DAC1AD40E94D6AA55C`）に保存済み:

- キー: `qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072`
- `cache_mib=4608`、`batch=4096`、`ubatch=2048`、`threads=8`
- `device="CUDA0,CUDA1"`、`mmproj_device="CUDA1"`、`layer_major=true`、`kv_resident=8192`
- env: `LLAMA_QSA_COMPACT_INDEXER=1`, `GGML_CUDA_KV_RESIDENT_GATHER=1`,
  `CUDA_VISIBLE_DEVICES=0,1`, `LLAMA_LM_HOST_FAST=1`, `GGML_CUDA_HC_PROMPT_FUSE=1`,
  `LLAMA_MOE_LAYER_MAJOR_SERVER=1`, `LLAMA_MOE_LAYER_MAJOR=1`
- `trim.mode="after_load"`, `above_mb=7500`, emergency 10000MB / 2s / 30s
- `warmup.enabled=true`, `max_tokens=64`（汎用14プロンプト）

`models.json` からは以前のPC固有 loop1 上書き値を削除した。
`backups/pre_tuning_20261229_qwen4_iq2_loop1_vision_ctx131072.json` の起動引数・env・warmup 14件と
一致することをテストで固定している。このPCの実測性能はこの manual プロファイルで維持される。

## 4. 自動チューニング

### 対象（プリセット）

`tuner.scoped_presets()` は次の4件だけを自動探索の対象にする。

1. Qwen4 IQ2_XXS loop1 Vision ON (ctx131072)
2. Qwen4 IQ2_XXS loop1 Vision OFF (ctx131072)
3. Qwen4 IQ1_S loop3 text-only (ctx131072)
4. Qwen3.5 4B Q4_K_M ctx262144

これ以外のモデル/設定も、TUI の Main で選択中のモデルを `n` から直接チューニングできる
（対象は選択中の量子化・loop・Vision・ctx）。自動探索は明示操作からしか始まらない。

### フロー

1. プリフライト: ハードウェア検出（CPU/RAM/GPU/VRAM）と必須ファイル・成果物指紋の確認。
2. モデルがロード済みなら**確認後に停止**してから実行する。停止できない場合は開始しない。
3. ハードウェアに応じて候補を生成（Qwen4: mmproj配置、cache MiB、batch、ubatch、threads、
   layer-major/env。標準: batch、ubatch、threads）。
   trim / warmup は探索中は固定し、現在の解決済みプロファイル（無ければ基準値）から引き継ぐ。
   runner は trim ポリシーと汎用ウォームアップを適用する。
4. 候補ごとに空きポートで隔離起動し、OOMや起動失敗の候補はスキップする。
5. Stage 1 スクリーニング: 各候補1パス。
6. 上位ファイナリストを**新規起動で再計測**（2パス）。
7. 平均 decode tok/s が最大の候補を選択（同率は最低 decode で比較）。prefill、load 時間、
   VRAM、RAM も記録する。
8. 回帰防止付きで auto プロファイルを保存し、結果を `logs/tuning/` 配下と
   `logs/tuning/last_run.json` に残す。各候補の stdout/stderr ログも保存する。

### モード（light / medium / full）

| モード | 候補上限 | ファイナリスト | 備考 |
|---|---:|---:|---|
| light | 4 | 2 | 最短。まず基準値と有力候補だけ比較 |
| medium | 8 | 3 | 既定。短時間で妥当な改善を探す |
| full | Qwen4 36 / 標準 28 | 4 | 各ノブを広く探索 |
| quick | 8 | 3 | 旧名の後方互換エイリアス（medium と同じ） |

### ctx・量子化も探索（`search_variants`）

選択中のモデルについて、現在の量子化・ctx に加えて候補を比較するオプション。
TUI の `n` ダイアログで `ctx・量子化も探索` をオンにすると有効になる。

- 量子化: `models.json` の量子化一覧（Qwen4 は IQ2_XXS / IQ1_S）を、現在の量子化を先頭にして候補化。
- ctx: 現在の ctx を先頭に、モデルの `ctx_max`・131072・65536・32768 からモード別に選択
  （light 2 / medium 3 / full 4 種類）。
- loop・Vision は選択中の値を固定する。
- 候補は「ctx×量子化」の各バリアントの基準設定（必要なら追加設定）をラウンドロビンで
  合計候補上限までスクリーニングし、全体上位をファイナリスト再計測する。
- 最良の組み合わせの auto プロファイルだけを保存し、job の `best_key` / `best_target` と
  完了通知に `最適: <quant> / ctx<N>` を表示する。CLI では `best target:` 行に表示する。
- **速度優先**の探索である。ctx を小さくすると decode が速くなる傾向があるため、
  長文コンテキストが必要な場合はオフのまま（選択中の ctx 固定）でチューニングする。
- 利用できない量子化/ctx のバリアントはプリフライト失敗として警告に残し、残りで続行する。

- 進捗表示とキャンセル（実行中のプロセスを終了し、途中結果を残す）に対応する。
- 同時実行できるチューニングジョブは1件のみ。実行中は `/api/server/start` を 409 で拒否する。
- 候補の実行結果が既存の同一ハードウェア・同一成果物の auto より悪い場合、auto は更新されない。
- 自動探索は明示操作（TUI Main の `n`、CLI `start`、`POST /api/tuning/start`）からのみ開始される。

## 5. TUI と手動チューニング

### Main の `n`（新規チューニング作成）

- 常設タブは `1 Main` / `2 Models` / `3 API` の3つ。旧 `4 Tuning` タブとキー `4` は廃止した。
- Main 画面で `n` を押す（または Main の `チューニング [n]: ...` 行 / フッターの `チューニング` をクリック）と、
  **新規チューニング作成**を開始する:
  1. 名前入力ダイアログ（`新規チューニング作成`）。既定値は対象モデルのタイトル。
     空名・80文字超はエラー表示でダイアログに留まる。`Esc` でキャンセル。
  2. 実行オプション「モデルをチューニング」:
     - 対象モデルのタイトル・名前・チューニングキー
     - レベル: `light` / `medium` / `full`（既定 `medium`）
     - チェックボックス: `ctx・量子化も探索（速度優先で最適な組み合わせを探索）`（既定オフ）
     - キー操作: `1`/`2`/`3` で light/medium/full、`←→↑↓` でレベルを循環、`v`/`t`/Space で
       ctx・量子化探索を切替、`Enter` で開始、`Esc`/`n` でキャンセル。マウスでレベル・チェックボックス・
       `開始`・`キャンセル` をクリック可能。
  3. 開始時にヘッダーが `Tuning…`（レベルと候補進捗、例 `Tuning… light 1/4`）に変わり、
     完了時に名前付きチューニングとして `named_tunings` へ自動保存される。完了通知は
     `自動チューニング完了「<name>」...`。実行中に `n` を押すと中止確認ダイアログを表示する。
- ロード中のモデルがある状態で開始すると確認モーダルを表示し、`y`/Enter で停止して開始する。
  API 側から `needs_confirmation` が返った場合も同じ確認を表示して `confirm_stop=true` で再送する。

### モデルロード時のチューニング選択

- Main で `Enter` / ダブルクリック / ロード実行時、選択中モデルに名前付きチューニング
  （`named_tunings` のうち `model_id` と target の量子化・loop・Vision・ctx が現在の Main 設定と一致する
  互換なもの）がある場合は **「モデルをロード」選択ダイアログ**を表示する。
  互換性のないチューニング（例: IQ1_S 選択中なのに IQ2_XXS 向けの設定）は候補に表示しない。
  - `現在の設定でロード（チューニングなし）`: 従来どおり現在の設定でロード。
  - 各名前付きチューニング: 名前・量子化・ctx・decode 指標を表示。選ぶとその `target`
    （互換な量子化/loop/Vision/ctx）を Main 設定へ反映し、`tuning_name=<name>` 付きで
    `/api/server/start` を呼ぶ。サイドカーは保存済み `config` を明示適用して起動する
    （`tuning_source="named"`、`tuning_name` を options に記録）。
  - `＋ 新規作成（チューニング開始）`: 上記 `n` の新規チューニング作成（名前入力）へ進む。
  - `↑↓` 選択、`Enter` 決定、`a`/`+` で新規作成、`Esc`/`q`/`n` キャンセル。行クリック対応。
- 互換な名前付きチューニングが無いモデルは、非互換の名前付きチューニングだけがある場合も含め、
  従来どおり現在の設定で直接ロードする。
- ヘッダー状態は 切断 > Tuning実行中 > ロード中 > ロード済み > ロード失敗 > 未ロード の優先順。
  Tuning 実行中はポーラーが約1秒間隔で `/api/tuning` を再取得する。
- 手動プロファイルの編集・削除は CLI（`scripts/tune.py manual` / `reset`）、HTTP API、または
  `tuning.json` の直接編集で行う（TUI の手動 JSON エディタは廃止）。
- Main の `チューニング [n]: [手動]/[自動]/[基準]` 行には、選択中の設定に対応する
  プロファイルの適用元・decode 指標・主要設定値が表示される。

### CLI（`scripts/tune.py`）

```powershell
# 対象一覧・解決結果の確認（ローカル tuning.json を直接読む）
.\.venv\Scripts\python.exe scripts\tune.py list
.\.venv\Scripts\python.exe scripts\tune.py show --preset 1
.\.venv\Scripts\python.exe scripts\tune.py show --preset 4 --json

# 自動探索（ローカル実行。llama-server が 8766/8765 で稼働中なら拒否）
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode light
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode medium
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode full

# ctx・量子化も探索（速度優先。--find-ctx-quant は別名）
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode medium --search-variants --name "My Fast Tune"

# 稼働中の TUI サイドカーへ API 経由で依頼（ロード中は --yes か対話確認）
.\.venv\Scripts\python.exe scripts\tune.py start --preset 1 --mode light --api http://127.0.0.1:8770 --yes

# 手動設定（--set はドットパス、--config は @file / - / JSON文字列）
.\.venv\Scripts\python.exe scripts\tune.py manual --preset 1 --set cache_mib=4608 --set ubatch=2048
.\.venv\Scripts\python.exe scripts\tune.py manual --preset 1 --config manual.json
.\.venv\Scripts\python.exe scripts\tune.py manual --preset 1 --show
.\.venv\Scripts\python.exe scripts\tune.py manual --preset 1 --set threads=6 --dry-run

# 削除・状態・前回結果
.\.venv\Scripts\python.exe scripts\tune.py reset --preset 1 --which manual
.\.venv\Scripts\python.exe scripts\tune.py reset --all-auto
.\.venv\Scripts\python.exe scripts\tune.py status
.\.venv\Scripts\python.exe scripts\tune.py last
.\.venv\Scripts\python.exe scripts\tune.py cancel
```

- `manual --config` は既存 manual 設定を置き換える。`--set` は既存 manual 設定
  （無ければ `--from-active` または基準値）へマージする。
- 同一設定を保存し直した場合のみ既存 metrics を保持し、設定を変更した場合は古い metrics を破棄する。
- `--json` で機械可読出力。`--api URL` は `status` / `cancel` / `start` を API 経由にする。
- `start --mode` は `light` / `medium` / `full`（`quick` は medium 互換）。既定は `medium`。
  `--search-variants`（別名 `--find-ctx-quant`）で ctx・量子化探索を有効にする。
  `--name NAME` を付けると完了結果を名前付きチューニングとして保存する（モデルロード時に選択可能）。
- 結果表示には `best target: <quant> / ctx<N> (<key>)` 行が追加される（ctx・量子化探索時）。
- `start --api` は非TTYで `needs_confirmation` の場合 `--yes` を要求する。ローカル `start` は
  `LLAMA_PORT` / `OPENAI_PORT` で正常な llama-server を検出すると拒否する。

### HTTP API

- `GET /api/tuning` — 対象、名前付きチューニング（`named_tunings`）、エントリ（手動/自動/適用元/解決設定/警告）、
  ハードウェア、ストア警告、チューニング状態、前回実行、ログディレクトリ。
- `GET /api/tuning/status` — `{"ok": true, "running": bool, "job": ...}`。
- `POST /api/tuning/start` — `{target | key | profile, mode, max_candidates?, finalists?,
  search_variants?, confirm_stop?, name?}`。`mode` は `light` / `medium` / `full`（`quick` は互換）。
  `search_variants: true`（別名 `find_ctx_quant: true`）で ctx・量子化も探索する。
  `name` を付けると完了時に `named_tunings` へ保存し、job に `name` / `named_saved` /
  `named_tuning` を記録する。
  ロード中のモデルがあり `confirm_stop` が無い場合は 409 + `needs_confirmation`。
  実行中も 409。その他の失敗は 400。
- `POST /api/server/start` — 通常の `{profile, ctx, quant?, vision?, loop?}` に加え、
  `tuning_name` を付けると `named_tunings` の保存済み設定を明示適用して起動する。
  対象が無い場合は `named tuning not found: <name>` を返す。
- `POST /api/tuning/cancel` — 実行中ジョブへ中止要求。`{"ok": true, "cancelled": bool, ...status}`。
- `POST /api/tuning/manual` — `{key | target, config, metrics?}`。検証失敗は 400。
- `POST /api/tuning/reset` — `{key | target, which: "manual"|"auto"|"all"}`、
  または `{which: "auto", all: true}` で全 auto 削除。
- `GET /api/status` に `tuning` 状態を含む。`GET /` の `features` に `"tuning"` を含む。

## 6. テストと検証（ローカル）

- 実行: `.\.venv\Scripts\python.exe -m pytest -q` → **133 passed**（2026-12-29、ロード時チューニング選択 + 名前付き保存後）。
- 主なテスト:
  - `tests/test_tuning.py` — ストア/バックアップ復旧、キー、検証、指紋、解決順と警告、回帰防止、
    リセット、候補生成の上限・重複除外。
  - `tests/test_tuner.py` — プリセット/スコープ、プリフライト、計測パース、候補実行、
    ジョブ全体フロー（スクリーニング→ファイナリスト再実行→保存）、キャンセル、単一ジョブ、
    light/medium/full の候補上限、ctx×量子化バリアント探索の分散・スキップ・勝者保存。
  - `tests/test_gui_qwen4_config.py` — ポータブル基準値、manual によるスナップショット再現、
    `ServerManager.start` の引数/trim/warmup。
  - `tests/test_qwen4_loop_args.py` — `qwen4_loop.py` の解決順（明示フラグ > manual > auto > 基準値）。
  - `tests/test_tune_cli.py` — `scripts/tune.py` の各コマンド、API 確認フロー、進捗監視。
  - `tests/test_gui_tuning.py` — `/api/tuning*`、手動保存/削除、標準モデルの
    manual/auto/別HW/別成果物/不正設定の解決。
  - `tests/test_tui.py` — Main の `n` 新規作成（名前入力・検証）、実行オプション
    （light/medium/full・ctx・量子化トグル・マウス・80x24）、モデルロード時のチューニング選択
    （名前付き適用・現在設定・新規作成・クリック）、開始確認・中止・エラー、Main サマリー、
    ヘッダー進捗、名前付き完了通知、ポーラー。
- テスト中に見つけて修正した不具合:
  - `SnapshotPoller` が `threading.Thread._stop` を `Event` で上書きしており、スレッド終了/join 時に
    `TypeError: 'Event' object is not callable` が発生していた → `_stop_event` に改名。
  - Tuning 実行中の高速更新条件が `fast_tuning` を OR に含み、1秒クランプが効かず
    ステータスポーリングごとに `/api/tuning` を取得していた → 条件から外し、実行中は約1秒間隔に。
- `tuning.json` はテスト実行後も変更なし（SHA-256 一致、manual のみ）。
- ローカルの隔離環境で `pytest` の autouse fixture が `HIKARI_TUNING_JSON` を一時ファイルへ向けるため、
  テストが実 `tuning.json` を書き換えることはない。

## 7. 未検証・注意

- **実機での自動探索ジョブ通し実行は未実施**。ユーザーの TUI/サイドカーを停止しないため、
  実モデルをロードした状態での `light`/`medium`/`full` 探索および ctx・量子化バリアント探索は
  再起動後に確認が必要。
- 新しいコード（TUI / サイドカー / `qwen4_loop.py`）を反映するには、稼働中の TUI とサイドカーの再起動が必要。
- このPCの既存性能は manual プロファイルで維持されることを引数・env・warmup の一致テストで確認済み。
  実際の速度再計測は行っていない（`docs/36` の実測が基準）。
- 自動探索の候補はハードウェアのGPU数・VRAMから生成するが、OOM/失敗候補のスキップと
  回帰防止は隔離テストでのみ検証済み。
