# TUI (HIKARI-K terminal UI)

HIKARI-K のデスクトップWPF GUIは、**ターミナルUI（TUI）**に置き換えました。
実体は `src/hikari/tui.py`（Python + `rich`）で、既存のAPIサイドカー
（`src/hikari/gui.py`）とOpenAI互換ゲートウェイをそのまま利用します。

TUIにチャット機能はありません。搭載機能は次のとおりです。

- **モデル管理（models.json ベース）**（モデル選択、Hugging Face URL追加、量子化選択・ダウンロード、
  ローカル削除、お気に入り、モデルID/表示名変更、コンテキスト長テキスト入力、画像対応モデルの
  ON/OFFラジオ、loop設定、Load/Eject）
- **RAM / VRAM使用量表示**（既存のシステムモニタをライブ表示）
- **システムプロンプト管理**（編集・保存し、OpenAI互換APIへ自動注入）
- **API画面**（OpenAI互換APIのURL/状態確認、ポート変更、エンドポイント一覧）

モデル一覧は Python にハードコードせず、プロジェクト直下の **`models.json`**
（`HIKARI_MODELS_JSON` で変更可）を唯一の情報源とします。

## Start

```powershell
powershell -ExecutionPolicy Bypass -File scripts\tui.ps1

# 旧エントリポイントはTUIのエイリアスとして維持
powershell -ExecutionPolicy Bypass -File scripts\gui.ps1

# ポート変更（GUI制御API / llama-server / OpenAI互換API）
powershell -ExecutionPolicy Bypass -File scripts\tui.ps1 -Port 8780 -LlamaPort 8767 -OpenAiPort 8775
```

直接起動:

```powershell
$env:PYTHONPATH="$PWD\src"
.\.venv\Scripts\python.exe -m hikari.tui
# 1画面だけ表示して終了（確認用）
.\.venv\Scripts\python.exe -m hikari.tui --snapshot
```

要件: Python `.venv`（`requirements.txt` に `rich` を追加）と `vendor/` / `models/`。
TUIはサイドカーが起動していなければ自動起動し、自分が起動した場合は終了時に
ロード中の管理サーバーを停止してサイドカーを終了します。
Windowsでは venv の `python.exe` が実体プロセスを子として起動するため、終了時は
プロセスツリーごと停止します。ターミナルウィンドウを閉じてTUIが強制終了された場合も、
サイドカーが `--parent-pid` の監視で自動停止し、llama-server とポートを解放します。
既存のサイドカーに接続した場合はTUI終了時に停止せず、その旨をフッターに表示します。

## Screens / popup windows

設定が増えすぎないよう、常設の3画面（ヘッダーのタブ表示）とポップアップ（モーダル）を使い分けます。

- **1 Main**: ダッシュボード。モデル一覧・選択中モデルの構成・リソース・システムプロンプト。
  設定を変更すると選択中モデルのJSONへ即時保存されます（`in_json` のモデルのみ）。
- **2 Models (MODEL MANAGER)**: ローカルDL済み・お気に入り・`models.json` にあるモデルの管理画面。
  一覧から選択、`Enter`/ダブルクリックでモデル設定画面へ。`a` でHugging Face URLからモデル追加、
  `f` お気に入り、`d` ローカルファイル削除（JSONは残す）、`x` JSONから削除（ローカルは残す）、
  `r` 再取得、`Esc` で Main へ戻る。
- **Settings (MODEL SETTINGS)**: モデルごとの設定画面（ポップアップ風の画面切替）。
  - モデルID / 表示名（テキスト編集、JSON保存。変更するとモデルIDが更新される）
  - コンテキスト長（全モデル共通でテキスト入力。範囲はQwen4が4,096〜最大、その他は256〜最大）
  - 画像入力（対応モデルのみ `● ON / ○ OFF` のラジオボタン。非対応は「非対応」）
  - loop回数（Qwen4のみ。`Enter` または `o` で切替）
  - お気に入り（`● ON / ○ OFF`）
  - Hugging Face URL（編集可。量子化の再取得で使用）
  - 量子化一覧（全モデルで選択可能。`●` 選択中、`[ローカル]` / `[未導入 X GB]` を表示。
    未導入の量子化を選ぶとダウンロード確認ポップアップを表示）
  - アクション: 量子化をHugging Faceから再取得 / 選択中の量子化をダウンロード /
    選択中の量子化のローカルファイル削除（JSONは残す） / このモデルをJSONから削除（ローカルは残す）
  - 下部に `JSON: <models.jsonのパス>` を表示。
- **3 API (API / SERVER)**: OpenAI互換APIのURL・稼働状態・ポート（`Enter`/クリックでテキスト編集し
  `POST /api/settings/openai_port` で即時変更・保存）、サイドカー/内部llamaポート、ロード中モデル、
  `models.json` の場所、OpenAI互換/モデル管理APIのエンドポイント一覧。長い場合は
  `PgUp/PgDn`・ホイールでスクロール。
- **Modal (popup)**: 現在の画面の上に中央寄せのポップアップウィンドウとして重ねて表示。
  テキスト入力（カーソル・Home/End/Backspace/Delete対応、`Enter`確定 / `Esc`キャンセル、エラー表示）と
  確認ダイアログ（`Enter`/`y` 実行、`Esc`/`n` キャンセル）。
  マウスクリックで `[確定]` `[キャンセル]` `[はい]` `[いいえ]` も操作可能。
  コンテキスト長（`c` / コンテキスト行クリック / Settingsのコンテキスト長項目）も
  このポップアップでテキスト入力します。

## Layout

- 端末サイズに応じてレスポンシブに配置（最小 `76x22`、`80x24` で全パネル表示可能）。
  これより小さい場合はサイズ拡大を促すメッセージを表示し、リサイズで自動再描画。
- **Header**: `選択:` モデル名 + モデルID、状態（`未ロード` / `ロード中:` / `ロード済み:`）と構成、
  画面タブ `1 Main / 2 Models / 3 API`、OpenAI API URL/状態、DL進捗。ロード失敗時は `Load failed`。
- **MODELS**: モデル一覧（モデル名 / ID / local・loaded・loading・missing）。お気に入りは ★。
  1モデル1行で表示し、収まらない場合は選択行を中心にスクロール（上下に件数を表示）。
  - `↑` / `↓`: モデル選択
  - 一覧には `qwen4-35b-a3b-*` の内部バリアントIDは出ず、`qwen4-35b-a3b` の1件に統合
- **MODEL CONFIG**: 選択中モデルの構成とロード状態。高さに応じて full / medium / compact / minimal
  表示へ自動切替。全モデルで量子化一覧、画像対応モデルは `● ON / ○ OFF` ラジオ、コンテキスト長
  （現在値 / 最大）、状態を表示。
- **RESOURCES**: システムRAM、GPU VRAM（使用量・利用率・温度）、サーバーRSS、CPU。
- **SYSTEM PROMPT**: 現在のシステムプロンプト（APIへ自動注入）。編集時はカーソル位置を
  反転表示し、長文はカーソルに追従してスクロール。通常表示でも長文はスクロール可能で、
  タイトルに `[表示行-最終行/総行数行]` を表示。
- **Footer**: 現在の画面の操作キーとステータスメッセージ（長いエラーは2行まで折り返し表示）。
  キー説明の各語はクリックでも実行可能。

### Keys (Main)

| Key | Action |
|---|---|
| `↑` / `↓` | モデル選択 |
| `Enter` | 選択中モデルをロード（未導入の量子化ならダウンロード確認） |
| `u` | モデルを取り外す（Eject。外部起動のllama-serverは停止不可） |
| `t` | 全モデルの量子化切替（未導入も選択可） |
| `v` | 画像対応モデルのVision ON/OFF |
| `o` | Qwen4のloop回数切替（1 なし / 2 推奨 / 3 最深） |
| `c` | コンテキスト長をテキスト入力（ポップアップ、全モデル対応） |
| `s` / `m` | 選択中モデルの設定画面を開く |
| `2` / `Tab` | モデル管理画面（モデル一覧・JSON操作）へ |
| `3` | API画面へ |
| `1` / `Esc` | メイン画面へ戻る（メインでは通知クリア） |
| `p` | システムプロンプト編集（下記） |
| `PgUp` / `PgDn` | 通常表示: システムプロンプトをページスクロール（編集時はカーソル移動） |
| `Home` / `End` | 通常表示: システムプロンプトを先頭/末尾へ（編集時は行頭/行末） |
| `f` | 選択中モデルのお気に入り切替 |
| `r` | プロファイル・ステータス・設定を再取得（バックグラウンド） |
| `q` | 終了 |

各画面のキーはフッターに表示されます（`2 Models`: `a` URL追加 / `f` お気に入り / `d` ローカル削除 /
`x` JSONから削除 / `r` 再取得 / `Esc` 戻る。`Settings`: `Enter` 決定・編集 / `t` 量子化 /
`v` 画像 / `o` loop / `f` お気に入り / `r` 量子化再取得 / `d` ダウンロード /
`Delete` ローカル削除 / `Esc` 戻る。`3 API`: `Enter`/`e` ポート編集 / `PgUp/PgDn` スクロール /
`r` 再取得 / `Esc` 戻る）。

### Mouse / click / wheel

- **モデル一覧**: クリックで選択、ダブルクリックでロード（Models画面では設定を開く）。ホイールで選択移動。
- **MODEL CONFIG**: クリックで操作。量子化名クリックでその量子化を選択、`画像`/`ON`/`OFF`
  クリックでVision切替、`loop`または現在値クリックでloop切替、コンテキスト行クリックで
  コンテキスト入力ポップアップを開く。
- **SYSTEM PROMPT**: 本文クリックで編集開始（編集中はクリック位置へカーソル移動）。
  ホイールで通常表示・編集中のどちらもスクロール（編集中のホイールはカーソルを動かさず表示のみ移動）。
  編集モードではヘッダーの `保存` / `キャンセル` もクリック可能。
- **各画面**: Models/APIの行・Settingsの項目行・モーダルのボタンはクリックで実行可能。
- **Footer**: 各画面のキー説明の語をクリックして実行可能。
- **その他**: プロンプトが長い場合、ホイールがどのパネル上にあってもプロンプトをスクロール
  （収まっていればモデル選択を移動）。
- Windowsでは `ReadConsoleInputW` でキーとマウスを直接取得し、QuickEditを無効化して
  クリック/ホイールを捕捉する。POSIXではSGRマウスレポート (`?1000h` / `?1006h`) を使用。

システムプロンプト編集モード:

- 文字入力（日本語含む）、`Enter` 改行、`Backspace` 削除、`Delete` 前方削除
- `←` / `→` 1文字移動、`↑` / `↓` 行移動、`Home` / `End` 行頭・行末、`PgUp` / `PgDn` ページ移動
- `Ctrl+S` 保存（`logs/gui_settings.json` に保存しAPIへ即時反映）、`Esc` / `Ctrl+C` キャンセル

## models.json（モデル定義・DL・お気に入り）

- 場所: プロジェクト直下の **`models.json`**（`HIKARI_MODELS_JSON` 環境変数で別ファイルも指定可）。
- 内容: モデルごとの `id` / `name` / `hf_url`（Hugging FaceモデルURL）/ `favorite` /
  `ctx` / `ctx_max` / `selected_quant` / `supports_vision` / `vision_enabled` /
  `quantizations`（量子化名・Hugging Face repo内ファイルパス・保存先・サイズ）/
  `runtime`（llama-server引数用のKV・batch等）。Qwen4の内部プロファイルとloopエンジン設定は
  `extra_profiles` / `loop_profiles` に保持。Python側（`profiles.py` / `model_store.py` /
  `model_registry.py`）はこのJSONから実行プロファイルとダウンロードカタログを生成し、
  モデル定義を直接持ちません。
- TUI/APIからの操作（保存はすべてJSONへ反映）:
  - Hugging Face URLからモデル追加（HF APIでGGUF量子化・mmprojを自動検出。検出失敗時もURL登録は残り、
    「量子化を再取得」で再試行可能）
  - モデルID・表示名・HF URL変更、お気に入り、コンテキスト長、画像ON/OFF、選択量子化
  - 量子化の再取得（Hugging FaceのGGUFファイル一覧から量子化を追加）
  - JSONからモデル削除（ローカルファイルは残す）
- ローカル保存ファイルの削除はJSONを変更しません。JSONに無いローカルGGUFは
  `models/` のスキャンで「ローカル検出（local-only）」として一覧に表示され、削除可能です。
- ダウンロードは選択量子化の全シャードとmmproj（対応モデル）を `models/<model-id>/...` に保存。
  共有ファイル（Qwen4のEngram/mmproj、カスタムモデルのmmproj）はローカル削除時に残します。

## Live updates / error handling

- `/api/status` と `/api/profiles` はバックグラウンドスレッドで取得するため、GPU情報取得や
  サイドカー応答が遅くてもキー入力・画面更新がブロックされません（ステータス2秒間隔、
  プロファイル10秒間隔＋ロード/取り外し/`r`時は即時再取得）。
- ロード開始後、完了時は `ロード完了: ...`、失敗時は `ロード失敗: ...` をフッターに表示し、
  サイドカーのエラーとログ末尾の原因行（例: 引数エラー）を併記します。
- モデル一覧の定期更新でも選択中モデルは名前で追跡して維持されます。
- インストール済みの量子化がデフォルトならそちらを初期選択します。

## Qwen4 35B-A3B configurable model

- GUI/TUIのQwen4は「Qwen4 35B-A3B」1件（モデルID `qwen4-35b-a3b`）に統合。
  内部プロファイル (`qwen4-35b-a3b-iq{1s,2-xxs}-loop[-vision]`) は実装・CLI/ベンチマーク用にのみ保持する。
- TUIで選んだ量子化・画像・loop・コンテキストから、起動引数と環境変数を動的に生成する:
  - テキスト: cache3584、threads4、loop 1ならloopファイルなし。
  - 画像ショート（ctx<65536）: GPU0 mmproj + cache1792 + threads4。
  - 画像ロング（ctx>=65536）: CPU mmproj (`--no-mmproj-offload`) + threads8 + mtmd4096。
    - IQ1_S: loop2/1はcache4096、loop3はcache3584。
    - IQ2_XXS: loop3/2はcache3584、loop1は最適化設定（cache4608 + batch8192 +
      `LLAMA_LM_HOST_FAST=1` / `GGML_CUDA_HC_PROMPT_FUSE=1`）。
  - 全構成で `GGML_CUDA_KV_RESIDENT_GATHER=1`、kv-resident8192。
- loop4は現行loopファイルに4パス用テンソルがないため選択肢から除外し、APIでもエラーを返す。
- CLIでのモデル管理は `python scripts/models.py list`（内部IDは `--all`）、
  ダウンロード/削除は `python scripts/models.py download qwen4-35b-a3b --quant IQ2_XXS` など。

## System prompt (APIにも自動反映)

- 既定値は汎用プロンプト:
  `You are a helpful assistant. Answer in the user's language.`
  （旧WPFの「HIKARI-K Agent」用プロンプトは廃止）
- TUIの `p` で編集し、`logs/gui_settings.json` に保存される。
- サイドカーの `/api/settings/system_prompt` で取得・変更可能。
- `/v1/chat/completions` へのリクエスト時、設定済みシステムプロンプトを
  **先頭の単一systemメッセージ**として自動挿入する。クライアントがsystemメッセージを
  送ってきた場合は、設定プロンプトと結合して1つのsystemメッセージにする。
- システムプロンプトを空文字にするとAPIへの注入を無効化する。

## Architecture

```
TUI (src/hikari/tui.py, rich)
        ↓ HTTP (default 8770)
hikari.gui sidecar (Python)
        ↓ OpenAI-compatible HTTP (default 8765, /v1/*)  → external clients
        ↓ internal proxy
llama-server.exe (default 8766, CUDA0 only, Q4 KV, low-memory flags)
```

- TUIはサイドカーURL (`http://127.0.0.1:<GUI_PORT>/`, default 8770) を確認し、
  起動していなければ `python -m hikari.gui` を自動起動する。
- 旧バージョンのサイドカーが残っている場合は互換性チェックで停止を促す。
- サイドカーは `--parent-pid` を受け取り、起動元TUIが消えたら管理サーバーを停止して自動終了する。
- サイドカーはGUI制御APIとOpenAI互換ゲートウェイを別ポートで提供する。
- 未ロード時も `/v1/models` は200を返し、推論リクエストは **502** を返す。

## API used by TUI

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | sidecar ping / version / features |
| GET | `/api/status` | server state, RAM/VRAM/GPU/RSS, settings, system_prompt |
| GET | `/api/profiles` | models.json由来のモデル一覧（量子化一覧・お気に入り・コンテキスト・画像対応・ローカル検出を含む） |
| GET | `/api/models` | `/api/profiles` と同じ + `json_path` |
| GET | `/api/models/json` | `models.json` のパスと生データ |
| POST | `/api/models/json/add` | `{url, id?, name?}` Hugging Face URLからモデル追加（量子化/mmproj自動検出） |
| POST | `/api/models/json/update` | `{id, new_id?, name?, hf_url?, favorite?, vision_enabled?, quant?, ctx?, ctx_max?}` JSON更新 |
| POST | `/api/models/json/delete` | `{id}` JSONからモデル削除（ローカルファイルは残す） |
| POST | `/api/models/quantizations/refresh` | `{id}` Hugging Faceから量子化一覧を再取得してJSONへマージ |
| GET | `/api/settings` | gateway ports/URL/status + `system_prompt` / `default_system_prompt` / `models_json` |
| POST | `/api/settings/system_prompt` | `{prompt}` save system prompt (applied to API) |
| POST | `/api/settings/openai_port` | `{port}` change OpenAI gateway port live (persisted) |
| POST | `/api/server/start` | `{profile, ctx, quant?, vision?}` or Qwen4 `{profile:"qwen4-35b-a3b", ctx, quant, vision, loop}` |
| POST | `/api/server/stop` | stop managed llama-server |
| GET/HEAD | `/v1/models` | OpenAI-compatible model list (Qwen4 is unified as `qwen4-35b-a3b`) |
| POST | `/v1/chat/completions` | chat completions; configured system prompt auto-injected |
| POST | `/api/models/download` | `{profile, quant?}` download job（モデルID + 量子化。未指定は選択中） |
| POST | `/api/models/delete` | `{profile, quant?}` ローカルファイル削除（JSONは残す。サーバー停止中のみ） |
| GET | `/api/benchmarks` | result cards from `results/` (legacy API) |

## Ports

Defaults: **OpenAI-compatible gateway = 8765**, **internal llama-server = 8766**,
**TUI control API (sidecar) = 8770**.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\tui.ps1 -Port 8780 -OpenAiPort 8775 -LlamaPort 8767
# Direct: --gui-port (alias --port), --llama-port, --openai-port
# Env: HIKARI_GUI_PORT, HIKARI_LLAMA_PORT, HIKARI_OPENAI_PORT
```

## Safety / limits

- すべて **127.0.0.1** のみにバインド。認証なし。
- 8GBに載らないモデルは従来どおり失敗し、TUI/APIにエラーを表示する。
- モデル削除は `models/` 配下の主GGUFのみ。ロード中は拒否。
- 共有Qwen4 Engram (`models/qwen4-35b-a3b/engram/`) は削除しない。
- チャットUI・エージェントUI・ベンチUIはTUIから削除済み。OpenAI互換APIは利用可能。
- `src/hikari/gui.py` はAPIサイドカー専用（旧WPFクライアントは削除済み）。
