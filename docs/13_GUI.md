# TUI (HIKARI-K terminal UI)

HIKARI-K のデスクトップWPF GUIは、**ターミナルUI（TUI）**に置き換えました。
実体は `src/hikari/tui.py`（Python + `rich`）で、既存のAPIサイドカー
（`src/hikari/gui.py`）とOpenAI互換ゲートウェイをそのまま利用します。

TUIにチャット機能はありません。搭載機能は次の3つです。

- **モデルロード機能**（モデル選択、Qwen4の量子化・画像・loop・コンテキスト選択、Load/Eject）
- **RAM / VRAM使用量表示**（既存のシステムモニタをライブ表示）
- **システムプロンプト管理**（編集・保存し、OpenAI互換APIへ自動注入）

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

## Layout

- **Header**: `選択:` モデル名 + モデルID、`ロード中:` 状態と構成、OpenAI API URL/状態
- **MODELS**: モデル一覧（モデル名 / ID / local・loaded・missing）
  - `↑` / `↓`: モデル選択
  - 一覧には `qwen4-35b-a3b-*` の内部バリアントIDは出ず、`qwen4-35b-a3b` の1件に統合
- **MODEL CONFIG**: 選択中モデルの構成とロード状態
- **RESOURCES**: システムRAM、GPU VRAM（使用量・利用率・温度）、サーバーRSS、CPU
- **SYSTEM PROMPT**: 現在のシステムプロンプト（APIへ自動注入）
- **Footer**: 操作キーとステータスメッセージ

### Keys

| Key | Action |
|---|---|
| `↑` / `↓` | モデル選択 |
| `Enter` | 選択中モデルをロード |
| `u` | モデルを取り外す（Eject） |
| `t` | Qwen4の量子化切替（`IQ2_XXS` / `IQ1_S`） |
| `v` | Qwen4の画像入力（Vision）ON/OFF |
| `o` | Qwen4のloop回数切替（1 なし / 2 推奨 / 3 最深） |
| `c` | コンテキスト長切替（4,096〜最大163,840） |
| `p` | システムプロンプト編集（Enter改行 / Ctrl+S保存 / Escキャンセル） |
| `r` | プロファイル・ステータス・設定を再取得 |
| `q` | 終了 |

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
- サイドカーはGUI制御APIとOpenAI互換ゲートウェイを別ポートで提供する。
- 未ロード時も `/v1/models` は200を返し、推論リクエストは **502** を返す。

## API used by TUI

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | sidecar ping / version / features |
| GET | `/api/status` | server state, RAM/VRAM/GPU/RSS, settings, system_prompt |
| GET | `/api/profiles` | model profiles + Qwen4 configurable entry (`variants`/`loops`/`max_ctx`) |
| GET | `/api/settings` | gateway ports/URL/status + `system_prompt` / `default_system_prompt` |
| POST | `/api/settings/system_prompt` | `{prompt}` save system prompt (applied to API) |
| POST | `/api/settings/openai_port` | `{port}` change OpenAI gateway port live (persisted) |
| POST | `/api/server/start` | `{profile, ctx}` or `{profile:"qwen4-35b-a3b", ctx, quant, vision, loop}` |
| POST | `/api/server/stop` | stop managed llama-server |
| GET/HEAD | `/v1/models` | OpenAI-compatible model list (Qwen4 is unified as `qwen4-35b-a3b`) |
| POST | `/v1/chat/completions` | chat completions; configured system prompt auto-injected |
| POST | `/api/models/download` | `{profile}` or `{profile:"qwen4-35b-a3b", quant}` download job (CLI/API) |
| POST | `/api/models/delete` | `{profile}` or `{profile:"qwen4-35b-a3b", quant}` delete primary GGUF |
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
