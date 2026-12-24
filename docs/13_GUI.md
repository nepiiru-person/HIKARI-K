# GUI (WPF desktop app)

![HIKARI-K WPF GUI](gui.png)

`desktop/Hikari.Desktop` is a **native WPF (.NET 8, `net8.0-windows`)** desktop
client styled after LM Studio's three-pane layout. No HTML, no browser, no
Electron, no external packages.

## Start

```powershell
powershell -File scripts\gui.ps1
# builds Release once, then launches:
# desktop\Hikari.Desktop\bin\Release\net8.0-windows\Hikari.Desktop.exe
```

Or build/run manually:

```powershell
dotnet build desktop\Hikari.Desktop\Hikari.Desktop.csproj -c Release
.\desktop\Hikari.Desktop\bin\Release\net8.0-windows\Hikari.Desktop.exe
```

Requirements: .NET SDK 8+ (tested with SDK 10.0.401 / WindowsDesktop 8.0.31) and
the project's `.venv` (Python sidecar + llama.cpp).

## Layout (LM Studio-like)

- **Window title bar / top header**: 選択中またはロード中のモデル名とモデルIDを表示
  （タイトルバー: `HIKARI-K — Qwen4 35B-A3B · IQ2_XXS [qwen4-35b-a3b]`）。
  上部ヘッダーは `MODEL` バッジ + モデル名 + 構成サマリー + `ID: qwen4-35b-a3b`。
  Qwen4のモデルIDは構成にかかわらず常に `qwen4-35b-a3b`（内部バリアントIDは表示しない）。
  モデル詳細カードにも「モデルID」を表示する。
- **Left sidebar**
  - model search and local model list (quant, context, size, local/loaded/missing)
  - **Qwen4 35B-A3B configurator**（統合プロファイル1件）:
    - 量子化: `IQ2_XXS` / `IQ1_S`
    - 画像入力（Vision）: ON / OFF
    - loop回数: `1 · なし` / `2 · 推奨` / `3 · 最深`（loop4は現行テンプレート非対応）
    - コンテキスト長: 8k〜163,840（画像ONは65,536以上で長文モードへ自動切替）
    - 構成サマリー（選択中の量子化・loop・Vision・ctx・動作モード）をカード表示
  - context-length selector up to the model's native size
  - **Load Model** / **Eject**
  - **Download** for missing catalog models (with live progress bar) /
    **Delete local file** for installed models (with confirmation dialog)
  - live RAM / VRAM bars, GPU utilization/temp, server RSS, API status
- **Center**
  - **Chat**: conversation document with code blocks, streaming status, token and
    tok/s metadata, Clear/Send, Enter-to-send (Shift+Enter newline)
  - **Agent**: workspace + task + max steps, live tool/observation trace, summary
  - **Bench**: cards loaded from `results/*.json`
- **Right panel**（カード分割で視認性を改善）
  - 生成: System Prompt, Temperature, Top P, Max Tokens
  - コンテキスト使用量、モデル詳細、ライセンス/note
  - **OpenAI-compatible API**: gateway URL, port setting + Apply, live status

See `docs/18_OPENAI_COMPATIBLE_API.md` for the OpenAI-compatible API usage.

## Qwen4 35B-A3B configurable model

- GUIのQwen4個別プロファイルは「Qwen4 35B-A3B」1件（モデルID `qwen4-35b-a3b`）に統合し、
  内部プロファイル (`qwen4-35b-a3b-iq{1s,2-xxs}-loop[-vision]`) は実装・CLI/ベンチマーク用に保持する。
  `/v1/models`、GUI、`scripts/models.py list` の既定表示には内部バリアントIDを出さない
  （`models.py list --all` でのみ表示）。
- CLIでのダウンロード/削除はモデルIDと量子化を指定:
  `python scripts/models.py download qwen4-35b-a3b --quant IQ2_XXS` /
  `delete qwen4-35b-a3b --quant IQ1_S --yes`。
- 起動時に量子化・画像・loop・ctxから引数と環境変数を動的に組み立てる:
  - テキスト: cache3584、threads4、loop 1ならloopファイルなし。
  - 画像ショート（ctx<65536）: GPU0 mmproj + cache1792 + threads4。
  - 画像ロング（ctx>=65536）: CPU mmproj (`--no-mmproj-offload`) + threads8 + mtmd4096。
    - IQ1_S: loop2/1はcache4096、loop3はcache3584。
    - IQ2_XXS: loop3/2はcache3584、loop1は最適化設定（cache4608 + batch8192 +
      `LLAMA_LM_HOST_FAST=1` / `GGML_CUDA_HC_PROMPT_FUSE=1`）。
  - 全構成で `GGML_CUDA_KV_RESIDENT_GATHER=1`、kv-resident8192。
- loop4は現行 `looped-qwen4-loop.gguf` に4パス用テンソルがないため選択肢から除外し、
  APIでもエラーを返す。

## Architecture

```
Hikari.Desktop.exe (WPF, net8.0-windows)
        │  control HTTP (default 8770)
        ▼
hikari.gui  (Python stdlib API sidecar + OpenAI gateway)
        │  OpenAI-compatible HTTP (default 8765, /v1/*)  ◀── external clients
        │  internal proxy
        ▼
llama-server.exe  (default 8766, CUDA0 only, Q4 KV, low-memory flags)
```

- On launch, WPF checks the sidecar URL (`http://127.0.0.1:<GUI_PORT>/`, default
  8770); if no sidecar is running it starts
  `.venv\Scripts\python.exe -m hikari.gui` with `PYTHONPATH=<root>\src`.
- The sidecar listens on the GUI control port (default 8770) **and** runs the
  OpenAI-compatible gateway on a separate port (default 8765). The gateway
  proxies `/v1/*` to the managed llama-server (default 8766).
- When no model is loaded, `/v1/models` still returns 200 (with installed
  models marked `loaded: false`); inference endpoints return **502** with an
  OpenAI-style error (`code: "model_not_loaded"`).
- On close, WPF calls `/api/server/stop` when it owns a loaded server and then
  kills its sidecar process tree.
- The sidecar has **no static HTML routes** anymore; `/` returns only a service
  descriptor. The web UI files were removed.

## API used by WPF

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | sidecar ping |
| GET | `/api/status` | server state + RAM/VRAM/GPU/RSS + active download progress |
| GET | `/api/profiles` | model profiles + availability + `downloadable` / `missing_gb` / repo; Qwen4は `configurable:"qwen4"` の統合エントリ（`variants` / `loops` / `max_ctx`） |
| GET | `/api/benchmarks` | result cards from `results/` |
| GET | `/api/logs` | llama-server log tail |
| GET | `/api/settings` | gateway ports/URL/status (`openai_port`, `openai_url`, `gui_port`, `llama_port`) |
| POST | `/api/settings/openai_port` | `{port}` change OpenAI gateway port live (persisted) |
| POST | `/api/server/start` | `{profile, ctx}` または Qwen4動的構成 `{profile:"qwen4-35b-a3b", ctx, quant, vision, loop}` |
| POST | `/api/server/stop` | stop managed server |
| POST | `/api/models/download` | `{profile}` または `{profile:"qwen4-35b-a3b", quant:"IQ2_XXS"}` start Hugging Face download job |
| POST | `/api/models/delete` | `{profile}` または `{profile:"qwen4-35b-a3b", quant}` delete local primary GGUF (server must be stopped) |
| POST | `/api/chat` | chat completion proxy |
| POST | `/api/agent/start` | `{task, workspace, max_steps}` |
| GET | `/api/agent/<id>` | live steps/status/summary |

## Ports

Defaults: **OpenAI-compatible gateway = 8765**, **internal llama-server = 8766**,
**GUI control API (sidecar) = 8770**.

```powershell
# GUI: change all three ports (args / env are also supported)
powershell -File scripts\gui.ps1 -Port 8780 -OpenAiPort 8775 -LlamaPort 8767
# Direct exe: --gui-port (alias --port), --openai-port, --llama-port
# Env: HIKARI_GUI_PORT, HIKARI_OPENAI_PORT, HIKARI_LLAMA_PORT

# Sidecar directly
.\.venv\Scripts\python.exe -m hikari.gui --port 8780 --openai-port 8775 --llama-port 8767

# Runtime change from the GUI: Settings -> OpenAI-compatible API -> Port -> Apply
# Saved to logs/gui_settings.json (priority: arg > env > saved > 8765)

# Standalone llama-server scripts (default port 8765 unless -Port/env)
powershell -File scripts\serve.ps1 -Port 8767
powershell -File scripts\serve_ornith.ps1 -Port 8767
# Clients (hikari CLI, benchmarks) use HIKARI_BASE_URL or HIKARI_LLAMA_PORT:
$env:HIKARI_BASE_URL = "http://127.0.0.1:8765"
$env:HIKARI_LLAMA_PORT = "8767"
```

- OpenAI gateway endpoints: `/v1/models`, `/v1/models/{id}`,
  `/v1/chat/completions` (SSE streaming supported), and proxied `/v1/*`.
  See `docs/18_OPENAI_COMPATIBLE_API.md`.
- `measure_memory.py` accepts `--port` (default: `HIKARI_LLAMA_PORT` or 8765).
- `run_suite.py` uses `HIKARI_LLAMA_PORT` and passes `HIKARI_BASE_URL` to benchmark children.
- `eval_all.ps1` accepts `-Port` and sets `HIKARI_BASE_URL` for the benchmark run.
- The sidebar footer shows the active ports (`API :<gui> · OpenAI :<openai>`).

## Safety / limits

- Both services bind **127.0.0.1** only. There is no authentication.
- Agent workspaces must resolve inside the HIKARI project root.
- A model that does not fit 8GB still fails; the GUI shows the sidecar/server
  error instead of hiding it.
- Model delete only touches the primary GGUF under `models/` and is refused while
  llama-server is running. Shared Qwen4 Engram (`models/qwen4-35b-a3b/engram/`)
  is preserved. See `docs/17_MODEL_MANAGEMENT.md`.
- `src/hikari/gui.py` is now only the API sidecar; the WPF client is the GUI.
- If the sidecar fails to start, run it manually to see its output:
  `$env:PYTHONPATH="$PWD\src"; .\.venv\Scripts\python.exe -m hikari.gui`
