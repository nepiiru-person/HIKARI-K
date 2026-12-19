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

- **Left sidebar**
  - model search and local model list (quant, context, size, local/loaded/missing)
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
- **Right panel**
  - System Prompt, Temperature, Top P, Max Tokens
  - Context usage, model details, license/note

## Architecture

```
Hikari.Desktop.exe (WPF, net8.0-windows)
        │  HTTP JSON on 127.0.0.1:8770
        ▼
hikari.gui  (Python stdlib API sidecar, launched automatically)
        │  OpenAI-compatible HTTP on 127.0.0.1:8765
        ▼
llama-server.exe  (CUDA0 only, Q4 KV, low-memory flags)
```

- On launch, WPF checks `http://127.0.0.1:8770/`; if no sidecar is running it
  starts `.venv\Scripts\python.exe -m hikari.gui` with `PYTHONPATH=<root>\src`.
- On close, WPF calls `/api/server/stop` when it owns a loaded server and then
  kills its sidecar process tree.
- The sidecar has **no static HTML routes** anymore; `/` returns only a service
  descriptor. The web UI files were removed.

## API used by WPF

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | sidecar ping |
| GET | `/api/status` | server state + RAM/VRAM/GPU/RSS + active download progress |
| GET | `/api/profiles` | model profiles + availability + `downloadable` / `missing_gb` / repo |
| GET | `/api/benchmarks` | result cards from `results/` |
| GET | `/api/logs` | llama-server log tail |
| POST | `/api/server/start` | `{profile, ctx}` |
| POST | `/api/server/stop` | stop managed server |
| POST | `/api/models/download` | `{profile}` start Hugging Face download job |
| POST | `/api/models/delete` | `{profile}` delete local primary GGUF (server must be stopped) |
| POST | `/api/chat` | chat completion proxy |
| POST | `/api/agent/start` | `{task, workspace, max_steps}` |
| GET | `/api/agent/<id>` | live steps/status/summary |

## Ports

Defaults: **WPF API sidecar = 8770**, **llama-server = 8765**. Both are configurable.

```powershell
# GUI: change both ports (args / env are also supported)
powershell -File scripts\gui.ps1 -Port 8780 -LlamaPort 8766
# Direct exe: --gui-port (alias --port), --llama-port
# Env: HIKARI_GUI_PORT, HIKARI_LLAMA_PORT

# Sidecar directly
.\.venv\Scripts\python.exe -m hikari.gui --port 8780 --llama-port 8766

# Standalone llama-server scripts
powershell -File scripts\serve.ps1 -Port 8766
powershell -File scripts\serve_ornith.ps1 -Port 8766
# Eval/CLI clients follow HIKARI_BASE_URL or HIKARI_LLAMA_PORT:
$env:HIKARI_BASE_URL = "http://127.0.0.1:8766"
```

- `measure_memory.py` accepts `--port` (default: `HIKARI_LLAMA_PORT` or 8765).
- `run_suite.py` uses `HIKARI_LLAMA_PORT` and passes `HIKARI_BASE_URL` to benchmark children.
- `eval_all.ps1` accepts `-Port` and sets `HIKARI_BASE_URL` for the benchmark run.
- The sidebar footer shows the active ports (`API: :<port> · llama :<port>`).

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
