# GUI (local web UI)

![HIKARI GUI](gui.png)

`python -m hikari.gui` serves a single-page local app on `127.0.0.1:8770`.
No Electron, no external CDN, no build step: Python stdlib HTTP server + vanilla
HTML/CSS/JS.

## Start

```powershell
powershell -File scripts\gui.ps1
# http://127.0.0.1:8770
```

`scripts\gui.ps1 -NoOpen` starts without opening the browser.

## What the GUI does

- **Model / context selector**: lists `src/hikari/profiles.py` profiles, marks
  missing GGUF files as unavailable, and lets you choose a context up to the
  model's native size.
- **Server lifecycle**: starts the selected profile with the project's low-memory
  flags (`--load-mode none|mmap`, Q4 KV, `--ctx-checkpoints 0 --cache-ram 0`,
  `--device CUDA0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`),
  shows loading/up, and stops it with a process-tree kill.
- **Chat**: OpenAI-compatible `/v1/chat/completions` proxy, Markdown/code rendering,
  prompt/completion token counts, tok/s, and latency.
- **Agent**: runs `HikariAgent` on a workspace *inside the project root* and
  streams every tool step. The agent's test gate and reviewer still apply.
- **Benchmarks**: reads `results/*.json` (Needle, HumanEval, MBPP, GSM8K,
  agentic, HIMA, Ornith 163k) and renders the measured values.
- **Live memory**: RAM, VRAM, GPU utilization/temperature, and llama-server RSS.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | server lifecycle + RAM/VRAM/GPU |
| GET | `/api/profiles` | model profiles and availability |
| GET | `/api/benchmarks` | result cards from `results/` |
| GET | `/api/logs` | server log tail |
| POST | `/api/server/start` | `{profile, ctx}` |
| POST | `/api/server/stop` | stop managed server |
| POST | `/api/chat` | `{messages, max_tokens, temperature}` |
| POST | `/api/agent/start` | `{task, workspace, max_steps}` |
| GET | `/api/agent/<id>` | live steps/status/summary |

## Safety / limits

- Binds to **127.0.0.1** only. There is no authentication; do not expose the port.
- Agent workspaces must resolve inside the HIKARI project root.
- The GUI is a convenience layer; the same scripts and CLI remain the source of
  truth. A model that does not fit the hardware still fails, and the UI reports
  the server log/error rather than hiding it.
- Browser rendering is deliberately dependency-free; if JS is disabled, the API
  still works with `curl`/PowerShell.
