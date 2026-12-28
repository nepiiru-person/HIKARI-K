# HIKARI-K — License / Third-Party Notices

HIKARI-K itself is released under the **MIT License**.
See `LICENSE` for the full text.

- **Created by Nepiiru**
- Copyright (c) 2026 Nepiiru

This file lists the licenses of the libraries and external components used by
HIKARI-K. The project's MIT license does not replace or alter the licenses of
these third-party components.

## Direct runtime dependencies (`requirements.txt`)

License names were checked from installed package metadata (`importlib.metadata`)
on 2026-12-26.

| Library | License | Notes |
|---|---|---|
| requests | Apache-2.0 | HTTP client (gateway proxy, TUI client, Hugging Face API calls) |
| rich | MIT | Terminal rendering (TUI) |
| psutil | BSD-3-Clause | RAM / CPU / process RSS monitoring |
| huggingface_hub | Apache-2.0 | Model file download and Hugging Face repository listing |

## Development / test dependency (not required at runtime)

| Library | License |
|---|---|
| pytest | MIT |

## External runtime (not bundled with this distribution)

| Component | License | How it is provided |
|---|---|---|
| Python | PSF-2.0 | User's Python installation (3.10+) |
| llama.cpp (`llama-server.exe`, build b13435) | MIT | Downloaded separately by `scripts/bootstrap.ps1` or supplied via `HIKARI_LLAMA_SERVER` |

## Transitive Python dependencies (observed in the development environment)

These packages may be installed automatically as dependencies of the direct
runtime dependencies above. Versions vary depending on when `pip install`
runs; each installed package's own license applies.

| Package | License |
|---|---|
| anyio | MIT |
| certifi | MPL-2.0 |
| charset-normalizer | MIT |
| click | BSD-3-Clause |
| colorama | BSD-3-Clause (BSD) |
| filelock | MIT |
| fsspec | BSD-3-Clause |
| h11 | MIT |
| hf-xet | Apache-2.0 |
| httpcore2 | BSD-3-Clause |
| httpx2 | BSD-3-Clause |
| idna | BSD-3-Clause |
| markdown-it-py | MIT |
| mdurl | MIT |
| packaging | Apache-2.0 OR BSD-2-Clause |
| Pygments | BSD-2-Clause |
| PyYAML | MIT |
| tqdm | MPL-2.0 AND MIT |
| truststore | MIT |
| typing_extensions | PSF-2.0 |
| urllib3 | MIT |

All third-party packages remain the property of their respective copyright
holders and are governed by their own license texts.

## Model weights (not bundled)

HIKARI-K does not include any model weights. Models listed in `models.json`
are downloaded separately from Hugging Face, and **each model's own license**
applies. Licenses recorded for the models currently listed in `models.json`:

| Model (model ID) | License |
|---|---|
| Qwen3.5 4B (`qwen3.5-4b`, Qwen3.5-4B) | Apache-2.0 |
| Ornith-1.5 9B (`ornith-1.5-9b`, Ornith-1.5-9B) | MIT |
| Qwen4 35B-A3B (`qwen4-35b-a3b`, Qwen4-35B-A3B) | Apache-2.0 |
| Gemma 4 12B QAT (`gemma4-12b`) | Apache-2.0 |
| Gemma 4 26B-A4B QAT (`gemma4-26b-a4b`) | Apache-2.0 |
| DeepSeek-R1-8B (`deepseek-r1-8b`) | MIT |
| Qwen3.8-27B Q3 (`qwen38-27b-q3`) | Apache-2.0 |
| Bonsai 2.5 27B Q2_0 (`bonsai-25-27b-q2`) | Apache-2.0 |
| Bonsai 2.5 27B PTQ1_0 (`bonsai-25-27b-ptq`) | Apache-2.0 |

Always confirm the current license on the Hugging Face model card for each
model you download. The Qwen4 Looped engine, if used, is a separate
experimental component and is not included in this distribution.
