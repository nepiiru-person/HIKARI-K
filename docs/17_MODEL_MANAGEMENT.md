# モデル管理と整理（2026-12-19）

## 1. 実施した整理

`models/` は 115.19 GB あり、P: の空きは 37.67 GB だった。
Qwen4 の実験で重複・不要になった以下を整理した。

| 対象 | サイズ | 対応 |
|---|---:|---|
| `qwen4-35b-a3b/UD-Q4_K_XL/...-00001-of-00002.gguf` | 24.72 GB | 削除（64k実測用。Q2/IQ2で置換済み） |
| `qwen4-35b-a3b/mtp/mtp-Qwen4-35B-A3B-Q4_0.gguf` | 1.09 GB | 削除（速度改善せず不採用） |
| `qwen4-35b-a3b/UD-Q4_K_XL/...-00002-of-00002.gguf` | 11.52 GB | **共有Engram**として `qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf` へ移動 |
| Qwen4 の `.cache` 等 | 小 | 削除 |

結果:
- `models/` 合計: **115.19 GB → 89.39 GB**
- P: の空き: **37.67 GB → 79.07 GB**（実測）

Qwen4 の Q2_K_XL / IQ2_XXS は共有 Engram を参照するよう `src/hikari/profiles.py` を更新した。
`--moe-cache-mib 3072` は Q2_K_XL / IQ2_XXS のプロファイル既定値にした。

### 現在の内訳

| フォルダ | サイズ | 備考 |
|---|---:|---|
| `qwen4-35b-a3b` | 39.56 GB | Q2_K_XL 16.16 + IQ2_XXS 11.88 + 共有Engram 11.52 |
| `ornith-15-35b-a3b` | 13.09 GB | Q2_K のみ（16kで18.96 tok/s）。Q3/Q4は18 tok/s未達のため削除、再DL可 |
| `bonsai-25-27b` | 13.67 GB | Q2_0 + PTQ1_0 |
| `qwen3.8-27b` | 13.15 GB | Q3_K_XL |
| `gemma4-12b` | 6.98 GB | QAT Q4_0 |
| `ornith-15-9b` | 5.78 GB | Q4_K_M |
| `deepseek-r1-0528-qwen3-8b` | 5.03 GB | Q4_K_M |
| `qwen35-4b` | 2.74 GB | Q4_K_M（コアモデル） |
| `phi-4-mini` | 2.49 GB | Q4_K_M |

旧実験モデル（Bonsai, Qwen3.8, Gemma4, DeepSeek, Phi-4 など）は自動削除していない。
不要なら GUI の **Delete local file** または CLI で削除できる（再ダウンロードも可能）。

## 2. モデル管理機能

### カタログ

`src/hikari/model_store.py` に全17プロファイルのダウンロード元
（Hugging Face repo / ファイル / サイズ）を定義した。
Qwen4 の4量子化（IQ1_S / IQ2_XXS / Q2_K_XL / Q4_K_XL）は、共有 Engram が無ければ
自動で一緒にダウンロードする。既にある場合は再利用する。

### TUI / APIサイドカー

TUIはモデルロードとリソース表示に専念し、チャットUIは搭載していません。
モデルのダウンロード・削除はCLIまたはAPIから行います。

- **missing のモデル** → API `POST /api/models/download`（CLIは `scripts/models.py download`）。
  バックグラウンドDLし、`/api/status` の `download` に進捗を返す。
- **local のモデル** → API `POST /api/models/delete`（CLIは `scripts/models.py delete`）。
  ロード中のモデルは削除不可（先に Eject）。削除中は llama-server 稼働も拒否。
- 削除するのは原則そのプロファイルの主GGUFのみ。共有 Engram / Qwen4 vision mmproj は残す。
- DL中は他モデルのDLを無効化（同時1件）。中断したDLは `models/_downloads/`
  に部分ファイルが残り、次回 `hf_hub_download` が再開を試みる。
- 空き容量が「必要量 + 0.5GB」未満の場合は開始前にエラー表示。

### CLI

```powershell
# 一覧（local/missing, 必要サイズ, repo）
.\.venv\Scripts\python.exe scripts\models.py list

# ユーザーが選んだモデルをダウンロード（Qwen4は統合ID + --quant）
.\.venv\Scripts\python.exe scripts\models.py download qwen4-35b-a3b --quant IQ2_XXS

# 削除（--yes で確認省略）
.\.venv\Scripts\python.exe scripts\models.py delete qwen4-35b-a3b --quant IQ1_S --yes
```

### API（TUI sidecar）

- `POST /api/models/download` `{"profile": "qwen4-35b-a3b", "quant": "IQ2_XXS"}` — DLジョブ開始
- `POST /api/models/delete` `{"profile": "qwen4-35b-a3b", "quant": "IQ2_XXS"}` — 主GGUF削除（サーバー停止中のみ）
- `GET /api/status` の `download` フィールド — 進捗スナップショット
  （`status, profile, pct, bytes, total_bytes, current_file, error`）
- `GET /api/profiles` — `available`, `downloadable`, `size_gb`, `missing_gb`, `repo`
- `GET /api/settings/system_prompt` / `POST /api/settings/system_prompt` `{"prompt": "..."}` — システムプロンプト（`/v1/chat/completions` に自動注入）
- TUIの `p` キーでも編集可能（`logs/gui_settings.json` に保存）

## 3. 注意

- ダウンロードにはインターネット接続と Hugging Face へのアクセスが必要。
  gated モデルは `HF_TOKEN` が必要（本カタログのモデルはすべて公開）。
- 削除は元に戻せない。必要なモデルは再ダウンロードできるが時間・通信量がかかる。
- 旧プロファイル `gemma4-26b-a4b` / `ornith-35b-a3b-q4` はローカルに無いが、
  カタログからDL可能。
