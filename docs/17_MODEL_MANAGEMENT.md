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

## 2. モデル管理機能（2026-12-26: models.json ベースへ移行）

### モデル定義 JSON

- モデル定義・ダウンロード元（Hugging Face URL / repo内ファイル / 保存先 / サイズ）は
  プロジェクト直下の **`models.json`** に移動した。Python（`profiles.py` /
  `model_store.py` / `tui.py`）にモデル一覧をハードコードしない。
  `HIKARI_MODELS_JSON` で別パスも指定可能。
- `src/hikari/model_registry.py` が JSON を読み、実行プロファイル（`PROFILES`）と
  ダウンロードカタログ（`CATALOG`）、TUI/API用メタデータを生成する。
- TUIの「モデル管理」画面・「モデル設定」画面から JSON を操作できる:
  - Hugging Face URL からモデル追加（HF APIで `.gguf` 量子化ファイルと `mmproj` を自動検出）
  - モデルID・表示名・HF URL・お気に入り・コンテキスト長・画像ON/OFF・選択量子化の変更
  - 量子化一覧の再取得（Hugging Faceから追加量子化をマージ）
  - JSONからモデル削除（ローカルに保存済みのファイルは削除しない）
- ローカルにあるが JSON に無い GGUF（`models/` 配下、mmproj/engram/MTPは除外）は
  local-only モデルとして一覧に表示され、設定・ロード・ローカル削除ができる。

### TUI / APIサイドカー

TUIはモデル管理・ロード・リソース表示・システムプロンプト・API設定を担当し、チャットUIは搭載していません。

- **量子化選択**: 全モデルで量子化一覧から選択可能。未導入の量子化を選ぶ/ロードすると
  ダウンロード確認ポップアップを表示し、`POST /api/models/download` でバックグラウンドDL。
  対応モデルは mmproj も共有ファイルとして一緒にダウンロードする。
- **ローカル削除**: Models画面 `d` / Settings画面 `Delete` / `POST /api/models/delete`。
  選択中量子化の非共有ファイル（分割GGUFの全シャード含む）を削除し、**JSONの定義は残す**。
  共有 Engram / mmproj は残す。サーバー稼働中は拒否。
- **JSON削除**: Models画面 `x` / `POST /api/models/json/delete`。JSONから消すだけで
  ローカルファイルは残す（残ったファイルは local-only として表示される）。
- **Hugging Face URL追加**: `POST /api/models/json/add`。応答が遅い/オフラインでも
  URLエントリ自体は保存し、後で「量子化を再取得」できる。
- DL中は他モデルのDLを無効化（同時1件）。中断したDLは `models/_downloads/` に部分ファイルが残る。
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

- `GET /api/profiles` / `GET /api/models` — models.json由来のモデル一覧
  （`title`, `selected_quant`, `variants`/`quantizations`, `context`, `ctx_max`, `vision_supported`,
  `vision_enabled`, `favorite`, `hf_url`, `in_json`, `source` などを含む）
- `GET /api/models/json` — `models.json` のパスと内容
- `POST /api/models/json/add` `{"url": "https://huggingface.co/owner/repo", "id": null, "name": null}` — モデル追加
- `POST /api/models/json/update` `{"id": "...", "new_id": "...", "name": "...", "hf_url": "...", "favorite": true, "vision_enabled": true, "quant": "...", "ctx": 32768, "ctx_max": 131072}` — JSON更新（指定キーのみ）
- `POST /api/models/json/delete` `{"id": "..."}` — JSONから削除（ローカルファイルは残す）
- `POST /api/models/quantizations/refresh` `{"id": "..."}` — Hugging Faceから量子化一覧を再取得
- `POST /api/models/download` `{"profile": "qwen4-35b-a3b", "quant": "IQ2_XXS"}` — DLジョブ開始（量子化省略時は選択中）
- `POST /api/models/delete` `{"profile": "qwen4-35b-a3b", "quant": "IQ2_XXS"}` — ローカルファイル削除（JSONは残す・サーバー停止中のみ）
- `GET /api/status` の `download` フィールド — 進捗スナップショット
  （`status, profile, pct, bytes, total_bytes, current_file, error`）
- `POST /api/server/start` `{"profile": "<model-id>", "ctx": ..., "quant": ..., "vision": ...}`（Qwen4は `loop` も）
- `GET/POST /api/settings/system_prompt` / `POST /api/settings/openai_port` — システムプロンプト・APIポート
- TUIの `p` キーでシステムプロンプト編集（`logs/gui_settings.json` に保存）、
  `3 API` 画面でOpenAI互換APIポートを変更可能

## 3. 注意

- ダウンロードにはインターネット接続と Hugging Face へのアクセスが必要。
  gated モデルは `HF_TOKEN` が必要（本カタログのモデルはすべて公開）。
- 削除は元に戻せない。必要なモデルは再ダウンロードできるが時間・通信量がかかる。
- 旧プロファイル `gemma4-26b-a4b` / `ornith-35b-a3b-q4` はローカルに無いが、
  カタログからDL可能。
