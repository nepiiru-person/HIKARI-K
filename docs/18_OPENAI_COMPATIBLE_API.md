# HIKARI-K OpenAI互換API・GUIポート設定 使い方

最終更新: 2026-12-19

HIKARI-K の WPF GUI は、外部クライアント（OpenAI SDK / curl / 他のチャットUIなど）から
接続できる **OpenAI互換ゲートウェイ** を提供します。  
モデルをロードしていない状態でも `/v1/models` は応答し、推論リクエストには **502** を返します。

---

## 1. ポートの既定値

| 用途 | 既定ポート | 待受 | 説明 |
|---|---:|---|---|
| OpenAI互換ゲートウェイ | **8765** | 127.0.0.1 | 外部クライアントが接続するポート（`/v1/...`） |
| GUI内部 llama-server | **8766** | 127.0.0.1 | GUIが起動・停止する内部推論サーバー |
| GUI制御API (sidecar) | **8770** | 127.0.0.1 | WPFクライアントが使う管理API（通常は直接使わない） |

接続先URL（既定）: `http://127.0.0.1:8765/v1`

> 単体起動スクリプト `scripts/serve.ps1` の既定は従来どおり 8765 です。
> GUIと単体サーバーを同時に動かす場合は、どちらかのポートを変更してください。

---

## 2. GUIの起動とポート指定

### 2.1 起動時に指定する

```powershell
# 既定で起動（OpenAI 8765 / 内部llama 8766 / GUI制御 8770）
powershell -File scripts\gui.ps1

# 例: GUI制御 8780 / OpenAI 8775 / 内部llama 8767
powershell -File scripts\gui.ps1 -Port 8780 -OpenAiPort 8775 -LlamaPort 8767
```

`-Port` は **GUI制御API** のポート、`-OpenAiPort` が **外部公開するOpenAI互換API** のポート、
`-LlamaPort` が **GUI内部のllama-server** のポートです。

### 2.2 exeを直接起動する場合

```powershell
.\desktop\Hikari.Desktop\bin\Release\net8.0-windows\Hikari.Desktop.exe `
  --gui-port 8780 --openai-port 8775 --llama-port 8767
```

- `--port` は `--gui-port` の別名です。
- `Hikari.Desktop.exe` は `--llama-port` と `--openai-port` を Python サイドカーへ引き渡します。

### 2.3 環境変数で指定する

```powershell
$env:HIKARI_GUI_PORT = "8780"
$env:HIKARI_OPENAI_PORT = "8775"
$env:HIKARI_LLAMA_PORT = "8767"
powershell -File scripts\gui.ps1
```

### 2.4 サイドカーを直接起動する

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m hikari.gui --host 127.0.0.1 --port 8780 --openai-port 8775 --llama-port 8767
```

---

## 3. GUI画面からOpenAI APIポートを変更する

1. GUI右上の **⚙ Settings** を開く。
2. 右パネル下部の **OpenAI-compatible API** を確認する。
   - 現在の接続先URL（例: `http://127.0.0.1:8765/v1`）
   - 現在の状態（`Listening on :8765 · no model loaded (chat returns 502)` など）
3. **Port** 欄に新しいポート番号（1〜65535）を入力し、**Apply** を押す。
4. 成功するとゲートウェイが即時に新しいポートへ切り替わり、表示URLも更新される。
   - 使用中のポートや、GUI制御API・内部llama-serverと重複するポートは拒否される。
   - 変更したポートは `logs/gui_settings.json` に保存され、次回起動時にも使われる。

### ポート決定の優先順位

1. 起動引数 `--openai-port` / `gui.ps1 -OpenAiPort`
2. 環境変数 `HIKARI_OPENAI_PORT`
3. GUIで保存した設定（`logs/gui_settings.json`）
4. 既定値 `8765`

---

## 4. モデルのロードと502の挙動

- GUIの左サイドバーでモデルを選び、**Load Model** を押すとロード完了。
- **モデル未ロード時**
  - `GET /v1/models` は **200** を返す（ローカルにあるモデルを `loaded: false` で列挙）。
  - `POST /v1/chat/completions` などの推論系 `/v1/*` は **502** を返す。
  - エラー例:
    ```json
    {
      "error": {
        "message": "No model is loaded in HIKARI-K. Load a model in the GUI first.",
        "type": "server_error",
        "param": null,
        "code": "model_not_loaded"
      }
    }
    ```
- **モデルロード済み**
  - `/v1/*` は内部llama-serverへプロキシされる。
  - `GET /v1/models` のロード中モデルは `loaded: true` / `status: "loaded"` になる。
  - リクエストの `model` がロード中モデルと一致しない場合は **502**（`code: "model_not_loaded"`）。
    `model` には `/v1/models` の `id`（プロファイル名）、GGUFファイル名、または拡張子なしファイル名を指定できる。
    `model` を省略した場合はロード中モデルへ送られる。

---

## 5. OpenAI互換エンドポイント

| メソッド | パス | 内容 |
|---|---|---|
| GET / HEAD | `/v1/models` | ローカルモデル一覧（`object: "list"`）。未ロードでも200 |
| GET / HEAD | `/v1/models/{id}` | ロード中なら200、インストール済みだが未ロードなら502、不明なら404 |
| POST | `/v1/chat/completions` | チャット補完。通常JSON・`stream: true` のSSE両対応 |
| POST など | `/v1/completions` 等の `/v1/*` | ロード中は内部llama-serverへそのままプロキシ |
| GET | `/health` | ゲートウェイ用: ロード中は200 `{"status":"ok"}`、未ロードは503 |
| OPTIONS | 各パス | CORSプリフライト（204） |

`/v1/models` のレスポンス例:

```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen35-4b",
      "object": "model",
      "created": 1797649957,
      "owned_by": "hikari-k",
      "loaded": false,
      "status": "not_loaded",
      "context_length": 262144,
      "quantization": "Q4_K_M",
      "license": "Apache-2.0"
    }
  ]
}
```

> `/v1/models` の一覧対象は、ローカルにファイルが揃っているプロファイルです。
> 未ダウンロードのモデルはGUIまたは `scripts/models.py` からダウンロードできます。

---

## 6. 接続例

### 6.1 curl（一覧取得）

```powershell
curl.exe http://127.0.0.1:8765/v1/models
```

### 6.2 curl（チャット・非ストリーミング）

```powershell
curl.exe http://127.0.0.1:8765/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"qwen35-4b\",\"messages\":[{\"role\":\"user\",\"content\":\"こんにちは\"}],\"max_tokens\":128}"
```

### 6.3 curl（ストリーミングSSE）

```powershell
curl.exe -N http://127.0.0.1:8765/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"qwen35-4b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"1から10まで数えて\"}]}"
```

### 6.4 PowerShell（Invoke-RestMethod）

```powershell
$body = @{
  model = "qwen35-4b"
  messages = @(@{ role = "user"; content = "こんにちは" })
  max_tokens = 128
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://127.0.0.1:8765/v1/chat/completions" `
  -Method Post -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

### 6.5 Python（requests）

```python
import requests

base = "http://127.0.0.1:8765/v1"
models = requests.get(f"{base}/models", timeout=10).json()
model_id = models["data"][0]["id"]  # 例: "qwen4-35b-a3b"（Qwen4は構成によらずこの統合ID）

r = requests.post(
    f"{base}/chat/completions",
    json={
        "model": model_id,
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 128,
    },
    timeout=600,
)
print(r.status_code)
print(r.json()["choices"][0]["message"]["content"])
```

### 6.5b 画像入力（Qwen4 Vision）

Qwen4 プロファイルをロード中は、`content` を配列にして `image_url`（data URL）を送れます。

```python
import base64, requests

img_b64 = base64.b64encode(open("photo.png", "rb").read()).decode()
payload = {
    "model": "qwen4-35b-a3b",  # /v1/models のロード中ID（Qwen4は常にこのID）
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "この画像を説明してください"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
    "max_tokens": 256,
}
r = requests.post("http://127.0.0.1:8765/v1/chat/completions", json=payload, timeout=600)
print(r.status_code, r.json()["choices"][0]["message"]["content"])
```

詳細・制限は `docs/20_QWEN4_VISION.md` を参照。

### 6.6 OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8765/v1",
    api_key="local-no-key",  # ゲートウェイは認証不要だがSDK用にダミーを渡す
)

for m in client.models.list().data:
    print(m.id)

resp = client.chat.completions.create(
    model="qwen35-4b",
    messages=[{"role": "user", "content": "こんにちは"}],
    max_tokens=128,
)
print(resp.choices[0].message.content)
```

> `openai` パッケージはプロジェクトの依存には含まれていません。使う場合は別途インストールしてください。

### 6.7 HIKARI-K 自身のCLIから接続する

`hikari` CLI などのクライアントは、既定で `http://127.0.0.1:8765`（OpenAIゲートウェイまたは単体llama-server）へ接続します。

```powershell
# 既定ポート（8765）のゲートウェイへ接続
.\.venv\Scripts\python.exe -m hikari.cli ask "Write a Python function that reverses a string."

# OpenAIゲートウェイのポートを8775に変えた場合
$env:HIKARI_BASE_URL = "http://127.0.0.1:8775"
.\.venv\Scripts\python.exe -m hikari.cli ask "Write a Python function that reverses a string."

# または
$env:HIKARI_LLAMA_PORT = "8775"
```

単体のllama-serverを `scripts\serve.ps1 -Port 8767` で起動した場合は、
`HIKARI_BASE_URL=http://127.0.0.1:8767` を設定してCLIから接続できます。

---

## 7. ポート設定API（上級者向け）

GUIの設定画面は以下のサイドカーAPIを呼び出しています。

```powershell
# 現在の設定を取得
Invoke-RestMethod http://127.0.0.1:8770/api/settings

# OpenAI互換ゲートウェイのポートを変更（例: 8775）
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8770/api/settings/openai_port `
  -ContentType "application/json" -Body '{"port":8775}'
```

- `/api/status` にも `openai_port`, `openai_url`, `openai_running`, `openai_error`,
  `gui_port`, `llama_port` が含まれます。
- ポート変更は即時反映され、`logs/gui_settings.json` に保存されます。

---

## 8. トラブルシューティング

| 症状 | 対処 |
|---|---|
| GUIに `Port unavailable: ...` と出る | ポートが他プロセスに使用中、またはGUI/内部llama-serverと重複。別ポートを指定 |
| `502` で `code: model_not_loaded` | GUIでモデルをロードしてからリクエストする |
| 別モデル名を指定して502になる | `/v1/models` の `id`（例: `qwen35-4b`）に合わせる。`model` 省略も可 |
| ストリーミングされない | リクエストに `"stream": true` を入れ、クライアント側でSSEを読む |
| `GET /v1/models` にモデルが出ない | モデルファイルが未ダウンロード。GUI/CLIでダウンロードする（`docs/17_MODEL_MANAGEMENT.md`） |
| `/health` が503 | ゲートウェイ自体は動作中だがモデル未ロード。GUIでLoad Modelする |
| 外部PCから接続できない | 待受は `127.0.0.1` のみ。必要なら `--host 0.0.0.0` で起動（認証なしのため非推奨） |

### 注意

- ゲートウェイは既定で **127.0.0.1 のみ** にバインドされ、**認証はありません**。信頼できるローカル環境以外へ公開しないでください。
- セキュリティ上、インターネットへ直接公開する場合はリバースプロキシ等で認証を追加してください。
- `scripts/gui.ps1 -Port` はGUI制御APIのポートであり、OpenAI APIのポートは `-OpenAiPort` です。
