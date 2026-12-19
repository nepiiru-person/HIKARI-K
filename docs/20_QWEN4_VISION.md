# Qwen4 画像入力（Vision）使い方

最終更新: 2026-12-19

HIKARI-K の Qwen4-35B-A3B プロファイルで、**画像を入力して質問する（マルチモーダル）**
ことができるようになりました。WPF GUI のチャット欄から画像を添付するか、
OpenAI互換APIの `image_url`（data URL）で送信できます。

## 1. 追加・変更したもの

- **Vision projector**: `models/qwen4-35b-a3b/mmproj/mmproj-F16.gguf`（899,283,200 bytes, SHA256 `3805de49…`）
  - Hugging Face `unsloth/Qwen4-35B-A3B-GGUF` の `mmproj-F16.gguf`（ライセンス Apache-2.0）
- Qwen4 プロファイル（`qwen4-35b-a3b-131k` / `q4-xl` / `q2-xl` / `iq2-xxs`）に `mmproj` を設定。
  llama-server 起動時に自動で `--mmproj <path>` が渡されます。
- Qwen4 のモデルカタログに mmproj を共有依存として追加。
  新規に Qwen4 をダウンロードすると mmproj も自動で取得され、モデル削除時は保持されます。
- **WPF GUI**: チャット入力欄に **「画像を添付」** ボタンと添付ファイル表示・「画像を外す」を追加。
  - Qwen4 ビジョン対応モデルを選択しているときだけ有効。
  - PNG / JPEG / WebP / GIF / BMP、最大32MB。
  - 画像は base64 data URL として `/api/chat` → llama-server に送信。
  - 右パネルの Model details に `Vision: 対応（画像添付可）` と表示。
- **OpenAI互換ゲートウェイ**（既定 `http://127.0.0.1:8765/v1`）でも、
  `content` 配列の `image_url` に対応（llama-serverへそのままプロキシ）。

## 2. WPF GUIでの使い方

1. `powershell -File scripts\gui.ps1` でGUIを起動（実行中の場合は再起動。コード更新後は `-Rebuild`）。
2. 左サイドバーで **Qwen4-35B-A3B IQ2_XXS** または **Q2_K_XL** を選択し、**Load Model**。
   - 右パネルに `Vision: 対応（画像添付可）` と出ていることを確認。
3. チャット欄の **「画像を添付」** を押して画像ファイルを選ぶ。
   - 入力欄の上に `画像: filename (xx KB)` と表示される。
4. 質問文を入力して **Send**（画像だけ添付して送信すると「この画像について説明してください。」を送信）。
5. 2枚目以降の画像は、一度送信するごとに付け直してください。会話履歴には画像も保持されます。

## 3. OpenAI互換APIで画像を送る

### 3.1 画像を data URL にする

OpenAI互換の vision 形式:

```json
{
  "model": "qwen4-35b-a3b-iq2-xxs",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "この画像を説明してください"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,...."}}
      ]
    }
  ],
  "max_tokens": 256
}
```

`model` は `/v1/models` の `id`（ロード中のプロファイル名）に合わせてください。
Pillow等がなくてもPythonの標準ライブラリだけで送れます:

```python
import base64, requests

img_b64 = base64.b64encode(open("photo.png", "rb").read()).decode()
payload = {
    "model": "qwen4-35b-a3b-iq2-xxs",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "この画像に何が写っていますか？"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
    "max_tokens": 256,
}
r = requests.post("http://127.0.0.1:8765/v1/chat/completions", json=payload, timeout=600)
print(r.status_code, r.json()["choices"][0]["message"]["content"])
```

- 画像URLを直接指定する場合は、llama.cpp 側の制限（既定では外部URL不可、ローカルURLは
  `--media-allow-private-urls` が必要）があるため、**data URL を推奨**します。
- ゲートウェイの `/v1/models` でロード中のモデルIDを確認できます。
- モデル未ロード時は従来どおり 502 (`model_not_loaded`) を返します。

### 3.2 サイドカー `/api/chat` を使う場合

WPFが使う `/api/chat` も同じ `messages` 配列（`content` に `text` / `image_url`）を受け付けます。
bodyサイズ上限は 64MB です。

## 4. 動作確認結果（ローカル実測）

- llama.cpp b13435 + Qwen4 UD-IQ2_XXS + mmproj-F16 + Q4_0 KV で、
  OpenAI互換 `/v1/chat/completions` に 64x64 の青画像を data URL で送信:
  - 応答: **"A solid blue square with no other visible content."**（HTTP 200）
  - prompt 41 tokens / completion 48 tokens、画像込み合計 7.57秒（warm）
  - VRAM 7,969 MiB（ctx=16,384, `--moe-cache-mib 3072` + mmproj）
- サイドカー `/api/chat` 経由でも同じ画像で **"Blue"**（HTTP 200、5.3秒）。
- Qwen4 プロファイルは mmproj をGPUに載せるため、**MoEキャッシュを 3072→2048 MiB に減らして**
  VRAM 8GBに収まるよう調整した（ctx=131,072 で実測 VRAM 約7,796〜7,969 MiB）。
  - テキストのみの速度は以前の計測（cache3072）よりわずかに低下する可能性があります。
  - 画像を大きくしすぎると vision tokens が増え、VRAM/処理時間が増加します。

## 5. 制限・注意

- 画像入力対応は **Qwen4-35B-A3B** のプロファイルのみ（Ornith・Qwen3.5などは未対応）。
- Qwen4 の mmproj はGPUオフロード（既定）。VRAMが足りない場合は
  `--no-mmproj-offload` でCPUに置くこともできますが、画像エンコードが遅くなります。
- 32MBを超える画像はGUIでは添付できません。大きな画像は事前に縮小してください。
- 画像の内容理解精度やOCR精度はモデル・量子化（IQ2_XXS/Q2_K_XL）に依存します。
- llama.cpp は Qwen-VL 向けに `--image-min-tokens 1024` を推奨する警告を出す場合があります
  （ grounding 精度向け。通常の説明用途では既定でも動作）。
- ゲートウェイ/サイドカーは 127.0.0.1 のみ・認証なしです。外部公開しないでください。

## 6. 関連ファイル

- `models/qwen4-35b-a3b/mmproj/mmproj-F16.gguf`
- `src/hikari/profiles.py` — `QWEN4_MMPROJ` と `ModelProfile.mmproj`
- `src/hikari/model_store.py` — mmproj の自動DL・利用可能判定
- `src/hikari/gui.py` — `--mmproj` 起動引数、`vision` フラグ、`/api/chat` 画像転送
- `desktop/Hikari.Desktop/MainWindow.xaml(.cs)` — 画像添付UI
- `docs/18_OPENAI_COMPATIBLE_API.md` — OpenAI互換API全般
- `docs/16_QWEN4_100K_SPEED.md` — Qwen4 速度計測（vision追加前のcache3072設定）
