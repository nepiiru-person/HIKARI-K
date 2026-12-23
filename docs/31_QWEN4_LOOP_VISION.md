# Looped-Qwen4 画像入力（Vision）項目

作成: 2026-12-22

Looped-Qwen4 v2.2 loop3 プロファイルで画像入力（`mmproj-F16.gguf`）を有効にするための項目を追加した。
今回の確認はローカル実測のみで、Web検索は使用していない。

> 更新（2026-12-22）: 画像入力の高速化として `GGML_CUDA_KV_RESIDENT_GATHER=1` を追加し、
> 短〜中コンテキスト用／150k長文用の2構成を、コンテキスト長で自動切替する1つの `*-loop-vision` プロファイルに統合した。
> 更新（2026-12-23）: IQ1_Sはloop2へ変更し、150k＋画像でdecode 31.32 tok/s（`docs/34_QWEN4_IQ1_30TPS.md`）。
> 最新の速度・設定は `docs/33_QWEN4_LOOP_VISION_SPEED.md` と `docs/34_QWEN4_IQ1_30TPS.md` を参照。以下は初期追加時の記録。

## 0. 追加した項目

### GUI（WPF）
モデル一覧に以下の **Vision対応プロファイル** を追加した。

- `qwen4-35b-a3b-iq2-xxs-loop-vision`
- `qwen4-35b-a3b-iq1s-loop-vision`

これらを選択するとモデル詳細に **「Vision: 対応（画像添付可）」** と表示され、
チャット欄の **「画像を添付」** ボタンが有効になる。

- 設定: `--mmproj models\qwen4-35b-a3b\mmproj\mmproj-F16.gguf`、loop3、ctx163,840、
  `--moe-cache-mib 1792`、`--kv-resident 8192`、`--load-mode auto`、RSS 5,000MBトリム。
- テキスト高速用の `qwen4-35b-a3b-iq2-xxs-loop` / `qwen4-35b-a3b-iq1s-loop` はそのまま残している
  （画像なしの150k速度を優先する場合用）。
- **注意**: すでに起動中のGUI（APIサイドカー）はプロファイル一覧を起動時に読み込むため、
  新しいVision項目を表示するにはGUIを再起動する必要がある。

### CLI / PowerShell
`scripts\serve_qwen4_loop.ps1` に `-Vision` スイッチを追加（従来の `-Mmproj` も同じ意味で使用可能）。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -Vision
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1 -Vision
```

`qwen4_loop.py` でも `--vision`（`--mmproj` の別名）が使える。

- Vision有効時は自動的に `cache=1792`、`--kv-resident 8192` に切り替える
  （テキスト用の `cache3584` のままだとmmprojと合わせてVRAM 8GBを超えるため）。
- `-CacheMiB` を明示すれば上書き可能。さらに余裕が欲しい場合は `-CacheMiB 1024` などに下げられる。
- `--mmproj-path` で別のmmprojファイルも指定可能。

## 1. 画像入力のローカル動作確認

条件: native Windows `vendor/llama-qwen4-loop/llama-server.exe`、loop3（`--loop-cd 0`）、ctx 163,840、
`LLAMA_QSA_COMPACT_INDEXER=1`、cache 1792MiB、kv-resident 8192、mmproj-F16、RSS 5,000MBトリム。
`docs/gui.png`（1440x900）を `image_url` data URL で添付し、`Briefly describe the attached image.` を依頼。

| モデル | Prompt tokens | HTTP | VRAM peak | 応答確認 |
|---|---:|---:|---:|---|
| IQ2_XXS + loop3 + Vision | 1,608 | 200 | 7,967 MiB | HIKARI-Kのデスクトップアプリ画面と説明 |
| IQ1_S + loop3 + Vision | 1,607 | 200 | 7,969 MiB | HIKARI-KのチャットUIと説明 |

- 両モデルとも画像内容を正しく認識し、非有限ロジットやエラーはなかった。
- 参考（初回コールド要求のため速度値は低め）: IQ2 prefill 48.59 / decode 11.22 tok/s、
  IQ1_S prefill 53.62 / decode 18.91 tok/s、max 64生成。
- 参考: cache 2048 + kv-resident 8192でも同様に画像説明に成功した（VRAMピーク 7,960〜7,968MiB）。
- 画像トークンは既定で最大2,116にキャップされる（ログ確認）。`docs/gui.png` では prompt全体が約1,608 tokens。

## 2. 注意・未検証

- **VRAMピークが約7,970 / 8,192MiB** と余裕が約220MiBしかない。他アプリがGPUメモリを使う場合や、
  大きい画像・複数枚・`--image-max-tokens` 増加ではOOMリスクがある。必要なら `-CacheMiB 1024` 等で下げる。
- **150kフル入力 + 画像**（約152k tokens）での実測は未実施。テキスト150kは `docs/32` で実測済み、
  画像付きは ctx163,840・短いテキスト＋画像で動作確認した段階。
- kv-residentによりQSA KVのコールド部分はピン留めホストメモリへ置かれる。プロセスRSSだけでなく
  システムRAMも確認すること。
- 品質ベンチマーク（`docs/29`）は画像なし・旧キャッシュ設定での結果。Vision付き品質評価は未実施。
