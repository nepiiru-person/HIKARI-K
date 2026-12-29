# Qwen4 IQ2_XXS loop1 ctx131072 Vision ON 平均62〜64 / 最高68.9 tok/s 計測

作成: 2026-12-28

対象: Qwen4 35B-A3B IQ2_XXS、loop1（`--loop 1`）、ctx 131,072、Vision ON。
環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16GB、Windows native。
エンジン: `vendor/llama-qwen4-loop/llama-server.exe`（CUDA sm75）。
確認はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 0. 結論（ローカル実測）

TUIテスト行列（`scripts/tui_test_matrix.py`）の5プロンプト、max 96/64生成、温度0、
実運用と同じサイドカー経由で計測した。ロード後の自動ウォームアップを含む。

| 試行 | load s | text_en | text_jp | text_code | image_shapes | image_screenshot | 平均 | 最低 | 最高 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| run3 | 48.08 | 68.91 | 64.57 | 58.42 | 64.94 | 64.58 | **64.28** | **58.42** | **68.91** |
| run4 | 49.19 | 67.79 | 63.21 | 57.43 | 64.67 | 59.83 | **62.59** | **57.43** | **67.79** |

- 単位は decode tok/s。5プロンプトの平均・最低・最高。
- **65 tok/s 超は一部プロンプトの最高値のみ**（`text_en`: run3 68.91 / run4 67.79）。
  **5プロンプト平均は run3 64.28 / run4 62.59 で65未満**。画像プロンプトの最高は
  run3 `image_shapes` 64.94 / run4 `image_shapes` 64.67 で65未満。
  「65+ tok/s 動作」は平均値ではなく最高値（text_en）を指す。
- 目標「平均50+ / 最低40+ / 最高65+」を2回とも達成した（平均65+ではない）。
- テキスト平均は run3 63.97 / run4 62.81、画像平均は run3 64.76 / run4 62.25。
- prefills も textで177〜228 tok/s、image_shapesで62〜72 tok/s、image_screenshotで56〜61 tok/s。
- VRAMはロード後 GPU0 7,665MiB / GPU1 2,354MiB（run3/run4とも）。RAM空きは0.6〜1.1GBまで縮む。
- 結果JSON:
  - `results/tui_test_iq2_loop1_131072_vision_2026-12-28_run3/`
  - `results/tui_test_iq2_loop1_131072_vision_2026-12-28_run4/`

## 1. 採用構成

`models.json` の `loop_profiles.iq2` と `src/hikari/qwen4_tuning.py`、
`resolve_qwen4_config` / `qwen4_server_args` / `qwen4_server_env` に反映した。

- IQ2_XXS / loop1 / ctx>=65,536 / Vision ON のみ:
  - `--device CUDA0,CUDA1 --split-mode none --main-gpu 0`
  - `--mmproj-offload --mmproj-device CUDA1 --mtmd-batch-max-tokens 4096`
  - `--moe-cache-mib 4608 --kv-resident 8192`
  - `--batch-size 4096 --ubatch-size 2048 --threads 8`
  - env: `CUDA_VISIBLE_DEVICES=0,1`、`LLAMA_QSA_COMPACT_INDEXER=1`、
    `GGML_CUDA_KV_RESIDENT_GATHER=1`、`LLAMA_LM_HOST_FAST=1`、
    `GGML_CUDA_HC_PROMPT_FUSE=1`、`LLAMA_MOE_LAYER_MAJOR_SERVER=1`、`LLAMA_MOE_LAYER_MAJOR=1`
- その他のQwen4構成（IQ1_S、loop2/3、短文Vision、テキスト専用）は従来設定を維持。

### 効いたポイント

1. **GPU1へmmprojを退避**: CPU mmprojよりホストRAMを約1〜1.5GB節約し、
   ホスト側の専門家参照・ページングの余裕を確保。VRAMはGPU0 8GB側をキャッシュに使う。
2. **MoEキャッシュ4608MiB**: GPU1 mmprojと組み合わせても成立する最大級。
   4864/5120MiBは計算バッファ確保でOOMした。
3. **RSSトリムを「ロード完了後1回」に変更**: 旧実装はRSS 5,000MB超で
   0.25秒ごとに `EmptyWorkingSet` を繰り返し、推論中にホットページを追い出して
   大幅に遅くしていた（同一構成で平均50→59、最高58→63程度の差）。
   通常は推論中トリムせず、緊急時のみ10,000MB超・クールダウン30秒で実行する。
4. **自動ウォームアップ**: ロード後に汎用14プロンプトを64トークンずつ生成
   （約26秒、ロード込み48〜49秒）。汎用プロンプトはTUIテスト行列と同一文面ではなく、
   英語・日本語・コード2種・科学・歴史・JSON・レシピ・水循環・Python比較・俳句・宇宙・SQL・HTTPS。
   全件が64トークン生成されることを確認した。
5. **layer-major明示**: 複数GPU指定で自動無効になるため
   `LLAMA_MOE_LAYER_MAJOR_SERVER=1` / `LLAMA_MOE_LAYER_MAJOR=1` を明示。

## 2. 実装した変更

- 自動ウォームアップ完了まで `/api/status` は `starting`（`warmup` 進捗付き）、
  OpenAI互換ゲートウェイは未ロード扱い。TUIは「ウォームアップ中 (n/14)」を表示。
- `scripts/tui_test_matrix.py` の待機をllama直接 `/health` からサイドカー
  `/api/status` の `running` 待ちに変更し、ウォームアップ完了後にテスト開始。
- `scripts/qwen4_loop.py start --profile iq2 --loop 1 --vision-long` も
  GPU1 mmproj・ubatch2048・ロード後トリム・自動ウォームアップに対応。
- 緊急トリムの閾値/クールダウンは `src/hikari/qwen4_tuning.py` に集約。

## 3. 再現

```powershell
# TUIテスト行列のIQ2_XXS loop1 ctx131072 Vision ONのみ
.\.venv\Scripts\python.exe -u scripts\tui_test_matrix.py `
  --out results\tui_test_iq2_loop1_131072_vision_2026-12-28_run5 `
  --iq2-loop 1 --only iq2_xxs_131072_vision

# CLIランチャー
.\.venv\Scripts\python.exe scripts\qwen4_loop.py start `
  --profile iq2 --loop 1 --vision-long --ctx 131072 --port 8765
```

## 4. 注意・未検証

- 速度は他アプリのGPU/RAM使用量、Windowsのメモリ圧縮状態で変動する。
  GPU1（GTX 1650）はディスプレイ兼用のため、他アプリがGPU1を多く使うとOOMリスクがある。
- ロードに約48〜49秒かかる（モデルロード約19秒＋自動ウォームアップ約26秒）。
  ウォームアップを省略すると初回応答は遅くなる。
- ctx131072は設定値であり、今回の計測プロンプトは最大1,414トークン。
  150k級の長文フル入力＋画像を新既定で再検証はしていない（docs/35は旧CPU mmproj設定）。
- 品質ベンチマークは未再実行。重み・KV形式・計算式は変えず、配置・キャッシュ・
  トリム・ウォームアップのみの変更。
- ローカル実測のみ。Web検索は使用していない。
