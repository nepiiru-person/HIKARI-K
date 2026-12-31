# Qwen4 35B-A3B IQ2_XXS Vision 131k 省メモリ（システムRAM 8GB以下）

作成: 2026-12-31

対象: Qwen4 35B-A3B IQ2_XXS、loop1、ctx 131,072、Vision ON。
環境: RTX 2080 SUPER 8GB / GTX 1650 4GB / i3-12100F / RAM 16.88GB、Windows native。
計測はローカル実測とローカルソースのみで、**Web検索は使用していない**。

## 0. 目的と結果（ローカル実測）

システムRAM使用量（Windows全体の used）を **8GB以下** に抑える省メモリプロファイルを追加した。
高速decodeプロファイルはそのまま残し、どちらも **モデルロード時のチューニング選択** から選べる。

| プロファイル | システムRAMピーク | load | decode平均 (min–max) | VRAMピーク | 備考 |
|---|---:|---:|---|---|---|
| 高速decode（既存） | 約15.66 GB | 51.2 s | **63.75** (57.65–67.04) tok/s | GPU0 7,665 / GPU1 2,202 MiB | `docs/v1/Qwen4.md` の値。ウォームアップ14×64あり |
| **省メモリ8GB** | **7.35 GB** | 12.6 s | **32.28** (22.37–44.18) tok/s | GPU0 7,621 / GPU1 2,192 MiB | ウォームアップなし。5プロンプト計測 |

省メモリ8GB の計測条件: ベースライン計測前のシステムRAM used 5.21GB、5プロンプト
（テキスト3本 max96 + 画像2本 max64、`scripts/tui_test_matrix.py` と同一）、
`psutil` で 0.05秒間隔サンプルの最大値。ロード中ピーク 7.02GB、テスト中ピーク 7.35GB、
空き最小 9.53GB、プロセスRSSピーク 0.79GB。

### 5プロンプト詳細（省メモリ8GB）

| 種別 | ID | prompt tok | 生成 tok | prefill tok/s | decode tok/s | 時間 s |
|---|---|---:|---:|---:|---:|---:|
| text | text_en | 41 | 96 | 11.22 | 22.37 | 7.94 |
| text | text_jp | 50 | 96 | 47.82 | 30.86 | 4.16 |
| text | text_code | 45 | 96 | 20.09 | 22.41 | 6.50 |
| image | image_shapes | 296 | 64 | 27.33 | 41.57 | 12.39 |
| image | image_screenshot | 1,395 | 64 | 54.01 | 44.18 | 27.32 |

- 計測は `ServerManager.start(..., tuning_name="省メモリ8GB")` で起動し、
  llama-server の `/v1/chat/completions` へ直接リクエスト。TUI/サイドカー経由と同じ起動設定。
- ウォームアップを無効化しているため初回応答は遅め。速度よりRAM上限を優先した構成。
- システムRAM使用量は他アプリ・OSキャッシュで変動する。閾値500MBは実測ピーク7.35GBと
  8GBに対して余裕を確保するため選択した。

## 1. 何が効いたか

計測した主な設定（高速decode設定からの差分）:

1. **`LLAMA_MOE_CACHE_MATERIALIZE=0` + `LLAMA_MOE_CACHE_DEVICE=0`**
   - ロード直後のシステムRAM used が約14GB → 約6.7GB、trim後 約5.8–6.6GB に低下。
   - プロセスRSS（ロード後）約8.1GB → 約1.5GB、private 約19.7GB → 約12.5GB。
   - これがない場合、EmptyWorkingSet 後もシステムRAM used は約13GB台に留まった。
2. **RSS連続トリム（`trim.mode="continuous"`, `above_mb=500`）**
   - 30〜60秒ごとの推論中もシステムRAM usedを約6.5〜7.35GBに維持。
   - 閾値比較（5プロンプト計測、システムRAMピーク）:
     - 500MB: **7.35GB** / decode平均 32.28
     - 750MB: 7.51GB / decode平均 31.72
     - 1000MB: 7.78GB / decode平均 32.10
     - 1500MB: 約7.96GB（短いプローブ、8GBに近い）
     - 2000MB: 8.47〜8.67GB（8GB超過）
   - 速度は閾値で大きく変わらず、8GB以下を確実にするため500MBを採用。
3. **ウォームアップ無効（`warmup.enabled=false`）**
   - ロード時間を約51秒（ウォームアップ14プロンプト込み）→約12.6秒に短縮し、
     ロード直後のメモリ・時間を削減。
4. 以下は省メモリ化には効かなかった（不採用）:
   - `--load-mode mmap` / `dio` / `--no-host` / `--no-repack`
   - `LLAMA_MOE_CACHE_DIRECT_IO=1`
   - batch/ubatch の縮小（512〜2048）だけではピークRSSが下がらなかった
   - CPU mmproj化（GPU1 mmprojの方が省メモリ）

## 2. 保存した名前付きチューニング（このPCのローカル `tuning.json`）

`tuning.json`（gitignored）に2つの `named_tunings` を保存した。既存の manual プロファイルは維持。

- **高速decode**
  - 対象: `qwen4-35b-a3b|IQ2_XXS|loop1|vision-on|ctx131072`
  - 設定: `cache_mib=4608`, `batch=4096`, `ubatch=2048`, `threads=8`,
    `device=CUDA0,CUDA1`, `mmproj_device=CUDA1`, `layer_major=true`, `kv_resident=8192`,
    env（QSA/GATHER/CUDA_VISIBLE_DEVICES=0,1/LM_HOST_FAST/HC_PROMPT_FUSE/LAYER_MAJOR×2）、
    `trim.mode=after_load` / `above_mb=7500` / emergency 10000MB・2s・30s、
    `warmup.enabled=true` / `max_tokens=64`
  - 再計測値: decode平均 63.75（min 57.65 / max 67.04）、load 51.2s、VRAM 7665/2202MiB（`docs/v1/Qwen4.md`）。
- **省メモリ8GB**
  - 同じ対象・同じ高速設定に以下を追加/変更:
    - env に `LLAMA_MOE_CACHE_MATERIALIZE=0`, `LLAMA_MOE_CACHE_DEVICE=0`
    - `trim.mode=continuous`, `above_mb=500`, emergency 10000MB・2s・30s
    - `warmup.enabled=false`
  - 再計測値: システムRAMピーク **7.35GB**、decode平均 32.28（min 22.37 / max 44.18）、
    load 12.6s、VRAM 7621/2192MiB。

## 3. モデルロード時の選択方法

TUI の Main でモデルをロード（Enter / ダブルクリック）すると「モデルをロード」選択ダイアログが開き、
`現在の設定でロード` / `高速decode` / `省メモリ8GB` / `＋ 新規作成（チューニング開始）` から選べる。
選んだ名前付きチューニングは `/api/server/start` に `tuning_name` として渡され、
`ServerManager.start` が保存済み target + config を明示適用する（`tuning_source="named"`）。

API から直接指定する例:

```json
POST /api/server/start
{
  "profile": "qwen4-35b-a3b",
  "ctx": 131072,
  "quant": "IQ2_XXS",
  "vision": true,
  "loop": 1,
  "tuning_name": "省メモリ8GB"
}
```

## 4. 検証

- `pytest -q` → **135 passed**
  - 名前付き省メモリ設定の env（MATERIALIZE/DEVICE）、continuous trim 500MB、warmup無効、
    VRAM/argsが `ServerManager.start(tuning_name=...)` で適用されることをテスト。
  - `extra_args` の Qwen4 起動引数への反映をテスト。
- 実測はローカル実測のみ。Web検索は使用していない。

## 5. 制限・注意

- システムRAM使用量は他アプリやWindowsの状態で変動する。本計測時はベースライン used 5.21GB、
  ピーク 7.35GB。他アプリを増やすと8GBを超える可能性がある。
- 省メモリ8GBはウォームアップなし・頻繁なWorking Setトリムのため、decodeは高速decodeの約半分
  （平均32 tok/s前後）になる。速度優先時は「高速decode」を選ぶ。
- `tuning.json` はローカル専用（gitignored）。別PCへ自動適用されるものではない。
- 設定は `LLAMA_MOE_CACHE_DEVICE=0` / `MATERIALIZE=0` と連続トリムに依存しており、
  将来のエンジン更新で挙動が変わる可能性がある。
