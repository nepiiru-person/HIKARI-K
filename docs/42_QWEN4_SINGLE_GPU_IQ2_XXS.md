# Qwen4 35B-A3B 単一GPU 8GB VRAM UD-IQ2_XXS DFlash2 高速化検証（131k / Vision ON、平均88 / 最低75 / 最大100 tok/s 目標）

作成日: 2027-01-02

対象: Qwen4 35B-A3B / **UD-IQ2_XXS** / loop1 / Vision ON / ctx 131,072
環境: Core i3-12100F、RAM 16.88GB、RTX 2080 SUPER 8GB（GPU0、display接続、WDDMベースライン実測 約530〜650 MiB）、
GTX 1650 は `nvidia-smi -L` に出ず未使用（`CUDA_VISIBLE_DEVICES=0` / `--device CUDA0` のみ）、Windows 10 Pro 22H2。
計測・検証はローカル実測とローカルソースのみ。**Web検索は使用していません。**
GGUF の取得・照合は Hugging Face の公開 URL を直接利用しました。

> 判定基準は未確認だったため「5プロンプト（text_en / text_jp / text_code 各 max96、image_shapes / image_screenshot 各 max64、
> temperature 0、thinking 無効）の decode tok/s を3回平均して **平均88以上・全プロンプト最低75以上・最大100以上**」と仮定して進めました。

## 0. 結論（ローカル実測）

**目標 平均88 / 最低75 / 最大100 tok/s は未達**です。

- クリーン状態（バックグラウンドGPU負荷なし）の最良フル5プロンプト実測（1回）:
  **平均 83.78 tok/s**、プロンプト別 **text_en 68.17 / text_jp 71.40 / text_code 98.16 /
  image_shapes 108.44 / image_screenshot 72.71**、最低 68.17、最大 108.44、GPU0ピーク **7,933 MiB**（8,192 MiB以下）。
  MoE cache hit 92.10%、ドラフト受理率 73.12%、load 20.16s、prefill 平均 98.02 tok/s。
- 同一設定の3回反復（最終計測時）は、**リモートデスクトップのGPUキャプチャが常時動作している劣化状態**にあたり、
  平均 **64.60 / 69.86 / 73.83 → 平均 69.43 tok/s**、最低 49.15、最大 100.44、GPU0ピーク 7,943 MiB でした。
  同じ設定でも環境負荷で **平均 +0〜+14 tok/s 程度の差** が出ます（§6）。
- 参考（旧ドラフト Q4_K_M、クリーン状態、同日12:39）: 平均 83.29 tok/s
  （text_en 68.71 / text_jp 70.83 / text_code 97.05 / image_shapes 107.95 / image_screenshot 71.90、7,949 MiB）。
- 目標との差分: 平均 +4.2、最低 +6.8（text_en）、最大は既に +8.4 超過。
  最低75を満たすには text_en / text_jp / image_screenshot を **+5〜10%** 引き上げる必要があります。

### 採用した最終構成 `IQ2XXS_131k_DFlash2_Q4KS`

- モデル: `models/qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`（11,876,524,128 bytes）
- ドラフト: **`dflash-Qwen4-35B-A3B-Q4_K_S.gguf`（233,861,184 bytes、SHA-256 `9b5785789f19ab5fb33f12704f0ebe3bc064df4a3b8d336d6c830808949f9881`）**
  - 既存の `dflash-Qwen4-35B-A3B-Q4_K_M.gguf`（240,357,440 bytes、SHA-256
    `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`）を `llama-quantize --allow-requantize` で再量子化:
    `llama-quantize --allow-requantize dflash-Qwen4-35B-A3B-Q4_K_M.gguf dflash-Qwen4-35B-A3B-Q4_K_S.gguf Q4_K_S`
  - Q4_K_M の Q6_K テンソル（ffn_down 等4本）を Q4_K に落とした構成（Q4_K_S は Q6_K を含まない）。
- 設定（`tuning.json` named_tuning `IQ2XXS_131k_DFlash2_Q4KS`、`scripts/single_gpu_bench.py` から利用）:
  - `cache_mib=4480`, `batch=1024`, `ubatch=512`, `threads=8`, `device=CUDA0`, `mmproj_device=CPU`,
    `layer_major=true`, `kv_resident=8192`
  - env: `CUDA_VISIBLE_DEVICES=0`, `LLAMA_QSA_COMPACT_INDEXER=1`, `GGML_CUDA_KV_RESIDENT_GATHER=1`,
    `LLAMA_LM_HOST_FAST=1`, `GGML_CUDA_HC_PROMPT_FUSE=1`, `LLAMA_DFLASH2_HEAD_VIEW=1`, `LLAMA_DFLASH2_CONV_FUSE=1`
  - extra_args: `--spec-type draft-dflash2 -md models/qwen4-35b-a3b/mtp/MTP/dflash-Qwen4-35B-A3B-Q4_K_S.gguf
    --spec-draft-n-max 2 --spec-draft-p-min 0.4 --spec-draft-n-ubatch 8 --spec-draft-ngl all`
- エンジン: 既存の3パッチ（`qwen4-mix-ed41b12-loop.patch`、`qwen4-dflash2-adaptive-skip.patch`、
  `qwen4-moe-cache-iq4xs-partial-materialize.patch`）のままで、**新しいエンジンパッチは不要**でした
  （§4 の適用試験はすべて環境変数ゲート付きの試験実装で、最終ソースからは元に戻し、再ビルド済み `vendor/llama-qwen4-loop/llama-server.exe` は既存パッチのみの構成）。

## 1. IQ2_XXS の実体と実行時の制約

- 41 blocks（40が本体、blk.40 は MTP/NextN で `--loop 1` では未使用）、expert 256、top-8。
  expert 総量 **8,880 MiB**（3グループ: 24層 4,944 MiB / 8層 1,840 MiB / 8層 2,096 MiB、1 expert あたり 0.80〜1.02 MiB）。
- dense 重み（attention/SSM/shared expert/embedding/output 等）は約2.5GiBでGPU側。
- MoEキャッシュは VRAM に **4,480 MiB**（スロット 3,098 / 1,032 / 1,032、c4480 で hit 92.1%）。
  - **4,608 MiB 以上は崩壊**（c4608 b512 平均52.28、c4800 平均32.35）。VRAM上限は 4,480 MiB。
- レイヤグループのデバイス lookup:
  - `kv_resident=8192` + c4480: group0（24層）のみ device lookup、group1/2（8層+8層=16層）は host lookup。
  - `kv_resident=0`（KV全VRAM常駐）では group0+group1（32層）が device lookup になるが、VRAM消費で
    cache を 3,840〜3,968 MiB に落とす必要があり、速度は同等かやや劣る（§3）。
- host expert は mmap または pageable RAM。`llama_moe_cache` の材料化/固定は前タスクのパッチで可能ですが、
  Windows WDDM のピン留め上限は実測 **約6.5〜7.2 GiB**、CUDA host buffer (`cudaMallocHost`) は
  device-mapped にならず `cudaHostRegister` 追加も上限で失敗するため、全40層の device lookup / in-graph lookup 化は不可。

## 2. 何が効いたか（実測）

### 2.1 ドラフトモデルの再量子化（Q4_K_M → Q4_K_S / Q3_K_M）

ドラフト1回の forward 時間（`LLAMA_DFLASH2_TIME=1` の計測、post=GPU同期込み）と text 3本平均:

| ドラフト | サイズ | forward (post) | 劣化状態 text平均 | クリーン状態 text平均 | 備考 |
|---|---:|---:|---:|---:|---|
| Q4_K_M | 240,357,440 B | 劣化時 9.16 ms / クリーン時 1.50 ms | 61.33 | 79.15 | Q6_K テンソル4本を含む |
| **Q4_K_S** | 233,861,184 B | 1.44 ms（劣化時も） | 79.41（別バッチ） | **79.41** | **最終採用**。受理率も維持 |
| Q3_K_M | 173.38 MiB | 1.68 ms | 73.67 | 未計測 | jp の受理率が低下（37/76 vs 44/77） |
| Q2_K | 132.74 MiB | 1.67 ms | 61.40（prefill劣化込み） | 未計測 | 受理率やや低下 |
| Q5_K_S | 282,980,416 B | 9.11 ms | 62.23 | 未計測 | Q6_K を含むため Q4_K_M と同じ遅い経路 |

- 劣化状態（バックグラウンドGPU/CPU負荷あり）では Q4_K_M のドラフト forward が **9.1 ms/round** に膨らみ、
  Q4_K_S/Q3_K_M/Q2_K は 1.4〜1.7 ms のままでした。クリーン状態では Q4_K_M も 1.5 ms で差なし。
- 効果: 劣化状態の text 3本平均が **61.33 → 79.41（+29%）**。クリーン状態では差なし（79.15 vs 79.41）。
- ドラフト受理率（全5プロンプト合計）: Q4_K_M 70.69% / Q4_K_S 73.12%（クリーン full 比較）。
  最終フル実測の5プロンプト合計: draft 生成 258・受理 189（73.12%）、MoE hit 92.10%。

### 2.2 ドラフト長 n と p_min（フル5プロンプト実測、Q4_K_S）

| 構成 | 平均 | text_en | text_jp | text_code | image_shapes | image_screenshot | ピーク |
|---|---:|---:|---:|---:|---:|---:|---:|
| **n2 p0.40（採用）** | **83.78** | **68.17** | **71.40** | 98.16 | **108.44** | **72.71** | 7,933 |
| n2 + adaptive（start4 floor2 dwell2 min_acc1.4） | 76.94 | 61.57 | 65.72 | 107.98 | 84.89 | 64.56 | 7,937 |
| n4 p0.40 | 76.22 | 55.95 | 63.43 | **115.25** | 94.04 | 52.45 | 7,937 |

- n4 は **text_code のみ +17.1 tok/s**（98.16→115.25）だが、text_en/jp/screenshot は -12〜-20 tok/s、image_shapes も -14.4。
  図形・スクリーンショットは n4 で1ラウンドの追加検証コスト（+9〜14ms）に受理増が釣り合いません。
- adaptive は start4 のプローブ費用と n4 滞在で shapes/screenshot を大きく落としました。
  score-based adaptive（c=0.20/0.25/0.30, dwell2, n_min2）= text平均 72.43〜73.46、
  promote 型（n2 開始・完全受理時のみ n4 へ）= 62.51〜65.93 でいずれも n2 固定に劣りました（劣化状態の計測も含む）。
- p_min 掃引（n2、text、劣化混在）: 0.40 が最良（78.02）。0.50 73.53 / 0.60 71.82 / 0.75 69.45 / 0.90 67.45。
- n3 は text平均 73.65（n2 78.02 より低い）。n1 は 44.6（旧ドラフト Q4_K_M 劣化時）。nospec は 63.76（クリーン寄り）。

### 2.3 その他試して不採用だったもの

- `kv_resident` 掃引（text）: ctrl 78.02、kv0 c3840 76.12（32/40 device lookupだが cache 減）、kv16 c4096 78.00、kv32 c4096 77.55。
- CPU expert pool（`--moe-cache-cpu-share 0.25/0.35` + `LLAMA_MOE_CPU_POOL=1`）: 72.18 / 73.91（ctrl 78.02）。不採用。
- MoE cache 拡大: c4608 52.28、c4800 32.35（VRAMスピルで崩壊）。c4480 が上限。
- `-ctkd q8_0 -ctvd q8_0`（ドラフトKV q8）、ドラフト Q8_0、MTP内蔵ドラフト: すべて明確に劣化（前タスク・本タスク計測）。
- in-graph lookup + Hadamard rot bypass 試験: ドラフト/Host側の pinned 化は WDDM 上限（約6.5〜7.2GiB）で
  必要な層グループ全テンソルを CUDA host buffer に置けず、CUDA host buffer が device-mapped にならないため
  `cache_fill` が unsupported のまま。group1（8層, 1,840 MiB）だけは条件を満たす場合があるが、
  group0 の既存 device lookup と併用すると pinned 上限超過・assert で不安定なため不採用。

## 3. ボトルネック実測と限界

- 1ラウンド（検証）の目安（クリーン時、n2）: text_en 約28.4ms/round（平均2.0〜2.1 tok/round）→ 68 tok/s。
  text_code は n2 約30.1ms/round（3.0 tok/round）→ 98 tok/s、n4 約38.4ms/round（4.5 tok/round）→ 115 tok/s。
  image_shapes は n2 約25.3ms/roundで 108 tok/s、n4 は 34.3ms/roundに増え 94 tok/s。
- 内訳（計測）: ドラフト forward は 1.4〜1.9ms、ドラフト特徴注入は 0.3ms launch、
  検証サンプリングは 0.01ms。残りはターゲットの検証 forward（n+1 トークン、MoEキャッシュ lookup 40層/round）。
- 追加1検証トークンあたり **約8.6ms** のコスト（ホスト lookup 層16層の選択/コピー、MoE miss の H2D コピー、
  Qwen4 の delta-net/SSM ロールバック再生、追加 expert 読み出し）が、prose の速度を律速しています。
  VRAM 8GB では MoE cache を 4,480 MiB より増やせず、miss の H2D を消せません。
  RAM 16.88GB では host expert 8,880MiB と GPU 非expert重み・KV・mmproj・draft を同時にピン留めできません。
- ドラフト Q4_K_M の劣化時 9ms 経路（Q6_K テンソル由来と推定）は Q4_K_S 化で回避できましたが、
  クリーン時の性能上限は 83.78 tok/s（平均）で、目標 88 には残り +4.2（約+5%）が不足しています。
- 28〜32 tok/s まで落ちる極端な劣化は、メモリ不足時のページキャッシュ追い出し（ループ先頭で
  ReadTransferCount が約0.85GB/リクエスト増加）と、`remoting_desktop`（アイドル時 GPU 11.2%）による
  GPU スケジューリング阻害の両方を確認しています（`available` が 1.7GB超だと安定、0.7〜1.2GBで劣化）。

## 4. 再現手順

```powershell
# 1) ドラフト Q4_K_S を作成（llama-quantize は build_qwen4_loop.ps1 のビルドツリーで --target llama-quantize を追加ビルド）
llama-quantize.exe --allow-requantize `
  models\qwen4-35b-a3b\mtp\MTP\dflash-Qwen4-35B-A3B-Q4_K_M.gguf `
  models\qwen4-35b-a3b\mtp\MTP\dflash-Qwen4-35B-A3B-Q4_K_S.gguf Q4_K_S

# 2) 5プロンプト full ベンチ（ServerManager 経由、--free-mem、IQ2_XXS）
.\.venv\Scripts\python.exe scripts\single_gpu_bench.py `
  --candidates <cand.json> --out <outdir> --prompt-set full --free-mem --quant IQ2_XXS --load-timeout 600
```

- 使用 named tuning: `tuning.json` の `IQ2XXS_131k_DFlash2_Q4KS`（`config` は §0 と同じ）。
- 集計: `results/single_gpu_8gb_20270102_iq2xxs/summary.json`、生データ `results/single_gpu_8gb_20270102_iq2xxs/raw/`（41 JSON）。
- ベンチは「1候補ずつサーバー起動→5プロンプト→停止」。GPU ピークは `nvidia-smi` 1秒未満サンプリングの最大値（display込み）。

## 5. 成果物

- `results/single_gpu_8gb_20270102_iq2xxs/summary.json` / `raw/`（最良クリーン full、3回反復、ドラフト量子化比較、n/p_min/adaptive/kv/cache/CPU pool の各比較）
- `tuning.json` named_tuning `IQ2XXS_131k_DFlash2_Q4KS`
- `docs/42_QWEN4_SINGLE_GPU_IQ2_XXS.md`（本書）
- 追加のドラフトファイル `models/qwen4-35b-a3b/mtp/MTP/dflash-Qwen4-35B-A3B-Q4_K_S.gguf`（models は gitignore 対象）
- エンジン: 既存3パッチのまま。`vendor/llama-qwen4-loop/llama-server.exe` は既存パッチのみで再ビルド済み。

## 6. 測定環境の揺れについて（重要）

- 同一設定・同一起動条件でも、時間帯により decode が **83.78 → 64.60 tok/s** まで変動しました。
  prefill はほとんど変わらず、decode の1ラウンドだけが +8ms 程度遅くなる形です。
- 原因として確認したもの: (a) 同時刻のアイドル GPU 使用率（`remoting_desktop` が約11%、dwm 1%）、
  (b) 常駐プロセスの CPU 使用（`esrv_svc.exe` が1コア使用、MemCompression 動作）、
  (c) 空き物理メモリ低下（after_load available 0.68〜1.47GB）による mmap host expert のページキャッシュ追い出し。
- したがって本結果は「クリーン状態の最良1回（83.78）」と「劣化状態の最終3回（平均69.43）」の両方を記録しています。
  目標判定にはクリーン状態の値を使うのが妥当ですが、どちらにせよ平均88・最低75には届いていません。

## 7. Web検索について

- 本検証のローカル最適化・計測・原因分析はすべてローカル実測とローカルソースのみで行い、**Web検索は使用していません**。
- 参照した外部情報は Hugging Face の公開 GGUF URL（ドラフト Q8_0 のサイズ/SHA-256 確認、実ダウンロードは不使用に終了）と
  既存のローカル文書・パッチのみです。
