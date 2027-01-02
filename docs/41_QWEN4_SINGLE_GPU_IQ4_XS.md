# Qwen4 35B-A3B 単一GPU 8GB VRAM UD-IQ4_XS 検証（131k / Vision ON、50 tok/s 目標）

作成日: 2027-01-02

対象: Qwen4 35B-A3B / **UD-IQ4_XS** / loop1 / Vision ON / ctx 131,072（設定コンテキスト）。
環境: Core i3-12100F、RAM 16.88GB、RTX 2080 SUPER 8GB（GPU0、display接続、WDDMベースライン実測 560〜660 MiB）、
GTX 1650 は未使用（`CUDA_VISIBLE_DEVICES=0` / `--device CUDA0` のみ）、Windows 10 Pro 22H2。
計測・検証はローカル実測とローカルソースのみ。**Web検索は使用していません。**
GGUF の取得・SHA-256 照合は Hugging Face の公開 URL を直接利用しました。

## 0. 結論（ローカル実測）

5プロンプト（テキスト3本 max96 + 画像2本 max64、temperature 0、thinking 無効）の decode tok/s 平均:

| 構成 | quant | 3回平均 / 中央値 (tok/s) | 3回範囲 | プロンプト別 平均 (en / jp / code / shapes / screenshot) | GPU0 ピーク最大 |
|---|---|---:|---:|---|---:|
| **IQ4XS_131k_最適化（最終プロファイル）** | IQ4_XS | **26.16 / 26.44** | 25.53〜26.52 | 30.63 / 35.64 / 25.80 / 27.14 / 11.60 | **7,945 MiB** |
| 参考: 同設定の先行試行（同日・画像decodeが速かった回） | IQ4_XS | 27.76（1回） | - | 30.67 / 35.30 / 25.69 / 27.16 / 19.96 | 7,939 MiB |
| 参考: ベースライン（pm8192 pageable, ClassLRU, 追加チューニング無し） | IQ4_XS | 20.98（1回） | - | 27.43 / 30.81 / 20.10 / 22.15 / 4.40 | 7,937 MiB |

- **50 tok/s は未達**。最終プロファイルの5プロンプト平均は **26.16 tok/s**（3回平均）、
  テキスト3本だけなら平均 **30.69 tok/s**（29.94 / 31.07 / 31.06）。
- GPU0 実使用量ピーク（display込み）は全3回 **7,937〜7,945 MiB** で 8,192 MiB 以下。
  System RAM ピークは 16.88GB（16.88GB機の実質上限）、サーバーRSSピーク 11.65GB。
- 画像2本目 `image_screenshot` の decode は回によって **4.4〜21.6 tok/s** と大きく振れ、
  最終3回は 11.28〜12.16 tok/s でした。テキスト・画像shapesは比較的安定しています。
  この振れの実測事実と限界は §6 に記載します。
- **50 tok/s に届かない理由はディスクI/OとRAM/VRAM容量の物理制約**です（§7）。
  IQ4_XS の expert 重み 16.64GB は RAM 16.88GB にも VRAM 8GB にも収まらず、
  最善構成でも VRAM キャッシュは expert の約25%（4,224MiB）で、ヒット率約86%、
  1トークンあたり約66MB相当の expert を毎回 VRAM にコピーする必要があります。
  アップロード経路（direct I/O + H2D）の短縮とVRAMキャッシュ容量が50 tok/sへの最大の壁です。

### 最終3回の内訳

| run | decode平均 | text_en | text_jp | text_code | image_shapes | image_screenshot | GPU0 peak | RAM peak | RSS peak | load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iq4_final_r1 | 25.53 | 29.58 | 34.97 | 25.27 | 26.46 | 11.35 | 7,945 MiB | 16.88GB | 11.53GB | 21.35s |
| iq4_final_r2 | 26.44 | 31.11 | 36.07 | 26.03 | 27.70 | 11.28 | 7,937 MiB | 16.88GB | 11.65GB | 23.43s |
| iq4_final_r3 | 26.52 | 31.19 | 35.89 | 26.10 | 27.27 | 12.16 | 7,937 MiB | 16.88GB | 11.54GB | 21.13s |

- MoE cache hit は 3回とも **85.61%**（hits 110,370 / misses 18,558、5プロンプト合計）。
- 5プロンプト合計のサーバー読み出し量は 3回とも 22,724.1 MB。
- prefill 平均は 28.51 / 30.00 / 29.69 tok/s、load 平均 21.97s。

## 1. IQ4_XS の実体とメモリ予算

ローカルGGUFヘッダ解析（`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`）:

- サイズ 20,516,282,464 bytes、SHA-256 `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`
  （`unsloth/Qwen4-35B-A3B-GGUF` の `UD-IQ4_XS/...-00001-of-00002.gguf` と一致）。
- Qwen4exp: 41 blocks（0〜39 が本体、40 は MTP/NextN で対象外）、expert 数 256、top-8。
- expert テンソルは 1レイヤあたり 3本:
  `ffn_gate_exps` [2048,512,256] IQ4_XS、`ffn_up_exps` [2048,512,256] IQ4_XS、
  `ffn_down_exps` [512,2048,256] Q4_K。合計 120 テンソル、**expert 総量 16,640 MiB**、
  1 expert あたり **1.624 MiB**。
- dense 重み（attention/SSM/shared expert/embedding/output など）は約 2.33GiB。
- **shard2（11.5GB）について**: ヘッダをHTTP Rangeで直接確認したところ、
  `UD-IQ4_XS/...-00002-of-00002.gguf` のテンソルは `per_layer_token_embd.weight` 1本のみ
  （[128, 160003584] IQ4_NL）でした。ローカル Engram ファイル
  `models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf`
  （11,520,258,240 bytes、SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`）は
  shard2 の LFS OID と完全一致しており、`--ple` で読み込まれるため
  `failed to open ...-00002-of-00002.gguf` の警告は無害です（モデル本体の欠落ではありません）。

容量の壁:

- RAM 16.88GB。OS/常駐プロセスで約4〜5GB、llama-server の基本RSSが約2.1〜2.6GB。
  実験では pageable 9,216MiB 追加でRAMピーク16.48GB・速度劣化（r34 pm9216）、
  実際に使える materialize は **約8.2〜9.2GB** が上限でした。
- VRAM 8GB（display込み）。dense 約2.3GB、KV/計算バッファ等を含めると
  MoEキャッシュは **4,224MiB 前後**が上限（4,352MiB はピーク7,960MiBで余裕が減り、
  速度改善も得られず。4,608MiB は他プロファイルでもピーク限界近傍）。
- したがって VRAM キャッシュは expert の約25%（2,601スロット相当）、
  RAM materialize を最大限使っても expert の約50〜55%をカバーするのが限界です。

## 2. ボトルネック実測（ローカル計測）

計測用の一時計装（`LLAMA_MOE_CACHE_TIME=1`、最終パッチにも同梱）で、
copyコールバック（ホストlookup + direct I/O + H2D）とGPU計算の時間を分解しました。

- テキスト3プロンプト（268 decodeトークン）での一例（r38: pm8192, cache 4224, seed有効）:
  - decode合計 10.77s、うち copy 合計 約6.5s（upload 約6.4s、ids同期 0.15s、plan 0.03s）。
  - upload は 1-token call で平均 0.61 ms/layer。fill合計 17,716 MiB のうち
    direct I/O 8,323 MiB、RAM→VRAM 9,393 MiB。
  - 実効レートは direct I/O 約1.7GB/s、pageable RAM→VRAM 約6.2GB/s
    （pinned化でRAM側が大きく改善: 後述）。
- **アップロードを一切行わない下限テスト**（`LLAMA_MOE_CACHE_SKIP_UPLOAD=1`、pm0、seed0）:
  decode 平均 **68.28 tok/s（14.7ms/token）**。
  これが現行のホストlookup構成（40レイヤごとの同期・GPU計算・plan）の計算下限です。
  実際の 25〜31 tok/s は「下限14.7ms + アップロード約12〜24ms/token」に相当します。
- NVMe（Samsung SSD 980 1TB、P:）の direct I/O 実測（512KiB ランダム、`FILE_FLAG_NO_BUFFERING`）:
  1スレッド 1.37GB/s、2スレッド 2.43、4 2.65、8 2.75、16 2.90GB/s。
  2MiB では 2スレッド以上で約3.0GB/s。
- 1レイヤのキャッシュミスは通常 1 expert = 3テンソル × 約0.53MiB の3ピース。
  レイヤごとにホストと同期してから読む現在の構造では同時実行が3〜6程度に制限され、
  実効 read は約1.7GB/s（理論値2.4〜2.8GB/s）にとどまります。
- `LLAMA_MOE_CACHE_DIRECT_IO=0`（mmap/page cache）は 10.38 / 6.87 tok/s（r33）で
  大きく悪化しました。16.6GB の expert を page cache に置けないためです。

## 3. 実装した最適化とアブレーション（テキスト3プロンプト、特に断りなしは平均 tok/s）

エンジン変更は `patches/qwen4-moe-cache-iq4xs-partial-materialize.patch`
（`src/llama-moe-cache.cpp`、219行追加）。主な機能:

1. `LLAMA_MOE_CACHE_MATERIALIZE_MB=N`: mmap の host expert テンソルを利用可能RAM
   （`LLAMA_MOE_CACHE_MATERIALIZE_RESERVE_MB`、既定1536MiBを残す）までレイヤ順に
   pageable RAM へ部分コピーし `model.adopt_buffer`。direct I/O を維持したまま、
   コピー済みテンソルの lookups を RAM から供給。
2. `LLAMA_MOE_CACHE_MATERIALIZE_PIN_MB=N`: 先頭N MiBを CUDA pinned host buffer
   （`ggml_backend_dev_host_buffer_type`）へコピー。失敗時は pageable にフォールバック。
   本機では 7,168MiB まで pinned 確保可、7,424MiB 以上は失敗（`cuMemHostAlloc` 実測）。
3. `LLAMA_MOE_CACHE_MATERIALIZE_ORDER=...`: materialize するレイヤの優先順。
   オフラインのキャッシュトレース（`LLAMA_MOE_CACHE_TRACE`、seed無効時のテキスト3本）で
   レイヤ別ミス数が多い上位20レイヤを先頭に配置。
   上位20: `0,1,2,3,4,5,8,12,13,14,18,22,23,25,26,29,35,36,38,39`。
4. `LLAMA_MOE_CACHE_LRU=1`: CRFクラスLRUの代わりに純粋LRUで victim 選択
   （既定は従来のクラスLRUのまま）。
5. 参考計装: `LLAMA_MOE_CACHE_TIME=1`（周期ログ）、トレースへの prefill seed 記録。
6. ホストlookup文脈（CPU share / trace / device lookup無効）でも部分materializeが動くよう、
   `init_device_lookup` がスキップするグループにも適用。

主要アブレーション（すべて同一手法: 単一RTX 2080 SUPER、cache 4224MiB、batch 2048/ubatch 1024、
kv_resident 8192、`--free-mem`、seed有効）:

| 実験 | 設定 | decode平均 | GPU peak | RAM peak | 備考 |
|---|---|---:|---:|---:|---|
| r34 pm0 | materializeなし, ClassLRU | 16.68 | 7,896 | 7.42GB | 全ミスがdirect I/O |
| r34 pm4096 | pageable 4096, ClassLRU | 20.67 | 7,896 | 12.07GB | |
| r34 pm6144 | pageable 6144, ClassLRU | 22.99 | 7,896 | 13.66GB | |
| r34 pm8192 | pageable 8192, ClassLRU | 25.10 | 7,896 | 15.26GB | direct I/O 8.3GB/268tok |
| r34 pm9216 | pageable 9216, ClassLRU | 22.98 | 7,896 | 16.48GB | RAM飽和で悪化 |
| r43 base2 | pageable 8192, ClassLRU | 23.48 | 7,958 | 16.25GB | 同日再計測 |
| r43 lru | + LRU | 24.16 | 7,958 | 16.09GB | hit 88.0%、read 15,487MB |
| r43 lru+order | + materialize order | 24.72 | 7,958 | 15.86GB | 同一hit、read 13,802MB (−11%) |
| r44 ctl | + order, pageable 8192 | 25.78 | 7,958 | 15.26GB | upload tok1 5.119s |
| r44 pin5632 | + 5632MiB pinned | 26.76 | 7,948 | 15.58GB | upload tok1 4.392s (−14%) |
| r45 m8704 pin5632 | materialize 8704 | 29.15 | 7,951 | 15.68GB | |
| r45 m9216 pin5632 | materialize 9216 | 30.53 | 7,951 | 15.89GB | |
| r46 m9728 pin6144 | materialize 9728 | 31.42 | 7,933 | 16.48GB | テキスト最良 |
| r46 m10240 pin5632 | materialize 10240 (実質9840) | 31.16 | 7,928 | 16.56GB | RAM限界 |

トレースによるキャッシュ方策の検証（seed無効、テキスト3本、2,601スロット）:

- seed無効・テキスト3本のトレースは MCT1 形式（`results/...` ではなくローカル一時ファイル）で
  取得し、ローカルのシミュレータで再生しました。結果は ClassLRU の hit 83.62%
  （misses 14,006、disk miss 7,005 / RAM側 7,001）に対し、
  純LRUは hit 85.41%（misses 12,472、disk miss 6,142 / RAM側 6,330）。
  LRUで総ミス −10.9%、diskミス −12.3%。
- レイヤ別のミス数は 185〜460 と大きな偏りがあり、ミス上位20レイヤをRAMへ優先配置すると
  diskミス 6,142→5,341（−13.0%）が得られる見込み（LRUトレース、実際のr43でも
  同一ヒットのまま direct I/O 8,323→6,810MiB）。
- 静的top-Nオラクル（seed0トレース）: top-2600でヒット78.4%にとどまり、
  時間的に適応するLRU/クラスLRU（83〜86%）の方が優れていました。
- CRF half-life 32〜512 の範囲では 32 がわずかに良い程度（83.98% vs 83.62%）。
  純LRUが最も良かったため、最終構成では `LLAMA_MOE_CACHE_LRU=1` を採用。

## 4. 最終プロファイル

- 名前付きチューニング: **`IQ4XS_131k_最適化`**（`tuning.json`）／対象キー
  `qwen4-35b-a3b|IQ4_XS|loop1|vision-on|ctx131072`
- 設定: `cache_mib=4224`, `batch=2048`, `ubatch=1024`, `threads=8`, `device=CUDA0`,
  `mmproj_device=CPU`, `layer_major=true`, `kv_resident=8192`, `trim=off`, `warmup=off`
- env:
  `CUDA_VISIBLE_DEVICES=0`, `LLAMA_QSA_COMPACT_INDEXER=1`,
  `GGML_CUDA_KV_RESIDENT_GATHER=1`, `LLAMA_LM_HOST_FAST=1`,
  `GGML_CUDA_HC_PROMPT_FUSE=1`, `LLAMA_MOE_CACHE_LRU=1`,
  `LLAMA_MOE_CACHE_MATERIALIZE_MB=9216`, `LLAMA_MOE_CACHE_MATERIALIZE_PIN_MB=6144`,
  `LLAMA_MOE_CACHE_MATERIALIZE_ORDER=0,1,2,3,4,5,8,12,13,14,18,22,23,25,26,29,35,36,38,39`
- 実測（3回）: 平均 26.16 / 中央値 26.44 / 25.53〜26.52 tok/s、text平均 30.69、
  画像平均 19.37（shapes 27.14 / screenshot 11.60）、load 平均 21.97s、
  GPU0 ピーク最大 7,945 MiB（displayベースライン630MiB込み）、
  System RAM ピーク 16.88GB、RSS ピーク 11.65GB、MoE hit 85.61%。
- 生成結果はベースラインと同一の回答（同一重み・同一ルーティング、キャッシュ方策のみ変更）。
- プロファイル定義（`models.json` の `qwen4-35b-a3b-iq4xs-loop` /
  `-iq4xs-loop-vision`）にも同じ batch/ubatch/cache/env と注記を反映済み。

## 5. 不採用・逆効果だった案（根拠）

- **DFlash2（IQ4_XS）**: pm0・cache3712で平均12.59 tok/s（通常16.68）、draft受理率49.49%、
  読み出し13.5〜14GB/prompt。投機検証で1ステップのexpert和集合が増え、ディスク律速では
  読み出し量が25〜30%増えて逆効果でした（r33）。ディスク削減後も投機の計算・VRAM消費が
  キャッシュ容量を削るため採用せず。
- **CPU share（materializedレイヤのミスをCPU計算）**:
  Qwen4のHadamard-folded expertでもCPU部分計算を許可する実験を追加して検証。
  出力は整合し、CPUミスでVRAMキャッシュを汚さない効果もありましたが、
  CPU消費が1リクエストあたり20〜25 CPU秒に増え、H2D削減分と相殺。
  r43 cpu0.4: 25.35（base 24.16、cpu0.2 22.27）、r45 pinned+cpu0.4: 26.90（pinのみ26.76）。
  明確な利得がないため最終パッチからは除外。
- **DFlash2無しのDFlashドラフト・MTP**: 使用せず。
- **VRAMキャッシュ 4,352MiB**: 5プロンプト1回で24.84 tok/s（r47 B）、
  4,224MiBの27.76（r47 A）より悪化。ピーク7,960MiBで余裕も減少。
- **pageable 9,216MiB以上（非pinned）**: テキストのみpm9216で22.98（pm8192 25.10）と悪化。
  pinned + 9.2GB はテキスト30.53まで伸びるが、5プロンプトではRAMピーク16.88GBに到達。
- **全pinned 7,072MiB（U1）**: テキスト26.25、フル21.49。pageableを無くしても
  image_screenshotの低下は防げませんでした（§6）。
- **マルチディスクへの同一ファイル複製による読み出し分散（未実装・検討のみ）**:
  実測でセカンダリは SATA CSSD 約400〜470MB/s、USB SanDisk 約245MB/s。
  1ミス=3×0.53MiB を分散すると各ディスクQDepthが1になり、
  NVMe単体QDepth3（約2.4GB/s）を上回る見込みが乏しいため不採用。
- **vLLM的なバッチ/並列**: 単一リクエスト・単一GPUのdecodeでは適用不可。
- **in-graph lookup / device lookup**: Qwen4は `model.hdmd.rot` が非空（Hadamard-folded）で
  in-graphが明示的に無効、device lookup は host expert の pinned 登録が16.6GB必要で不成立。

## 6. 5プロンプト計測の振れ（image_screenshot）と限界

同一設定でも `image_screenshot` の decode が大きく変動しました:

| 実行 | 構成 | image_shapes | image_screenshot | 5プロンプト平均 | GPU peak |
|---|---|---:|---:|---:|---:|
| r47 A | m9216 pin6144, cache4224 | 27.16 | 19.96 | 27.76 | 7,939 |
| r47 B | m9216 pin6144, cache4352 | 25.78 | 10.60 | 24.84 | 7,960 |
| r48 | m8192 pin6144 | 25.47 | 18.55 | 26.17 | 7,916 |
| r48 | m7680 pin5632 | 24.55 | 21.56 | 26.11 | 7,938 |
| r49 F | m9728 pin6144 | 27.14 | 8.71 | 25.84 | 7,937 |
| r49 H | ベースライン pageable8192 | 22.15 | 4.40 | 20.98 | 7,937 |
| r50 T1 | m7680 pin7168 | 24.05 | 4.52 | 22.18 | 7,937 |
| r51 U1 | 全pinned 7072 | 22.91 | 5.78 | 21.49 | 7,940 |
| r52 | 画像のみ, 全pinned 7072 | 23.34 | 3.88 | - | - |
| r53 | m9216 pin6144 | 26.67 | 12.13 | 25.87 | 7,940 |
| 最終3回 | m9216 pin6144 | 27.14 | 11.60 | 26.16 | 7,945 |

- 遅い回では `copy` の内訳のうちアップロード時間が画像prefill直後から
  1-tokenあたり 0.4ms → 1.0〜1.2ms/layer に増加し、direct I/O 読み出しが
  実効 0.3GB/s 程度まで低下していました（r49 H/T1、r50 T1/T2、r51 U1の `time@` ログ）。
  ヒット数・ミス数・読み出しバイト数は速い回とほぼ同一です。
- 全pinned（pageable materialized 0）でも再現したため、単純な「pageableキャッシュの
  pagefile追い出し」だけでは説明できません。画像prefill（1396トークン、CPU mmprojで
  約60秒・CPU時間230秒前後、プロセスRSSが+2.5GB、RAMピーク16.6〜16.9GB）後の
  ホスト側メモリ/IO状態が影響していると見られますが、OS内部の原因は完全には特定できていません。
- 対策として、`LLAMA_MOE_CACHE_MATERIALIZE_MB` は利用可能RAMから自動クランプされるため、
  搭載RAMが少ない環境や他アプリが動いている環境では自動的に materialize 量を減らします。
  画像プロンプトのdecode速度を最優先する場合は materialize を 7680MiB 程度に下げる選択肢があります
  （r48: 26.11 tok/s、screenshot 21.56）。

## 7. なぜ 50 tok/s に届かないか（定量）

最終構成の1トークンあたりの時間はおよそ:

- 計算・同期の下限（アップロード無し実測）: **14.7 ms/token**（68.28 tok/s）
- アップロード: 最終構成のテキストでは 5プロンプト合計22.7GBのうち大半がキャッシュミス由来。
  VRAMキャッシュ 4,224MiB（2,601スロット、expertの25.4%）のヒット率85.6%でも
  1トークンあたり約40回の expert ミスが発生し、1回1.624MiBの転送が必要。
  実効 mix（direct I/O 〜1.7GB/s + RAM H2D 6〜12GB/s）で **12〜24 ms/token**。
- 合計 **26〜39 ms/token（25〜38 tok/s）** が現行アーキテクチャの範囲で、
  50 tok/s（20 ms/token）にはアップロードを約4分の1（≦5ms/token）にする必要があります。
- VRAMキャッシュを増やすには dense重み（約2.3GB）とdisplay/KVを削るしかなく、
  MoEキャッシュは最大でも4.4GB前後。RAM materializeを増やすには16.88GBの物理RAMと
  OS/エンジン常駐分（合計5〜6GB）が壁で、9.2〜9.8GBを超えるとRAM飽和・ページングで劣化。
  残る expert はディスクに置くしかなく、direct I/O の同時実行はレイヤ単位の同期で
  3〜6程度に制限されます。
- 50 tok/sを狙うには、たとえば (a) 32GB級RAMでの全expert常駐（VRAMキャッシュだけで済む）、
  (b) VRAM 16GB級GPU、(c) expert単位の2階層RAMキャッシュ＋prefill seed＋CPU計算の併用など
  アーキテクチャ変更が必要です。単一RTX 2080 SUPER 8GB / RAM 16.88GB固定では、
  **IQ4_XSの最善は本プロファイル（5プロンプト平均26.16 tok/s、テキストのみ30.69 tok/s）** です。

## 8. 再現方法・成果物

- エンジン: `scripts/build_qwen4_loop.ps1` が
  1) `patches/qwen4-mix-ed41b12-loop.patch`
  2) `patches/qwen4-dflash2-adaptive-skip.patch`
  3) `patches/qwen4-moe-cache-iq4xs-partial-materialize.patch`
  を順に適用してビルド（CUDA 13.5.79、sm_75、MSVC 19.51）。
  既存のビルド済み `vendor/llama-qwen4-loop/llama-server.exe` も更新済み。
- 計測: `scripts/single_gpu_bench.py`（`ServerManager` 経由、単一llama-server、
  0.05〜0.2s周期でnvidia-smi / RAM / RSS / プロセス読み出し量を記録）。
  実行例:
  ```powershell
  .venv\Scripts\python.exe scripts\single_gpu_bench.py `
    --candidates <cand.json> --out results\single_gpu_8gb_20270102 `
    --prompt-set full --free-mem --quant IQ4_XS --load-timeout 600
  ```
- 生データ: `results/single_gpu_8gb_20270102/raw/`（最終3回・ベースライン・
  テキストアブレーションのJSONとログ）、集計 `results/single_gpu_8gb_20270102/summary.json`。
- 名前付きチューニング: `tuning.json` の `IQ4XS_131k_最適化`。
- 注意: 131,072 は設定コンテキストであり、131kを満杯にした長文stress testのdecode速度ではありません
  （docs/39, 40と同じ5プロンプトの短いベンチマーク）。画像2本はCPU mmprojのため
  `image_screenshot` のprefillに約60〜70秒かかります（decode速度とは別）。8GB VRAM判定は
  display込みの `nvidia-smi memory.used` ピークで、今回の全実行で最大 7,960 MiB（§6の参考実行）でした。
- Web検索は不使用。ローカル実測・ローカルソース、および Hugging Face 公式URLの直接取得のみ。
