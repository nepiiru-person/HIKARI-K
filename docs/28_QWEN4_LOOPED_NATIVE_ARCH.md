# Looped-Qwen4 ネイティブWindowsアーキテクチャ（Unsloth mix + loop v2.2）

作成: 2026-12-20

## 0. 結論（ローカル実測）

Qwen4-35B-A3B の既存 GGUF を変更せず、Looped-Qwen4（Jason Titus v2.2 loop file）を
**Windowsネイティブの高速エンジン**で動かし、**150kフル（約151k tokens）で loop 3 の目標を達成**した。

| モデル | Loop | Prompt tokens | Prefill tok/s | Decode tok/s | VRAM peak | プロセスRSS peak | 目標 |
|---|---:|---:|---:|---:|---:|---:|---|
| **UD-IQ2_XXS** | 3 | 151,119（128生成） | **408.29** | **16.49** | 7,810 MiB | **4,842.2 MB** | ≥15 tok/s 達成 |
| **UD-IQ1_S** | 3 | 151,121（128生成） | **521.68** | **23.46** | 7,608 MiB | **4,987.3 MB** | ≥20 tok/s 達成 |

- 条件: RTX 2080 SUPER 8GB（sm75）、i3-12100F、RAM 16GB、ctx 163,840、Q4_0 KV、
  `LLAMA_QSA_COMPACT_INDEXER=1`、MoE GPUキャッシュ 2048MiB、RSS 5,000MB超で
  `EmptyWorkingSet` トリム、`--no-mmproj`（テキスト専用）、greedy、
  `enable_thinking=False`、`--loop-cd 0`。
- 生成結果は両モデルとも正常な英文（海洋の段落、128 tokens）。NaNや非有限ロジットは出ていない。
- 追加のメモリ実測: IQ2 は before 8.02GB → システムピーク 14.84GB、IQ1_S は before 7.90GB →
  13.96GB（他アプリ・ページキャッシュ込みのシステム使用量）。プロセスRSSピークは両方とも5GB未満。
  詳細は結果JSONを参照。
- **追加高速化（2026-12-22, `docs/32_QWEN4_LOOP3_KV_GATHER.md`）**:
  `GGML_CUDA_KV_RESIDENT_GATHER=1` と `cache3584 + kv-resident8192` により、
  IQ2_XXS **prefill 437.62 / decode 23.84 tok/s**、IQ1_S **prefill 566.35 / decode 29.41 tok/s**（loop3時点）。
- **IQ1_S 30 tok/s超（2026-12-23, `docs/34_QWEN4_IQ1_30TPS.md`）**:
  IQ1_Sをloop2（推奨）に変更し、150kでテキスト **decode 33.33 tok/s**、
  150k＋画像 **decode 31.32 tok/s**（CPU mmproj + cache4096）。IQ2はloop3のまま。

### 短いプロンプトでの確認（ctx 131,072、約1,958 tokens、64生成、cache 2048、trim5G）

| モデル | Prefill tok/s | Decode tok/s | VRAM peak | RSS peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|
| IQ2_XXS loop 3 | 226.83 | 18.58 | 7,373 MiB | 3,418.3 MB | 94.6% |
| IQ1_S loop 3 | 335.51 | 26.77 | 7,169 MiB | 2,946.5 MB | 95.7% |

- 参考（ネイティブビルドの妥当性確認）: loopなしの IQ2_XXS、352 tokens で
  prefill 106.84 / decode 31.04 tok/s。同じ条件で既存 Unsloth prebuilt（`vendor/llama-unsloth-older`）は
  prefill 103.04 / decode 32.54 tok/s で、ビルド間の大きな速度差はなかった。
- パッチ修正の効果（同じ IQ2_XXS 352 tokens、cache2048、trim5G）:
  `shares_layer_weights()` ガードを外す前は prefill 39.04 / decode 16.68 tok/s、
  外した後は prefill 52.14 / decode 17.20 tok/s。短い351 tokensでは固定オーバーヘッドが大きく、
  8k文字プロンプト（1,958 tokens）では prefill 226.83 tok/s まで伸びた。

## 1. アーキテクチャ

```
Windows (RTX 2080 SUPER 8GB / i3-12100F / RAM 16GB)
├─ vendor/llama-qwen4-loop/llama-server.exe   ← ネイティブ実行エンジン
│    = ggml-org/llama.cpp b13171 (88405c1)
│    + Unsloth mix b13171-mix-ed41b12 (232 pins, SETHASH ed41b12)
│    + Looped-Qwen4 loop patch + 統合修正2点
│    + CUDA 13.5 / MSVC 19.51 ビルド (sm75)
├─ 既存モデル（変更なし）
│    ├─ Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf + 共有 Engram
│    └─ Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf + 共有 Engram
├─ vendor/looped-qwen4/looped-qwen4-loop.gguf  ← 既存のloopアダプタ (v2.2)
├─ scripts/qwen4_loop.py             ← 起動/停止/状態/smoke/logs + RSSトリム監視
├─ scripts/serve_qwen4_loop.ps1      ← PowerShell 起動ラッパー
├─ scripts/stop_qwen4_loop.ps1       ← PowerShell 停止ラッパー
├─ scripts/build_qwen4_loop.ps1      ← ソース取得+パッチ適用+CMake/Ninjaビルド
├─ patches/qwen4-mix-ed41b12-loop.patch  ← 再現用の統合パッチ
└─ OpenAI互換 API: http://127.0.0.1:8765/v1
```

- 実行エンジンは **WSLを使わないWindowsネイティブ**。WSL2は既定VM RAMが7.6GiBで、
  CUDAのホストメモリマップが失敗しやすいため、実測ではWSL内でloop3の非有限ロジットや
  大きく低下した速度に当たった。ネイティブWindowsでは同じソースが安定して動作した。
- サーバーは `LLAMA_QSA_COMPACT_INDEXER=1`（QSA indexerの省メモリ・チャンク処理）、
  `--cpu-moe --lazy-mode on -ot per_layer_token_embd=CPU --fit off`、
  `--moe-cache-mib 2048`、`--loop-file ... --loop 3 --loop-cd 0` で起動する。
- プロセスRSSを5,000MB超で下げる監視プロセス（`qwen4_loop.py _trim`、またはGUIの
  ServerManager内スレッド）が `EmptyWorkingSet` を実行する。これが6GB級RAM目標の一部。

## 2. 実装上の修正点（ローカル検証済み）

1. **`post_arch_tensors` の loop1 クラッシュ修正**
   - `llama_model_qwen4exp::post_arch_tensors()` は `loop_passes > 1` のときだけ
     追加キャッシュスロットへレイヤーを共有する。`loop_passes <= 1` で早期returnする。
   - 修正前は `--loop 1`（loop fileなし）で `layer_phys()` の剰余演算が0除算（SIGFPE）していた。
2. **共有レイヤーの選択的expert copyを再有効化**
   - `llama_context::sched_copy_experts_impl()` のガードを Unsloth mix が持つ
     `ggml_backend_sched_get_n_copies(...) > 1` のみに戻し、
     `LLM_ARCH_INKLING2_LOOP || shares_layer_weights()` 条件を外した。
   - Unsloth の `llama_model_shared_host_views()` が loop の各訪問に別ビューを割り当てるため、
     共有重みでもfallbackコピーがstale device copyを読まない。
   - これによりネイティブloop3のprefillが改善した（上記 39.04→52.14 tok/s、351 tokens）。
3. **ネイティブビルド環境**
   - このマシンのVisual Studioは 18 / MSVC 19.51 で、CUDA 12.8の `nvcc` は
     `-allow-unsupported-compiler` を付けても `cudafe++` がアクセス違反で失敗した。
   - CUDA Toolkit **13.5** の公式WindowsインストーラをWeb検索で確認・取得し（SHA-256一致）、
     7-Zipで展開してポータブルなツールキットとして使用。MSVC 19.51 + CUDA 13.5でビルド成功。
   - `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON
     -DBUILD_SHARED_LIBS=OFF`。実行には同じディレクトリへ `cublas64_13.dll` /
     `cublasLt64_13.dll` / `cudart64_13.dll` を配置する（ビルドスクリプトがコピーする）。

## 3. ビルドと起動

### 3.1 ビルド（再現用）

前提: Visual Studio 18（MSVC + CMake + Ninja）、CUDA Toolkit 13.5。
CUDAを標準外の場所に展開した場合は `-CudaRoot` を指定する。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_qwen4_loop.ps1 `
  -CudaRoot "C:\path\to\cuda-13.5" -Jobs 6
```

- ベースの `b13171`（`88405c1`）を `.build\qwen4-loop-src` に取得し、
  `patches\qwen4-mix-ed41b12-loop.patch` を適用して `.build\qwen4-loop-build` でビルドする。
- 生成物は `vendor\llama-qwen4-loop\llama-server.exe` と必要DLLへコピーされる。
- パッチ適用・configureだけを確認する場合は `-ConfigureOnly` を付ける。

### 3.2 起動・停止

```powershell
# IQ2_XXS + loop3 + ctx163840 + cache2048 + RSS 5GB trim（既定）
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2

# IQ1_S + loop2（既定）
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1

# 動作確認・ログ・停止
.\.venv\Scripts\python.exe scripts\qwen4_loop.py status --port 8765
.\.venv\Scripts\python.exe scripts\qwen4_loop.py smoke --port 8765 --max-tokens 64
.\.venv\Scripts\python.exe scripts\qwen4_loop.py logs -n 60
powershell -ExecutionPolicy Bypass -File scripts\stop_qwen4_loop.ps1
```

- 既定ポートは 8765（OpenAI互換 `/v1`）。`-Port` / `HIKARI_LLAMA_PORT` で変更可能。
- `-Vision` / `-Mmproj` を付けると画像プロジェクタ（mmproj-F16）を有効化する。VRAM確保のため
  `cache=1792` + `kv-resident8192` に切り替わり、ctx163,840で `docs/gui.png` の画像説明に成功した
  （VRAMピーク約7,970MiB。150kフル入力＋画像は未検証、詳細は `docs/31_QWEN4_LOOP_VISION.md`）。
- GUIにも `qwen4-35b-a3b-iq2-xxs-loop-vision` / `qwen4-35b-a3b-iq1s-loop-vision` を追加し、
  「Vision: 対応（画像添付可）」として画像添付ボタンが有効になる。
- 画像高速化の最新構成は `docs/33_QWEN4_LOOP_VISION_SPEED.md`（`-loop-vision` 1プロファイルでctx<65536/>=65536を自動切替）。
- GUI（WPF）にも以下のプロファイルを追加した:
  - `qwen4-35b-a3b-iq2-xxs-loop`（loop3 / ctx163840 / cache2048 / trim5G）
  - `qwen4-35b-a3b-iq1s-loop`（loop3 / ctx163840 / cache2048 / trim5G）
  - GUIの Load / Eject から起動・停止でき、ServerManagerが同じRSSトリムを実行する。

### 3.3 再現計測コマンド（IQ2 150kの例）

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 --no-mmproj `
  --prompt-chars 619000 --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--moe-cache-mib 2048 --loop-file vendor\looped-qwen4\looped-qwen4-loop.gguf --loop 3 --loop-cd 0" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_native_loop_iq2xxs_loop3_c2048_trim5g_full150k.json
```

- IQ1_Sは `--profile qwen4-35b-a3b-131k` を使う。
- 150kプロンプトは `datasets/gutenberg` の英文619,000文字 + nonce + 質問。実測prompt tokensは
  IQ2 151,119 / IQ1_S 151,121。

## 4. 実測結果の詳細

### 4.1 150kフル（ctx 163,840、128生成、cache 2048、trim5G）

| 項目 | IQ2_XXS loop3 | IQ1_S loop3 |
|---|---:|---:|
| Prompt tokens | 151,119 | 151,121 |
| 生成 tokens | 128 | 128 |
| Prefill tok/s | **408.29** | **521.68** |
| Decode tok/s | **16.49** | **23.46** |
| 合計時間 | 377.96 s | 295.23 s |
| VRAM peak（GPU0） | 7,810 MiB | 7,608 MiB |
| プロセスRSS peak | 4,842.2 MB | 4,987.3 MB |
| リクエスト後RSS | 4,455.1 MB | 4,045.8 MB |
| private peak | 12,588.2 MB | 11,907.0 MB |
| MoE cache hit / miss | 68,877 / 4,283（94.1%） | 69,672 / 3,488（95.2%） |
| MoE upload bytes | 4.01 GB | 2.66 GB |
| トリム回数 | 1 | 1 |
| システムRAM before → peak | 8.02 → 14.84 GB | 7.90 → 13.96 GB |

### 4.2 短いプロンプト（ctx 131,072、約1,958 tokens、64生成、cache 2048、trim5G）

| 項目 | IQ2_XXS loop3 | IQ1_S loop3 |
|---|---:|---:|
| Prefill tok/s | 226.83 | 335.51 |
| Decode tok/s | 18.58 | 26.77 |
| VRAM peak | 7,373 MiB | 7,169 MiB |
| RSS peak | 3,418.3 MB | 2,946.5 MB |
| MoE hit率 | 94.6% | 95.7% |

### 4.3 結果ファイル

- `results/memory_qwen4_native_loop_iq2xxs_loop3_c2048_trim5g_full150k.json`
- `results/memory_qwen4_native_loop_iq1s_loop3_c2048_trim5g_full150k.json`
- `results/memory_qwen4_native_loop_iq2xxs_loop3_8k_c2048_trim5g.json`
- `results/memory_qwen4_native_loop_iq1s_loop3_8k_c2048_trim5g.json`

## 5. 注意・未検証・Web確認との区別

### ローカル実測で言えること
- IQ2_XXS / IQ1_S の既存GGUF + loop file（loop 3, LoopCD 0）で、150kフル・128生成の
  decodeがそれぞれ 16.49 / 23.46 tok/s。要求の 15 / 20 tok/s を満たす。
- loop 3 の150kで、プロセスRSSピークは5GB未満（trim watchdog 1回）。VRAMは8GB上限まで
  残り約380〜580MiBで、IQ2は特に余裕が小さい。
- ネイティブWindowsビルドは既存Unsloth prebuiltと同程度のloopなし速度（短文比較）。

### 未検証・注意
- **loop3 + mmproj（画像入力）の150kフル入力**は未検証（ctx163,840・短い入力＋画像は `docs/31` で動作確認済み。
  VRAMピーク約7,970MiBのため大きい画像や他アプリ併用時はOOMリスクあり）。
- **loop3の品質ベンチマーク**（HumanEval/MMLU/MBPP等）は今回未実施。ストレートな英文生成の
  確認のみ。loopなしの既存IQ2/IQ1品質結果は `docs/25` / `docs/26` を参照。
- **loop 2** や `loop_cd != 0`、thinking有効時の速度・品質は今回の目標外で未計測。
- 速度は他アプリのRAM/GPU使用量、ページキャッシュ状態で変動する。今回は before used 7.9〜8.0GB、
  WSL停止状態で計測した。システムRAMピークは他アプリ込みの値であり、モデル＋サーバー単体の
  使用量はプロセスRSS（約4.8〜5.0GB）を参照。
- `cudaHostRegister` のホストマップは今回の実行でも一部失敗したが、フォールバック経路で
  正常に生成され、150k速度目標を満たした。WSL内ではこの経路が不安定だったため、最終実行環境は
  Windowsネイティブとした。

### Web確認事実（今回の新規検索）
- CUDA Toolkit 13.5.0 Windowsインストーラ:
  `https://developer.download.nvidia.com/compute/cuda/13.5.0/local_installers/cuda_13.5.0_windows_x86_64.exe`
  （Web検索で公式配布URLを確認し、ダウンロードしたファイルのSHA-256が
  `7788a8581fe50ff29e9df507c44a2a9d1ae3b6b0fe2de3c7e4d8fa3c2d12f292` に一致した）。
- Looped-Qwen4（v2.2 loop file、3パスで総合品質は通常Qwen4とほぼ同等、planning/bugfixで思考トークン
  約半分、数学・競技コードで約1.8倍時間）とUnsloth prebuiltのピン留め最適化は、既存の
  ローカルWeb調査記録 `docs/27_LOOPED_QWEN4_TRIAL.md` / `docs/24_QWEN4_UNSLOTH_150K_20TPS.md`
  のWeb確認済み情報を参照（今回のセッションで新しくWeb検索したのはCUDA 13.5の配布確認）。
- 上記以外の考察・推測は本ドキュメント内で「推測」と明記した部分に限る。
