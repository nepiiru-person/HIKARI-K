# Qwen4 IQ2_XXS loopなし 画像150k 計測と高速化

作成: 2026-12-23

対象: IQ2_XXS（`Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`）、loopなし（`--loop 1`、loopファイルなし）。
環境: RTX 2080 SUPER 8GB / i3-12100F / RAM 16GB、Windows native
`vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、CUDA sm75）。
ctx 163,840、`docs/gui.png` 添付、151k級Gutenberg長文（prompt-chars 619000）、max 128生成、
CPU mmproj（`--no-mmproj-offload`）、`GGML_CUDA_KV_RESIDENT_GATHER=1`、kv-resident8192、
ubatch4096、threads8、mtmd-batch4096、RSS 5,000MB超でEmptyWorkingSetトリム。
ローカル実測のみで、**Web検索は使用していない**。

## 0. 結論（ローカル実測）

| 構成 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|---:|
| 初期設定（cache4096、batch4096） | 813.81 | 21.93 | 193.26 | 7,613MiB | 6,971.5MB | 85.6% |
| **最適化後（cache4608、batch8192 + LM_HOST_FAST + HC_PROMPT_FUSE）** | **924.14** | **26.73** | **169.90** | 7,841MiB | 7,225.8MB | **88.6%** |

- 初期比: prefill **+13.6%**、decode **+21.9%**、合計時間 **-12.1%**。
- 26.73 tok/sは30 tok/s未満。今回の条件・現行アーティファクトでは30には届いていない。
- 応答はHIKARI-Kの3ペインUIを正常に説明（HTTP 200、非有限ロジットなし）。
- 最適化構成は、`qwen4_loop.py --profile iq2 --loop 1 --vision-long` の既定値に組み込んだ。
- GUIの「Qwen4 35B-A3B」統合エントリでも、量子化=IQ2_XXS / 画像=ON / ctx>=65536 / loop=1を選ぶと
  この最適化設定（cache4608 + batch8192 + `LLAMA_LM_HOST_FAST` / `GGML_CUDA_HC_PROMPT_FUSE`）が自動適用される。

## 1. 初期計測（cache4096、batch4096）

| 項目 | 値 |
|---|---:|
| Prompt tokens | 152,377 |
| 生成 | 128 |
| Prefill | 813.81 tok/s |
| Decode | 21.93 tok/s |
| 合計時間 | 193.26秒 |
| VRAM peak | 7,613MiB |
| RSS peak | 6,971.5MB（ロード直後、リクエスト後3,631.5MB） |
| システムRAM peak | 15.74GB（他アプリ込み） |
| MoEキャッシュ | hit 35,625 / miss 5,977（85.6%）、upload 5.65GB |

- loopなしで起動し、ログに `qwen4exp loop:` のパス実行行は出ていない（`--loop 1`）。
- ログには `ggml_cuda_host_map: failed to map 8880.00 MiB / 4944.00 MiB of host memory: out of memory` と
  `CUDA0 cannot map the host experts ... host lookups` が出た。ホストRAM不足でdevice lookupが使えない。

## 2. 高速化の試行（150k画像、ローカル実測）

| 試行 | Prefill | Decode | 合計秒 | VRAM peak | 結果 |
|---|---:|---:|---:|---:|---|
| cache4352 / 4608、batch4096 | — | — | — | 7,970〜7,974MiB | プロンプト中にGPU OOM |
| kv-resident 16384、cache4096 | 165.60 | 15.66 | 928.74 | 7,974MiB | 大幅悪化、不採用 |
| batch12288 + cache4608 + 2 env | 887.10 | 26.07 | 176.91 | 7,681MiB | b8192よりdecode・合計とも劣る |
| batch8192 + cache4864 + 2 env | 224.83 | 27.07 | 682.70 | 7,971MiB | VRAM逼迫でprefill崩壊、不採用 |
| **batch8192 + cache4608 + 2 env** | **924.14** | **26.73** | **169.90** | **7,841MiB** | **採用** |
| 参考: batch8192 + cache4608（envなし） | 130.91 | 21.09 | 1,170.41 | 7,976MiB | prefill崩壊、env必須 |

- 2 envは `LLAMA_LM_HOST_FAST=1` と `GGML_CUDA_HC_PROMPT_FUSE=1`。
  batch8192でlayer-majorプロンプト経路を有効にし、VRAMピークを7,841MiBに抑えて
  prefill 924 tok/sを維持するために必要だった（envなしは7,976MiBでprefill 131 tok/s）。
- cache4608 + batch8192でMoE hit率が85.6→88.6%、upload 5.65→4.56GBへ改善。
- 試したが不採用/対象外:
  - `LLAMA_FA_POS_MASK=1` はQwen4では有効化ログが出ず対象外。
    （1回だけ29.78 tok/sが出たが、同一設定の再計測では再現せず、実行状態のばらつきと判断）
  - `GGML_CUDA_FA_Q8_INLINE=1` はq8_0 KV/Gemma向けで、今回のq4_0 KVには対象外。
  - `GGML_CUDA_MOE_DOWN_OVERLAP=1` は対応quant（Q4_K/Q5_K等）外で対象外。
  - kv-resident 16384はVRAM逼迫によりprefillが大幅低下。
- 1条件・1回の比較のため±数%の変動はある。初期設定の再計測は decode 23.50 tok/s（prefill903.38）だった。

## 3. 採用した構成

### 計測コマンド（最適化後）

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
$env:GGML_CUDA_KV_RESIDENT_GATHER = "1"
$env:LLAMA_LM_HOST_FAST = "1"
$env:GGML_CUDA_HC_PROMPT_FUSE = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 `
  --image docs/gui.png --prompt-chars 619000 --question "Briefly describe the attached image." `
  --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--no-mmproj-offload --moe-cache-mib 4608 --kv-resident 8192 --batch-size 8192 --ubatch-size 4096 --threads 8 --mtmd-batch-max-tokens 4096 --loop 1" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4608_b8192_gather_full150k.json
```

### ランチャー既定値（`scripts/qwen4_loop.py`）

- `--profile iq2 --loop 1 --vision-long` で以下を自動設定:
  - loopなし（`--loop 1`、`--loop-file` なし）
  - CPU mmproj（`--no-mmproj-offload`）、cache4608MiB、batch8192、ubatch4096、kv-resident8192、threads8、mtmd4096
  - `GGML_CUDA_KV_RESIDENT_GATHER=1`、`LLAMA_LM_HOST_FAST=1`、`GGML_CUDA_HC_PROMPT_FUSE=1`
- 例: `powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -Loop 1 -VisionLong`
- IQ2 loop2/loop3のVision長文（cache3584/batch4096）とIQ1の設定は変更なし。

## 4. 結果JSON

- 最適化後: `results/memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4608_b8192_gather_full150k.json`
- 初期設定: `results/memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4096_gather_full150k.json`

## 5. 注意・未検証

- 画像1枚（docs/gui.png）・固定長文・max 128生成の1条件。他解像度・複数画像・継続会話は未検証。
- 品質ベンチマークは未実施。速度のみの比較。
- VRAMピーク7,841 / 8,192MiB（余裕351MiB）。他GPUアプリ併用時はOOMリスクがある。
- 速度は他アプリのRAM/GPU使用量・ページキャッシュ状態で変動する。

## 6. 2026-12-28 更新

IQ2_XXS loop1 の Vision 長文既定を、GPU1 mmproj + cache4608 + batch4096 + ubatch2048 +
layer-major明示 + ロード後1回トリム + 汎用14プロンプト自動ウォームアップへ変更した。
TUIテスト行列（ctx131072、Vision ON、短〜中プロンプト）では5プロンプト平均62.59〜64.28、
最低57.43〜58.42、最高67.79〜68.91 tok/sを確認。ロード込み48〜49秒。
65+ tok/sは最高値（text_en）のみで、5プロンプト平均は65未満（詳細 `docs/36`）。
詳細と注意点は `docs/36_QWEN4_IQ2_LOOP1_50TPS.md` を参照。
本ドキュメントの150k級フル長文＋画像の計測値は旧CPU mmproj構成のもので、新既定での再検証は未実施。
