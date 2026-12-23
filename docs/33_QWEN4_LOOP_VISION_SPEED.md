# Looped-Qwen4 画像入力（Vision）高速化

作成: 2026-12-22
更新: 2026-12-23（IQ1をloop2 + cache4096に変更し、150k＋画像で31.32 tok/s。詳細 `docs/34_QWEN4_IQ1_30TPS.md`）

対象: `vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、native Windows）、IQ2=loop3 / IQ1=loop2、ctx163,840。
画像: `docs/gui.png`（1440x900）。`--no-mmproj` なし、RSS 5,000MB超でEmptyWorkingSetトリム、`LLAMA_QSA_COMPACT_INDEXER=1`。
ローカルソースとローカル実測のみで、Web検索は使用していない。

## 0. 結論（ローカル実測）

画像入力は `*-loop-vision` 1プロファイルに統合し、コンテキスト長で構成を自動切替する（ctx<65536: GPU0 mmproj、ctx>=65536: CPU mmproj）。
両構成とも `GGML_CUDA_KV_RESIDENT_GATHER=1` を適用した。

| プロファイル | 構成 | 得意な場面 | 画像の実測 |
|---|---|---|---|
| プロファイル `*-loop-vision` | 画像入力を1プロファイルに統合（ctxで自動切替）。IQ2=loop3 / IQ1=loop2。ctx<65536: GPU0 mmproj + cache1792 + kvres8192 + GATHER=1 + threads4。ctx>=65536: CPU mmproj (`--no-mmproj-offload`) + cache (IQ2 3584 / IQ1 4096) + kvres8192 + GATHER=1 + threads8 + mtmd4096 | 短〜中コンテキストは画像エンコード重視、長文はdecode重視 | 短い画像入力: IQ2 19.97秒 / IQ1(loop2) 10.61秒。150k＋画像: IQ2 decode **15.49** tok/s・396.97秒 / IQ1(loop2) decode **31.32** tok/s・217.93秒 |

- IQ2の150k＋画像では、ctx>=65536のCPU mmproj設定がctx<65536のGPU0構成より **decode約2倍（7.73→15.49 tok/s）**、合計時間 **423.72→396.97秒**。
- IQ1(loop2)の150k＋画像（ctx>=65536、cache4096）は **decode 31.32 tok/s**、217.93秒。旧loop3/cache3584の24.28 tok/sから改善した。
- テキスト用プロファイルの最新値は IQ2 23.84 / IQ1 **33.33** tok/s（IQ1はloop2、`docs/34_QWEN4_IQ1_30TPS.md`）。
- IQ2_XXS loopなし（`--loop 1`）の150k＋画像は最適化後 **prefill 924.14 / decode 26.73 tok/s**・169.90秒、VRAM 7,841MiB（初期21.93 tok/s、`docs/35_QWEN4_IQ2_LOOP1_VISION.md`）。
- 応答は全条件でHIKARI-KのUIを正しく説明し、HTTP 200・非有限ロジットなし。

## 1. 短い画像入力（prompt約1,606〜1,607 tokens、max64生成）

| 構成 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak |
|---|---:|---:|---:|---:|
| IQ2 GPU0 mmproj + cache1792 + GATHER=1 | **103.91** | 14.17 | **19.97** | 7,233MiB |
| IQ2 同構成 GATHERなし（以前のVision既定） | 48.59 | 11.22 | 38.78 | 7,967MiB |
| IQ2 CPU mmproj + cache3584 + GATHER=1（threads4） | 28.40 | 18.07 | 60.09 | 7,881MiB |
| IQ2 CPU mmproj + cache3584 + GATHER=1（threads8+mtmd4096） | 40.58 | 19.63 | 42.82 | 7,881MiB |
| **IQ1 loop2 GPU0 mmproj + cache1792 + GATHER=1** | **206.70** | 22.60 | **10.61** | 6,601MiB |
| IQ1 loop3 GPU0 mmproj + cache1792 + GATHER=1（以前の既定） | 137.16 | 13.73 | 16.37 | 7,043MiB |
| IQ1 loop3 同構成 GATHERなし | 53.62 | 18.91 | 33.35 | 7,969MiB |

- **GATHER=1が画像入力でも大きく効く**: 短い画像入力でIQ2は合計38.8→20.0秒、IQ1(loop3)は33.4→16.4秒。
  VRAMピークも下がり、余裕が大きく増えた。
- IQ1はloop2にすることで短い画像入力も16.37→10.61秒、decode 13.73→22.60 tok/sへ改善した。
- CPU mmprojは画像エンコードが遅い（IQ2で約40秒）。`--threads 8` で短縮できるが、GPU0 mmprojには及ばない。
- GPU0 mmproj構成でcacheを2304/2560に増やすと、短い入力ではdecodeが14.17→15.37 tok/sへ上がる一方、
  合計は20.0→21.1秒、VRAMは7,233→7,967MiBと悪化したためcache1792を採用。
- `--mtmd-batch-max-tokens 4096/1024` はGPU0構成では短い入力の合計を改善しなかった（19.97→20.7/20.5秒）。

## 2. 150kフル＋画像（prompt約152,377 tokens、128生成）

| モデル・構成 | Prompt tokens | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ2 GPU0 mmproj + cache1792 + GATHER | 152,378 | 374.27 | 7.73 | 423.72 | 7,301MiB | 4,918.4MB | 84.6% |
| **IQ2 loop3 CPU mmproj + cache3584 + GATHER** | 152,378 | **392.16** | **15.49** | **396.97** | 7,917MiB | 4,995.2MB | **92.7%** |
| IQ1 loop3 CPU mmproj + cache3584 + GATHER + threads8（以前の既定） | 152,376 | 516.45 | 24.28 | 300.45 | 7,725MiB | 4,989.9MB | 95.2% |
| **IQ1 loop2 CPU mmproj + cache4096 + GATHER + threads8** | 152,376 | **712.97** | **31.32** | **217.93** | 7,785MiB | 4,992.8MB | **95.0%** |

- 150k＋画像では、画像を含む質問の回答トピック（UI説明）がGutenberg埋め込みテキストと異なるためか、
  デコード時のMoEキャッシュミスがテキスト専用より増える（IQ2: hit 84.6〜92.7%）。
  そのためcache1792のGPU0 Vision構成はdecodeが落ちる。cache3584/4096を使えるCPU mmproj構成が有利。
- IQ1 loop2のcache比較: cache3584はprefill 801.73 / decode 29.29 tok/s・194.63秒・VRAM 7,275MiB・hit 93.2%。
  cache4096はprefill 712.97 / decode **31.32** tok/s・217.93秒・VRAM 7,785MiB・hit 95.0%。
  decode 30 tok/s以上を優先してcache4096をIQ1の既定にした（合計時間はcache3584より23.3秒長い）。
- CPU mmproj構成のシステムRAMピーク: IQ2 before 8.32GB → peak 16.36GB、IQ1(loop3) before 7.11GB → peak 15.59GB、
  IQ1(loop2/cache4096) before 7.03GB → peak 15.20GB（他アプリ込み、trim 1回）。
- IQ2のCPU mmproj構成の短い画像入力は約43秒（threads8+mtmd4096）とGPU0構成（約20秒）より遅い。
  画像1枚＋150k長文ならCPUエンコードの追加時間よりキャッシュ増量の利益が大きい。

### GPU1（GTX 1650）へmmprojを置く案（不採用）
- 短い画像入力: IQ2 cache3328 + GPU1 mmprojは prefill 49.24 / decode 19.60 tok/s、合計35.92秒、
  GPU0 VRAM 7,625MiB / GPU1 2,465MiB。cache3072では合計36.07秒。
- しかし150kフル（cache3328）では prefill約45kトークン地点でGPU0の `cudaMalloc` OOMが発生。
  またGPU1はGTX1650で画像エンコードがGPU0より遅く、構成も複雑になるため採用しなかった。

## 3. 更新した項目・既定値

### GUIプロファイル（`src/hikari/profiles.py`）
- `qwen4-35b-a3b-iq2-xxs-loop-vision` / `qwen4-35b-a3b-iq1s-loop-vision`
  - 画像入力はこの1プロファイルに統合。選択したコンテキスト長で自動切替する。
  - loop既定: IQ2=loop3、IQ1=loop2（エンジンヘルプの `2 = recommended`）。
    - `ctx < 65536`: mmproj=GPU0、cache1792、kv-resident8192、GATHER=1、threads4（短〜中コンテキスト向け）
    - `ctx >= 65536`: `--no-mmproj-offload`（CPU mmproj）、cache=IQ2 3584 / IQ1 4096、kv-resident8192、GATHER=1、threads8、mtmd4096（150k長文＋画像向け）
  - 短〜中用と150k用の2プロファイル（`-loop-vision-150k`）は廃止し、この1つにまとめた。
- 旧プレーンプロファイル `qwen4-35b-a3b-iq2-xxs` / `qwen4-35b-a3b-131k` はベンチ再現用として残すが、GUIの一覧からは非表示（`hidden=True`）。

### CLI / PowerShell
```powershell
# 短〜中コンテキストの画像入力（GPU0 mmproj + GATHER）
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -Vision
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1 -Vision

# 150k長文＋画像（CPU mmproj + cache: IQ2=3584 / IQ1=4096 + threads8）
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -VisionLong
powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1 -VisionLong
```
- `qwen4_loop.py` は `--vision`（短〜中用）と `--vision-long`（150k用）に対応。
  既定loopはIQ2=3、IQ1=2。Vision長文のcacheはプロファイル別（IQ2=3584、IQ1=4096）。
- IQ2テキストは `docs/32` の `cache3584 + kvres8192 + GATHER=1` のまま。
  IQ1テキストはloop2/cache3584で33.33 tok/s（`docs/34_QWEN4_IQ1_30TPS.md`）。

## 4. 再現用の計測コマンド（IQ2 150k＋画像・長文用）

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
$env:GGML_CUDA_KV_RESIDENT_GATHER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 `
  --image docs/gui.png --prompt-chars 619000 --question "Briefly describe the attached image." `
  --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--no-mmproj-offload --moe-cache-mib 3584 --kv-resident 8192 --ubatch-size 4096 --threads 8 --mtmd-batch-max-tokens 4096 --loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf --loop 3 --loop-cd 0" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_vision_loop_iq2xxs_cpu_mmproj_c3584_gather_full150k.json
```

IQ1 loop2版の再現コマンドは `docs/34_QWEN4_IQ1_30TPS.md` を参照。

## 5. 注意・未検証

- 150k＋画像の実測は **1枚の画像（docs/gui.png）+ 固定Gutenberg長文 + 128生成** の1条件。
  複数画像・他解像度・継続会話での速度は未検証。
- 長文用Visionプロファイルは画像エンコードをCPUで行うため、短い画像チャットでは通常Visionプロファイルより遅い。
- 品質ベンチマークはloop3の旧設定で取得済み。IQ1のloop2変更後の品質再実行・Vision付き品質評価は未実施。
- VRAMピークはIQ2長文用7,917 / IQ1(loop2)長文用7,785 / 8,192MiB、通常Vision IQ2 7,233MiB、IQ1(loop2) 6,601MiB。
  他GPUアプリ併用時はOOMリスクがある。
