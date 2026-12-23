# Qwen4 IQ1_S テキスト・画像 30 tok/s 達成

作成: 2026-12-23

対象: RTX 2080 SUPER 8GB / i3-12100F / RAM 16GB、Windows native
`vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、CUDA sm75）。
ctx 163,840、Q4_0 KV、`--load-mode auto`、`LLAMA_QSA_COMPACT_INDEXER=1`、
`GGML_CUDA_KV_RESIDENT_GATHER=1`、RSS 5,000MB超でEmptyWorkingSetトリム。
ローカル実測とローカルバイナリのヘルプ確認のみで、**Web検索は使用していない**。

## 0. 結論（ローカル実測）

IQ1_S を **loop2**（エンジンヘルプで `2 = recommended`）に変更し、150kコンテキストで
テキスト・画像とも **decode 30 tok/s以上**を達成した。

| 条件 | Prompt tokens | 生成 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ1 loop2 テキスト（cache3584） | 151,121 | 128 | **725.32** | **33.33** | **212.81** | 7,269MiB | 4,949.6MB | 97.4% |
| IQ1 loop2 画像150k（CPU mmproj + cache4096） | 152,376 | 128 | **712.97** | **31.32** | **217.93** | 7,785MiB | 4,992.8MB | 95.0% |

- テキスト: MoE hit 55,410 / miss 1,494、MoE upload 1.28GB。
- 画像: `docs/gui.png` 添付、MoE hit 55,321 / miss 2,914、MoE upload 2.27GB。
  応答はHIKARI-Kの3ペインUI（左モデル一覧、中央チャット、右設定）を正しく説明した。
- 両条件ともHTTP 200、max 128生成、1条件の実測。Web検索は使用していない。
- 追試（セクション7）でもloop2はテキスト **35.23** / 画像 **30.64** tok/s、loop3は29.30 / 22.30 tok/s。
  loop4は現行loopファイルに4パス用テンソルがなく起動不可だった。

## 1. 変更前の状態とボトルネック

変更前のIQ1既定はloop3で、150kの実測は以下のとおり30 tok/s未達だった。

| 条件 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|
| loop3 テキスト cache3584 | 566.35 | 29.41 | 271.15 | 7,719MiB | 98.3% |
| loop3 画像150k CPU mmproj cache3584 | 516.45 | 24.28 | 300.45 | 7,725MiB | 95.2% |

テキストはcacheを3584→3840MiBへ増やしても decode **29.57 tok/s**
（prefill 560.91、273.9秒、VRAM 7,949MiB、hit 98.6%）で、目標に届かなかった。
画像は画像入り質問でMoEキャッシュミスが増え、decode 24.28 tok/sだった。

短い画像入力のloop3向け追加検証（CPU mmproj + cache3584、max64）:

| 試験 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | 判定 |
|---|---:|---:|---:|---:|---|
| 基準 | 45.47 | 28.02 | 37.65 | 7,679MiB | — |
| `LLAMA_MOE_CACHE_SEED=0` | 13.31 | 14.64 | 125.14 | 7,966MiB | 大幅悪化 |
| `LLAMA_MOE_CPU_POOL=1` + `--moe-cache-cpu-share 0.2` | 15.92 | 15.26 | 105.17 | 7,964MiB | 悪化 |
| 同 0.5 | 20.68 | 6.21 | 88.00 | 7,964MiB | 悪化 |

## 2. loop2への変更（採用）

ローカルバイナリの `--help` で、`--loop N` は
`1 = plain model, 2 = recommended, 3 = deepest` と案内されていることを確認した。
IQ1のみloop2に変更し、150kで再計測した。

### テキスト比較

| 構成 | Prompt tokens | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| loop3 cache3584 | 151,120 | 566.35 | 29.41 | 271.15 | 7,719MiB | 5,000.0MB | 98.3% | 30未達 |
| loop3 cache3840 | 151,120 | 560.91 | 29.57 | 273.90 | 7,949MiB | 4,906.3MB | 98.6% | 30未達 |
| **loop2 cache3584** | 151,121 | **725.32** | **33.33** | **212.81** | 7,269MiB | 4,949.6MB | 97.4% | **採用（30超）** |

### 画像150k比較（`docs/gui.png`、CPU mmproj、threads8、mtmd4096）

| 構成 | Prompt tokens | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| loop3 cache3584 | 152,376 | 516.45 | 24.28 | 300.45 | 7,725MiB | 4,989.9MB | 95.2% | 30未達 |
| loop2 cache3584 | 152,375 | 801.73 | 29.29 | 194.63 | 7,275MiB | 4,994.3MB | 93.2% | 30未達 |
| **loop2 cache4096** | 152,376 | **712.97** | **31.32** | **217.93** | 7,785MiB | 4,992.8MB | 95.0% | **採用（30超）** |

- loop2 cache3584は合計時間・prefillは速いがdecodeが29.29 tok/sで30未達。
  decode 30 tok/s以上を優先し、cache4096をIQ1 Vision長文の既定にした。
  その代わり合計時間はcache3584より23.3秒長い（194.63→217.93秒）。
- loop3のテキストcache3840はVRAM 7,949MiBまで使うが29.57 tok/sで、loop2の方が速くVRAMも少ない。
- 画像の短い入力（参考）: loop2 GPU0 mmproj + cache1792 + GATHER=1、
  prompt 1,606 tokens / max64で prefill 206.70 / decode 22.60 tok/s、合計10.61秒、VRAM 6,601MiB。
  loop3の同条件16.37秒・decode 13.73 tok/sから改善したが、短入力のdecode自体は30未達。
  30 tok/s以上は150k条件での値。

## 3. 更新したファイル・既定値

- `src/hikari/profiles.py`
  - `qwen4-35b-a3b-iq1s-loop`: loop3→**loop2**、cache3584のまま。
  - `qwen4-35b-a3b-iq1s-loop-vision`: 短/長ともloop3→**loop2**、
    ctx>=65536のCPU mmproj構成のcacheを3584→**4096**へ変更。
  - IQ2プロファイルはloop3/cache3584のまま変更なし。
- `scripts/qwen4_loop.py`
  - IQ1プロファイルの既定を `loop=2`、`cache_mib_vision_long=4096` に変更。
  - `--vision-long` のcacheをプロファイル別（IQ1=4096 / IQ2=3584）に変更。
  - `--loop` / `--vision-long` のヘルプを現行値に更新。
- `scripts/serve_qwen4_loop.ps1`: コメントをIQ1=loop2に更新（動作変更なし）。
- `desktop/Hikari.Desktop/MainWindow.xaml.cs`: IQ1の表示名を「loop2」「loop2 Vision」に更新。
- `docs/33_QWEN4_LOOP_VISION_SPEED.md`: Visionの現行値を更新。
- 結果JSONを `results/` に保存。

## 4. 再現用コマンド

### テキスト150k

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
$env:GGML_CUDA_KV_RESIDENT_GATHER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-131k --ctx 163840 --mode mmap --port 8795 `
  --no-mmproj --prompt-chars 619000 --max-tokens 128 `
  --load-timeout 300 --timeout 1800 `
  --extra="--moe-cache-mib 3584 --ubatch-size 4096 --kv-resident 8192 --loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf --loop 2 --loop-cd 0" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_native_loop_iq1s_loop2_c3584_u4096_kvres8192_gather_full150k.json
```

### 画像150k

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
$env:GGML_CUDA_KV_RESIDENT_GATHER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-131k --ctx 163840 --mode mmap --port 8795 `
  --image docs/gui.png --prompt-chars 619000 --question "Briefly describe the attached image." `
  --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--no-mmproj-offload --moe-cache-mib 4096 --kv-resident 8192 --ubatch-size 4096 --threads 8 --mtmd-batch-max-tokens 4096 --loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf --loop 2 --loop-cd 0" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_vision_loop_iq1s_loop2_cpu_mmproj_c4096_gather_full150k.json
```

## 5. 結果JSON

- `results/memory_qwen4_native_loop_iq1s_loop2_c3584_u4096_kvres8192_gather_full150k.json`
- `results/memory_qwen4_vision_loop_iq1s_loop2_cpu_mmproj_c4096_gather_full150k.json`
- `results/memory_qwen4_vision_loop_iq1s_loop2_cpu_mmproj_c3584_gather_full150k.json`（cache比較）
- `results/memory_qwen4_vision_loop_iq1s_loop2_short_gpu0_gather.json`（短い画像入力）

## 6. 注意・未検証

- 150kの実測は **固定Gutenberg長文 + 画像1枚（docs/gui.png）+ max 128生成** の1条件。
  他解像度・複数画像・継続会話・長い生成での速度は未検証。
- IQ1をloop3からloop2へ変更したため、**loop2での品質ベンチマークは未実施**。
  既存の品質値はloop3時点のもの: HumanEval 144/164 (87.8%)、MMLU 88/114 (77.2%)、
  MBPP 14/20、GSM8K 10/10（`docs/29_QWEN4_LOOP3_BENCHMARKS.md`）。
  loop2はエンジンヘルプでrecommendedだが、本プロジェクトのベンチで品質を確認したわけではない。
- 画像150kはCPU mmprojのため、短い画像チャットではGPU0 mmproj構成（ctx<65536）が速い。
- VRAMピークはテキスト7,269MiB、画像7,785MiB（8,192MiB中）。他GPUアプリ併用時はOOMリスクがある。
- 起動中のGUI/サーバーは、再起動後にloop2設定が反映される。

## 7. loop2 / loop3 / loop4 再検証（2026-12-23、IQ1のみ）

同一条件（ctx 163,840、150k、max 128生成、GATHER=1、RSS 5,000MBトリム）で再計測した。
結果はローカル実測のみで、Web検索は使用していない。

### 7.1 テキスト150k（cache3584）

| loop | Prompt tokens | 生成 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **loop2** | 151,118 | 128 | **762.08** | **35.23** | **202.04** | 7,271MiB | 4,990.2MB | 97.4% |
| loop3 | 151,121 | 119 | 576.91 | 29.30 | 266.11 | 7,721MiB | 4,903.4MB | 98.0% |
| loop4 | — | — | — | — | — | — | — | 起動不可 |

### 7.2 画像150k（`docs/gui.png`、CPU mmproj、cache4096、threads8、mtmd4096）

| loop | Prompt tokens | 生成 | Prefill tok/s | Decode tok/s | 合計秒 | VRAM peak | RSS peak | MoE hit率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **loop2** | 152,378 | 128 | **710.65** | **30.64** | **218.73** | 7,785MiB | 4,982.3MB | 94.8% |
| loop3 | 152,376 | 128 | 106.17 | 22.30 | 1,441.08 | 7,969MiB | 4,816.3MB | 96.2% |
| loop4 | — | — | — | — | — | — | — | 起動不可 |

- loop2の画像は前回31.32 tok/s、今回30.64 tok/sで、2回とも30 tok/s以上。
- loop3の画像cache4096はログに `ggml_cuda_host_map: failed to map 7056.00 MiB of host memory: out of memory` が出て、
  prefillが106.17 tok/sまで低下し合計1,441.08秒だった。loop3のcache3584（516.45 / 24.28 tok/s・300.45秒）より悪化。
- loop3はテキスト・画像とも30 tok/s未達（テキストも再計測で29.30 tok/s）。
- **loop4は検証不能**: 現行 `vendor/looped-qwen4/looped-qwen4-loop.gguf` には `loop2.*` と `loop3.*` のテンソルしかなく、
  `loop4` 用テンソルが存在しない。`--loop 4` で起動すると以下で失敗する。
  `qwen4exp loop: the file has no loop files for 4 passes (run: looped-qwen4 gguf-add-loop)`
  証跡: `results/loop4_iq1_probe_error.log`。
- 結論: 現行アーティファクトで150kのテキスト・画像両方を30 tok/s以上にできるのは **loop2のみ**。
  loop2既定を維持する。loop4はloop4用テンソルを含むloopファイルがない限り速度・品質を評価できない。
- 再検証JSON:
  - `results/memory_qwen4_iq1s_verify_loop2_text_c3584_full150k.json`
  - `results/memory_qwen4_iq1s_verify_loop3_text_c3584_full150k.json`
  - `results/memory_qwen4_iq1s_verify_loop2_vision_c4096_full150k.json`
  - `results/memory_qwen4_iq1s_verify_loop3_vision_c4096_full150k.json`
