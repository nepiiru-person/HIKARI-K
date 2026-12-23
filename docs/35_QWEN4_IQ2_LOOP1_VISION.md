# Qwen4 IQ2_XXS loopなし 画像150k 計測

作成: 2026-12-23

対象: IQ2_XXS（`Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`）、loopなし（`--loop 1`、loopファイルなし）。
環境: RTX 2080 SUPER 8GB / i3-12100F / RAM 16GB、Windows native
`vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、CUDA sm75）。
ctx 163,840、`docs/gui.png` 添付、151k級Gutenberg長文（prompt-chars 619000）、max 128生成、
CPU mmproj（`--no-mmproj-offload`）+ cache4096MiB + kv-resident8192 + `GGML_CUDA_KV_RESIDENT_GATHER=1`、
ubatch4096、threads8、mtmd-batch4096、RSS 5,000MB超でEmptyWorkingSetトリム。
ローカル実測のみで、**Web検索は使用していない**。

## 結果（ローカル実測）

| 項目 | 値 |
|---|---:|
| Prompt tokens | 152,377 |
| 生成 | 128 |
| Prefill | **813.81 tok/s** |
| Decode | **21.93 tok/s** |
| 合計時間 | 193.26秒 |
| VRAM peak | 7,613MiB（GPU0）/ 984MiB（GPU1） |
| RSS peak | 6,971.5MB（ロード直後・トリム前）、リクエスト後 3,631.5MB |
| システムRAM | before 7.98GB → peak 15.74GB（他アプリ込み） |
| MoEキャッシュ | hit 35,625 / miss 5,977（85.6%）、upload 5.65GB |
| HTTP | 200、応答はHIKARI-KのUI説明として正常 |

- loopなしで起動し、llama-serverログに `qwen4exp loop:` のパス実行行は出ていない（`--loop 1`）。
- ログには `ggml_cuda_host_map: failed to map 8880.00 MiB / 4944.00 MiB of host memory: out of memory` と
  `CUDA0 cannot map the host experts ... host lookups` が出た。RSSトリムは5回実行。
- 参考（同一条件の比較、ローカル実測）:
  - IQ2 loop3 画像150k（CPU mmproj + cache3584 + GATHER=1 + threads8）: prefill 392.16 / decode **15.49** tok/s・396.97秒・VRAM 7,917MiB。
  - IQ1 loop2 画像150k（CPU mmproj + cache4096 + GATHER=1 + threads8）: prefill 712.97 / decode **31.32** tok/s・217.93秒・VRAM 7,785MiB（再計測は30.64 tok/s）。
- 判定: IQ2_XXS loop1の画像150kは **decode 21.93 tok/s** で、今回の条件では30 tok/s未満。
  IQ2 loop3（15.49）より速いが、IQ1 loop2（30超）には届かない。

## 再現コマンド

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
$env:GGML_CUDA_KV_RESIDENT_GATHER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 `
  --image docs/gui.png --prompt-chars 619000 --question "Briefly describe the attached image." `
  --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--no-mmproj-offload --moe-cache-mib 4096 --kv-resident 8192 --ubatch-size 4096 --threads 8 --mtmd-batch-max-tokens 4096 --loop 1" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4096_gather_full150k.json
```

## 結果JSON

- `results/memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4096_gather_full150k.json`

## 注意・未検証

- 画像1枚（docs/gui.png）・固定長文・max 128生成の1条件。他解像度・複数画像・継続会話は未検証。
- 品質ベンチマークは未実施。速度のみの比較。
