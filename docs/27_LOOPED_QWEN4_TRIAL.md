# Looped-Qwen4 試行（UD-IQ2_XXS / UD-IQ1_S）

作成: 2026-12-20

## 0. 結論

- **Looped-Qwen4（Jason Titus v2.2 loop adapter）は IQ2_XXS / IQ1_S の既存GGUFで動作した。**
  パッチ版 `llama-server`（llama.cpp 4066b9d + qwen4exp loop patch）に `--loop-file looped-qwen4-loop.gguf`
  と `--loop 2|3 --loop-cd 0` を渡すだけで、モデル本体は変更不要。
- ログで `qwen4exp loop: 3 passes over layers [12, 28), LoopCD omega 0.000, 72 cache slots` を確認。
  短文の生成（海洋の段落）は IQ2_XXS / IQ1_S とも文法的・意味的に正常だった。
- **速度コストは大きい**。短文（約350トークン、64生成）でのdecodeは:
  - IQ1_S: loop1 22.14 → loop2 14.75（67%）→ loop3 10.71 tok/s（48%）
  - IQ2_XXS: loop1 17.62 → loop2 5.44 / loop3 5.69 tok/s（約31〜32%）
    （IQ2のloop2/3はロード時RSS急増→トリムの影響で過度に低下した可能性あり）
- **旧ベース（4066b9d）のパッチ版はprefillが遅い**（CPU MoEでおおむね10〜27 tok/s）。
  150kフル入力をこのビルドで回すと数時間かかるため未実施。Unsloth prebuilt（QSA長文カーネル、
  compact indexer、MoE cache v2入り）とは別物のエンジンであり、絶対速度を直接比較できない。
- VRAMはloop1で7,221〜7,383MiB、loop2/3で7,939〜7,955MiB（8GBのほぼ上限）。
  RAMはロード直後に6.1〜8.8GBまで増えるケースがあり、RSS 5GBトリム後も終了時1.1〜5.0GBだった。
- **150k/20 tok/s/6GBの本命構成としては、現状のパッチ版旧ビルドは不向き**。
  loop機構自体は動くので、次は新しめのllama.cpp/Unsloth相当へloop patchを移植して再評価する価値がある。
- **後続（2026-12-20）**: ネイティブWindows向けにUnsloth mix（`b13171-mix-ed41b12`）+ loop patchをビルドし、
  loop3 150kで IQ2_XXS 16.49 tok/s / IQ1_S 23.46 tok/s・RSSピーク5GB未満を達成した。詳細は `docs/28_QWEN4_LOOPED_NATIVE_ARCH.md`。

## 1. Looped-Qwen4とは（Web/HF/GitHub確認事実）

- 配布元: `internet-projects/looped-qwen4` / `sliderforthewin/Looped-Qwen4-35B-A3B`（v2.2, MIT）、
  `netprojects/Looped-Qwen4`（GGUF loop file 93.65MB）。
- Qwen4-35B-A3B の中間コア層 `[12, 28)` を2回または3回通す**純粋リカレンス・ブリッジ**
  （12.8Mパラメータ、lora_rank=0）。T=1（loop1）は通常モデルとbit-for-bit同等。
- v2.2の制御再試験（5アーム×8スイート、4,305ロールアウト）:
  3パスは総合で通常Qwen4と統計的に同等（82.57% vs 81.98%、p=0.795）。
  planning/bug fixingでは思考トークンが約半分になる一方、オープン数学・競技プログラミングでは
  ほぼ節約なしで約1.8倍の時間がかかると報告。3パスはagent/tool/bug-fix向け、数学・競技コードは
  plain（`--loop 1`）推奨。
- GGUF版はパッチ版llama.cppが必要。`--loop-file` でloop tensorsを別ファイル読み込み。
  loop中はMTP無効。LoopCDは `--loop-cd`（既定は0推奨、v2.2再試験に合わせ0を使用）。
- 参照:
  - https://github.com/internet-projects/looped-qwen4
  - https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B
  - https://huggingface.co/netprojects/Looped-Qwen4

## 2. 本機での検証設定

- ハード: RTX 2080 SUPER 8GB（sm75）、i3-12100F、RAM 16GB、NVMe。
- パッチ版: `vendor/looped-qwen4/llama-server.exe`
  - release `llama-4066b9d-loop5` の `looped-qwen4-llama-win-x64-cuda12.zip`
  - llama.cpp `4066b9d` + `qwen4exp-loop.patch`（MSVCビルド）、`looped-qwen4-loop.gguf` 同梱（89.3MB）
- モデル: `UD-IQ2_XXS` / `UD-IQ1_S`（既存GGUF、変更なし）＋共有Engram（`--ple`）。
- 起動条件（`scripts/measure_memory.py`）:
  `--ctx 131072 --mode mmap --no-mmproj --prompt-chars 1000 --max-tokens 64 --trim-above-mb 5000`
  `--extra="--loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf --loop N --loop-cd 0"`
  プロファイル既定の `--cpu-moe --lazy-mode on -ot per_layer_token_embd=CPU --fit off --moe-cache-mib 2048`
  （IQ1_Sはprofile既定512を `--moe-cache-mib 2048` で上書き）。
- 比較のため loop1 / loop2 / loop3 を各モデルで実行。ctx=131072、short prompt（約350 tokens）、64生成。

## 3. 実測結果（短文：prompt約350 tokens、64生成、greedy）

| モデル | Loop | Prefill tok/s | Decode tok/s | VRAM peak | RSS peak | 終了時RSS | システムRAM peak | before used |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **IQ2_XXS** | 1（plain） | 27.08 | **17.62** | 7,383 MiB | 4,979.8 MB | 5,016.9 MB | 13.00 GB | 7.24 GB |
| **IQ2_XXS** | 2 | 14.09 | 5.44 | 7,953 MiB | 7,742.3 MB | 1,110.6 MB | 16.57 GB | 7.54 GB |
| **IQ2_XXS** | 3 | 17.64 | 5.69 | 7,949 MiB | 8,757.9 MB | 4,795.8 MB | 16.53 GB | 8.02 GB |
| **IQ1_S** | 1（plain） | 9.64 | **22.14** | 7,221 MiB | 4,858.4 MB | 3,582.5 MB | 11.83 GB | 12.11 GB |
| **IQ1_S** | 2 | 20.62 | 14.75 | 7,955 MiB | 6,125.1 MB | 3,763.3 MB | 15.12 GB | 7.05 GB |
| **IQ1_S** | 3 | 17.20 | 10.71 | 7,939 MiB | 6,931.2 MB | 3,809.7 MB | 15.98 GB | 9.62 GB |

- 生成例（両モデル・loop3）: "The ocean stretches beyond human comprehension, a vast and ever-changing tapestry..." /
  "The ocean stretches beyond the horizon in a vast, unbroken expanse..." と正常な英文。
- 参考: trimなしのIQ2_XXS loop3（prompt 352 tokens）は prefill 14.24 / decode 5.16 tok/s、
  VRAM peak 7,949MiB、RSS peak 8,163.8MB、システムRAM peak 16.85GB。
- 参考: 同じくパッチ版のIQ2_XXS loop1を8kプロンプト・trimなしで測ると prefill 16.29 / decode 10.51 tok/s、
  VRAM peak 7,474MiB、RSS peak 8,292.9MB。旧エンジンのprefillはプロンプト長でも大きく変わらず低い。

## 4. 考察・注意

- **decode速度**: IQ1_Sは想定通り loop2で約67%、loop3で約48%に低下。
  IQ2_XXSはloop2/3で約31%まで落ちたが、loop2/3のロード直後RSSが7.7〜8.8GBに達して
  RSS 5GBトリムが効き、ページ再フォールトが発生した影響が大きいと推測。
  クリーンなメモリ状態・十分なRAMではもう少し高い可能性がある。
- **prefillが致命的に遅い**: 旧ベース4066b9dのCPU MoE prefillは10〜27 tok/s。
  150kトークンでは単純計算で1.5〜4時間かかり、実用外。Unsloth prebuiltの
  IQ2_XXS 150k prefill 1,012.54 tok/s（loopなし）とはエンジン世代が違いすぎる。
- **VRAM**: loop1は7.2〜7.4GB、loop2/3は約7.95GBで8GB上限ギリギリ。
  MoEキャッシュ2048MiBのままではloop3で余裕がない。cache削減が必要。
- **RAM**: ロード直後のRSSが6〜8.8GBと大きく、6GB目標はこのビルドでは未達。
  トリム後も終了時1.1〜5.0GB。外部トリムはページ再フォールトで速度を下げる。
- **未検証**: 品質ベンチマーク（HumanEval/MMLU等）のloop1/2/3比較、thinking有効時の挙動、
  画像入力（mmproj）との併用、150k長文。旧エンジンがあまりに遅いため、品質評価は
  新しめのエンジンへloop patchを移植してから行うのが現実的。
- **パッチ移植の価値**: loopアダプタはMIT・軽量（約90MB GGUF）で、任意のQwen4 GGUFに適用可能。
  Unsloth/mainlineのQSA長文カーネルやMoE cache v2と組み合わせられれば、
  「loop3でdecode約5割減・思考トークン削減でエージェント作業を効率化」の検証が現実的な速度で可能になる。

## 5. 成果物

- 結果JSON:
  - `results/memory_qwen4_looped_iq2xxs_loop1_short.json` / `loop2_short.json` / `loop3_short.json`
  - `results/memory_qwen4_looped_iq1s_loop1_short.json` / `loop2_short.json` / `loop3_short.json`
  - `results/memory_qwen4_looped_iq2xxs_loop3_short_notrim.json`
- ランタイム: `vendor/looped-qwen4/llama-server.exe`（win-x64-cuda12, 4066b9d + loop patch）、
  `vendor/looped-qwen4/looped-qwen4-loop.gguf`
- 計測: `scripts/measure_memory.py`
