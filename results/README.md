# Result files

| File | Contents |
|---|---|
| `env.json` | GGUF config, model SHA-256, llama.cpp build, server context, GPU state |
| `needle.json` | cold-cache needle runs at 8k / 32k / 131k / 262k, peak VRAM, answers |
| `needle_small.json` | raw 8k/32k/131k invocation used to build `needle.json` |
| `needle_262k_test.json` | raw 262k invocation |
| `humaneval.json` | first full run (pre-harness-fix); kept for audit |
| `humaneval_v2.json` | final HumanEval run with self-contained prompt + import prelude |
| `mbpp.json` | MBPP 100-item subset |
| `gsm8k.json` | GSM8K 100-item subset |
| `agentic.json` | five repo-repair tasks with hidden-test verification |
| `agentic_v2.json` | seven-task run with the upgraded agent (search + test gate) |
| `agentic_v3.json` | seven-task run after malformed-tool-call hardening |
| `agentic_final2.json` | final seven-task run with reviewer pass and flat-memory server |
| `memory_*.json` | host RAM / VRAM measurements for mmap vs `--load-mode none` |
| `needle_ornith_131k.json` | Ornith 1.5 9B needle at 131k (130,630 tokens, exact) |
| `memory_ornith_131k_*.json` | Ornith 9B host RAM / VRAM at 13k/109k/127k tokens |
| `memory_ornith9b_163k.json` | Ornith 9B 163k: 161,971 tokens, 30.3 tok/s, 7.9GB VRAM |
| `memory_ornith9b_262k_30k.json` | Ornith 9B 262k auto-fit: 28k, 12.5 tok/s, 6.95GB VRAM |
| `memory_ornith35_q2_16k.json` | Ornith 1.5 35B-A3B Q2_K 16k full input: 15,163 tokens, decode 18.54 tok/s |
| `memory_ornith35_q2_16k_warm.json` | Same, repeat warm: 15,164 tokens, prefill 577.83 / decode 18.96 tok/s |
| `memory_ornith35_q2_128k.json` | Ornith 1.5 35B-A3B Q2_K 128k full input: 128,235 tokens, decode 13.10 tok/s (target missed at 128k) |
| `memory_ornith35_q3_short128k.json` | Ornith 35B Q3_K_M, 128k config short prompt: decode 15.08 tok/s (<18; file deleted) |
| `memory_ornith35_q4_short128k.json` / `memory_ornith35_q4_short16k.json` | Ornith 35B Q4_K_M short prompt: 12.59 / 14.64 tok/s (<18; file deleted) |
| `memory_qwen4_q4_64k.json` | Qwen4-35B-A3B UD-Q4_K_XL at 64k (prefill 46.45 / decode 1.80 tok/s) |
| `memory_qwen4_iq2xxs_100k.json` | Qwen4-35B-A3B UD-IQ2_XXS + b13435 + MoE cache 3072MiB at 100k (prefill 672.34 / decode 22.48 tok/s) |
| `memory_qwen4_q2_100k.json` | Qwen4-35B-A3B UD-Q2_K_XL + b13435 + MoE cache 3072MiB at 100k: 100,440 tokens, prefill 577.12 / decode 15.62 tok/s |
| `memory_qwen4_*_vision_2k/64k/full128k.json` | Qwen4 Vision対応後（mmproj+cache2048）の短文/63k/130,449 tokens満杯の速度実測（`docs/21_QWEN4_SPEED_VISION.md`） |
| `memory_qwen4_iq2xxs_dual_*.json` | Qwen4 IQ2_XXS + mmprojをGTX1650へオフロードした2GPU検証（満杯decode 14.45 tok/s、改善なし） |
| `memory_qwen4_iq2xxs_directio_full128k.json` | DirectIO env + mmap/no-host 満杯検証: RSS 7.67GB/system 15.88GBで削減効果なし |
| `memory_qwen4_iq2xxs_q8kv_full128k.json` | Q8_0 KV フル130k: decode 14.78 tok/s（Q4_0 14.69とほぼ同等） |
| `memory_qwen4_iq2xxs_dflash2_short.json` | DFlash2 Q4_K_M ショート（散文）: acceptance 37.3%、decode 18.81 tok/s |
| `memory_qwen4_iq2xxs_unsloth_short.json` | Unsloth b13171-mix-ed41b12 短文基準: prefill 543.63 / decode 41.34 tok/s（RSS peak 6.64GB, VRAM 6438MiB） |
| `memory_qwen4_iq2xxs_unsloth_full150k.json` | Unsloth IQ2_XXS 151,122tok（trimなし, cache2048）: prefill 895.29 / decode 21.13 tok/s、RSS peak 8.58GB |
| `memory_qwen4_iq2xxs_unsloth_compact_trim5g_full150k.json` | **compact indexer + cache2048 + RSS5GB trim, 151,120tok**: prefill 897.58 / decode **27.58 tok/s**、RSS peak 6.07GB (終了4.84GB)、VRAM 6341MiB |
| `memory_qwen4_iq2xxs_unsloth_compact_cache2816_trim5g_full150k.json` | **最終候補: compact + cache2816 + trim5G, 151,121tok**: prefill **1012.54** / decode **36.11 tok/s**、RSS peak **6.29GB** (終了4.12GB)、VRAM 7109MiB、hit 92.2% |
| `memory_qwen4_iq1s_unsloth_compact_trim5g_full150k.json` | IQ1_S(1-bit) 151,122tok: prefill 1229.48 / decode 39.81 tok/s、RSS peak 6.60GB、VRAM 6159MiB |
| `memory_qwen4_iq2xxs_unsloth_compact_2k.json` / `..._cache2816_trim5g_2k.json` / `..._cache3328_trim5g_2k.json` | compact indexer・MoEキャッシュ増量の短文A/B（cache2816: hit 94.9% / decode 38.1、cache3328: hit 95.8% / decode 41.6） |
| `memory_qwen4_iq2xxs_unsloth_mtp_trim5g_2k.json` | 内蔵MTP(n-max2)短文: acceptance 43.7%、decode 22.1 tok/s（通常より低下）、VRAM 7795MiB |
| `memory_qwen4_iq2xxs_unsloth_vision_cache2048_trim5g_full150k.json` | **画像入力+150k満杯**: `docs/gui.png`添付、152,376 tokens、prefill 847.73 / decode **19.68 tok/s**、VRAM 7543MiB、RSS peak 6.29GB、MoE hit 74.3% |
| `memory_qwen4_iq2xxs_unsloth_vision_cache2816_short_2k.json` | Vision短文（image 1,608 tokens, cache2816+mmproj）: VRAM peak 7931MiB（ほぼ満杯）、decode 22.06 |
| `showdown_iq1s_humaneval30.json` / `showdown_q2xl_humaneval30.json` / `showdown_iq2xxs_humaneval30.json` | Q1/IQ2/Q2 HumanEval先頭30問: IQ1_S 29/30 (96.7点, 122.8s) = Q2 29/30 (96.7点, 414.6s) > IQ2 28/30 (93.3点, 194.8s) |
| `showdown_*_humaneval164.json` | **フルHumanEval 164問**: IQ2_XXS 147/164 (89.6%) > IQ1_S 144/164 (87.8%) > Q2_K_XL 135/164 (82.3%)。Q2は17問がmax_tokens上限 |
| `showdown_*_mmlu114.json` | MMLU 114問（57科目×2、文法強制1文字）: IQ2_XXS 95/114 (83.3%) > Q2_K_XL 86/114 (75.4%) > IQ1_S 80/114 (70.2%) |
| `showdown_*_mbpp20.json` | MBPP 20問（seed0）: IQ2_XXS 16/20 (80%) > IQ1_S 14/20 (70%) = Q2_K_XL 14/20 (70%) |
| `showdown_*_gsm8k10.json` | GSM8K 10問（先頭10、max_tokens512）: 3モデルとも 10/10 (100%) |
| `memory_qwen4_looped_iq2xxs_loop{1,2,3}_short.json` / `..._loop3_short_notrim.json` | Looped-Qwen4（4066b9d+loop patch）IQ2_XXS 短文: loop1/2/3 decode 17.62/5.44/5.69 tok/s、VRAM 7383/7953/7949MiB、RSS peak 4.98/7.74/8.76GB |
| `memory_qwen4_looped_iq1s_loop{1,2,3}_short.json` | Looped-Qwen4 IQ1_S 短文: loop1/2/3 decode 22.14/14.75/10.71 tok/s、VRAM 7221/7955/7939MiB、RSS peak 4.86/6.13/6.93GB |
| `memory_qwen4_q2xl_unsloth_compact_cache2816_trim5g_full150k_busyenv.json` | Q2_K_XL テキスト150k（混雑環境 before 10.85GB）: prefill 609.87 / decode 10.29 tok/s、VRAM 7439MiB、RSS raw peak 5008MB |
| `memory_qwen4_q2xl_unsloth_vision_cache2048_trim5g_full150k_busyenv.json` | Q2_K_XL 画像+150k（混雑環境 before 10.65GB）: prefill 578.19 / decode 6.32 tok/s、VRAM 7847MiB、RSS raw peak 5031MB |
| `memory_qwen4_iq1s_unsloth_compact_trim5g_full150k.json` | IQ1_S テキスト150k（クリーン before 7.48GB, cache2048）: prefill 1229.48 / decode 39.81 tok/s、VRAM 6159MiB、RSS peak 6597.8MB |
| `memory_qwen4_iq1s_unsloth_vision_cache2048_trim5g_full150k_busyenv.json` | IQ1_S 画像+150k（混雑環境 before 11.53GB）: prefill 914.87 / decode 18.56 tok/s、VRAM 7343MiB、RSS raw peak 5070MB |
| `memory_qwen4_iq1s_unsloth_compact_2k.json` / `..._trim5g_2k.json` / `memory_qwen4_iq1s_quality.json` | IQ1_S短文（trimなし/trim5G）と品質プレビュー（正常な英文） |
| `memory_qwen4_iq2xxs_unsloth_cache0_2k.json` / `..._norepack_2k.json` / `..._trim6g_2k.json` / `..._combo_2k.json` | 不採用A/B: cache0 (decode 16.6)、no-repack (prefill 222)、trim6G、host_fast+HC fuse |
| `memory_qwen4_native_loop_iq2xxs_loop3_c2048_trim5g_full150k.json` | **Looped-Qwen4 native Windows (loop3) IQ2_XXS, ctx163840, 151,119 tokens, cache2048+compact+trim5G**: prefill 408.29 / decode **16.49 tok/s**, VRAM 7,810MiB, RSS peak 4,842.2MB, hit 94.1% |
| `memory_qwen4_native_loop_iq1s_loop3_c2048_trim5g_full150k.json` | **Looped-Qwen4 native Windows (loop3) IQ1_S, ctx163840, 151,121 tokens, cache2048+compact+trim5G**: prefill 521.68 / decode **23.46 tok/s**, VRAM 7,608MiB, RSS peak 4,987.3MB, hit 95.2% |
| `memory_qwen4_native_loop_iq2xxs_loop3_8k_c2048_trim5g.json` / `memory_qwen4_native_loop_iq1s_loop3_8k_c2048_trim5g.json` | Looped-Qwen4 native Windows loop3 short (~1,958 tokens, ctx131072, 64 gen): IQ2 226.83/18.58 tok/s, IQ1_S 335.51/26.77 tok/s, RSS peak 3.42/2.95GB |
| `memory_bonsai_*.json` | Bonsai 2.5 27B Q2_0/PTQ1_0 at 8k/32k/131k |
| `loop3_<model>_humaneval164.json` | **Looped-Qwen4 loop3 フルHumanEval 164**: IQ2_XXS 149/164 (90.9%)、IQ1_S 144/164 (87.8%)（先頭30+残り134統合） |
| `loop3_<model>_mmlu114.json` | Looped-Qwen4 loop3 MMLU 114: IQ2_XXS 96/114 (84.2%)、IQ1_S 88/114 (77.2%) |
| `loop3_<model>_mbpp20.json` | Looped-Qwen4 loop3 MBPP 20: IQ2_XXS 15/20 (75%)、IQ1_S 14/20 (70%) |
| `loop3_<model>_gsm8k10.json` | Looped-Qwen4 loop3 GSM8K 10: 両モデル 10/10 (100%) |
| `memory_qwen4_native_loop_iq2xxs_loop3_c3584_u4096_kvres8192_full150k.json` | **Looped loop3 IQ2_XXS tuned 150k**: cache3584/ubatch4096/kv-resident8192, prefill 410.74 / decode **18.91 tok/s**, VRAM 7,940MiB, RSS peak 4,609MB |
| `memory_qwen4_native_loop_iq1s_loop3_c2304_u4096_full150k.json` | **Looped loop3 IQ1_S tuned 150k**: cache2304/ubatch4096, prefill 530.30 / decode **25.41 tok/s**, VRAM 7,819MiB, RSS peak 4,888MB |
| `memory_qwen4_native_loop_iq2xxs_loop3_c3584_u4096_kvres8192_gather_full150k.json` | **Looped loop3 IQ2_XXS 最新 150k**: cache3584+kvres8192+GATHER=1, prefill **437.62** / decode **23.84 tok/s**, VRAM 7,919MiB, RSS peak 4,860MB, hit 97.9% |
| `memory_qwen4_native_loop_iq1s_loop3_c3584_u4096_kvres8192_gather_full150k.json` | Looped loop3 IQ1_S 以前の既定 150k: cache3584+kvres8192+GATHER=1, prefill 566.35 / decode 29.41 tok/s, VRAM 7,719MiB, RSS peak 5,000MB, hit 98.3% |
| `memory_qwen4_vision_loop_iq2xxs_short_gpu0_gather.json` / `memory_qwen4_vision_loop_iq1s_short_gpu0_gather.json` | Vision短入力（docs/gui.png・約1607 tokens・64生成）GPU0 mmproj+GATHER=1: IQ2 103.91/14.17 tok/s・19.97秒、IQ1 137.16/13.73 tok/s・16.37秒 |
| `memory_qwen4_vision_loop_iq2xxs_gpu0_c1792_gather_full150k.json` | Vision 150k＋画像 GPU0 mmproj+cache1792+GATHER=1 (IQ2): prefill 374.27 / decode 7.73 tok/s、423.72秒、VRAM 7,301MiB、hit 84.6% |
| `memory_qwen4_vision_loop_iq2xxs_cpu_mmproj_c3584_gather_full150k.json` | **Vision 150k＋画像 CPU mmproj+cache3584+GATHER=1 (IQ2)**: prefill 392.16 / decode **15.49 tok/s**、396.97秒、VRAM 7,917MiB、hit 92.7% |
| `memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4096_gather_full150k.json` | Vision 150k＋画像 IQ2_XXS loopなし（--loop 1）初期: CPU mmproj+cache4096+GATHER=1+threads8, prefill 813.81 / decode 21.93 tok/s、193.26秒、VRAM 7,613MiB、hit 85.6% |
| `memory_qwen4_vision_iq2xxs_loop1_cpu_mmproj_c4608_b8192_gather_full150k.json` | **Vision 150k＋画像 IQ2_XXS loopなし 最適化後（cache4608+batch8192+LM_HOST_FAST+HC_PROMPT_FUSE）**: prefill 924.14 / decode **26.73 tok/s**、169.90秒、VRAM 7,841MiB、hit 88.6% |
| `memory_qwen4_vision_loop_iq1s_cpu_mmproj_c3584_gather_full150k.json` | Vision 150k＋画像 CPU mmproj+cache3584+GATHER=1+threads8 (IQ1_S loop3・以前の既定): prefill 516.45 / decode 24.28 tok/s、300.45秒、VRAM 7,725MiB、hit 95.2% |
| `memory_qwen4_native_loop_iq1s_loop2_c3584_u4096_kvres8192_gather_full150k.json` | **Looped loop2 IQ1_S 最新 150k（30 tok/s超）**: cache3584+kvres8192+GATHER=1, prefill **725.32** / decode **33.33 tok/s**, 212.81秒, VRAM 7,269MiB, RSS peak 4,949.6MB, hit 97.4% |
| `memory_qwen4_vision_loop_iq1s_loop2_cpu_mmproj_c4096_gather_full150k.json` | **Vision 150k＋画像 CPU mmproj+cache4096+GATHER=1+threads8 (IQ1_S loop2・30 tok/s超)**: prefill **712.97** / decode **31.32 tok/s**、217.93秒、VRAM 7,785MiB、RSS peak 4,992.8MB、hit 95.0% |
| `memory_qwen4_vision_loop_iq1s_loop2_cpu_mmproj_c3584_gather_full150k.json` | Vision 150k＋画像 loop2 IQ1_S cache3584比較: prefill 801.73 / decode 29.29 tok/s、194.63秒、VRAM 7,275MiB、hit 93.2%（decode 30未達） |
| `memory_qwen4_vision_loop_iq1s_loop2_short_gpu0_gather.json` | Vision短入力 loop2 IQ1_S（docs/gui.png・1,606 tokens・64生成）GPU0 mmproj+cache1792+GATHER=1: prefill 206.70 / decode 22.60 tok/s・10.61秒、VRAM 6,601MiB |
| `memory_qwen4_iq1s_verify_loop2_text_c3584_full150k.json` | **IQ1 loop2 テキスト150k 再検証**: prefill 762.08 / decode **35.23 tok/s**、202.04秒、VRAM 7,271MiB、hit 97.4% |
| `memory_qwen4_iq1s_verify_loop3_text_c3584_full150k.json` | IQ1 loop3 テキスト150k 再検証: prefill 576.91 / decode 29.30 tok/s、266.11秒、VRAM 7,721MiB、hit 98.0%（30未達） |
| `memory_qwen4_iq1s_verify_loop2_vision_c4096_full150k.json` | **IQ1 loop2 画像150k 再検証**: prefill 710.65 / decode **30.64 tok/s**、218.73秒、VRAM 7,785MiB、hit 94.8% |
| `memory_qwen4_iq1s_verify_loop3_vision_c4096_full150k.json` | IQ1 loop3 画像150k cache4096 再検証: prefill 106.17 / decode 22.30 tok/s、1,441.08秒、VRAM 7,969MiB（host map OOM警告、30未達） |
| `loop4_iq1_probe_error.log` | IQ1 `--loop 4` 起動失敗ログ: 現行loopファイルに4パス用テンソルなし（`the file has no loop files for 4 passes`） |
| `agentic_ornith_smoke.json` | Ornith 9B agent smoke (bigrepo, csv, lru: 3/3) |
| `fit_qwen4-*.json` | Qwen4-35B-A3B Q4/Q3 memory preflight (both infeasible on 8+4GB) |
| `memory_gemma12_*.json` | Gemma4-12B Q4 at 32k/64k/262k-config |
| `memory_gemma26_*.json` | Gemma4-26B-A4B Q4 at 30k (131k aborted) |
| `memory_qwen38_30k.json` | Qwen3.8-27B Q3 at 28k |
| `memory_phi4mini_*.json` | Phi-4-mini Q4 at 13k/119k |
| `memory_deepseek8_30k.json` | DeepSeek-R1-8B Q4 at 28k |
| `hima_1m.json` | 1M-token retrieval via HIMA (if run) |
| `history/` | timestamped copies of every intermediate save |
| `tmp/` | disposable sandboxes used while scoring generated code |

Every JSON includes the per-item outputs/errors, so a score can be recomputed or
audited without re-running the model. `docs/04_RESULTS.md` is generated from these
files by `python -m hikari.bench.report`.
