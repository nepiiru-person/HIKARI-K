# Qwen4 150k / 20 tok/s / モデル＋サーバー6GB 調査レポート

作成: 2026-12-19

目標: **Qwen4-35B-A3B を 150kコンテキストで 20 tok/s**、**モデル＋サーバーのRAM 6GB程度（最大7GB）**。
本レポートは「ローカル実測」「Web/HFで確認した事実」「私の設計判断・優先順位」を分けて記録する。

> **2026-12-20 追記（達成）**: Unsloth prebuilt `b13171-mix-ed41b12`（Windows CUDA12-older/sm75）＋
> IQ2_XXS ＋ `LLAMA_QSA_COMPACT_INDEXER=1` ＋ MoEキャッシュ2816MiB ＋ RSS 5GBトリムで、
> **151,121トークン・prefill 1012.54 tok/s・decode 36.11 tok/s・RSSピーク6.29GB（終了時4.12GB）・VRAM 7109MiB**
> を実測。RAM優先のcache2048構成でも **decode 27.58 tok/s・RSSピーク6.07GB**。
> IQ1_Sでは **decode 39.81 tok/s**。詳細と再現手順は `docs/24_QWEN4_UNSLOTH_150K_20TPS.md`。

---

## 0. 結論サマリー

- 現行の llama.cpp b13435 + `--cpu-moe` + mmap 構成のままでは、**150k・20 tok/s・RAM6GBは無理**。
  - 現状実測: Qwen4 IQ2_XXS 130kフル入力で decode **14.69 tok/s**、RSS 7.67GB、system 15.95GB。
  - ローカル追試: Q8_0 KV化しても 14.78 tok/s（ほぼ同じ）、`--no-repack`/DirectIO envもRAM削減効果なし。
- ただし **20 tok/sに近づくための部品は既に世の中に存在**し、それらを組み合わせれば「不可能」とまでは言えない。
  最重要は次の4点:
  1. **Engram(11.52GB)のDirectストリーミング**（mmap lazyをやめる）→ RAMの主因を除去。
  2. **適応型/ClassLRU GPU専門家キャッシュ + 非重複RAM管理 + Direct SSD先読み**。
  3. **Qwen4 QSA sparse attentionの長文最適化**（Unsloth pins / ik_llama / Turing向けfork）。
  4. **DFlash2/MTP投機デコード**（コード・数学では1.3〜2倍、散文では効果薄の報告）。
- ただし既存の高速エンジン（Strata / ik_llama / 各種fork）の公開実測は、多くが **16〜64GB RAM** を前提としている。
  **6GB RAMで150k・20 tok/sを出した公開実測はまだ無い**。新規性があり、要プロトタイプ・要検証。

---

## 1. ローカル実測（このマシン）

環境: RTX 2080 SUPER 8GB（Turing SM7.5）、i3-12100F 4C/8T、RAM 15.72GB、NVMe Samsung SSD 980、llama.cpp b13435。

| 実験 | 条件 | 結果 |
|---|---|---|
| IQ2_XXS 130kフル（現行） | ctx131072, cache2048, mmproj有, Q4 KV | decode **14.69 tok/s**、prefill 646.55、RSS 7.67GB、sys 15.95GB |
| **Q8_0 KVフル130k** | ctx131072, cache2048, **mmproj無**, `-ctk q8_0 -ctv q8_0` | decode **14.78 tok/s**、prefill 641.38、RSS 7.66GB、sys 15.62GB、VRAM 7,194MiB → **Q4 KV(14.69)とほぼ同等** |
| **DFlash2 ショート** | IQ2, 1959 prompt, `draft-dflash2`, Q4_K_M(240MB), n_max=7, p_min=0.50, n_ubatch=16, mmproj無 | decode **18.81 tok/s**、acceptance **37.3%**（41/110）、mean len 1.73。プロンプトが散文のためか、同条件の通常decode(約20〜22)より低下 |
| DirectIO envフル130k | `LLAMA_MOE_CACHE_DIRECT_IO=1 --load-mode mmap --no-host` | RSS 7.67GB / sys 15.88GB / decode 14.89 → RAM削減効果なし |
| `--no-repack` 短文 | `-nr` | RSS/privateほぼ変化なし、decode 21.94 |
| Q4_K_M / Q3_K_M (Ornith参考) | — | 別モデルだがRAM/速度の参考データあり |

- Q8 KVはVRAMが約0.7〜0.8GiB増える（130kで7,194MiB）。Turingの現行CUDAカーネルではQ4→Q8の速度利得は出なかった。
- DFlash2はb13435にPR #33695(`attn_mix` tap修正)が入っており動作した。ショートの散文では受入率37.3%と伸びず。
  **コード/数学プロンプトや150kフルコンテキストでの検証は未実施**（次実験候補）。

---

## 2. Qwen4のアーキテクチャとQSA（Web/HF確認）

### 2.1 Qwen4-35B-A3B の構成（HF `Qwen/Qwen4-35B-A3B` config.json 取得）

- 40層: 30層 linear_attention (Gated DeltaNet) + **10層 Qwen Sparse Attention (QSA)**（3,7,...,39）
- MoE: 256 experts / 8 active、hidden 2048、shared expert 512
- MTP: 1層（full_attention、hybrid）
- **QSA indexer**: `indexer_budget=2048`、`indexer_compress_ratio=4`、`indexer_n_heads=4`、
  `indexer_kv_heads=1`、`indexer_head_dim=128`
- PLE/Engram: `ple_layer_ids=[2]`、`heads_per_ngram=8`（20.5Bパラメータのn-gramテーブル）

### 2.2 QSAの仕組み（NInferno docs / llama.cpp PR群）

- 4トークンを1プール、top-k budget 2048 keys = **512プール**。
- 各QSA層でindexerが全プールをスコアし、上位512プール（2048セル）だけをsparse attention。
- 本来attention本体はO(2048)で済むが、**indexerの全プールスコアリング・TOP_K_MASK生成・
  疎maskのindex listコンパクション**がcontext長に比例して重くなる。
- llama.cppの関連実装:
  - PR #28770（merged 2026-09）: CUDAでQwen4 sparse FA有効化。当時「attention自体が未最適化、KV全再スコア」とコメント。
  - commit `141f3f5`（2026-09-10）: QSA indexerのpooled-keyインクリメンタルキャッシュ。Qwen3.8-Flash-Nextで
    114k depthのdecode +9.4%。
  - PR #33007（2026-12-10, b13435に含まれる）: QSA選択をK/V row list経由でattend。
  - **b13435（0c93da0d7, 2026-12-17）に含まれる**: #33695 DFlash2修正、#31234 q4_0/q8_0 KV tile kernel、#34202 draft compute buffer共有、#33873は未マージ、#568/#520/#515はUnsloth forkのみ。
  - **未マージ/別forkの有力最適化**:
    - Unsloth fork **#165**: gather-based sparse attention for QSA decode。2x RTX A6000 (sm86), UD-IQ4_XS, q8 KV:
      34K 17.4→27.8、68K 12.0→28.5、**141K 7.1→18-22 tok/s（2.5〜3.1倍）**。
      従来は141Kでindexerが全KVを走査し、flash_attn_ext_f16が1 QSA層あたり約15ms/tokenかかっていた。
    - Unsloth fork **#568/#520/#515/QSA chain**: 長文QSA選択カーネル（chunked sparse FA mask compaction、
      TOP_K_MASK分割、multi-block indexer top-k、indexer gather fusion）。
      RTX5090で plain decode **+4.2% @64K/128K**、**DFlash d5 +19.0%@64K / +29.6%@128K**、MTP n3 +3.2%@64K。
    - **#33873**: 全poolがtop_kに収まるときindexerをバイパス（短〜中期コンテキスト向け。150kには効果なし）。
    - **ik_llama.cpp #3177（2026-12-16 merged）**: Qwen4 indexer top_kの高速CUDA実装。
      **PP +15% @128k、0→128k sweep +10%**（TGは改善せず、batch>group_sizeのみ適用）。
  - **Turing向け**: issue #29371で `gigaroai/llama.cpp` の `lance-v2` forkがTuring (RTX20)で動作し、
    Qwen3.8-27B 4090で128k約+50%、フル近傍で約2倍との報告（未検証・自己申告）。

---

## 3. Engram（PLE）11.52GB がRAMを食う仕組みと対策

### 3.1 ページキャッシュ爆発の実データ（ImportStatic記事）

- テーブル: 160,003,584行 × 128値、IQ4_NLで **72 bytes/row**、ファイル11.52GB。
- 1トークンあたり **16行**（2-gram/3-gramのn-gramハッシュ、heads_per_ngram=8）。
- 行は72BだがOSは4KiB/16KiBページ単位で読むため、ページがほぼ毎回別物になる。
  - 実測シミュレーション（189,075 tokensの英文+Goコード）: 128,000 tokens時点で
    **4KiBページ 3.55GB**、16KiBページ 8.73GB に触れる。189kで4.41GB / 9.67GB。
  - 1トークンで16ページ（4KiBなら64KiB、16KiBなら256KiB）読む計算。decodeはランダム小読み出しの
    レイテンシ律速になりやすい。
- **llama.cppの `--lazy-mode on` は今もmmapベース**。PR #28136「direct reads for lazy PLE table」は
  GB10で実入力prefillが2〜3倍（300→750-800 tok/s）だったがclosed/unmerged。
  #29030/#30772も未マージ。mainlineにはdirect PLE読みが無い。
- これが我々のRSS増加（短文3.26GB → 満杯7.67GB、増加約4.4GB）の主因と整合する。

### 3.2 既存の対策実装（Web確認）

- **ik_llama.cpp**:
  - `--defer-ple` でper-layer token embeddingをresident memoryから外す（#2389 merged）。
  - PLE row prefetch（Windows対応 #3166, 2026-12-14 merged）。`--mlock`時もPLEをfile-backedに保つ #3192。
  - `qwen4-turing-lab` は `ik_llama.cpp` + SM7.5パッチで **`-dple`（Direct PLEストリーミング、0GiB pinned RAM）**
    と `-dexp` を使用。32GBマシンでGTX1660 SUPER 6GB VRAMながら128K decode **37.9〜39.3 tok/s**、
    256K 31.55 tok/s（ただしsystem RAMは約20GB使用：expert file 17.9GB mmap + 2.1GB）。
- **Strata / Strata8GB**:
  - `--ple-io direct`: n-gram tableをSSDからunbuffered直読み。UD-IQ4_XSで**RSS 33.5→22.8GiB（約10.6GiB削減）**、
    推論速度への影響は誤差程度（RTX4060 8GB + 64GB RAM、128k prompt130,892 tokens→74s、prefill1,771 tok/s、
    decode51〜55 tok/s）。
  - `STRATA_PLE_AUTO_RAM=0` / `--ple-io direct` で PLE 11.5GBを0 RAM・0 VRAMで流す事例（SkorpionGamer、RTX5060Ti 8GB + 16GB RAM Windows）。
  - `--resident-budget-gib N`（専門家のうちホット上位N GiBだけRAMに置き残りはファイル読み、4GiB headroom）、
    `--mmap-experts` のlow-RAMモード。ただしRAMが少ないとSSD読みで大幅に遅くなると明記。
- **JetBrains Junie Local / Strata fork**: 10.7GiB PLEを**95MBの頻出トークンキャッシュ**に置換してSSD直読み。
  非重複RAMストレージでllama.cpp比42〜53% RAM削減（それでも大容量RAM前提）。
- **PLE量子化の限界**（piskle/Qwen4-35B-A3B-PLE-GGUF）:
  - IQ4_NL相当 Q4_0 11.5GBが推奨。Q2_0 5.76GB・Q1_0 2.88GBは「not recommended」（品質が厳しい）。
  - よって**テーブルを小さくするより、direct streaming＋小さなホット行キャッシュ**が本筋。

---

## 4. MoE専門家・キャッシュ・RAM

### 4.1 専門家キャッシュの強い偏り（Web確認）

- JetBrains/Strata記事: Qwen4の実コーディングセッションで
  **専門家の10%がルックアップの50%超をカバー**。
  - 12GB VRAM（専門家の約45%を保持）で適応キャッシュヒット率93%
  - 16GB VRAM（約70%）で98.4%
- Strata issue #9249: `--expert-cache-per-layer` でヒット率 **46%→87%**（到着順キャッシュの偏りを解消）。
- `ik_llama.cpp` は **ClassLRU**（`--moe-cache-policy` #2861）とCPU share（#2883）を実装。
  `qwen4-turing-lab`のGTX1660S 6GB実測: `cpu-share 0.92` + ClassLRUで
  32K decode **41.81 tok/s**（ClassLRUなし23.24、cpu-share 0.00で29.15）と+79.9%。
  128KでもIQ4_NL KV + QSA indexer Q8_0 + ClassLRUで **37.9〜39.3 tok/s**。
- ただし mainline b13435 の `--moe-cache-cpu-share` は低VRAMlab実測（RTX3070 8GB, IQ3_XXS）で
  **0.90付近にすると60 tok/s→102 tok/sへ悪化**（0が最良）。CPU性能/PCIe/キャッシュ方式で最適値が変わるため要実測。
- Qwen4のCPUオフロード時の注意: 投機デコードのverify batchが `n_max+1` トークンを評価すると、
  1トークンあたりの専門家アクセスが最大 `(n_max+1)×` に増える。RAM/SSDから読む構成では
  投機が逆効果になり得る（OINF RX9070、Strata、Mac 16GBの実測）。

### 4.2 既存エンジンのRAM・速度（主なもの）

| エンジン | 対応 | RAM実態 | 速度例 | 備考 |
|---|---|---|---|---|
| llama.cpp b13435 | Win/Linux/Mac | mmapページで15.6GB peak（本機） | IQ2 130k decode14.69 | 6GB不可。Direct PLE未実装。QSA最適化は一部のみ |
| **ik_llama.cpp** + SM7.5 patch | Linux中心・Win要ビルド | qwen4例は約20GB (IQ4_XS, 32GB機) | GTX1660S 6GB VRAM: 128K 37.9-39.3 tok/s、256K 31.55 | `-dple`直接Engram、`--defer-ple`、ClassLRU、QSA sparse/PP fast、DFlash2対応。Turingはbf16パッチ必要 |
| **Strata / Strata8GB** | Win/Linux/Mac | IQ4_XS+ple-directでRSS22.8GiB（64GB機） | RTX4060 8GB+64GB RAM: 51-55 tok/s @54k、128k prefill1771 tok/s | `--ple-io direct`、`--resident-budget-gib`、adaptive cache、DFlash2。Turing `.strata`はshared memバグ報告あり |
| qwen4-turing-lab | Linux/Mac | 32GB機でexpert file 17.9GB mmap + 2.1GB | 上記 | `-dple -dexp` + ClassLRU + KV IQ4NL/indexer Q8。cgroup MemoryMaxで保護 |
| Krlooo/qwen4-35b-on-8gb | Windows 11 | 約10GB RAM | Q4_K_M, RTX5050 8GB: 23.5 tok/s@4K? /128k | PolyStrata + MTP-1207、SSD専門家2層先読み。32GB RAM前提 |
| Expert Streaming Engine (ESE) | ？ | 参考情報 | 10GB RTX3080でQwen4 IQ3 1Mコンテキスト等の報告 | `--defer-experts --defer-ple`、`--expert-vram-cache-mib`。要検証 |
| Splash | macOSのみ | 32-128GB Mac | — | 本機不可 |
| Gufo | AMD Strix Halo | 大RAM | Q4 DFlash2 98 tok/s | 本機不可 |

---

## 5. 投機デコード（DFlash2 / MTP）

### 5.1 ファイル・対応状況

- Unsloth `Qwen4-35B-A3B-GGUF` の `MTP/` に公式ドラフター:
  - `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` **240.4MB**、`Q8_0` **431.1MB**
  - `mtp-Qwen4-35B-A3B-Q4_K.gguf` 1.58GB、Q5_K 1.69GB、Q6_K 1.80GB、Q8_0 2.01GB、BF16 3.76GB
- MTPはDec 7更新版が全quantに内蔵済み（旧版比で深度2-3の受入率が大幅改善）。
- **b13435はPR #33695（Qwen4 DFlash2の`attn_mix` tap修正）と #34202（draft compute buffer共有）を含む**
  （確認: b13435 commit 0c93da0d7 は #33695 merge 6d44fea7 の53コミット後）。
- DFlash2の棚卸し: `--spec-type draft-dflash2 -md dflash....gguf --spec-draft-n-max 7
  --spec-draft-p-min 0.5 --spec-draft-n-ubatch 16`。
- MTP: `--spec-type draft-mtp -md mtp-...gguf --spec-draft-n-max 2`。

### 5.2 公開ベンチマーク

- Unsloth MTP README（B200, Q4_K_XL, 384tok, greedy）:
  - built-in MTP updated: 146.6→220.8 tok/s（**1.51x**）
  - separate MTP Q8_0: 146.6→237.9 tok/s（**1.63x**）
  - 受入率: draft1 0.85 / draft2 0.68 / draft3 0.55、平均採用長3.07
  - 推奨 `--spec-draft-n-max 2`（decoder側のUnsloth設定）
- PR #33695（RTX PRO 6000, Q4_K_M target + DFlash2 Q8_0, 512 tokens）:
  - code 210→434 tok/s（51% accepted）、math 210→510、json 209→495、**prose 210→203（ほぼ無効）**
  - 修正前（layer_input）は code 282/math369/prose172/json276 で、修正の効果が大きい。
- R9700 262K比較（Q4_K_XL, q8 KV）: Vulkan DFlash2 n3 at94K 86.9-92.5 tok/s（no spec 80.0-80.4）。
- **CPU/GPUオフロード（--n-cpu-moe系）では効果が縮む/逆効果**:
  - OINF RX9070 XT 16GB + 32GB RAM (`--n-cpu-moe`、MTP2): code 52.2 vs 40.1 (+30%)、math 54.9 vs 42 (+31%)、
    prose 36.5 vs 38.8 (-6%)。16K prompt後は MTP2 40.8 vs DFlash2 n3 34.6 / n5 21.7 / n7 24.8。
  - Mac 16GB（-ncmoe）でDFlash2 Q4_K_M n7 p-min0.5: 5K decode 33.7 tok/s、acceptance 64%、
    n-mmproj無し。Draft compute buffer共有(#34202)と `--spec-draft-n-ubatch 16` が重要。
  - Strata 8GB/ICO: DFlash2 + dual-level(suffix/lookup)で91.5 tok/s @100K、受入60-68%。
    ただしこちらはGPUキャッシュヒット88%・RAM大前提。
- **ローカルDFlash2追試（本機, IQ2, 短文1959）**: acceptance 37.3%、mean len1.73、decode 18.81 tok/s。
  散文では効果薄。コード/数学・長文での実測が次の判断材料。

---

## 6. KVキャッシュ・Attentionカーネル

- b13435に含まれる: PR #31234（CUDA q4_0/q8_0 K/V in tile kernel, merged 12/14）。
- ローカル追試: Q8_0 KVフル130kで decode 14.78（Q4_0 14.69と同等）。VRAMは+~0.7GiB。
  → 現行TuringビルドではQ8化の速度メリットなし。
- 未マージ/別実装の有力カーネル:
  - **#30792**: q8_0 KV（およびf16K+q8V）をtile kernelで直接処理。ROCm gfx1151で
    `q8_0/q8_0`が16k +19%、63k **+62%**（f16K/q8V +77%）。
  - **#31802**: q8_0/q4_0/f8 KVのdequantをMMA FAカーネルへ融合。dense27Bで
    +17%@32k→+49%@64k→+63%@131k→+79%@171k、Qwen3.6-35B-A3B MoE +34%、
    FAスクラッチで0.5〜1GiB/GPU節約。
  - **#34075**: q4_0 KV向けsparse FA decode（open）。
  - **#165**（Unsloth fork）: QSA decodeのgather sparse attentionで141K **2.5〜3.1倍**（A6000）。
  - **#501**（Unsloth fork）: sparse FA decodeでq8/q4 KVの選択行だけ変換。
  - **ik_llama.cpp #3177**: Qwen4 indexer top_k高速化 PP +15%@128k、TGは変化なし。
  - **gigaroai/llama.cpp lance-v2**: TuringでQwen3.8-27B 128k約+50%・フル近傍2倍の報告（要検証）。
- Qwen4のKVは150k Q4で約824MiBと小さい。KV量子化より**QSA選択/indexer処理とカーネル効率**が本質。

---

## 7. 6GB RAM・150k・20 tok/sへの統合設計（私の提案）

### 7.1 必要コンポーネント（優先順）

1. **Engram Direct Streaming**
   - mmap lazyを捨てて、`-dple`/`-ple-io direct` 相当のunbuffered row読み＋**頻出行キャッシュ（100〜500MB）**。
   - これだけでRSSから数GB（128kで約3.5GB）削減可能。ik_llamaなら `-dple`/`--defer-ple`、
     Strataなら `--ple-io direct` が既に存在。mainline採用なら #28136系のdirect読みパッチが必要。
2. **非重複RAM + 適応型専門家キャッシュ**
   - expertsをRAMに全コピーしない（mmap/direct SS読み、必要ならWindows Job Object/cgroupでpage cache制限）。
   - VRAM専門家キャッシュは **ClassLRU/適応型＋per-layer割当**。ヒット率は一様8/256よりはるかに高い
     （実測で10% experts→50%超ヒット、per-layer化で46%→87%）。
   - 予算例（モデル＋サーバー≤6GB目標）: ステージング0.25GB + Engramキャッシュ0.5GB +
     runtime/CUDAホスト/安全域2〜3GB + OS最小1〜1.5GB = 合計5〜6.5GB（最大7GB）。
3. **150k対応のQSA最適化**
   - ik_llama.cpp（QSA prefill高速化#2738、indexer top_k #3177）、またはUnsloth fork pins
     （#165/#568/#520/#515）やTuring向けlance-v2の取り込み。
   - KVはQ8/IQ4_NL + QSA indexer Q8_0（`-ictk q8_0`）でVRAMを節約し専門家キャッシュへ回す。
4. **投機デコード（DFlash2/MTP）**
   - GPU常駐draft（DFlash2 Q4_K_M 240MB / Q8 431MB、またはMTP separate）で、コード・数学では1.3〜1.6倍。
   - 散文では効果薄。CPU/SSDオフロード時はverify batchで専門家読みが増えるため、
     `--spec-draft-p-min 0.5`・draft depth 3〜5・`--spec-draft-n-ubatch 16`・GPU常駐を必須に近い条件として検証。
5. **OSハード上限**
   - Linux最小構成＋cgroup v2 `MemoryHigh/MemoryMax`、Swap=0が最も確実。
   - WindowsならJob Object＋ワーキングセット解放＋専用アプリ最小化。ただしOS/常駐アプリがロード前8〜9GB使用している現状は要改善。

### 7.2 20 tok/sの見通し（私の評価）

- **現行llama.cpp b13435の延長**: 不可能（14.7 tok/s、RAMも6GB不可）。
- **ik_llama.cpp / Strata の技術を取り込む案**: 可能性はあるが未実証。
  - 既存の似た構成（GTX1660S 6GB VRAM + 32GB RAM、ClassLRU + -dple + KV IQ4NL/indexer Q8）で
    128K decode 37.9〜39.3 tok/s。これは**RAMに17.9GBのexpert fileをmmapできる**ことが前提。
  - これを6GB RAMに落とすと、専門家のSSD読みが増える。ClassLRUの高いヒット率と先読みQDで
    I/Oを隠せれば20 tok/sも射程だが、150kフル入力での実測は誰も公開していない。
  - DFlash2はコード/数学では大きな武器。散文中心だと伸びないので、用途を選ぶ。
- **したがって「20 tok/s絶対無理」とは言わないが、確実に出すにはエンジン改造と徹底的な実測が必要**。
  まずは下記の優先実験で、20に届くか/12〜15が現実的かを確定させるべき。

---

## 8. 次の実験計画（優先順）

### 短期（このマシンで即検証可能）
1. **DFlash2 フル130k/150k**（b13435は修正入り）:
   - コード/数学寄りプロンプトで acceptance と decode を測る。proseは期待薄。
   - 併せて MTP separate Q4_K/Q8_0（GPU常駐、`--spec-draft-ngl all`）と `--spec-draft-p-min 0.5` を比較。
2. **150kコンテキスト**:
   - ctx=163,840, prompt-chars≈619,000 で現行構成/DFlash/ Q8 KV を実測。
3. **ik_llama.cpp ビルド検証（Windows or WSL/Linux）**:
   - SM7.5パッチ適用、`-dple -dexp`、`--defer-ple`、ClassLRU (`--moe-cache-policy`)、`--moe-cache-cpu-share` をテスト。
   - `--defer-ple`/direct PLE のRAM削減量を本機で実測。
4. **Strata 低RAMモード検証**:
   - IQ2_XXS + `--ple-io direct` + `--resident-budget-gib 0〜1` / `--mmap-experts` + expert-cache auto で
     system RAM≤6-7GBに収まるか、Turingで起動するか、速度を確認。
5. **b13435のClassLRU/cpu-share/キャッシュ政策の再確認**:
   - `--moe-cache-cpu-share` 0/0.5/0.92、`--moe-cache-mib`、`--fit`系を本機でA/B（報告により最適値が真逆）。

### 中期（エンジン改造）
6. mainline llama.cppへの **Direct Engram row read** パッチ（#28136系）と **Windows working-set release** の適用。
7. Unsloth pins（QSA #568/#520/#515）または gigaroai/lance-v2（Turing）のQSA/FAカーネル統合。
8. 150k・system RAM≤7GBの合否をJSONで記録し、20 tok/s達成可否を判定。

---

## 9. 出典（Web / HF API、2026-12-19時点）

- Qwen4 config: https://huggingface.co/Qwen/Qwen4-35B-A3B （config.json）
- Unsloth Qwen4 docs: https://unsloth.ai/docs/models/qwen4 （量子化表・MTP・精度）
- Unsloth MTP README: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/README.md
- llama.cpp PR #33695 (DFlash2 Qwen4 fix): https://github.com/ggml-org/llama.cpp/pull/33695
- llama.cpp PRs #28770/#33007/#34318/#31234/#34202, commit 141f3f5 ほか
- Unsloth fork PRs #568/#520/#515/#165/#501/#33873, ik_llama PRs #3177/#2738/#2861/#2883/#3103
- KV FA PRs #30792/#31802/#34075, issue #29371 / #30001
- Engram/ImportStatic: https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory
- llama.cpp PRs #28136/#29030/#27794/#27837, qwen4exp direct PLE
- luisfelrib/qwen4-turing-lab: https://github.com/luisfelrib/qwen4-turing-lab （-dple/-dexp/ClassLRU/SM75）
- Niko1221/Strata: https://github.com/Niko1221/Strata （--ple-io direct / --resident-budget-gib）
- arnavprabhu/Strata8GB, Krlooo/qwen4-35b-on-8gb, xero00000/expert-streaming-engine
- JetBrains Junie Local blog (2026-12-17): Qwen4 block-sparse attention / adaptive expert cache / direct PLE
- OINF RX9070 XT article: MoE offloadでのMTP/DFlash比較
- piskle/Qwen4-35B-A3B-PLE-GGUF: PLE量子化の推奨/非推奨
