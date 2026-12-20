# Qwen4-35B-A3B 対決: UD-Q2_K_XL vs UD-IQ2_XXS vs UD-IQ1_S（ローカル実測）

作成: 2026-12-20

> **フルHumanEval（164問）追記**: 先頭30問の点数はフルの順位を代表しなかった。
> フル164問では **IQ2_XXS 147/164 (89.6%) > IQ1_S 144/164 (87.8%) > Q2_K_XL 135/164 (82.3%)**。
> Q2_K_XLは失敗29問中17問がmax_tokens=384上限到達（長文化・停止失敗）で、同一ハーネス条件での結果。
> 詳細・MMLU等は `docs/26_QWEN4_FULL_BENCHMARKS.md` を参照。

同じエンジン・同じハーネスで、**UD-Q2_K_XL**、**UD-IQ2_XXS**、**UD-IQ1_S** の点数・速度・VRAM・RAMを比較する。
本レポートはすべて**このマシンでのローカル実測**（Webの公表値ではない）。

## 0. 結論

| 項目 | 勝者 | 内容 |
|---|---|---|
| 点数（HumanEval 30問サブセット） | **Q2_K_XL / IQ1_S 同点** | 両者 29/30 (96.7点)、IQ2_XXS 28/30 (93.3点)。※フル164問では順位が変わる（上記追記参照） |
| 速度 | **IQ1_S** | テキスト150k: 1229.48 / 39.81 tok/s、画像+150k: 914.87 / 18.56 tok/s（画像は混雑環境） |
| VRAM | **IQ1_S** | テキスト 6159MiB（IQ2 7109 / Q2 7439）、画像 7343MiB（IQ2 7543 / Q2 7847） |
| RAM（RSS） | 計測上は同水準 | 全モデル外部トリムで約5〜6.6GB以内。ファイルサイズは IQ1_S 9.75GB < IQ2_XXS 11.88GB < Q2_K_XL 16.16GB（+共有Engram 11.52GB） |
| ベンチマーク所要時間 | **IQ1_S** | 同じ30問で IQ1_S 122.8s < IQ2_XXS 194.8s < Q2_K_XL 414.6s |

- **点数だけ見ると IQ1_S と Q2_K_XL が同点（29/30）**。ただし HumanEval先頭30問は上限に近く、
  1-bit と 2-bit の総合品質が同じとは言えない。難タスクでの差はフルベンチ（164問やMBPP/GSM8K等）で要確認。
- **速度・VRAM・ファイルサイズの総合王者は IQ1_S**。IQ2_XXSは品質リスクを抑えつつ高速（30〜36 tok/s台）。
- **Q2_K_XL** は点数が高いが、この30問ではIQ1_Sと同点で、速度は大幅に遅くVRAMも最大。
  Q2_K_XLのフル150k速度は他アプリ使用中の参考値なので、クリーン環境では改善する可能性がある。

> **環境の注意**: フル150k計測のうち、Q2_K_XL（テキスト/画像）と IQ1_S（画像）は他アプリ（Unity等）が
> RAM約10.6〜11.5GBを使用中の時間帯に実施した参考値。IQ2_XXS（テキスト/画像）と IQ1_S（テキスト）は
> before used 7.4〜7.8GBのクリーンな時間帯の値。**同一環境での厳密比較ではない**。
> 特にQ2_K_XL/IQ1_S画像のRSSは低RAMでロード時のページウォームが効かず低めに出ている。
> VRAMピークは環境非依存で比較可能。クリーン環境でのQ2_K_XL再計測が必要。

## 1. ベンチマーク方法

### 1.1 点数: HumanEval 先頭30問

- データセット: `openai/openai_humaneval`（MIT）の先頭30問（`HumanEval/0`〜`HumanEval/29`）。
  フル164問ではないサブセット。1問 = 3.33点（pass@1×100）。
- ハーネス: `scripts/run_suite.py humaneval --limit 30 --workers 1 --max-tokens 384`
  → `src/hikari/bench/humaneval.py`（zero-shot、temp=0.0、コード抽出・サンドボックス実行）。
- 共通: `vendor/llama-unsloth-older/llama-server.exe`（b13171-mix-ed41b12）、
  `--ctx-size 16384`、`--moe-cache-mib 3840`、`--no-mmproj`、`LLAMA_QSA_COMPACT_INDEXER=1`、
  RSS 6500MBトリム、`--parallel 1`。
- 結果:
  - **IQ1_S**: **29/30 = 96.7点**（失敗: HumanEval/10）、elapsed 122.8s
  - **Q2_K_XL**: **29/30 = 96.7点**（失敗: HumanEval/9）、elapsed 414.6s
  - **IQ2_XXS**: **28/30 = 93.3点**（失敗: HumanEval/9, HumanEval/10）、elapsed 194.8s
- 注: 30問サブセットなので1問の差は3.3点。フル164問での再現・他ベンチ（MBPP/GSM8K）は未実施。
  elapsed は別時間帯の計測で環境状態も異なるため参考値だが、IQ1_Sが最も速くQ2が最も遅かった。

### 1.2 速度・VRAM・RAM: 150k満杯（テキスト／画像）

- エンジン: Unsloth prebuilt `b13171-mix-ed41b12`（Windows CUDA12-older/sm75）、`LLAMA_QSA_COMPACT_INDEXER=1`。
- プロンプト: Gutenberg英文 619,000文字 ≈ **151,1xx tokens**、ctx 163,840、greedy 128生成（nonce付きコールドプロンプト）。
- 画像: `docs/gui.png`（1440×900）を `image_url` data URLで添付、`mmproj-F16`有効、質問「Briefly describe the attached image.」。
  画像込みpromptは **152,376〜152,377 tokens**。
- 共通: `measure_memory.py` の `--trim-above-mb 5000`（Windows `EmptyWorkingSet`）でRSSを制御。
- キャッシュ: テキストは IQ2/Q2 が cache2816MiB、IQ1_S は既存クリーン計測の cache2048MiB。
  画像は mmproj がVRAMを使うため全モデル cache2048MiB。

## 2. 点数と使用量の比較表

### 2.1 点数・速度・VRAM・RAM（総合表）

| モデル | 点数（HE30） | パターン | Prefill tok/s | Decode tok/s | 合計時間 | VRAM peak | RSS peak | RSS終了時 | MoE hit | before used |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **IQ1_S** | **96.7点 (29/30)** | テキスト150k | **1229.48** | **39.81** | 126.35s | **6159 MiB** | 6597.8 MB | 4254.1 MB | 90.2% | 7.48 GB |
| **IQ2_XXS** | 93.3点 (28/30) | テキスト150k | 1012.54 | 36.11 | 152.99s | 7109 MiB | 6286.7 MB | 4120.7 MB | 92.2% | 7.37 GB |
| **Q2_K_XL** | **96.7点 (29/30)** | テキスト150k（混雑環境） | 609.87 | 10.29 | 260.26s | 7439 MiB | 5008.0 MB (raw) / 4886.5 MB (trim後) | 2140.7 MB | 81.5% | 10.85 GB |
| **IQ1_S** | **96.7点 (29/30)** | **画像+150k（混雑環境）** | **914.87** | 18.56 | 173.64s | **7343 MiB** | 5069.9 MB (raw) / 4979.7 MB (trim後) | 3748.0 MB | 79.7% | 11.53 GB |
| **IQ2_XXS** | 93.3点 (28/30) | **画像+150k** | 847.73 | **19.68** | 186.56s | 7543 MiB | 6291.8 MB | 93.8 MB | 74.3% | 7.79 GB |
| **Q2_K_XL** | **96.7点 (29/30)** | **画像+150k（混雑環境）** | 578.19 | 6.32 | 283.83s | 7847 MiB | 5031.1 MB (raw) / 4908.6 MB (trim後) | 2286.2 MB | 68.4% | 10.65 GB |

- RSS終了時はトリム後の値。RSSピークはロード直後を含む最大値。Q2/IQ1_S画像の速度・RSSは混雑環境のため過小評価の可能性がある。
- モデルサイズ（シャード1、Engram 11.52GBは共有）: **IQ1_S 9.75GB / IQ2_XXS 11.88GB / Q2_K_XL 16.16GB**。
- システムRAM使用ピーク:
  - テキスト: IQ1_S 15.16GB（before 7.48）/ IQ2_XXS 15.57GB（before 7.37）/ Q2_K_XL 15.43GB（before 10.85）
  - 画像: IQ1_S 16.61GB（before 11.53）/ IQ2_XXS 15.68GB（before 7.79）/ Q2_K_XL 15.64GB（before 10.65）
- 画像応答: 3モデルとも画像のUIを説明。IQ1_S/IQ2_XXS/Q2_K_XLのプレビューでは同様に左パネルのモデル一覧等に言及。

### 2.2 テキスト150kの詳細

- **IQ1_S**（before 7.48GB、cache2048、trim5G、クリーン）:
  prefill 1229.48 / decode 39.81 tok/s、合計126.35s、VRAM 6159MiB、RSSピーク6,597.8MB（終了時4,254.1MB）。
  MoE hit 36,651 / miss 3,997 = 90.2%、upload 3.04GB。
  cache2048でも他モデルのcache2816より速い。
- **IQ2_XXS**（before 7.37GB、cache2816、trim5G、クリーン）:
  prefill 1012.54 / decode 36.11 tok/s、合計152.99s、VRAM 7109MiB、RSSピーク6,286.7MB（終了時4,120.7MB）。
  MoE hit 37,466 / miss 3,182 = 92.2%、upload 3.10GB。
- **Q2_K_XL**（before 10.85GB、cache2816、trim5G、混雑環境）:
  prefill 609.87 / decode 10.29 tok/s、合計260.26s、VRAM 7439MiB、RSS rawピーク5,008.0MB（終了時2,140.7MB）。
  MoE hit 33,123 / miss 7,525 = 81.5%、upload 10.07GB。
  ロードログではQ2のmmap専門家グループが7,344MiB/5,312MiBと大きく、利用可能RAM 5,491MiBでは
  materialize（ホストへのコピー）されず、ロード直後RSSは881.7MBだった。このためホスト読み出しが不利で、
  クリーン環境（空きRAM 9GB前後）では速度が改善する可能性がある。
- 応答（参考）: 3モデルとも海洋について正常な英文を生成した。

### 2.3 画像+150kの詳細

- **IQ1_S**（before 11.53GB、cache2048、mmproj有効、trim5G、混雑環境）:
  prefill 914.87 / decode 18.56 tok/s、合計173.64s、VRAM 7343MiB、RSS rawピーク5,069.9MB（終了時3,748.0MB）。
  MoE hit 33,140 / miss 8,448 = 79.7%、upload 6.27GB。画像のUIを説明。
  混雑環境でもIQ2_XXSのクリーン値（prefill 847.73 / decode 19.68）に迫る速度。
- **IQ2_XXS**（before 7.79GB、cache2048、mmproj有効、trim5G、クリーン）:
  prefill 847.73 / decode 19.68 tok/s、合計186.56s、VRAM 7543MiB、RSSピーク6,291.8MB。
  MoE hit 30,923 / miss 10,675 = 74.3%、upload 9.91GB。画像のUI（HIKARI-K）を正しく説明。
- **Q2_K_XL**（before 10.65GB、cache2048、mmproj有効、trim5G、混雑環境）:
  prefill 578.19 / decode 6.32 tok/s、合計283.83s、VRAM 7847MiB、RSS rawピーク5,031.1MB。
  MoE hit 28,461 / miss 13,157 = 68.4%、upload 17.34GB。画像のUI（HIKARI-K）を正しく説明。
- 画像では全モデルでテキストよりdecodeが低下（IQ1_S 39.81→18.56、IQ2 36.11→19.68、Q2 10.29→6.32）。
  mmprojに約1.1〜1.2GiBのVRAMを使い、cache2816→2048に制限されること、画像＋長文でMoEミスが増えることが要因。
- cache2816+mmprojはIQ2短文でもVRAMピーク7,931MiB（Q2はさらに大きい）で、150k画像にはcache2048が上限。

## 3. 考察（実測に基づく）

1. **品質**: HumanEval先頭30問では IQ1_S 29/30、Q2_K_XL 29/30、IQ2_XXS 28/30。
   IQ1_SとQ2_K_XLが同点で、IQ2_XXSが1問下。30問サブセットで天井に近く、1-bitと2-bitの実力差を
   測るには不十分。総合品質は Q2_K_XL > IQ2_XXS > IQ1_S という一般的な量子化順序を否定しない
   （この30問ではIQ1_Sが善戦した、という結果）。
2. **速度**: IQ1_Sが最速。テキスト150kでは IQ1_S 39.81 > IQ2 36.11 >> Q2 10.29 tok/s（Q2は混雑環境）。
   画像+150kでは IQ1_S 18.56（混雑環境）≒ IQ2 19.68（クリーン）>> Q2 6.32（混雑環境）。
   ベンチマーク30問の所要時間も IQ1_S 122.8s < IQ2 194.8s < Q2 414.6s。
   理由は IQ1_Sの専門家が小さく、VRAMキャッシュに収まる割合が高いため（hit 90.2%、upload 3.04GB）。
3. **VRAM**: IQ1_Sが最小（6159/7343MiB）、IQ2_XXS（7109/7543MiB）、Q2_K_XL（7439/7847MiB）の順。
   画像+150kのQ2は7,847/8,192MiBで余裕が約345MiBしかない。
4. **RAM**: 全モデル外部トリムでRSSピーク約5〜6.6GBに収まった。IQ1_Sテキストはクリーン環境で
   RSSピーク6,597.8MBと3モデル中やや高め（ロード時にページウォームが効いたため）だが、
   終了時は4,254MB。混雑環境のQ2/IQ1画像はロード時ウォームが効かず低めに出ている。
   モデルファイルは IQ1_Sが最小（9.75GB、Q2比 -6.41GB）。
5. **総合判定**:
   - **速度・VRAM・軽さ重視（1-bit許容）**: **IQ1_S**。HE30点数もQ2と同点（29/30）。
   - **品質と速度のバランス**: **IQ2_XXS**。2-bitで1-bitより品質リスクが低く、速度も30〜36 tok/s台。
   - **品質最優先（速度・VRAM余裕を犠牲に）**: **Q2_K_XL**。ただしこの30問ではIQ1_Sと同点で、
     速度は明確に劣る。フルベンチでの品質確認が必要。

## 4. 成果物

- 点数JSON: `results/showdown_iq1s_humaneval30.json`, `results/showdown_q2xl_humaneval30.json`,
  `results/showdown_iq2xxs_humaneval30.json`
- 速度JSON:
  - IQ1_S: `results/memory_qwen4_iq1s_unsloth_compact_trim5g_full150k.json`（テキスト・クリーン）,
    `results/memory_qwen4_iq1s_unsloth_vision_cache2048_trim5g_full150k_busyenv.json`（画像・混雑環境）
  - IQ2_XXS: `results/memory_qwen4_iq2xxs_unsloth_compact_cache2816_trim5g_full150k.json`,
    `results/memory_qwen4_iq2xxs_unsloth_vision_cache2048_trim5g_full150k.json`
  - Q2_K_XL: `results/memory_qwen4_q2xl_unsloth_compact_cache2816_trim5g_full150k_busyenv.json`,
    `results/memory_qwen4_q2xl_unsloth_vision_cache2048_trim5g_full150k_busyenv.json`
- ハーネス: `scripts/run_suite.py`, `scripts/measure_memory.py`
