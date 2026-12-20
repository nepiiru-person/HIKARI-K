# Qwen4-35B-A3B 対決: UD-Q2_K_XL vs UD-IQ2_XXS（ローカル実測）

作成: 2026-12-20

同じエンジン・同じハーネスで、**UD-Q2_K_XL** と **UD-IQ2_XXS** の点数・速度・VRAM・RAMを比較する。
本レポートはすべて**このマシンでのローカル実測**（Webの公表値ではない）。

## 0. 結論

| 項目 | 勝者 | 内容 |
|---|---|---|
| 点数（HumanEval 30問） | **Q2_K_XL** | 29/30 (96.7点) vs 28/30 (93.3点)。差は +1問（+3.3点） |
| 速度 | **IQ2_XXS** | テキスト150k: 36.11 vs 10.29 tok/s、画像+150k: 19.68 vs 6.32 tok/s（Q2は他アプリ使用中の参考値、後述の注意あり） |
| VRAM | **IQ2_XXS** | Q2_K_XLがテキスト+330MiB、画像+304MiB多い（7439/7847 vs 7109/7543 MiB） |
| RAM（RSS） | 計測上は同水準 | 両者トリムで5〜6.3GB以内。Q2はモデルファイルが+4.28GB大きく、Q2のRSSは低RAM環境でロード時ウォームが効かず低めに出た点に注意 |

- **総合**: 品質を1問でも優先するなら Q2_K_XL、速度・VRAM余裕・実用性なら IQ2_XXS。
  20 tok/s @150k の目標は IQ2_XXS のみが満たす（画像+満杯はIQ2でも19.68 tok/s）。
- **重要な注意**: Q2_K_XLのフル150k計測は、他アプリ（Unity等）がRAM約10.7〜10.9GBを使用中の時間帯に行った。
  IQ2_XXSのフル値は before used 7.4〜7.8GBのクリーンな時間帯の値であり、**同一環境での厳密比較ではない**。
  Q2_K_XLの速度はクリーン環境ではこれより速くなる可能性が高い。VRAMピークは環境非依存で比較可能。
  ベンチマーク（HumanEval 30問）は両者とも同条件で、経過時間も IQ2 194.8s vs Q2 414.6s（約2.1倍）だった。

## 1. ベンチマーク方法

### 1.1 点数: HumanEval 先頭30問

- データセット: `openai/openai_humaneval`（MIT）の先頭30問（`HumanEval/0`〜`HumanEval/29`）。
  フル164問ではないサブセット。1問 = 3.33点（pass@1×100）。
- ハーネス: `scripts/run_suite.py humaneval --limit 30 --workers 1 --max-tokens 384`
  → `src/hikari/bench/humaneval.py`（zero-shot、temp=0.0、コード抽出・サンドボックス実行）。
- 両モデル共通: `vendor/llama-unsloth-older/llama-server.exe`（b13171-mix-ed41b12）、
  `--ctx-size 16384`、`--moe-cache-mib 3840`、`--no-mmproj`、`LLAMA_QSA_COMPACT_INDEXER=1`、
  RSS 6500MBトリム、`--parallel 1`。
- 結果:
  - IQ2_XXS: **28/30 = 93.3点**（失敗: HumanEval/9, HumanEval/10）、elapsed 194.8s
  - Q2_K_XL: **29/30 = 96.7点**（失敗: HumanEval/9）、elapsed 414.6s
- 注: 30問サブセットなので1問の差は3.3点。フル164問での再現・他ベンチ（MBPP/GSM8K）は未実施。
  elapsed は別時間帯の計測で環境状態も異なるため、参考値（ベンチマーク中のQ2は約2倍時間がかかった）。

### 1.2 速度・VRAM・RAM: 150k満杯（テキスト／画像）

- エンジン: Unsloth prebuilt `b13171-mix-ed41b12`（Windows CUDA12-older/sm75）、`LLAMA_QSA_COMPACT_INDEXER=1`。
- プロンプト: Gutenberg英文 619,000文字 ≈ **151,1xx tokens**、ctx 163,840、greedy 128生成（nonce付きコールドプロンプト）。
- 画像: `docs/gui.png`（1440×900）を `image_url` data URLで添付、`mmproj-F16`有効、質問「Briefly describe the attached image.」。
- 共通: `measure_memory.py` の `--trim-above-mb 5000`（Windows `EmptyWorkingSet`）でRSSを制御。
- テキストは cache2816MiB、画像は mmproj がVRAMを使うため cache2048MiB（両モデル共通）。

## 2. 点数と使用量の比較表

### 2.1 点数・速度・VRAM・RAM（総合表）

| モデル | 点数（HE30） | パターン | Prefill tok/s | Decode tok/s | VRAM peak | RSS peak | RSS終了時 | MoE hit | before used |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **IQ2_XXS** | 93.3点 (28/30) | テキスト150k | **1012.54** | **36.11** | 7109 MiB | 6286.7 MB | 4120.7 MB | 92.2% | 7.37 GB |
| **Q2_K_XL** | **96.7点 (29/30)** | テキスト150k（混雑環境） | 609.87 | 10.29 | 7439 MiB | 5008.0 MB (raw) / 4886.5 MB (trim後) | 2140.7 MB | 81.5% | 10.85 GB |
| **IQ2_XXS** | 93.3点 (28/30) | **画像+150k** | **847.73** | **19.68** | 7543 MiB | 6291.8 MB | 93.8 MB | 74.3% | 7.79 GB |
| **Q2_K_XL** | **96.7点 (29/30)** | **画像+150k（混雑環境）** | 578.19 | 6.32 | 7847 MiB | 5031.1 MB (raw) / 4908.6 MB (trim後) | 2286.2 MB | 68.4% | 10.65 GB |

- RSS終了時はトリム後の値。RSSピークはロード直後を含む最大値。Q2の値は他アプリ使用中のため、RSS・速度は過小評価の可能性がある。
- モデルサイズ: IQ2_XXS 11.88GB + Engram 11.52GB / Q2_K_XL 16.16GB + Engram 11.52GB（どちらも共有Engram）。
- 画像は `docs/gui.png`（1440×900）1枚、mmproj-F16有効。画像込みpromptは両者152,376 tokens、テキストは151,121 tokens。
- システムRAM使用ピーク: IQ2テキスト14.87GB / Q2テキスト15.43GB（before 7.81/10.85GB）、
  IQ2画像15.68GB / Q2画像15.64GB（before 7.79/10.65GB）。

### 2.2 テキスト150kの詳細

- **IQ2_XXS**（before 7.37GB、cache2816、trim5G）:
  prefill 1012.54 / decode 36.11 tok/s、合計152.99s、VRAM 7109MiB、RSSピーク6,286.7MB（終了時4,120.7MB）。
  MoE hit 37,466 / miss 3,182 = 92.2%、upload 3.10GB。
- **Q2_K_XL**（before 10.85GB、cache2816、trim5G）:
  prefill 609.87 / decode 10.29 tok/s、合計260.26s、VRAM 7439MiB、RSS rawピーク5,008.0MB（終了時2,140.7MB）。
  MoE hit 33,123 / miss 7,525 = 81.5%、upload 10.07GB。
  ロードログではQ2のmmap専門家グループが7,344MiB/5,312MiBと大きく、利用可能RAM 5,491MiBでは
  materialize（ホストへのコピー）されず、ロード直後RSSは881.7MBだった。このためホスト読み出しが不利で、
  クリーン環境（空きRAM 9GB前後）では速度が改善する可能性がある。
- 応答（参考）: 両者とも海洋について正常な英文を生成した。

### 2.3 画像+150kの詳細

- **IQ2_XXS**（before 7.79GB、cache2048、mmproj有効、trim5G）:
  prefill 847.73 / decode 19.68 tok/s、合計186.56s、VRAM 7543MiB、RSSピーク6,291.8MB。
  MoE hit 30,923 / miss 10,675 = 74.3%、upload 9.91GB。画像のUI（HIKARI-K）を正しく説明。
- **Q2_K_XL**（before 10.65GB、cache2048、mmproj有効、trim5G）:
  prefill 578.19 / decode 6.32 tok/s、合計283.83s、VRAM 7847MiB、RSS rawピーク5,031.1MB。
  MoE hit 28,461 / miss 13,157 = 68.4%、upload 17.34GB。画像のUI（HIKARI-K）を正しく説明。
- 画像では両者ともテキストよりdecodeが低下（IQ2 36.11→19.68、Q2 10.29→6.32）。
  VRAMがmmprojに約1.1〜1.2GiB使われ、cache2816→2048に制限されること、画像＋長文でMoEミスが増えることが要因。
- cache2816+mmprojはIQ2短文でもVRAMピーク7,931MiB（Q2はさらに大きい）で、150k画像にはcache2048が上限。

## 3. 考察（実測に基づく）

1. **品質**: HumanEval先頭30問では Q2_K_XL 29/30 vs IQ2_XXS 28/30。差は1問（+3.3点）で、
   30問サブセットのため統計的な差としては小さい。Q2_K_XLがわずかに上回った。
2. **速度**: テキスト150kで IQ2_XXS は Q2_K_XL の約3.5倍、画像+150kで約3.1倍（Q2は混雑環境）。
   同じHumanEval 30問の所要時間も 194.8s vs 414.6s（Q2が約2.1倍）で、Q2の方が明確に遅い。
   理由は Q2の専門家が大きく、VRAMキャッシュに収まる割合が低く、MoEミス・転送量が多いため
   （テキスト: upload 3.10→10.07GB、hit 92.2→81.5%）。
3. **VRAM**: Q2_K_XLはIQ2_XXSより約0.3GiB多い（テキスト+330MiB、画像+304MiB）。
   画像+150kでは Q2が7,847MiB/8,192MiBで余裕が約345MiBしかない。
4. **RAM**: 両者とも外部トリムで5,000MB前後に抑えられたが、Q2のRSSが低く出たのは
   混雑環境でロード時materializeが効かなかったためで、モデル自体の常駐量が少ないわけではない
   （ファイルサイズはQ2が+4.28GB）。クリーン環境でのQ2の再計測が必要。
5. **総合判定**: 点数はQ2_K_XL、速度・VRAM・扱いやすさはIQ2_XXS。
   25 tok/s超え・VRAM余裕・20 tok/s@150kを重視するなら **IQ2_XXS** を推奨。

## 4. 成果物

- 点数JSON: `results/showdown_iq2xxs_humaneval30.json`, `results/showdown_q2xl_humaneval30.json`
- 速度JSON: `results/memory_qwen4_iq2xxs_unsloth_compact_cache2816_trim5g_full150k.json`,
  `results/memory_qwen4_iq2xxs_unsloth_vision_cache2048_trim5g_full150k.json`,
  `results/memory_qwen4_q2xl_unsloth_compact_cache2816_trim5g_full150k_busyenv.json`,
  `results/memory_qwen4_q2xl_unsloth_vision_cache2048_trim5g_full150k_busyenv.json`
- ハーネス: `scripts/run_suite.py`, `scripts/measure_memory.py`
