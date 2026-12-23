# Looped-Qwen4 v2.2（loop3）ベンチマークと loopなし比較

作成: 2026-12-20

対象: **UD-IQ2_XXS** / **UD-IQ1_S** に **Looped-Qwen4 v2.2 loop file（`--loop 3 --loop-cd 0`）** を適用。
エンジン: `vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、native Windows、sm75）。
比較元: `docs/26_QWEN4_FULL_BENCHMARKS.md` の loopなし3モデル結果（同一マシン・同一ハーネス・同一サブセット）。

すべて**このマシンでのローカル実測**。Webの公表値ではない。

## 0. 結論

- **IQ2_XXS loop3**:
  - HumanEval 164: **149/164 = 90.9%**（loopなし 147/164 = 89.6%、**+2問 / +1.3点**）
  - MMLU 114: **96/114 = 84.2%**（loopなし 95/114 = 83.3%、**+1問 / +0.9点**）
  - MBPP 20: **15/20 = 75.0%**（loopなし 16/20 = 80.0%、**-1問 / -5.0点**）
  - GSM8K 10: **10/10 = 100%**（loopなしと同点、天井）
  - 3ベンチ平均（HE/MMLU/MBPP）: **83.4点**（loopなし 84.3点、-0.9点）
  - 4ベンチ平均: **87.5点**（loopなし 88.2点、-0.7点）
- **IQ1_S loop3**:
  - HumanEval 164: **144/164 = 87.8%**（loopなしと同点。修正1問・悪化1問）
  - MMLU 114: **88/114 = 77.2%**（loopなし 80/114 = 70.2%、**+8問 / +7.0点**）
  - MBPP 20: **14/20 = 70.0%**（loopなしと同点）
  - GSM8K 10: **10/10 = 100%**（loopなしと同点、天井）
  - 3ベンチ平均（HE/MMLU/MBPP）: **78.3点**（loopなし 76.0点、**+2.3点**）
  - 4ベンチ平均: **83.7点**（loopなし 82.0点、**+1.7点**）

**一言まとめ（ローカル実測ベース）**: loop3は速度目標（IQ2 15+ / IQ1 20+ tok/s＠150k）を満たす構成で、
品質は **IQ2_XXSがほぼ同等（ベンチ平均 -0.7〜-0.9点、誤差範囲）**、**IQ1_SはMMLUが明確に改善（+7.0点）**した。
MBPPは20問と小さいため1問の差が5点になる点に注意。

## 1. 実行条件（前回との対応）

| 項目 | 前回（docs/26） | 今回（loop3） |
|---|---|---|
| エンジン | Unsloth prebuilt `b13171-mix-ed41b12`（Windows CUDA12-older） | 同ソース + loop patch の native Windows ビルド（`vendor/llama-qwen4-loop`） |
| Loop | なし（plain） | `--loop 3 --loop-cd 0 --loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf` |
| Indexer | `LLAMA_QSA_COMPACT_INDEXER=1` | 同左 |
| コンテキスト | ctx 16,384 | 同左 |
| MoEキャッシュ | `--moe-cache-mib 3840` | 同左 |
| Vision | `--no-mmproj` | 同左 |
| 並列 | HumanEval先頭30: parallel1/workers1、残り134: parallel6/workers6。MMLU/MBPP/GSM8K: parallel6/workers6 | 同左 |
| RSSトリム | 7000MB超でEmptyWorkingSet | 同左（`HIKARI_TRIM_ABOVE_MB=7000`） |
| 生成設定 | greedy / temperature 0.0 / `enable_thinking=False` | 同左 |

- 前回のHumanEval 164は「先頭30問（parallel1/workers1）+ 残り134問（parallel6/workers6）」を統合したもの。
  今回も同じ2段階で実行し、同じ方法で統合した（`results/loop3_*_humaneval164.json`）。
- MMLU 114（57科目×2、seed0、文法でA〜D 1文字強制）、MBPP 20（seed0、max_tokens=384）、
  GSM8K 10（test先頭、max_tokens=512）も前回と同じ引数・同じデータセット。
- モデルリクエストのタイムアウトやハーネスエラーは0件（失敗はすべてテスト不一致・上限到達）。

## 2. 4ベンチ比較表

### 2.1 IQ2_XXS: loopなし → loop3

| ベンチ | loopなし | loop3 | 差分 | 前回時間 | loop3時間 |
|---|---:|---:|---:|---:|---:|
| HumanEval 164 | 147/164 = **89.6%** | 149/164 = **90.9%** | **+2問 / +1.3点** | 614.8s | 1689.0s |
| MMLU 114 | 95/114 = 83.3% | 96/114 = 84.2% | +1問 / +0.9点 | 157.0s | 287.3s |
| MBPP 20 | 16/20 = 80.0% | 15/20 = 75.0% | -1問 / -5.0点 | 52.0s | 120.5s |
| GSM8K 10 | 10/10 = 100% | 10/10 = 100% | 0問 | 45.8s | 82.1s |
| **3ベンチ平均** | **84.3点** | **83.4点** | -0.9点 | — | — |
| **4ベンチ平均** | **88.2点** | **87.5点** | -0.7点 | — | — |

- HumanEval失敗15問: 9, 32, 63, 68, 74, 81, 83, 91, 120, 124, 127, 130, 132, 145, 151。
  loopなしから **10, 50, 93, 109, 129 の5問を修正**、**32, 83, 127 の3問が悪化**。
  平均生成トークンは170.1 → **165.5**、384上限到達は5問で同数。
- MBPPの差分は1問（Task 141が pass → fail）。20問中1問なので全体への影響は限定的。

### 2.2 IQ1_S: loopなし → loop3

| ベンチ | loopなし | loop3 | 差分 | 前回時間 | loop3時間 |
|---|---:|---:|---:|---:|---:|
| HumanEval 164 | 144/164 = **87.8%** | 144/164 = **87.8%** | 0問 / 0.0点 | 360.9s | 903.6s |
| MMLU 114 | 80/114 = 70.2% | 88/114 = **77.2%** | **+8問 / +7.0点** | 87.0s | 153.4s |
| MBPP 20 | 14/20 = 70.0% | 14/20 = 70.0% | 0問 | 26.0s | 76.9s |
| GSM8K 10 | 10/10 = 100% | 10/10 = 100% | 0問 | 20.9s | 47.1s |
| **3ベンチ平均** | **76.0点** | **78.3点** | **+2.3点** | — | — |
| **4ベンチ平均** | **82.0点** | **83.7点** | **+1.7点** | — | — |

- HumanEvalは **HumanEval/95 を修正、HumanEval/132 が悪化**の入れ替わりのみ。
  平均生成トークンは176.4 → **172.0**、384上限到達は7問で同数。
- MMLUは **+12問改善 / -4問悪化 = 純+8問**。ジャンル別の内訳は
  abstract_algebra, electrical_engineering, elementary_mathematics, formal_logic, global_facts,
  high_school_mathematics, high_school_physics, international_law, moral_scenarios×2, philosophy,
  prehistory が改善。high_school_world_history, medical_genetics, professional_law,
  professional_medicine が悪化。

### 2.3 3モデル比較（loop3を加えた総合表、点数は100点換算）

| モデル | HumanEval 164 | MMLU 114 | MBPP 20 | GSM8K 10 | 3ベンチ平均 | 4ベンチ平均 |
|---|---:|---:|---:|---:|---:|---:|
| **IQ2_XXS loop3** | **90.9** | **84.2** | **75.0** | 100.0 | **83.4** | **87.5** |
| IQ2_XXS loopなし | 89.6 | 83.3 | 80.0 | 100.0 | 84.3 | 88.2 |
| **IQ1_S loop3** | 87.8 | 77.2 | 70.0 | 100.0 | **78.3** | **83.7** |
| IQ1_S loopなし | 87.8 | 70.2 | 70.0 | 100.0 | 76.0 | 82.0 |
| Q2_K_XL（前回・loopなしのみ） | 82.3 | 75.4 | 70.0 | 100.0 | 75.9 | 81.9 |

- 今回の3モデル比較では、**IQ2_XXS loop3がHumanEval・MMLU・3ベンチ平均で1位**。
- IQ1_S loop3はMMLUでQ2_K_XL（75.4）を上回り、3ベンチ平均でもQ2_K_XL（75.9）を上回った。
- Q2_K_XLは今回loop3版を新規計測していないため、前回のloopなし結果を参考値として併記。

## 3. 速度・時間の比較（参考）

| ベンチ | IQ2 loopなし → loop3 | IQ1 loopなし → loop3 |
|---|---:|---:|
| HumanEval 164 | 614.8s → 1689.0s（2.75倍） | 360.9s → 903.6s（2.50倍） |
| MMLU 114 | 157.0s → 287.3s（1.83倍） | 87.0s → 153.4s（1.76倍） |
| MBPP 20 | 52.0s → 120.5s（2.32倍） | 26.0s → 76.9s（2.96倍） |
| GSM8K 10 | 45.8s → 82.1s（1.79倍） | 20.9s → 47.1s（2.25倍） |

- loop3はコア層[12,28)を3回通すため、総レイヤー通過数が40→72（1.8倍）になり、
  実測でもベンチマーク時間が約1.8〜3倍になった。並列6・GPU共有下の実測であり、
  単一リクエストのdecode tok/sそのものではない。
- 速度目標（150kフルでIQ2 16.49 tok/s、IQ1_S 23.46 tok/s）は `docs/28` のとおり達成している。
  最新の150k速度は IQ2 23.84 / IQ1_S **33.33** tok/s（IQ1はloop2へ変更、`docs/34_QWEN4_IQ1_30TPS.md`。
  IQ1 loop3時点は29.41 tok/s、`docs/32_QWEN4_LOOP3_KV_GATHER.md`）。
- 品質ベンチはloop3・初期キャッシュ設定（cache3840）で取得した。IQ1のloop2変更後・チューニング設定での品質再実行は未実施。

## 4. 解釈と注意（推測を含む）

- **IQ2_XXS**: 4ベンチ平均 -0.7点、3ベンチ平均 -0.9点で、HumanEval +2問・MMLU +1問・MBPP -1問。
  小規模サブセット（MBPP 20問、GSM8K 10問、MMLU 114問）では1問の重みが大きく、
  **「loopなしと同等」と解釈するのが妥当**（この差だけで有意な劣化・改善とは言えない）。
- **IQ1_S**: MMLU +7.0点（+8問）は比較的大きい。ただしMMLUは57科目×2問の114問サブセットであり、
  フルMMLUでの検証や複数シードでの再現は未実施。改善を一般化するには追加検証が必要。
- 前回のHumanEvalは先頭30問と残り134問で並列数が異なる統合結果であり、今回も同じ手順を踏襲した。
  greedy・temperature 0であるが、完全に同一のサーバー並列条件ではない点は前回同様の注意点。
- MBPP 20問は1問=5点、MMLU 1問≈0.9点。特にMBPPの-5点を過大解釈すべきではない。
- Q2_K_XLのloop3品質は未計測。GSM8K 10問は3モデルとも満点で識別力がない。
- `enable_thinking=False` で計測しているため、Looped-Qwen4の「planning/bugfixで思考トークンが減る」効果は
  今回のベンチマークでは直接測定していない。

## 5. 成果物

新規結果JSON（`results/`）:
- `loop3_iq2xxs_humaneval164.json`（loop3、30問+134問統合）
- `loop3_iq1s_humaneval164.json`
- `loop3_iq2xxs_humaneval30.json` / `loop3_iq2xxs_humaneval_rest.json`
- `loop3_iq1s_humaneval30.json` / `loop3_iq1s_humaneval_rest.json`
- `loop3_iq2xxs_mmlu114.json` / `loop3_iq1s_mmlu114.json`
- `loop3_iq2xxs_mbpp20.json` / `loop3_iq1s_mbpp20.json`
- `loop3_iq2xxs_gsm8k10.json` / `loop3_iq1s_gsm8k10.json`

比較元: `results/showdown_*` と `docs/26_QWEN4_FULL_BENCHMARKS.md`。
実行エンジン・速度実測: `docs/28_QWEN4_LOOPED_NATIVE_ARCH.md`。
