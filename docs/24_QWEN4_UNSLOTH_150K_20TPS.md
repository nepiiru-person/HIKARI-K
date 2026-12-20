# Qwen4-35B-A3B 150k・20 tok/s・低RAM 実測レポート（Unsloth prebuilt）

作成: 2026-12-20

目標: **Qwen4-35B-A3B を 150kコンテキストで decode 20 tok/s以上**、**モデル＋サーバーのRAM 6GB程度（最大7GB）**。

本レポートは **ローカル実測**・**Web/HF/GitHubで確認した事実**・**私の推測/判断** を分けて記録する。
関連: 調査レポート `docs/23_QWEN4_150K_20TPS_RESEARCH.md`、低RAM設計 `docs/22_LOW_RAM_ARCHITECTURE.md`。

---

## 0. 結論（ローカル実測）

**Qwen4-35B-A3B UD-IQ2_XXS + Unsloth prebuilt `b13171-mix-ed41b12`（Windows CUDA12-older / sm75）で目標を達成した。**
最終候補は **MoEキャッシュ2816MiB**（compact indexer＋RSS 5GBトリム併用）。

| 項目 | 実測値（最終候補 cache2816） | 参考: RAM優先 cache2048 |
|---|---:|---:|
| プロンプト | **151,121 tokens**（ctx 163,840） | 151,120 tokens |
| 生成 | 128 tokens（greedy、nonce付きコールドプロンプト） | 128 tokens |
| Prefill | **1,012.54 tok/s** | 897.58 tok/s |
| Decode | **36.11 tok/s**（目標20の1.81倍） | 27.58 tok/s（1.38倍） |
| プロセスRSSピーク | **6,286.7 MB（6.29 GB）**（ロード直後、最大7GB以内） | 6,065.8 MB（6.07 GB） |
| プロセスRSS（終了時） | **4,120.7 MB（4.12 GB）** | 4,842.1 MB（4.84 GB） |
| VRAMピーク | **7,109 MiB / 8,192 MiB**（GPU0） | 6,341 MiB / 8,192 MiB |
| MoEキャッシュ | hit 37,466 / miss 3,182 = **92.2%**、upload 3.10 GB | hit 87.7%、upload 4.71 GB |
| システムRAM使用 | before 7.37GB → peak 15.57GB（16.88GB中） | before 7.81GB → peak 14.87GB |
| 応答品質（簡易確認） | 正常な英文（"The ocean is a vast, untamed expanse..."） | 同左 |

- 使用設定: `--moe-cache-mib 2816` ＋環境変数 `LLAMA_QSA_COMPACT_INDEXER=1` ＋
  RSS 5,000MB超で `EmptyWorkingSet` を0.25秒間隔で実行する外部トリム。
- **trimなし**のIQ2_XXS cache2048 151k実測は decode 21.13 tok/s、prefill 895.29 tok/s、
  RSSピーク 8,583.4MB、VRAM 6,910MiB。Unsloth prebuilt単体でも20 tok/sは超えるが、
  RAM 7GB以内には trim が必要だった。
- cache2816はVRAM 7,109MiB（空き約1.0GiB）・RSS 6.29GBで、速度とメモリ余裕のバランスが良い。
- **UD-IQ1_S**（1-bit）ではさらに速く、同条件（trim 5GB、cache 2048）で
  prefill **1,229.48 tok/s**、decode **39.81 tok/s**、RSSピーク **6,597.8MB**（終了時4,254.1MB）、VRAM 6,159MiB、
  hit 90.2%。ただし1-bit量子化のため品質リスクがあり、簡単な英文生成は正常でも本採用は品質評価次第。

- **画像入力＋150k満杯（mmproj有効、cache2048、2026-12-20追加実測）**: `docs/gui.png`（1440x900）添付で
  prompt **152,376 tokens**、prefill **847.73 tok/s**、decode **19.68 tok/s**、合計186.56秒、VRAMピーク7,543MiB、
  RSSピーク6.29GB。テキスト専用（27.58 tok/s）より約29%低下。混雑環境では13.50 tok/sまで低下した。

> 注: `空きRAM`は他アプリ・WSLの状態で大きく変動する。上記の数値は before used 7.5〜8.4GB の
> 比較的クリーンな状態で取得した。WSL2が起動しているだけでホストRAMを約5GB保持していたため、
> 計測前に `wsl --shutdown` で解放した。他アプリ起動中（before used 11〜13GB）の計測は
> ロード時キャッシュ量が減り速度が低下するため、本レポートの結論には採用していない。

---

## 1. 再現設定

### 1.1 ハード・ソフト

- GPU0: RTX 2080 SUPER 8GB（Turing sm75）、GPU1: GTX 1650 4GB（未使用）
- CPU: Intel Core i3-12100F（4C/8T）、RAM 15.7GiB（psutil表記16.88GB）、NVMe Samsung 980
- サーバー: `vendor/llama-unsloth-older/llama-server.exe`
  - Unsloth prebuilt `b13171-mix-ed41b12`、Windows x64 `cuda12-older`（sm70/75/80/86/89対応）、CUDA 12.8ビルド
- モデル: `models/qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
  ＋共有Engram `models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf`
- IQ1_S: `models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`
  （HF sha256 `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee`、9.75GB、検証済み）

### 1.2 コマンド（IQ2_XXS・最終候補）

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-unsloth-older\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"

.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 --no-mmproj `
  --prompt-chars 619000 --max-tokens 128 --timeout 1800 --load-timeout 300 `
  --extra="--moe-cache-mib 2816" --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_iq2xxs_unsloth_compact_cache2816_trim5g_full150k.json
```

- RAM余裕を優先する場合は `--moe-cache-mib 2048`（decode 27.58 tok/s、RSSピーク6.07GB、VRAM 6,341MiB）。
- プロファイルの実引数: `--cpu-moe --lazy-mode on -ot per_layer_token_embd=CPU --fit off --moe-cache-mib 2048 --ple <engram>`
  （`--extra` の2816が後勝ちで上書きする。重複指定のDEPRECATED警告が出るが動作は最後の値）。
- 計測: `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --batch-size 4096 --ubatch-size 4096 --threads 4 --parallel 1 --ctx-checkpoints 0 --cache-ram 0 --jinja --metrics --no-webui`
- `--no-mmproj` のため **テキスト専用**（Vision mmproj有効での150kは未計測）。
- `--trim-above-mb 5000`: Windowsの `psapi.EmptyWorkingSet` を別スレッドからRSS>5000MB時に0.25秒間隔で実行。
  **サーバー本体の機能ではなく計測ハーネス側の外部ガード**。本番運用では同等のウォッチドッグが必要。

### 1.3 150kプロンプト

`datasets/gutenberg` の英文を619,000文字（実測151,120〜151,122トークン）にした長文＋
「Write a detailed 100-word paragraph about the ocean.」＋リクエストごとのnonce。
temperature 0.0、`enable_thinking=False`、生成128トークン。同一プロンプトキャッシュは使っていない。

---

## 2. 主要実測結果

### 2.1 フル150k（151.1k tokens）

| 構成 | Prefill tok/s | Decode tok/s | RSSピーク | RSS終了時 | VRAMピーク | MoE hit | 備考 |
|---|---:|---:|---:|---:|---:|---:|---|
| b13435 IQ2_XXS, 130,449tok（参考・旧基準） | 646.55 | 14.69 | 7,665 MB | - | 7,549 MiB | - | mmproj有、ctx131072 |
| Unsloth IQ2_XXS, 151,122tok, cache2048, trimなし | 895.29 | 21.13 | **8,583.4 MB** | - | 6,910 MiB | - | RAM目標超過 |
| Unsloth IQ2_XXS, 151,120tok, cache2048 + compact + trim5G | **897.58** | **27.58** | **6,065.8 MB** | 4,842.1 MB | 6,341 MiB | 87.7% | 目標達成（RAM優先） |
| **Unsloth IQ2_XXS, 151,121tok, cache2816 + compact + trim5G** | **1,012.54** | **36.11** | **6,286.7 MB** | 4,120.7 MB | 7,109 MiB | 92.2% | **最終候補** |
| Unsloth IQ1_S, 151,122tok, cache2048 + compact + trim5G | **1,229.48** | **39.81** | 6,597.8 MB | 4,254.1 MB | 6,159 MiB | 90.2% | 1-bit・高速参考値 |
| Unsloth IQ2_XXS, cache2048 + trim6G（trimのみ） | 750.80 | 15.72 | 5,939.3 MB | - | 6,890 MiB | 85.3% | before used 10.99GBの混雑環境・参考 |

- 最終候補（cache2816）のシステムRAM: before 7.37GB → after load 13.74GB → peak 15.57GB → 終了時 13.50GB（16.88GB中）。
  空きはロード直後3.14GB、終了時3.37GB。private bytesピークは14.64GB。
- cache2048 のシステムRAM: before 7.81GB → after load 13.88GB → peak 14.87GB → 終了時 14.52GB。private bytesピーク13.91GB。
- private bytes（コミットチャージ）はRSSより大きい。物理RAMの実使用はRSS/ワーキングセット側で判断する必要がある。
- IQ1_S のシステムRAM: before 7.48GB → after load 14.06GB → peak 15.16GB → 終了時 14.13GB。

### 2.2 短文（約1,960トークン、128生成、ctx131072、no-mmproj）

| 構成 | Prefill | Decode | RSSピーク | VRAMピーク | hit率 | 備考 |
|---|---:|---:|---:|---:|---:|---|
| IQ2_XXS cache2048 基準 | 524〜538 | 41.6〜41.8 | 6,645〜6,650 MB | 6,439 MiB | 92.9% | クリーン環境 |
| IQ2_XXS cache0 | 134.4 | 16.6 | 8,809 MB | 4,365 MiB | - | GPU MoEキャッシュ必須 |
| IQ2_XXS cache1024 | 215.8 | 34.8 | 9,385 MB | 5,411 MiB | - | materializeコピーでRSS増 |
| IQ2_XXS cache2048 + compact indexer | 487.0 | 30.7 | 5,297 MB | 6,055 MiB | 92.7% | VRAM -342MiB、RSS減。速度は環境差あり |
| IQ2_XXS cache2816 + compact + trim5G | 215.5 | 38.1 | 6,283 MB | 6,827 MiB | 94.9% | before used 7.55GB |
| IQ2_XXS cache3328 + compact + trim5G | 220.8 | 41.6 | 6,282 MB | 7,339 MiB | 95.8% | before used 12.15GB（混雑） |
| IQ2_XXS + 内蔵MTP(n-max2) + compact + trim5G | 214.9 | 22.1 | 6,411 MB | 7,795 MiB | 89.8% | acceptance 43.7%、CPUオフロードでは逆効果 |
| IQ1_S cache2048 + compact（trimなし） | 534.0 | 56.7 | 8,091 MB | 5,857 MiB | 94.7% | クリーン環境 |
| IQ1_S cache2048 + compact + trim5G | 408.8 | 51.6 | 6,595 MB | 5,857 MiB | 94.1% | trimのコスト小 |
| IQ2_XXS cache2048 + trim6G | 442.7 | 40.4 | 6,327 MB | 6,462 MiB | 92.4% | trimコスト -16% prefill / -3% decode |

未採用の試行（短文）:
- `--no-repack`: prefill 222 tok/s、decode 40.9、RSSピーク9,167MB（悪化）。
- `LLAMA_MOE_CACHE_DEVICE=0`: after_load RSS 1,765MB、decode 37.4、prefill 134（prefill大幅減）。
- `LLAMA_MOE_CACHE_MATERIALIZE=0`: after_load RSS 1,765MB、decode 37.1、prefill 151（コールド読みでprefill減）。
- `LLAMA_MOE_CACHE_DEVICE=0` + trim3G: RSSピーク2,927MB、decode 30.9、prefill 127（RAMは減るが速度減）。
- `LLAMA_LM_HOST_FAST=1` + `GGML_CUDA_HC_PROMPT_FUSE=1`（compact併用）: 短文では prefill 485 / decode 28.4 で明確な改善なし。
- Windows Job Object / `SetProcessWorkingSetSize` / `VirtualUnlock` による選択的トリム: 割当拒否・未強制・未ロックページに無効で不採用。

### 2.3 画像入力＋150k満杯（Vision mmproj有効・2026-12-20追加実測）

条件: IQ2_XXS、ctx 163,840、`docs/gui.png`（1440×900、148,585 bytes）を data URL で添付、
619,000文字の英文＋「Briefly describe the attached image.」、128 tokens生成（greedy）。
`mmproj-F16.gguf`（0.90GB）を有効化（GPUオフロード）、`LLAMA_QSA_COMPACT_INDEXER=1`、RSS 5GBトリム。
キャッシュは **cache2048**（cache2816はVRAM不足のため不採用）。

| 構成 | prompt tokens | Prefill | Decode | 合計時間 | VRAM peak | RSS peak / 終了時 | MoE hit | 備考 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **cache2048 + mmproj（クリーン環境）** | **152,376** | **847.73** | **19.68** | **186.56 s** | **7,543 MiB** | **6,291.8 MB / 93.8 MB** | 74.3% | before 7.79GB、system peak 15.68GB |
| cache2048 + mmproj（混雑環境・参考） | 152,377 | 822.11 | 13.50 | 195.08 s | 7,547 MiB | 5,010 MB / 594 MB | 75.8% | before 9.32GB、system peak 16.80GB |
| cache2816 + mmproj 短文 | 1,608 | 98.93 | 22.06 | 18.46 s | 7,931 MiB | 5,340 MB / 523 MB | - | 短文でVRAMほぼ満杯（フルは危険） |

- 画像込みの prompt は **152,376 tokens**（テキスト約151.1k＋画像由来 約1.25k tokens）。
  画像の最大トークンは既定で2116にキャップされる（ログに表示。`--image-max-tokens` で変更可、メモリ増）。
- **テキストのみ**（cache2048、151,120 tokens）は prefill 897.58 / decode 27.58 tok/s、VRAM 6,341MiB。
  画像＋満杯では **decode 27.58→19.68 tok/s（約29%低下）**、prefill 897.58→847.73（約6%低下）。
  合計時間は 173.15s → 186.56s（+13.4秒）。
- 低下の主因（私の分析・一部推測）:
  - mmproj-F16がVRAMを約1.1〜1.2GiB使用し、MoEキャッシュを2816→2048MiBに制限（VRAMピーク7,543MiB/8,192MiB）。
  - 画像＋長文で専門家の利用が分散し、MoE hit率が87.7%→74.3%、uploadが4.71GB→9.91GBに増加。
  - prefillは長文テキスト処理が支配的なため影響が小さい。
- 応答は画像の内容（HIKARI-KのUI、左パネルのモデル一覧など）を正しく説明した。
- 混雑環境（他アプリがRAM/GPUを使用）では decode 13.50 tok/s まで低下した。RAM/GPUの空き状況に敏感。

---

## 3. 何が効いたか（実測ベースの分析）

1. **Unsloth prebuilt のピン留め最適化（Web確認＋実測）**
   - リリース `b13171-mix-ed41b12` は QSA長文カーネル（#568/#520/#515系）、MoE cache v2、DFlash2 adaptive、
     MTP改善、HCカーネル、KV resident等を上游b13171にピン留め。
   - 実測でも b13435 の IQ2_XXS 130k（14.69 tok/s、prefill 646.55）から、
     Unsloth IQ2_XXS 151k（21.13 tok/s、prefill 895.29）へと、長文側の速度が大きく向上。
     **QSA indexer/疎attention処理の長文最適化が効いている**と判断（私の推測を含むが、短文集計より長文で差が大きい）。
2. **GPU MoE専門家キャッシュ（`--moe-cache-mib`）**
   - cache0では短文decode 16.6 tok/s、cache2048では41.6 tok/s。ヒット率は短文92.9%、150kでも87.7%。
   - 専門家キャッシュをVRAMに置くことが20 tok/sの前提。150kフルでは cache2048→2816 で
     hit率 87.7%→**92.2%**、prefill 897.58→**1,012.54**、decode 27.58→**36.11 tok/s** に向上し、
     VRAMピークは6,341→7,109MiB（8192MiB中、空き約1.0GiB）だった。
   - 短文ではcache2816/3328でヒット率94.9/95.8%、decode 38.1/41.6 tok/s（混雑環境）、
     VRAMピーク6,827/7,339MiB。cache3328の150kフルはVRAM余裕が少ないため未計測。
3. **`LLAMA_QSA_COMPACT_INDEXER=1`（QSA indexerの省メモリ化）**
   - 短文でVRAMピーク -342MiB、RSS -0.3〜0.6GB。VRAMに余裕ができ、MoEキャッシュ増量や
     長時間コンテキストでの安定に寄与。
   - Web（Unsloth PR #684）では CUDA compute buffer 1528→523MiB、host buffer 476→68MiB（4slot/4096ubatch例）、
     decode +1〜4%の報告。本機の1slot/150kでもメモリ削減と速度維持に有効だった。
4. **量子化サイズ（IQ1_S vs IQ2_XXS）**
   - IQ1_Sは専門家が小さく、2GBのVRAMキャッシュにより多くの専門家が入るためヒット率・転送量が改善
     （短文hit 94.7%、upload 約1.7GB vs IQ2 約2.8GB）。
   - 結果として短文56.7 tok/s、150k 39.8 tok/s。ただし1-bit量子化で品質リスク。
5. **外部RSSトリム（EmptyWorkingSet）**
   - mmapページとプライベートページを定期的にワーキングセットから外すことで、RSSピークを6.07GBに抑制。
     終了時は4.8GB（IQ2）/4.25GB（IQ1_S）。
   - 短文ではtrimによりprefill -16%、decode -3%（trim6G）、IQ1_Sではprefill -23%、decode -9%。
     150k IQ2ではtrimなし8.58GB→trim5Gで6.07GB、decode 21.13→27.58（compact indexer併用の効果も含む）。
6. **内蔵MTP（`--spec-type draft-mtp --spec-draft-n-max 2`）**
   - Qwen4のMTPヘッドはGGUFシャード1に内蔵（Web確認: Unsloth MTPガイド）。
   - 本機構成（CPU MoEオフロード、IQ2_XXS、cache2048）では acceptance 43.7%、decode 22.1 tok/sと
     通常の短文41.6 tok/sより大幅に低下。検証バッチで専門家アクセス/キャッシュミスが増えるためと推測。
     VRAMも7,795MiBまで増加。**現構成では不採用**。

---

## 4. 測定義務・注意点

- **RSSとprivate bytesの違い**: RSS（ワーキングセット）ピークは最終候補で6.29GB（cache2048で6.07GB）だが、
  private bytesは14.6GB（cache2048で13.9GB）。WindowsのCUDAホストマップ/予約コミットを含むため、
  物理RAMの指標はRSS/システム使用量で見るべき。
- **システムRAM**: 最終候補（cache2816）は before 7.37GB → peak 15.57GB（16.88GB中、空き約1.3GB）。
  cache2048は before 7.81GB → peak 14.87GB。OS/他アプリを最小化したクリーン環境で、16GB機でも動作可能。
  他アプリが11GB以上使っているとロード時のウォーム量が減り、prefill/decodeが低下する
  （実測でIQ2 trim5Gが15.7 tok/sまで低下した例あり）。
- **WSL2のRAM保持**: WSLを起動しているとホストRAMが最大約5GB消費される。計測前に `wsl --shutdown` が必須。
- **テキスト計測は `--no-mmproj`、画像計測はmmproj有効**: テキスト専用の結果はmmprojなし。
  画像＋150kの結果は §2.3 に記載（画像は `docs/gui.png` 1枚のみ）。他画像サイズ・複数枚・Vision品質評価は未実施。
- **ベンチマーク内容**: Gutenberg英文フィラー＋海洋の段落生成（テキスト）または画像説明、greedy、128トークン。
  コーディング/数学/長文生成での速度・品質は未評価。DFlash2長文も未評価。
- **IQ1_Sの品質**: 短い英文段落は正常だが、1-bit量子化のため難タスク品質は要評価。

---

## 5. Web/HF/GitHubで確認した事実（出典）

- Unsloth prebuilt `b13171-mix-ed41b12` のリリースノート（2026-12-19）:
  QSA長文カーネル (#568)、疎FA list (#520)、indexer gather (#515)、MoE cache v2 (#567)、
  DFlash2 adaptive (#565)、MTP/Qwen4ピン、compact QSA indexer (#684) 等をピン留め。
- Unsloth PR #684: `LLAMA_QSA_COMPACT_INDEXER=1` で range mask化・chunked indexer scoring。
  RTX 4090/5060Tiでのcompute buffer削減とdecode +1〜4%の報告。
- Unsloth MTPガイド/llama.cpp docs: Qwen4はGGUFシャード1にMTPヘッド内蔵、`--spec-type draft-mtp --spec-draft-n-max 2`。
- 詳細なWeb調査・PR番号・Qwen4アーキテクチャは `docs/23_QWEN4_150K_20TPS_RESEARCH.md` を参照。

---

## 6. 次の一手（提案）

1. **本番統合**: この構成（Unsloth prebuilt + IQ2_XXS + compact indexer + MoEキャッシュ + RSSウォッチドッグ）を
   HIKARIのサーバー起動オプション／GUIプロファイルへ組み込む。
2. **Visionの追加検証**: 他画像サイズ・複数枚・画像位置、cache2304/2560のVRAM余裕、mmproj CPUオフロードの速度比較。
   cache2816はVRAM空き約1.0GiBなので、Vision利用時はcache2048が安全。
3. **cache3328の150k本計測**は未実施（短文VRAMピーク7,339MiB、フルではOOMリスク）。
4. **品質評価**: IQ2_XXSのHumanEval/GSM8K/長文一貫性、IQ1_Sとの比較。
5. **ik_llama.cpp（WSL CUDA 12.4導入済み）**: `-dple`直接Engram、ClassLRU、`--moe-cache-cpu-share`で
   トリムなし6GB化の可能性を検証。
