# Ornith-1.5 35B-A3B 高速化実験（2026-12-19）

目標: **Ornith-1.5 35B-A3B を 18 tok/s 以上で動かす**。  
候補: Q3/Q4、コンテキスト 128k（必要なら 16k などへフォールバック）、
それでも無理なら他の手法、最終的に無理ならモデルファイルを削除する。

> 本ファイルの速度・メモリ値はすべて **このマシンでのローカル実測**。
> モデル仕様・量子化ファイル情報は Hugging Face API / model card（Web）で確認。

## 1. 条件・構成

- GPU: RTX 2080 SUPER 8GB（画面出力は GTX 1650）
- CPU: Intel Core i3-12100F 4C/8T
- RAM: 15.72GB（Windows、常駐アプリ込み）
- llama.cpp: **b13435**（`vendor/llama-b13435/llama-server.exe`, CUDA 12.4）
- 共通フラグ: `--cpu-moe --fit off -ngl all --flash-attn on -ctk q4_0 -ctv q4_0
  --batch-size 4096 --ubatch-size 4096 --load-mode mmap`
- モデルファイルはすべて NTFS 非圧縮化して計測。
- 計測ポートは専用 8795（GUI/他サーバーとの競合回避）。GUIでロード中だった
  Qwen4 Q2 は `/api/server/stop` で Eject してから実施。

### Ornith-1.5 35B-A3B の仕様（config.json / GGUF 確認）

- 35B total / **約3B active** の MoE（Qwen3.5 MoE ベース）
- 40層 = 30 linear_attention + 10 full_attention、hidden 2048
- MoE: 256 experts / 8 active、shared expert あり
- KV: full attention 10層 × 2 KV heads × head_dim 256 → Q4_0 で約 5.625 KiB/token
  （128kで約0.72GiB、16kで約0.09GiB）
- native context 262,144、MIT、視覚 mmproj は未使用
- MTP層（blk.40.nextn）を内蔵（後述の通り今回は速度改善せず）

### ダウンロードした量子化（SHA256検証済み）

| 量子化 | 配布元 | ファイルサイズ | SHA256 |
|---|---|---:|---|
| **Q4_K_M** | ornith-ai official | 21.71 GB (21,713,463,040 B) | `42739874…59d41f` |
| **Q3_K_M** | bartowski | 16.70 GB (16,696,952,480 B) | `5aa203a8…dc2943` |
| **Q2_K** | bartowski | 13.09 GB (13,085,779,616 B) | `6e5742a1…0718fe1` |

## 2. 実測結果

### 2.1 Q4_K_M（21.71GB）— 18 tok/s 未達

| ctx | cache MiB | threads | 入力 tokens | Prefill | Decode | VRAM peak |
|---:|---:|---:|---:|---:|---:|---:|
| 131,072 | 3328 | 4 | 1,949 | 199.72 | 11.44 | 7,789 MiB |
| 131,072 | 3584 | 4 | 1,948 | 187.55 | 12.59 | 7,963 MiB |
| 16,384 | 5120 | 4 | 1,947 | 190.79 | **14.64** | 7,965 MiB |

- 最良でも **14.64 tok/s**（16k設定・ショートプロンプト）。128k設定は 12.59 tok/s。
- 16kフル入力・128kフル入力はさらに遅くなるため未実施（明らかに18未満）。

### 2.2 Q3_K_M（16.70GB）— 18 tok/s 未達

| ctx | cache MiB | threads | 入力 tokens | Prefill | Decode | VRAM peak | 備考 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 131,072 | 512 | 4 | 1,949 | 76.70 | 5.27 | 4,939 MiB | 初回(冷) |
| 131,072 | 3072 | 4 | 1,949 | 211.28 | 12.20 | 7,501 MiB | warm |
| 131,072 | 3328 | 4 | 1,948 | 260.96 | 14.34 | 7,757 MiB | warm |
| 131,072 | 3584 | 4 | 1,948 | 211.80 | 14.69 | 7,965 MiB | warm |
| 131,072 | 3584 | 8 | 1,946 | 213.10 | **15.08** | 7,965 MiB | warm・Q3最良 |
| 16,384 | 5120 | 8 | 1,948 | 259.85 | 13.81 | 7,926 MiB | 16k設定 |
| 131,072 | 2560 + MTP depth2 | 4 | 1,949 | 194.91 | 4.88 | 7,964 MiB | 内蔵MTPは大幅悪化 |

- 最良でも **15.08 tok/s**。MTP内蔵（`--spec-type draft-mtp --spec-draft-n-max 2`）は
  draft experts がCPU/SSD側に回り、メモリも圧迫して 4.88 tok/s に悪化したため不採用。

### 2.3 Q2_K（13.09GB）— 16kフル入力で 18 tok/s 達成、128kは未達

| ctx | cache MiB | threads | 入力 tokens | Prefill | Decode | VRAM peak | 備考 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 131,072 | 3584 | 8 | 1,949 | 288.93 | 16.67 | 7,865 MiB | warm |
| 131,072 | 3584 | 4 | 1,948 | 292.97 | **20.35** | 7,865 MiB | warmショート |
| **131,072** | **3584** | **4** | **128,235** | **464.11** | **13.10** | **7,891 MiB** | **128kフル入力・未達** |
| 16,384 | 5120 | 4 | 1,949 | 306.40 | 18.54 | 7,779 MiB | 16k設定ショート |
| **16,384** | **5120** | **4** | **15,163** | **550.83** | **18.54** | **7,805 MiB** | **16kフル入力・達成** |
| **16,384** | **5120** | **4** | **15,164** | **577.83** | **18.96** | **7,810 MiB** | **再現確認・達成** |
| 16,384 | 5376 | 4 | 15,165 | 367.79 | 15.68 | 7,948 MiB | Q4計測後の初回（ページキャッシュ冷） |

- 128kフル入力（128,235 tokens）: prefill 464.11 tok/s、decode **13.10 tok/s**、
  合計 285.49秒、VRAM 7,891 MiB、RSS peak 3.41GB、private peak 10.89GB、システムRAM使用 11.66GB。
  → **128k では 18 tok/s 未達**（フル入力のattention負荷でショートプロンプトの20.35から低下）。
- 16kフル入力（15,163〜15,164 tokens）: prefill 550〜578 tok/s、decode **18.54〜18.96 tok/s**、
  合計 33〜34秒、VRAM 7,805〜7,810 MiB、RSS peak 2.45GB、private peak 9.85GB、
  システムRAM使用 11.18〜11.66GB。→ **18 tok/s 達成**。
- ただし 18 tok/s はギリギリで、**OSページキャッシュが冷えていると 15.68 tok/s** まで落ちる
  （Q4ダウンロード直後の初回）。モデル再読込後やウォーム状態では 18.5〜19.0 tok/s。

## 3. 最終判断とモデルファイル整理

- **Q3_K_M / Q4_K_M は 128k・16kのいずれでも 18 tok/s 未達**（Q3最良15.08、Q4最良14.64）。
- **Q2_K は 16kフル入力で 18.54〜18.96 tok/s** を達成。128kでは 13.10 tok/s。
- 目標「18 tok/s以上」は **16kコンテキスト + Q2_K** で達成（128kは未達）。
  ユーザーの「128k、もし16kとかで」のフォールバック条件に相当。
- モデルファイル:
  - **残す**: `models/ornith-15-35b-a3b/Ornith-1.5-35B-A3B-Q2_K.gguf`（13.09GB）
  - **削除**: Q3_K_M（16.70GB）、Q4_K_M（21.71GB）— 18 tok/s未達のため削除
  - 削除後 P: 空き **66.43GB**。Q3/Q4はGUI/CLIから再ダウンロード可能。

### プロファイル

- `ornith-35b-a3b-q2`: **ctx=16384**, `--moe-cache-mib 5120`, CPU MoE, mmap,
  batch/ubatch 4096（16kで18.9 tok/s用の設定）
- `ornith-35b-a3b-q3` / `ornith-35b-a3b-q4`: ファイル削除済み（missing）。
  再DL用のカタログ定義は残してある（cache 3584, ctx 131072）。

## 4. 再現コマンド

```powershell
cd "P:\AI Program\AI"
$env:HIKARI_LLAMA_SERVER="P:\AI Program\AI\vendor\llama-b13435\llama-server.exe"

# 16kフル入力（18.5〜19.0 tok/s）
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile ornith-35b-a3b-q2 --ctx 16384 --mode mmap --port 8795 `
  --prompt-chars 65000 --max-tokens 128 --timeout 600 --load-timeout 300 `
  --threads 4 --out memory_ornith35_q2_16k_warm.json

# 128kフル入力の確認（13.1 tok/s、cacheを3584へ上書き）
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile ornith-35b-a3b-q2 --ctx 131072 --mode mmap --port 8795 `
  --prompt-chars 530000 --max-tokens 128 --timeout 1800 --load-timeout 300 `
  --threads 4 --extra "--moe-cache-mib 3584" --out memory_ornith35_q2_128k.json
```

Q3/Q4を再取得する場合:

```powershell
.\.venv\Scripts\python.exe scripts\models.py download ornith-35b-a3b-q3
.\.venv\Scripts\python.exe scripts\models.py download ornith-35b-a3b-q4
```

## 5. 注意・限界

- **ページキャッシュ依存**: 16kでの18.9 tok/sは、15.7GB RAMの空き領域にモデルページが
  残っているウォーム状態の値。Q4取得直後のコールド寄り状態では15.68 tok/s。
  6GB RAM制約の環境では再現しない（private peak 約9.8GB）。
- **量子化品質**: Q2_K は2bit量子化であり、Q3/Q4より品質が低い。今回の目的は速度達成のため、
  品質評価（perplexity/accuracy）は未実施。
- **128kは未達**: Q2_Kでも128kフル入力は13.10 tok/s。18 tok/sを128kで出すには、より高速な
  attention（GPU/バックエンド変更）や大幅な小型化・MTPの別実装などが必要。
- **MTP**: 内蔵MTPは `--cpu-moe` と併用すると draft experts の影響で大幅に遅くなった。
- 数値は他の常駐アプリ・ページキャッシュ状態で変動する（±10〜20%程度）。

## 6. 出典（Web / HF API）

- Hugging Face API: `ornith-ai/Ornith-1.5-35B-A3B-GGUF`, `bartowski/Ornith-1.5-35B-A3B-GGUF`
  （ファイルサイズ・SHA256、2026-12-19取得）
- Hugging Face `ornith-ai/Ornith-1.5-35B-A3B` の `config.json`（40層・10 full attention・
  256 experts/8 active・native 262,144 など）
- Ornith-1.5-35B-A3B model card（128K評価、llama.cpp/OpenAI互換APIの記載）
