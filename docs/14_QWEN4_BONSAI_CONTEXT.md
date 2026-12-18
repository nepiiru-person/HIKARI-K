# Qwen4-35B-A3B / Ternary Bonsai 2.5 27B — 最大コンテキスト調査

条件: RTX 2080 SUPER 8GB VRAM、システムRAM **最大6GB**、SSD容量無制限。
VRAMは「画面出力をGTX 1650へ移し、2080Sを8GBフルに使える」場合を基本とし、
画面出力が2080Sに残る場合は約1GB減として併記する。

> これは **GGUFヘッダから読んだ実サイズ + KV計算式による算出** であり、
> 1Mコンテキストの実ロード試験ではない。SSDストリーミングの速度は別問題。

## 1. 共通の前提

- 重み・エキスパート・Engramテーブルは **SSDに置き mmap / lazy で読む**。
- 6GB RAM は llama.cpp のランタイム + ページキャッシュ用。OS/デスクトップは別。
- VRAMには「KVキャッシュ + GPU常駐の非エキスパート層 + 計算バッファ(0.8GB)」を置く。
- エキスパートはCPU/SSD側に置き、必要分だけ読む。

---

## 2. Qwen4-35B-A3B (Apache-2.0)

### 2.1 仕様（確認済み）

- 35B total / **3B active**、40層 = 10×(3 Gated DeltaNet + 1 Qwen Sparse Attention) + MoE
- Full attention: **10層 / 2 KV heads / head_dim 256**
- KV: FP16 **20 KiB/token**、Q8_0 **10 KiB/token**、Q4_0 **5.625 KiB/token**
- Native context: **1,048,576**
- 20B n-gram (Engram) テーブルは別シャード **11.52GB**。6GB RAMには載らないので
  **SSDに置いたまま lazy 読み**が必須（`--lazy-mode` / `--ple` 等）。

### 2.2 GGUF実サイズ（Unsloth UD、ヘッダ解析）

| Packing | 重み本体 | うち routed experts | **非エキスパート** | Engram別シャード | 合計 |
|---|---:|---:|---:|---:|---:|
| UD-Q2_K_XL | 16.15 GB | 13.72 GB | **2.43 GB** | 11.52 GB | 27.68 GB |
| UD-Q3_K_XL | 19.36 GB | 16.59 GB | **2.76 GB** | 11.52 GB | 30.88 GB |
| UD-Q4_K_XL | 24.72 GB | 21.94 GB | **2.76 GB** | 11.52 GB | 36.24 GB |

### 2.3 最大コンテキスト（Q4_0 KV、エキスパートはSSD）

計算: `(8 GiB − 非エキスパート − 0.8GB) ÷ 5.625 KiB/token`

| 量子化 | 画面出力を1650へ（VRAM 8GiB） | 画面出力が2080S（実質7GiB） | 追加最適化（埋め込み/出力をCPUへ） |
|---|---:|---:|---:|
| **Q2_K_XL** | **約93万 token** | 約74万 token | **1,048,576（native上限）** |
| **Q3_K_XL** | **約87万 token** | 約69万 token | 約100万 token（ギリギリ） |
| **Q4_K_XL** | **約87万 token** | 約69万 token | 約100万 token（ギリギリ） |

- Q2/Q3/Q4 の差は主に **エキスパートのSSD容量と読み出し量**。最大コンテキストは
  Q3/Q4でほぼ同じ、Q2がやや有利。
- **262k / 512k は全量子化で余裕を持って収まる**（Q4: 262k KV 1.5GB、512k KV 3.0GB）。
- 1M（native上限）は Q2なら届く。Q3/Q4は表示を1650へ移し、埋め込み/出力をCPUへ
  逃がせば理論上ギリギリ届くが、余裕はほぼない。
- Q8 KVにすると KV が2倍（262kで2.5GiB、1Mで10GiB）になり、最大contextは約半分。

### 2.4 6GB RAMでの速度（重要）

- Active routed expertsは 8/256:
  - Q2: 13.72×8/256 = **0.43 GB/token**
  - Q3: 16.59×8/256 = **0.52 GB/token**
  - Q4: 21.94×8/256 = **0.69 GB/token**
- 6GB RAMでは全エキスパートを持てないため、SSDから読む。NVMe 3–7GB/sでも
  decode は数 tok/s〜10 tok/s程度、prefillはバッチ単位で大量のSSD読み出しが発生し、
  262kで数十分〜、1Mでは数時間規模になる見込み。
- **「動く最大」は上表、「実用速度で使うなら 32k〜131k」**が現実的。

---

## 3. Ternary Bonsai 2.5 27B (Apache-2.0)

### 3.1 仕様（確認済み）

- Base: Qwen3.8-27B、64 blocks、hybrid attention（16 full attention）、4 KV heads × 256
- 27.36B total、**全言語重みが三値 {-1,0,+1}**（1.76 bits/weight）、5.93GB
- Native context: **262,144**
- KV: FP16 **64 KiB/token**、Q8 **32 KiB/token**、Q4_0 **18 KiB/token**

### 3.2 Packing（Q3/Q4は存在しない）

| Packing | サイズ | ランタイム |
|---|---:|---|
| **PTQ1_0** | **5.93 GB** | PrismML llama.cpp fork（NVIDIA向け・最小・最速） |
| PQ2_0 | 約7.2 GB | PrismML fork（Apple向け） |
| **Q2_0** | **約7.67 GB** | upstream llama.cpp b11556以降（この環境はb13023で対応） |

Bonsaiは三値量子化モデルなので「Q2/Q3/Q4」の重み量子化はありません。
選べるのは packing（PTQ1_0 / PQ2_0 / Q2_0）と **KVキャッシュの量子化** です。

### 3.3 最大コンテキスト

KVのFP16/Q8/Q4を262kで使うと: **16 GiB / 8 GiB / 4.5 GiB**。

| KV量子化 | KV/262k | 6GB RAMに収まる最大 | 8GB VRAM + 6GB RAM の最大 |
|---|---:|---:|---:|
| **Q4_0** | 4.5 GiB | 約29万 token | **262,144（native上限）** |
| Q8_0 | 8.0 GiB | 約16万 token | **約160,000** |
| FP16 | 16.0 GiB | 約8.2万 token | **約80,000** |

- **PTQ1_0 (5.93GB) をGPUに載せ、KV Q4をシステムRAM（6GB）に置く**構成で
  262,144 token が上限。KV 4.5GiB + ランタイム約1GiB = 5.5GiB で6GBに収まる。
- 画面出力が2080Sに残っていても、PTQ1_0 5.5GiB + デスクトップ1GiB = 6.5GiB で
  VRAMに収まり、KVはRAMに置けるので 262k は成立する。
- **upstream Q2_0 (7.67GB)** は全層GPUだと 7.14GiB + 計算バッファで8GBを超えるため、
  一部層をCPU/RAMへ逃がす必要がある。262k Q4 KV (4.5GiB) と併用するとRAM 6GBは
  かなり厳しい。PTQ1_0（PrismML fork）の方が余裕が大きい。
- **全KVをVRAMに置く（高速）場合**の上限は PTQ1_0 + Q4 KV で:
  - 画面出力なし: 約 **10万 token**
  - 画面出力あり: 約 **4万 token**
  - 32k は全GPUでも収まりやすい。

### 3.4 速度

- 262k は KV 4.5GiB を毎token読むため、KVをRAM/CPUに置くとPCIe帯域律速で
  **数 tok/s 以下**、prefillも長時間。実用速度なら KVをVRAMに置ける
  **32k〜64k**、欲張っても 100k 程度。
- PTQ1_0 + MTP（draft head）で decode は 1.5–1.8x 高速化可能（PrismML fork）。

---

## 4. 結論（条件: 8GB VRAM / RAM 6GB / SSD無制限）

| モデル | 重み | 最大コンテキスト（現実的な上限） | 高速に使える目安 |
|---|---|---:|---:|
| Qwen4-35B-A3B Q2_K_XL | 16.2GB + Engram 11.5GB | **約93万**（最適化で1,048,576） | 32k〜131k |
| Qwen4-35B-A3B Q3_K_XL | 19.4GB + Engram 11.5GB | **約87万** | 32k〜131k |
| Qwen4-35B-A3B Q4_K_XL | 24.7GB + Engram 11.5GB | **約87万** | 32k〜131k |
| Bonsai 2.5 27B PTQ1_0 | 5.93GB（三値） | **262,144（Q4 KV）** | 32k〜64k（全GPUなら約100k） |
| Bonsai 2.5 27B Q2_0 (upstream) | 7.67GB | 262,144は要層オフロード | 32k〜64k |

- Qwen4 は **Q2/Q3/Q4 すべて 262k〜512k は容量上いける**。1MはQ2が本命、
  Q3/Q4は表示を1650へ移して埋め込み/出力をCPUへ逃がせば理論上可能だがギリギリ。
- Bonsai 2.5 27B は **Q4 KVなら native 上限の 262k が可能**。Q8なら約160k、
  FP16なら約80k。ただし262kはKVがRAM側になり低速。
- どちらも「最大容量」と「実用速度」は別物。6GB RAM + SSDストリーミングでは
  エキスパート読み出しが律速になるため、常用は 32k〜131k が現実的。

## 出典

- Unsloth `Qwen4-35B-A3B-GGUF` README / HF tree（Q2/Q3/Q4の実ファイルサイズ）
- 上記GGUF shard1のヘッダをRange取得して解析（非エキスパート/エキスパート集計）
- PrismML `Ternary Bonsai 2.5 27B` docs / llama.cpp guide（5.93/7.2/7.67GB、64KiB/token、262k）
- Qwen3.8-27B architecture（64 blocks / 16 full attention / 4 KV heads × 256）
