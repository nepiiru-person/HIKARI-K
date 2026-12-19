# HIKARI-LR: システムRAM 最大7GB のための低メモリ推論アーキテクチャ設計

作成: 2026-12-19

目標: **システムRAM使用量を 5〜7GB（最大7GB）に収める**。  
対象: Qwen4-35B-A3B（Vision対応）を、RTX 2080 SUPER 8GB 単体・SSD無制限で動かす。

> 本設計は「現状の実測」「Webで確認したllama.cppの仕組み」「私の設計案・概算」を分けて記載する。

---

## 1. まず現状の事実（ローカル実測）

### 1.1 現在のメモリ使用量（Qwen4 Vision構成, ctx=131,072）

| 条件 | システム使用 peak | プロセスRSS peak | private peak | VRAM peak |
|---|---:|---:|---:|---:|
| IQ2_XXS 短文 1,958 tok | 12.15 GB | 3.26 GB | 10.05 GB | 7,553 MiB |
| IQ2_XXS 64k 63,219 tok | 13.50 GB | 5.78 GB | 10.06 GB | 7,498 MiB |
| **IQ2_XXS 満杯 130,449 tok** | **15.95 GB** | **7.67 GB** | **10.07 GB** | **7,549 MiB** |
| **Q2_K_XL 満杯 130,449 tok** | **15.47 GB** | **7.86 GB** | **10.40 GB** | **7,812 MiB** |

- 物理RAMは 16.875GB（15.72GiB）。満杯時はほぼ上限まで使用。
- **モデルをロードする前の時点で、OS＋常駐アプリが 7.6〜9.3GB 使用**していた
  （計測前の `before.system_used_gb`）。つまり **現在のデスクトップ環境のままでは、
  モデルを一切動かさなくても「システム全体で最大7GB」は既に超えている**。
- モデルプロセスのRSSは短文 3.26GB → 満杯 7.67GB に増加。増加分の主因は
  mmapされたモデル/EngramページとOSページキャッシュ。private（コミット）は
  短文中も約10GBでほぼ一定（CUDA/llama.cppのホスト側確保分を含むと推定）。

### 1.2 追加検証の結果（RAM削減の効き目）

| 試行 | 結果 |
|---|---|
| `--no-repack` (`-nr`) | RSS 3,255MB / private 10.05GB / 速度 21.94 tok/s（短文）でほぼ変化なし |
| `LLAMA_MOE_CACHE_DIRECT_IO=1` + `--load-mode mmap --no-host` | 満杯時 RSS **7.67GB** / system **15.88GB** / private 10.07GB / decode 14.89 tok/s。**RAMは減らなかった** |
| GTX1650へmmprojオフロード | GPU1追加使用 約1.15GB、2080SのVRAMは約1.16GB空くが、満杯decode 14.45 tok/s・system 16.38GBで改善なし |
| Q4 KV・MoEキャッシュ2048→3328 | 満杯decodeはほぼ変化なし（attention/CPU律速） |

**分かったこと**:
- 現行の `mmap` ベース llama.cpp では、**Engramテーブル(11.52GB, lazy) と専門家ウェイトの
  ページフォールト/ページキャッシュ**がコンテキスト増に伴ってRSS・システムRAMを押し上げる。
  `LLAMA_MOE_CACHE_DIRECT_IO=1` を付けても、b13435+この構成ではページキャッシュ増を防げなかった
  （Engramのlazy mmap読みはMoEキャッシュのDirect I/O経路を通らないため、と推測）。
- Qwen4の現行 mmap 構成のままでは、**満杯時RSS 7.7〜7.9GB > 7GB**、システム全体では 15GB超。
- **システム全体7GBを守るには、(A) OS/常駐アプリのベースライン削減 と
  (B) モデルページをOSページキャッシュに載せない新ランタイム の両方が必要。**

### 1.3 Webで確認した既存の関連機能（2026-12時点）

- llama.cpp `docs/moe-cache.md`: ホスト側MoE専門家がRAMより大きい場合、**unpinned mmap専門家を
  Direct I/Oで読む経路**がある（Linux O_DIRECT、Windows unbuffered overlapped reads、
  pinned 64MiB staging buffer per GPU、8スレッド、`LLAMA_MOE_CACHE_DIRECT_IO=0/1` で制御）。
- PR #26014「Windows unbuffered model load」: Windowsでmmapのページキャッシュによる
  Sysmem pressureを避けるDirect I/O読み込み。
- PR #31709「Release unused mapped pages from the Windows working set」（open）:
  mmapページをWindowsワーキングセットから解放する試み。
- ただしこれらは主にモデル/専門家ウェイト向けで、**Qwen4のEngram 11.52GBをmmap lazyで読む経路**
  は別問題として残る。Bespokeなストリーミング層が必要。

---

## 2. 新アーキテクチャ概要: HIKARI-LR（Low-RAM Streaming Runtime）

### 2.1 基本原則

1. **モデル全体（およびEngram全体）をOSページキャッシュに載せない**
   - mmap lazy読みをやめ、NVMeから非バッファI/Oで必要チャンクだけを
     「固定サイズのステージングリング」へ読み込む。
2. **ホストRAMは「固定予算」でハード上限をかける**
   - Linux: cgroup v2 `MemoryHigh=6G`, `MemoryMax=7G`, `SwapMax=0`
   - Windows: Job Object (`JOB_OBJECT_LIMIT_PROCESS_MEMORY` / working set)＋
     定期ワーキングセット解放＋専用アプライアンス化
   - 推奨は **専用の最小Linux**。現行Windowsデスクトップ（無負荷で7.6〜9.3GB使用）は
     そのままでは合計7GBに絶対に入らない。GUIは別PCのWPFクライアントから接続する構成が現実的。
3. **VRAMを主記憶にする（単体2080 SUPER 8GB）**
   - 非専門家ウェイト・KV(Q4_0)・Vision mmproj（使用時のみ）・計算バッファ・
     GPU専門家キャッシュをVRAMに置く。
   - GPUに載らない専門家とEngram行だけをSSDからストリーミングする。
4. **CPUは重みを保持せず、I/Oとルーティングに徹する**
   - CPU側の重みキャッシュ/リパックを最小化（`--no-repack` 相当）。
   - 専門家MatMulはVRAM/ステージングバッファ上の重みでGPUが実行。

### 2.2 ホストRAM予算（目標: 合計5〜6.5GB、ハード上限7.0GB）

| 項目 | 目標 | 備考 |
|---|---:|---|
| OS + 最小デスクトップ/サービス | 1.2〜2.0 GB | 専用Linux minimal / Windows LTSC等。現行Windowsは7.6〜9.3GBで不可 |
| HIKARI API/オーケストレータ/トークナイザ | 0.3〜0.5 GB | GUIは別プロセス/別PCでも可 |
| Direct I/O ステージングリング（pinned） | 0.125〜0.256 GB | 64MiB×2〜4、GPUとI/Oをオーバーラップ |
| Engram 行キャッシュ（ホット行のみ） | 0.5〜1.0 GB | 11.52GB全表は載せない |
| 安全マージン/OSキャッシュ最小 | 1.0〜1.8 GB | スパイク対策・cgroupヘッドルーム |
| **合計** | **4.1〜5.6GB（通常）→ 最大6.5GB** | `MemoryMax=7G` で強制 |

- プロセスRSSの目標: **1.5〜3.0GB**（現在7.7〜7.9GB）。
- モデルファイルをmmapしないため、ページキャッシュによる「使っているように見えるRAM」は発生しない。
- `private` の10GB常駐（CUDA/llama.cpp確保分）も、ホストバッファを最小化し
  VRAM側へ移す/解放する設計にする（要プロファイリング）。

### 2.3 VRAM予算（RTX 2080 SUPER 8GB・単体）

| 項目 | 目標 | 備考 |
|---|---:|---|
| 非専門家ウェイト（IQ2_XXS） | 約2.3GB | attention/linear/shared expert/埋め込み。GGUFメタデータで確定要 |
| KVキャッシュ Q4_0 128k | 0.72 GiB | 262kなら1.44GiB（128k運用を基本に） |
| 計算バッファ | 1.0〜1.5 GiB | ubatch 1024〜4096。4096はprefill高速だがVRAM消費大 |
| Vision mmproj-F16（画像セッション時のみ） | 1.15 GiB | テキスト時はロードしない/動的差し替えで解放 |
| GPU専門家キャッシュ | 残り 2.0〜3.5 GiB | LRU/LFU。ヒット分はSSD不要 |
| 合計 | ≤8 GiB | 画像・大きいubatch・キャッシュの同時最大化は不可 |

- mmprojは常時ロードせず、画像リクエスト時にロード→テキスト復帰時にアンロードする
  「ビジョン・スワップ」方式にすると、テキスト時に約1.15GBを専門家キャッシュへ回せる。
- GTX1650は「単体でいい」との方針のため使わない（使ってもRAM peakは減らなかった）。

### 2.4 データ経路（SSD → ホスト → GPU）

```
[Router/Token loop]
  ├─ active experts (8/256/layer) を決定
  ├─ VRAM expert cache lookup
  │    ├─ hit  : GPUで即計算
  │    └─ miss : NVMe Direct I/O (unbuffered, QD 32-64, 2-8MB aligned)
  │               → 固定ステージングリング(64-256MB)
  │               → GPUへDMA/コピー → GPUで計算 → VRAMキャッシュへ
  └─ Engram n-gram row lookup
       ├─ ホット行キャッシュ(0.5-1GB) hit → 即利用
       └─ miss : NVMe Direct I/O → ステージング → GPU/CPUで加算
```

- **prefill**: ubatch（例: 4096）単位で各層の使用専門家集合を重複排除し、
  1回のubatchで各専門家を1回だけ読む（現在の高速prefillと同じ償却）。
  ubatchを小さくしすぎると専門家の再読みが激増するため、VRAM計算バッファと相談して決める。
- **decode**: 1トークンあたりIQ2で約0.30GBの専門家重みが対象（9.5GB×8/256の概算）。
  VRAMキャッシュでヒット率を上げ、ミス分だけDirect I/O。
- **先読み**: 次層・次ubatchの専門家/Engram行をI/Oスレッドで先読みし、GPU計算と重ねる。
- **I/O性能**: 当環境のNVMe(Samsung 980)は非圧縮・新規ファイルで3.85GB/s（ローカル実測）。
  Direct I/Oは高Queue Depthで複数ブロックを並列発行する（単発curl級ではなくQD32〜64）。
- **制限**: 1M contextはKVだけで約5.6GB(Q4) + 重みで8GB VRAMを超えるため、まずは
  **128k context (KV 0.72GiB) を正式サポート**とし、1MはKVストリーミング/別設計とする。

---

## 3. 実装方式の選択肢

### 案A（推奨・本命）: ストリーミングMoE専用ランタイム + 最小Linux
- C++/Rust製の軽量ランタイム（またはllama.cppフォーク）で、上記のDirect I/Oリング、
  Engram行ロード、VRAM専門家キャッシュ、GPU MatMulを実装。
- OSはUbuntu Server等の最小構成＋cgroup v2で `MemoryMax=7G` を強制。
- GGUFの量子化データを自前で読むため、既存のQwen4 IQ2_XXS/Q2_K_XLを再利用可能。
- WPF GUIは同じLAN上のWindowsからOpenAI互換API（既存sidecar）で利用。
- 難所: llama.cppの計算グラフを再利用するか自作するか。まずはllama.cppの
  CPUバッファを独自Direct I/Oバッファに差し替えるフォーク方式が現実的。

### 案B: Windows維持・llama.cpp改造＋OSメモリ制御
- Windows専用アプライアンスとして、最小起動（不要アプリ停止）＋Job Objectメモリ制限＋
  定期的なmmapページのワーキングセット解放（`SetProcessWorkingSetSize`/`EmptyWorkingSet`、
  PR #31709相当）をランチャーに組み込む。
- Engramのmmap lazy読みをDirect I/O＋有界キャッシュへ差し替える改造が必須。
- 制約: Windowsのページキャッシュ/コミット会計はLinux cgroupほど制御しにくく、
  合計7GBの保証が弱い。検証には `Get-Counter` の利用可能メモリとプロセスWorking Set、
  Commit Sizeの監視が必要。

### 案C（簡易フォールバック）: 7GBに収まるモデルへ切り替え
- **Qwen4を諦めずに**軽くする場合: IQ1_S (9.75GB+Engram11.5GB)でもEngramが重い。
- **Ornith-1.5 35B-A3B Q2_K (13.09GB, Engramなし, 16k 18.96 tok/s実測)**:
  Engramストリーミングが不要で、低RAM化の難易度が大幅に下がる。
  ただしQwen4の128k/1MやVisionが不要なら選択肢。
- Ornith 9B Q4等の小型モデルなら7GB総RAMにも収めやすいが、性能低下。

---

## 4. 概算性能（私の計算。実測ではない）

- IQ2_XXSの専門家総量 ≈ 9.5GB、active 8/256 → 約0.30GB/token。
- VRAMキャッシュ 3GB（ヒット率25〜35%と仮定）→ SSD読み出し 約0.20〜0.22GB/token。
- 実効Direct I/O 1.5〜3GB/s → 7〜14 tok/s（attentionコスト別）。
  現行128k満杯decodeは14.69 tok/sなので、**RAM 7GB制約下でも10 tok/s前後を目標**にする。
- prefillはubatch4096で約32バッチ×専門家9.5GB≒300GB読み出し。
  実効2GB/sで約150秒＋計算 → 概算 300〜600 tok/s（現行646 tok/sに近い水準を狙う）。
- 実際の速度はDirect I/OのQD/ブロックサイズ、Engram行I/O、GPUオーバーラップ次第。
  **プロトタイプで必ず実測検証する。**

---

## 5. 段階的ロードマップ

1. **Phase 0: 予算の確定とベースライン削減**
   - 「システム合計7GB」か「プロセス7GB」かを確定。
   - 専用Linux最小構成（目標: OS+サービス ≤2GB）またはWindows最小起動を用意。
   - cgroup v2 / Job Objectのハード上限を設定し、アイドル時使用量を計測。
2. **Phase 1: llama.cpp改造プロトタイプ**
   - Qwen4 IQ2_XXS + `--load-mode mmap --no-host` 相当から、専門家・Engramの
     mmap lazyをDirect I/O＋有界ステージング/キャッシュへ置き換え。
   - 128k満杯で `system used peak ≤7GB`、`RSS ≤3GB` を確認。
   - 速度・Vision（mmprojスワップ）・Web API互換を検証。
3. **Phase 2: HIKARI-LRランタイム統合**
   - 予算ガード（起動前にVRAM/RAM見積もり、超過なら拒否/キャッシュ縮小）。
   - GUI/APIにメモリ内訳表示、画像時mmprojオンデマンド。
   - 16k / 64k / 128k / Vision の回帰テストとJSON記録。
4. **Phase 3: 高速化**
   - 専門家キャッシュ方策（LFU/学習型ホットセット）、I/O QD最適化、先読み、
     Engram行キャッシュ、prefillチャンク並列化。
   - 目標: 128k満杯 decode ≥10 tok/s（できれば15+）、prefill ≥300 tok/s。

---

## 6. 結論（提案）

- **現行のWindowsデスクトップ＋llama.cpp mmap構成の延長では、最大7GBは無理**。
  理由: (1) ロード前のOS/常駐アプリだけで7.6〜9.3GB、(2) mmap+Engram lazyで満杯時RSSが7.7〜7.9GB・
  システム15.5〜16.0GB、(3) DirectIO/no-repack/GTX1650ではRAMが減らなかった。
- **新アーキテクチャは「最小OS＋固定予算＋SSD直結ストリーミングMoE」**とする。
  - ホストRAMは 5〜6.5GB目標・cgroup/Job Objectで7.0GBハード上限。
  - モデル/Engramをページキャッシュに載せず、64〜256MBのステージングリングと
    0.5〜1GBのEngram行キャッシュだけを持つ。
  - 非専門家・KV・Vision・計算・専門家キャッシュは8GB VRAM内で管理（単体2080 SUPER）。
  - Linux最小構成を推奨。Windowsを維持する場合はJob Object＋ワーキングセット解放＋
    Engram Direct I/O改造が必須。
- まずは **「プロセス7GB」か「システム全体7GB」かの確定**と、**専用最小OS環境の準備**
  から始めるのが最短。次にPhase 1プロトタイプ（Engram/専門家のDirect I/O化）を実装する。
