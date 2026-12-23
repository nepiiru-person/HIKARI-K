# Looped-Qwen4 loop3 追加速度チューニング（150k）

作成: 2026-12-22

対象: `vendor/llama-qwen4-loop/llama-server.exe`（Unsloth mix `b13171-mix-ed41b12` + loop patch、native Windows）。
条件: IQ2_XXS / IQ1_S、`--loop 3 --loop-cd 0`、ctx 163,840、`LLAMA_QSA_COMPACT_INDEXER=1`、`--no-mmproj`、Q4_0 KV、max 128生成、RSS 5,000MB超でEmptyWorkingSetトリム。
比較元は `docs/28_QWEN4_LOOPED_NATIVE_ARCH.md` の初期設定（IQ2/IQ1とも `cache2048 / ubatch4096 / kv-residentなし`）。

## 0. 結論（ローカル実測）

**IQ2_XXS**
- 初期設定: prefill 408.29 / decode **16.49 tok/s**、VRAM 7,810MiB、RSS peak 4,842.2MB、377.96秒
- チューニング後（`--moe-cache-mib 3584 --ubatch-size 4096 --kv-resident 8192`）:
  **prefill 410.74 / decode 18.91 tok/s（decode +14.7%）**、VRAM 7,940MiB、RSS peak 4,609.0MB、374.77秒
- prefillをほぼ維持し、decodeと合計時間の両方を改善。MoEキャッシュヒット率 94.1% → **97.9%**、アップロード 4.01GB → 1.65GB。

**IQ1_S**
- 初期設定: prefill 521.68 / decode **23.46 tok/s**、VRAM 7,608MiB、RSS peak 4,987.3MB、295.23秒
- チューニング後（`--moe-cache-mib 2304 --ubatch-size 4096`、kv-residentなし）:
  **prefill 530.30 / decode 25.41 tok/s（decode +8.3%）**、VRAM 7,819MiB、RSS peak 4,888.4MB、290.04秒（126生成）
- ヒット率 95.2% → 96.3%。decode・prefill・合計時間のすべてが改善。

採用設定は `scripts/qwen4_loop.py` とGUIプロファイル（`qwen4-35b-a3b-iq2-xxs-loop` / `qwen4-35b-a3b-iq1s-loop`）に反映済み。
両プロファイルで `--load-mode auto` を使用する（下記の理由）。

## 1. 150kフル比較

| モデル・設定 | Prefill tok/s | Decode tok/s | 合計s | VRAM peak | RSS peak | MoE hit率 | Upload |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ2_XXS 初期（c2048/u4096） | 408.29 | 16.49 | 377.96 | 7,810 MiB | 4,842.2 MB | 94.1% | 4.01 GB |
| **IQ2_XXS 採用（c3584/u4096/kvres8192）** | **410.74** | **18.91** | **374.77** | 7,940 MiB | 4,609.0 MB | **97.9%** | 1.65 GB |
| IQ1_S 初期（c2048/u4096） | 521.68 | 23.46 | 295.23 | 7,608 MiB | 4,987.3 MB | 95.2% | 2.66 GB |
| **IQ1_S 採用（c2304/u4096）** | **530.30** | **25.41** | **290.04** | 7,819 MiB | 4,888.4 MB | **96.3%** | 2.07 GB |

- プロンプトは IQ2 151,121 tokens / IQ1 151,122 tokens。生成は最大128（IQ1採用設定は126で終了）。
- 応答は両モデルとも正常な英文で、HTTP 200・非有限ロジットなし。
- IQ2採用設定のシステムRAMは before 11.74GB → peak 16.36GB（他アプリ使用中の混雑環境）。
  kv-residentでQSA KVの一部がピン留めホストメモリへ移るため、プロセスRSSだけでは実使用量を表さない場合がある。
  IQ1採用設定は before 7.72GB → peak 13.26GB、trim 1回。

## 2. 何を試して、何を採用/不採用にしたか

### 2.1 試した主な設定（短い入力〜150k）

| 設定 | 入力 | Prefill | Decode | VRAM peak | 判定 |
|---|---|---:|---:|---:|---|
| c2048/u4096（初期） | 約2k tokens | 226.60 | 19.56 | 7,768 MiB | 基準 |
| c2304/u4096 | 約2k tokens | 192.99 | 20.23 | 7,954 MiB | 短い入力でdecode +3%だがVRAM厳しい |
| c2816/u1024 | 約2k tokens | 130.76 | 23.64 | 7,412 MiB | ubatch縮小でprefill大減 |
| c2816/u2048 | 約2k tokens | 237.87 | 23.05 | 7,744 MiB | 短い入力では良好 |
| c4096/u2048/kvres4096 | 約2k tokens | 235.41 | 26.80 | 7,598 MiB | 短い入力では最速クラス |
| c2816/u2048/kvres4096 | 約2k tokens | 229.49 | 24.59 | 6,541 MiB | VRAM大幅減 |
| c3072/u2048 | 約2k tokens | 234.83 | 23.95 | 7,957 MiB | VRAM厳しい |
| c2048/u4096 + cpu-share 0.2 | 約2k tokens | 220.93 | 17.74 | 7,760 MiB | **不採用**（decode低下） |
| c2816/u2048/prefer-in-graph=0 | 約2k tokens | 239.90 | 22.99 | 7,744 MiB | ほぼ同等、採用理由なし |
| c2816/u2048/threads=6 | 約2k tokens | 239.49 | 22.44 | 7,744 MiB | **不採用**（やや低下） |
| c2816/u2048/seed=0 | 約2k tokens | 237.26 | 21.17 | 7,754 MiB | **不採用**（低下） |

### 2.2 150kフルでの検証（重要）

| 設定 | Prefill | Decode | 合計s | VRAM peak | 判定 |
|---|---:|---:|---:|---:|---|
| IQ2 c2816/u2048（kvresなし） | 285.08 | 20.67 | 536.38 | 7,708 MiB | decodeは最速だがprefill -30%、合計が大幅悪化 |
| IQ2 c4096/u2048/kvres4096 | 313.23 | 19.82 | 489.00 | 7,602 MiB | prefill減、合計悪化 |
| IQ2 c3840/u4096/kvres4096 | 106.97 | 19.26 | 1419.52 | 7,954 MiB | **不採用**（ubatch4096とホット4096でprefill崩壊） |
| **IQ2 c3584/u4096/kvres8192** | **410.74** | **18.91** | **374.77** | 7,940 MiB | **採用** |
| IQ1 c3584/u4096/kvres8192 | 564.69 | 23.25 | 273.19 | 7,767 MiB | prefill+8%・合計-7.5%だがdecodeはほぼ同等 |
| **IQ1 c2304/u4096（kvresなし）** | **530.30** | **25.41** | **290.04** | 7,819 MiB | **採用**（decode/prefill/合計すべて改善） |

- **`--ubatch-size` を4096→2048に下げると、150k prefillが約30%低下**した（短い入力では見えない）。
  そのため最終設定は `ubatch4096` を維持した。
- `--kv-resident` 単体ではVRAMを約1.2GB解放できる。ただし `ubatch4096` と小さいホットウィンドウ（4096セル）の
  組み合わせではprefillが極端に遅くなったため、IQ2ではホットウィンドウを8192セルにして採用した。
- `--kv-resident` はQSA KVのコールド部分をピン留めホストメモリへ置く。150kではホストRAM使用量が増えるため、
  6GB級のプロセスRSS目標を重視するなら効果はあるが、システム全体のRAMには余裕を見る必要がある。
- IQ1は元々MoEキャッシュのヒット率が高く、kv-residentのgatherコストがdecode改善を相殺したため、
  キャッシュ2304のみ（kvresなし）の方が速かった。
- `GGML_CUDA_KV_RESIDENT_GATHER=1` を使う設定は `docs/32_QWEN4_LOOP3_KV_GATHER.md` を参照
  （2026-12-22時点のloop3: 150kで IQ2 decode 23.84 / IQ1_S decode 29.41 tok/s）。
- 2026-12-23: IQ1_Sはloop2 + Vision cache4096でテキスト33.33 / 画像31.32 tok/s（`docs/34_QWEN4_IQ1_30TPS.md`）。
- **`--load-mode auto` が重要**: MoEキャッシュの「mmap重みをその場でページロック」機能は
  `LLAMA_LOAD_MODE_AUTO` のときだけ有効。`--load-mode mmap` を明示するとページロックされない。
  今回の実測はすべて既定の auto で行い、ランチャー/GUIプロファイルも `auto` に統一した。

## 3. 更新した既定設定

### `scripts/qwen4_loop.py`
- IQ2: `cache_mib_text=3584`, `kv_resident_text=8192`, `ubatch=4096`, `--load-mode auto`
- IQ1: `cache_mib_text=2304`, `kv_resident_text=0`, `ubatch=4096`, `--load-mode auto`
- Vision（`-Vision` / `-Mmproj` / `--vision`）使用時はVRAM確保のため `cache=1792` + `kv-resident8192` に
  自動切り替えする。GUIには専用の `qwen4-35b-a3b-iq2-xxs-loop-vision` / `qwen4-35b-a3b-iq1s-loop-vision`
  プロファイルを追加（詳細 `docs/31_QWEN4_LOOP_VISION.md`）。

### GUIプロファイル（`src/hikari/profiles.py`）
- `qwen4-35b-a3b-iq2-xxs-loop`: cache 3584 / kv-resident 8192 / load_mode auto
- `qwen4-35b-a3b-iq1s-loop`: cache 2304 / load_mode auto
- 起動例はこれまでと同じ:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq2
  powershell -ExecutionPolicy Bypass -File scripts\serve_qwen4_loop.ps1 -Profile iq1
  ```

## 4. 再現用の計測コマンド（IQ2 150kの採用設定）

```powershell
$env:HIKARI_LLAMA_SERVER = "P:\AI Program\AI\vendor\llama-qwen4-loop\llama-server.exe"
$env:LLAMA_QSA_COMPACT_INDEXER = "1"
.\.venv\Scripts\python.exe -u scripts\measure_memory.py `
  --profile qwen4-35b-a3b-iq2-xxs --ctx 163840 --mode mmap --port 8795 --no-mmproj `
  --prompt-chars 619000 --max-tokens 128 --load-timeout 300 --timeout 1800 `
  --extra="--moe-cache-mib 3584 --ubatch-size 4096 --kv-resident 8192 --loop-file vendor/looped-qwen4/looped-qwen4-loop.gguf --loop 3 --loop-cd 0" `
  --trim-above-mb 5000 --trim-interval 0.25 `
  --out memory_qwen4_native_loop_iq2xxs_loop3_c3584_u4096_kvres8192_full150k.json
```

IQ1は `--profile qwen4-35b-a3b-131k`、extraを `--moe-cache-mib 2304 --ubatch-size 4096 --loop-file ... --loop 3 --loop-cd 0` にする。

## 5. 注意・未検証

- 今回のチューニングは速度のローカル実測。品質ベンチマーク（`docs/29`）は旧キャッシュ設定で取得済みで、
  新しいキャッシュ/ resid設定での再実行はしていない。MoEキャッシュは量子化重みのコピー、
  kv-residentはKVセルの配置変更であり計算式は変えない設計だが、厳密な同一出力の再検証は未実施。
- IQ2の採用設定はVRAMピーク7,940 / 8,192MiBで余裕が約250MiB。他アプリがGPUメモリを使う環境では
  OOMリスクがあるため、`--moe-cache-mib 3072 --kv-resident 8192` などへの引き下げ余地を残している。
- kv-residentのホストKVはプロセスRSSに現れにくい場合がある。システムRAMピークも併記して評価すること。
- 速度は他アプリのRAM/GPU使用量・ページキャッシュ状態で変動する。IQ2採用設定の150k実測は
  before used 11.74GBの混雑環境で取得した（それでも初期設定より高速）。
- Web検索は使用せず、ローカルソース（`docs/moe-cache.md` 相当のソースツリー）とこのマシンの実測のみで判断した。
