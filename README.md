# PCC-study — 3D 点群の可逆圧縮の研究と符号器 PCC3 の実装

実運用データ（航空 LiDAR・車載 LiDAR・地上型スキャナ・三角測量スキャナ）を対象に、
「どこにビットが使われているか」を実測し、そこから設計した完全可逆・決定論的の点群符号器 **PCC3 v3** と、
研究の成果をまとめた論文 4 本を置いている。

指標の順は、可逆を前提に **サイズ → 速度 → メモリ**。

---

## 論文（時系列順）

| 時期 | 論文 | 内容 |
|---|---|---|
| 2026-09 | [Lossless Coding of Airborne LiDAR Attributes in a Geometry-Derived Order](paper/coding.pdf) | 容器が幾何を先に復号する性質を使い、座標だけで決まる順序と予測子を副情報なしで使う |
| 2026-09 | [A Representation Normalization Layer for Point Cloud Compression](paper/pcc.pdf) | 符号化の前段に置く可逆写像の族と、恒等写像を含む実測選択による非劣化保証（自前容器 PCC2 を含む） |
| 2026-09 | [Input Order Is an Uncontrolled Variable in Lossless Point Cloud Compression Benchmarks](paper/order.pdf) | 点の並びが可逆符号器の比較を左右することを、8 通りの順序・4 符号器・17 ファイルの 41 ブロック（計 324 行）で示す |
| 2026-12 | [Ray-Coupled Context Mixing and Physical-DAG Streaming for Bit-Exact Point Cloud Compression](paper/pcc3.pdf) | **PCC3 v3**: 純整数固定小数点ロジスティック文脈混合・光線結合条件付き座標復号（RCCD-MoE）・KD 木不要の物理因果 DAG コンテナ・決定性マルチコア並列・高速プロファイル・誤差上限保証 (`--eps`) の理論と全実測 |

---

## 主な結果（PCC3 v3、2026-12-22）

すべての数値は **点の次元・ExtraBytes・VLR・EVLR・ヘッダまで完全保存したうえでの実測値** である（8 vCPU / 50 GB RAM / GCC 13.3 / `-O3 -march=x86-64 -fwrapv -ffp-contract=off`、GPU・外部学習重みなし）。詳細および負の結果の記録は [paper/pcc3.pdf](paper/pcc3.pdf)・[docs/pcc3_theory_and_results.md](docs/pcc3_theory_and_results.md) を参照。

### フル 4,929 万点 AHN4 タイル（`439.74 MB` LAZ = `71.369 bpp`）

`--chunk 500000 --threads 8`（99 チャンク）、全 49,292,437 点で往復検証済み。

| モード | サイズ | bpp | 元 LAZ 比 | 符号化 | 復号 | 検証 |
|---|---:|---:|---:|---:|---:|---|
| **PCC3 v3 `max-8t`（完全可逆）** | **286.73 MB** | **46.536** | **−34.80% (−153.0 MB)** | 77.33s | 62.58s | `verified OK` |
| **PCC3 v3 `fast-8t`（完全可逆）** | **303.38 MB** | **49.238** | **−31.01% (−136.4 MB)** | **21.87s** (2.25M/s) | **23.34s** (2.11M/s) | `verified OK` |
| `max-8t --eps 0.004` (4mm, 属性可逆) | 253.19 MB | 41.092 | −42.42% | 70.42s | — | `verified OK` |
| `max-8t --eps 0.008` (8mm, 属性可逆) | 243.49 MB | 39.518 | −44.63% | 69.79s | — | `verified OK` |
| `max-8t --eps 0.016` (16mm, 属性可逆) | 231.60 MB | 37.587 | −47.33% | 67.16s | — | `verified OK` |
| `max-8t --eps 0.032` (32mm, 属性可逆) | **219.18 MB** | **35.573** | **−50.16% (−220.6 MB)** | 64.94s | — | `verified OK` |

### 200 万点 × 6 ALS タイル完全可逆（全列・VLR/EVLR・ExtraBytes 込み）

`max-8t`・`fast-8t` は `--chunk 250000 --threads 8`。全 24 条件で `VERIFY OK`・`det=OK`（1 スレッドと 8 スレッドでバイト完全一致）。

| タイル (2M 点) | LASzip | **PCC3 `max-1t`** (enc/dec) | **PCC3 `max-8t`** (enc/dec) | **PCC3 `fast-8t`** (enc/dec) | LAZ 比 (`max-1t`) | 復号高速化 |
|---|---:|---:|---:|---:|---:|---:|
| **`AHN4`** (17列+EB) | 71.250 | **46.453** (15.3s / 11.8s) | **47.018** (3.52s / 2.53s) | **48.966** (0.93s / **0.88s**) | **−34.80%** | **13.4×** |
| **`AHN3`** (14列) | 52.427 | **46.651** (13.5s / 10.0s) | **46.592** (2.85s / 2.20s) | **49.124** (0.86s / **0.80s**) | **−11.02%** | **12.5×** |
| **`AHN5`** (14列) | 56.370 | **49.237** (14.4s / 10.4s) | **49.714** (3.10s / 2.47s) | **52.974** (0.90s / **0.87s**) | **−12.65%** | **12.0×** |
| **`workshop`** (10列) | 34.505 | **27.852** (8.81s / 5.94s) | **27.963** (1.87s / 1.34s) | **29.337** (0.61s / **0.59s**) | **−19.28%** | **10.1×** |
| **`red-rocks`** (13列) | 20.857 | **18.404** (6.02s / 4.15s) | **18.525** (1.30s / 0.92s) | 19.097 (0.37s / **0.47s**) | **−11.76%** | **8.7×** |
| **`autzen-2023`** (13列) | 86.496 | **79.134** (11.1s / 11.1s) | **79.121** (2.86s / 2.47s) | 83.118 (1.01s / **0.94s**) | **−8.51%** | **11.8×** |

- **車載 LiDAR（KITTI `drive_0001`, 108 frame / 13,178,862 点）**: 入力順序を完全保存したまま幾何 **`14.470 bpp`**（17.90s、ピーク RAM 27.8 MB、108/108 `rt=OK`）。フルファイル（`000000.bin`）は **`19.230 bpp`** で元の `.bin` と SHA-256 完全一致。
- **地上型 LiDAR（Würzburg RIEGL VZ-400 `lecturehall`, 200 万点）**: **`43.159 bpp`**（`max-1t`, ピーク RAM 451 MB, `rt=OK det=OK`）。

---

## 仕組みの要約（PCC3 v3）

- **因子分解コンテキスト混合 (`mixer_coder.hpp`)**: 残差を「0 判定・符号・桁数 $k$・上位仮数部・デッドゾーン下位ビット」に分離し、純整数固定小数点の 6 入力 `LogisticMixer<6>`＋`SseTable`（`--profile max`）または軽量線形ブレンド（`--profile fast`）で符号化する。
- **光線結合条件付き座標復号 (`geom_rccd.hpp`)**: 入力順序を一切変えず、ALS 複数戻りでは $Z \to (X, Y)$ を同一光線上で予測、回転 LiDAR では支配水平軸 $v_0 \to v_1 \to Z$ を前リング方位角バッファと円錐モデルで予測する。純整数 3-Shear 可逆回転 (`IntRot3`)・軸別差分 GCD・レート最適バックポインタ・2 層 DSM/DTM 空間ハッシュ（~2.5 MB）を対数ビットコスト EMA でオンライン選択する。
- **KD 木不要の物理因果 DAG コンテナ (`attr_pcc3.hpp`, `pcc3_container.hpp`)**: `bit_fields` → `gps_time`（2 階層 256 スロット MTF＋有理クロック PLL）→ 幾何 → `classification`（空間近傍＋地上高）→ `RGB`（可逆 `YCoCg-R`＋$|e_Y|$ エッジ文脈）→ `NIR`・`intensity`（$Z$-RLS）・`Reflectance`・ExtraBytes を $O(N)$ 空間ハッシュのみで処理する。
- **決定性チャンク並列と誤差上限保証 (`--chunk`, `--threads`, `--eps`)**: 点群を独立チャンクに分割して並列符号化・復号し、スレッド数によらずビット列が完全一致する。`--eps <m>` 指定時は奇数ステップ $q_a = 2\lfloor\frac{\varepsilon/\sqrt{3}}{s_a}\rfloor + 1$ による整数丸め量子化で全点 $\|\hat{\mathbf{x}}_i - \mathbf{x}_i\|_2 \le \varepsilon$ を保証しつつ、全属性・ヘッダ・VLR/EVLR をビット完全のまま保持する。

---

## 検証と再現性

- **自動検証スイート** `python/verify_pcc3_suite.py`:
  - **ISA 独立性**: `-march=x86-64` と `-march=native` の出力 SHA-256 完全一致（8 ファイル × 2 プロファイル＋4 `--eps` = **20/20 PASS**）
  - **スレッド独立性**: `--threads 1 == 4 == 8` の出力 SHA-256 完全一致（`max`・`fast` とも **PASS**）
  - **形式完全往復**: LAS / VLR / EVLR / ExtraBytes 全欄照合、KITTI `.bin` 生バイト SHA-256 一致、`--eps` 誤差上限検証（**ALL PASS**）
- **復号時 `libm` ゼロ**: 復号経路は純整数演算のみで、浮動小数点や標準数学ライブラリに依存しない。既定の命令セットは `x86-64`。

---

## セットアップとビルド

```bash
bash scripts/setup.sh      # 冪等。ビルド依存・Python 環境・サンプルデータを用意する

cd cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
export LD_LIBRARY_PATH=$HOME/tools/laszip-install/lib:$LD_LIBRARY_PATH

# ISA 独立性検証用（-march=native ビルド）
cmake -S . -B build_native -G Ninja -DCMAKE_BUILD_TYPE=Release -DPCC_MARCH=native
ninja -C build_native pcc3
```

---

## 使い方

```bash
# 最高圧縮（完全可逆・決定性マルチスレッド・往復自己検証つき）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile max  --chunk 500000 --threads 8 --verify

# 高速プロファイル（200 万点/秒超・完全可逆）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile fast --chunk 500000 --threads 8 --verify

# 誤差上限保証モード（例: 全点 3D ユークリッド誤差 <= 8mm、属性は完全可逆）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile max  --chunk 500000 --threads 8 --eps 0.008 --verify

# 復号・単体検証・自動検証スイート
./cpp/build/pcc3 unpack output.pcc3 restored.laz --threads 8
./cpp/build/pcc3 verify input.laz --profile fast --chunk 250000 --threads 8
python3 python/verify_pcc3_suite.py
```

主なオプション

| オプション | 内容 |
|---|---|
| `--profile max\|fast` | `max`（既定）: ロジスティック文脈混合＋SSE による最高圧縮 / `fast`: 軽量ブレンドによる高速符号化・復号 |
| `--chunk N` | チャンク点数（`0` で単一チャンク、未指定時は 250 万点超で自動 100 万点分割） |
| `--threads T` | 並列スレッド数（出力ビット列は `T` によらず完全一致） |
| `--eps M` | 3D ユークリッド誤差上限 [m]。属性・VLR/EVLR・ヘッダは完全可逆のまま保持 |
| `--max N` | 先頭 `N` 点のみ処理（ベンチマーク・検証用） |
| `--verify` | `pack` 直後に復号し全列（または誤差上限＋属性完全一致）を照合する |

ベンチマーク用バイナリ

```bash
./cpp/build/pcc3_bench_full  input.laz --max 2000000 --breakdown
./cpp/build/pcc3_bench_geom  input.laz --max 200000
./cpp/build/pcc3_bench_scale --kitti-dir /path/to/velodyne_points/data --frames 108
```

---

## ディレクトリ

```
cpp/
  include/pcc3/  PCC3 v3 本体（mixer_coder・geom_rccd・geom_octree_mix・geom_kitti_seq・attr_pcc3・pcc3_container）
  include/pcc/   共通 I/O・Frame・LAS/LAZ・旧 PCC2 対照実装
  src/           CLI (`pcc3`, 対照用 `pccnorm`)・ベンチマーク実装
  tests/fixtures/  回帰試験用データ
paper/           論文 4 本（coding.pdf・pcc.pdf・order.pdf・pcc3.pdf）
docs/            PCC3 v3 詳細検証記録（pcc3_theory_and_results.md）
python/          自動検証スイート（verify_pcc3_suite.py）およびベンチマークスクリプト
scripts/         環境構築（setup.sh）
data/            サンプルデータ（git 管理外）
```

---

## ライセンス

[Apache License 2.0](LICENSE)。同梱・参照している第三者のコードとデータの出典は [NOTICE](NOTICE) にまとめてある。`cpp/include/pcc/nanoflann.hpp` は [nanoflann](https://github.com/jlblancoc/nanoflann)（BSD-2-Clause）。
