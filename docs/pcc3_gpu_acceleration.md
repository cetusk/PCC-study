# PCC3 GPU ハードウェアアクセラレーション — 3 段階アーキテクチャ設計と Tesla T4 実測報告

**測定環境**: NVIDIA Tesla T4 (Turing `sm_75`, 40 SMs, 15.6 GB GDDR6, 320 GB/s), CUDA 13.0 (`nvcc V13.0.88`), Ubuntu 24.04。  
**共通要件**: 外部学習重みゼロ・`libm` ゼロの純整数演算・全件ビット完全可逆 (`rt=OK` / `all=OK` / `mset=OK`)・CPU↔GPU 間の決定性検証 (`cpu==gpu=EXACT`)。

---

## 1. 3 段階アーキテクチャの比較概要

| 階層 | アーキテクチャ (`cpp/include/pcc3/`) | 圧縮方式・並列単位 | 2M AHN4 幾何 bpp | T4 復号速度 (カーネル / E2E) | CPU↔GPU 互換性 |
|---|---|---|---:|---:|---|
| **CPU 基準** | `GeomRccdCodec` (`v4 --profile fast`, 1t) | 逐次 2-table レンジ符号 + 9 MB 空間ハッシュ | 18.084 | 0.90 M pts/s (2,211 ms) | — |
| **Tier 1** | `gpu_tier1_chunk.cuh` | 既存 `v4 --profile fast` のチャンク並列 CUDA 移植 (1 thread / chunk, O(1) 世代タグ空間ハッシュ) | 18.273–18.458 | **1.12–2.21 M pts/s** (903–1,788 ms) | 既存 `v4 fast` とビット同一 (`chunk>=16k` 6/6 ALS `EXACT`) |
| **Tier 2** | `gpu_rans.hpp`, `gpu_tier2_codec.hpp`, `gpu_tier2_cuda.cuh` | 物理因果 DAG レジスタ予測 + **128-Lane 11-bit Warp-Interleaved rANS** (32,768 点/ブロック, 24 KB 共有メモリ LUT, 除算ゼロ復号) | **20.014** | **99.0 M / 54.8 M pts/s** (20.2 / 36.5 ms) | **CPU↔GPU 100% SHA-256 一致** (7/7 `EXACT`) |
| **Tier 3** | `gpu_tier3_octree.cuh` | **100% GPU 並列 Order-Free 八分木** (64-bit Morton CUB Radix Sort + `MW-PNC` Morton 窓並列近傍文脈 + **GPU-IDCM** ビット密詰 XY・Z 残差) | 26.201 *(autzen: **20.564**)* | **214.3 M / 82.6 M pts/s** (9.3 / 24.2 ms) | 純整数決定的 (`mset=OK` 完全マルチセット一致) |

---

## 2. Tier 1 チャンクサイズ掃引 — 直列レンジ符号の「ワープ発散壁」の実証 (`AHN4` 2M)

| `chunk_size` | チャンク数 | 幾何 bpp | T4 符号化 (カーネル) | T4 復号 (カーネル) | 対 CPU 1t | `rt` / `cpu==gpu` |
|---:|---:|---:|---:|---:|---:|---|
| 32,768 | 62 | 18.241 | 4,020 ms (0.50 M/s) | 3,474 ms (0.58 M/s) | 0.6× | `OK` / `EXACT` |
| 16,384 | 123 | 18.273 | 2,137 ms (0.94 M/s) | 1,786 ms (1.12 M/s) | 1.2× | `OK` / `EXACT` |
| 8,192 | 245 | 18.341 | 1,170 ms (1.71 M/s) | 907 ms (2.21 M/s) | 2.4× | `OK` / `DIFF`* |
| 4,096 | 489 | 18.458 | 1,150 ms (1.74 M/s) | 903 ms (2.21 M/s) | 2.4× | `OK` / `DIFF`* |

> **知見**: 1 スレッド/チャンクの単純並列化では、32 チャンク間のビット長・分岐不揃い（ワープ発散）と 9 MB/ワーカーの空間ハッシュによる L2 スラッシングのため **2.21 M pts/s で完全に飽和** する。これに対し、予測とエントロピー符号化を 128 レーンの 11-bit rANS へ再設計した **Tier 2 は 45〜60× 高速**、GPU 並列八分木の **Tier 3 は 97× 高速** となる。
>
> *注記*: Tier 1 の `chunk=16384/32768` は 6/6 ALS タイルで完全ビット一致 (`cpu==gpu=EXACT`) だが、`chunk<=8192` の特定境界 (AHN4 offset 24,580) および KITTI (chunk 3 pt 6) に 1 バイトの微小差異が残存（GPU 復号自体は全件 `rt=OK`）。一方 **Tier 2 は全 7 データセットで 100% `cpu==gpu=EXACT`**。

---

## 3. 航空 LiDAR 200 万点 × 6 タイル — 全階層比較 (Tesla T4)

### 3.1 幾何単体 (bpp & T4 復号カーネル速度)

| タイル (2M 点) | CPU `v4-fast` 1t | Tier 1 CUDA (`16k`) | **Tier 2 Warp-rANS** (enc / dec 速度) | **Tier 3 GPU-Oct+IDCM** (dec 速度) |
|---|---:|---:|---|---|
| **`AHN4`** | 18.084 (0.90 M/s) | 18.273 (1.12 M/s) | **20.014** (**101.9 / 99.0 M/s**, 20.2 ms) | 26.201 (**214.3 M/s**, 9.3 ms) |
| **`AHN3`** | 20.097 (1.01 M/s) | 20.128 (1.09 M/s) | **21.454** (**96.7 / 96.2 M/s**, 20.8 ms) | 27.670 (**207.1 M/s**, 9.7 ms) |
| **`AHN5`** | 22.588 (0.65 M/s) | 22.811 (0.93 M/s) | **24.489** (**97.0 / 96.5 M/s**, 20.7 ms) | 27.179 (**203.2 M/s**, 9.8 ms) |
| **`workshop`** | 16.117 (0.75 M/s) | 16.310 (1.05 M/s) | **17.862** (**99.3 / 99.0 M/s**, 20.2 ms) | 20.492 (**183.3 M/s**, 10.9 ms) |
| **`red-rocks`** | 6.986 (1.21 M/s) | 7.085 (2.43 M/s) | **7.899** (**131.5 / 126.6 M/s**, 15.8 ms) | 11.750 (**179.9 M/s**, 11.1 ms) |
| **`autzen-2023`** (COPC) | 19.316 (0.77 M/s) | 19.632 (1.17 M/s) | 21.841 (**112.1 / 107.1 M/s**, 18.7 ms) | **20.564** (**178.9 M/s**, 11.2 ms) |

*(全 6 タイルとも Tier 1/2 `rt=OK`・`cpu==gpu=EXACT`、Tier 3 `mset=OK`)*

### 3.2 フル多列 GPU 圧縮 (`Tier 2 FULL-GPU`: 全属性＋ExtraBytes＋GPU `YCoCg-R`＋自動重複除去＋参照列差分)

| タイル (2M 点) | 列数 | LASzip 1.4 | **Tier 2 FULL-GPU** | 符号化 (カーネル / E2E) | 復号 (カーネル / E2E) | 検証 |
|---|---:|---:|---:|---|---|---|
| **`AHN4`** | 17+EB | 71.250 | **56.972 bpp** (`−20.0%` vs LAZ) | 36.5 ms (54.8 M/s) / 96.2 ms | **27.5 ms (72.7 M/s)** / 85.1 ms | `all=OK` |
| **`AHN3`** | 14 | 52.427 | 62.213 bpp | 36.9 ms (54.2 M/s) / 90.7 ms | **28.0 ms (71.4 M/s)** / 79.8 ms | `all=OK` |
| **`AHN5`** | 14 | 56.370 | 59.518 bpp | 39.6 ms (50.6 M/s) / 92.9 ms | **29.5 ms (67.9 M/s)** / 78.7 ms | `all=OK` |
| **`workshop`** | 10 | 34.505 | 35.640 bpp | 28.2 ms (70.9 M/s) / 64.1 ms | **24.0 ms (83.4 M/s)** / 58.8 ms | `all=OK` |
| **`red-rocks`** | 13 | 20.857 | **20.948 bpp** | 18.8 ms (106.5 M/s) / 47.8 ms | **17.5 ms (114.4 M/s)** / 44.2 ms | `all=OK` |
| **`autzen-2023`** | 13 | 86.496 | **67.900 bpp*** | 36.7 ms (54.4 M/s) / 85.6 ms | **26.9 ms (74.2 M/s)** / 73.9 ms | `all=OK` |

*\*注記: `autzen-2023` は `pcc::load_frame` の厳密可逆 `apply_column_grid`（下位ゼロ桁除算）適用後の 13 列に対する bpp（LASzip は生 16-bit RGB をそのまま格納）。`AHN3` は `gps_time` が 11.36 bpp を占めており（多戻りパルス間隔の不規則性）、256-slot MTF の GPU 化でさらに ~8 bpp 削減可能。*

---

## 4. 大規模 4,929 万点フル `AHN4` タイル（439.74 MB LAZ）の GPU 実測

| 手法 | 出力サイズ | 対 LAZ | 符号化 (カーネル / E2E) | 復号 (カーネル / E2E) | 対 CPU `v4 fast-8t` 復号比 |
|---|---:|---:|---|---|---:|
| 元 LAZ 1.4 (`31HZ1_20.LAZ`) | 439.74 MB (71.37 bpp) | 基準 | — | — | — |
| CPU `PCC3 v4 max-8t` (stream) | **286.28 MB** (46.46 bpp) | −34.9% | 221.5 s | 161.9 s | 0.43× |
| CPU `PCC3 v4 fast-8t` (stream) | 303.26 MB (49.22 bpp) | −31.0% | 99.7 s | 68.8 s | 1.0× |
| **GPU Tier 2 FULL-GPU (T4)** | **350.87 MB** (56.95 bpp) | **−20.2%** | **1.80 s** (27.4 M/s) / 3.57 s | **1.22 s** (40.3 M/s) / **2.69 s** | **25.6× (E2E) / 56.2× (カーネル)** |
| **GPU Tier 2 Geom (T4)** | 124.43 MB (20.19 bpp) | — | **0.58 s** (85.3 M/s) / 1.11 s | **0.54 s** (92.0 M/s) / **0.95 s** | — |
| **GPU Tier 3 Octree+IDCM (T4)** | 158.25 MB (25.68 bpp) | — | **0.54 s** (91.4 M/s) / 1.44 s | **0.31 s** (**158.8 M/s**) / **1.15 s** | — |

---

## 5. 車載 LiDAR `KITTI drive_0001` 全 108 フレーム（1,317.9 万点）リアルタイム実測

| モード (`108/108 all_ok=OK`) | 平均 bpp | 符号化 / frame (カーネル / E2E) | 復号 / frame (カーネル / E2E) | 対 10 Hz センサー比 |
|---|---:|---|---|---:|
| **Tier 2 Geom (順序保存)** | **17.503 bpp** | **9.81 ms (102 Hz)** / 10.85 ms | **9.64 ms (104 Hz)** / 10.65 ms | **10.4× リアルタイム** |
| **Tier 2 Full (XYZ+Intensity)** | **22.658 bpp** | **11.07 ms (90 Hz)** / 12.43 ms | **10.35 ms (97 Hz)** / 11.68 ms | **9.7× リアルタイム** |
| **Tier 3 GPU-Octree+IDCM** | 22.479 bpp | 19.95 ms (50 Hz) / 23.12 ms | **5.44 ms (184 Hz)** / 7.46 ms | **18.4× リアルタイム** |

---

## 6. `pcc3 --profile gpu` CLI 統合と CPU↔CUDA SHA-256 完全一致検証

Tier 2（128-Lane 11-bit Warp-Interleaved rANS）を `Pcc3Container`（`pflags & 8`）および `pcc3` CLI の `--profile gpu` として統合した（`gpu_t2_host.hpp` + `pcc3_gpu_dispatch.cu`）。`-DENABLE_CUDA=OFF` の CPU 専用ビルドと `-DENABLE_CUDA=ON` の CUDA ビルド（Tesla T4）で同一入力を圧縮・クロス復号した全 7 ケースの結果：

| テストケース | オプション | bpp | 出力サイズ | `.pcc3` SHA-256 先頭 | CPU==CUDA / クロス復号 |
|---|---|---:|---:|---|---|
| `eb_fixture.las` (ExtraBytes) | `--profile gpu` | 55.7520 | 13,938 B | `662bc1d6...` | **EXACT / PASS** |
| `plane.laz` (28,185 点) | `--profile gpu` | 19.6314 | 69,164 B | `77ed0556...` | **EXACT / PASS** |
| `red-rocks` (2M, 13列+RGB) | `--chunk 250000 --threads 1` | 20.9869 | 5,246,718 B | `9cac22a8...` | **EXACT / PASS** |
| `red-rocks` (2M, 13列+RGB) | `--chunk 250000 --threads 4` | 20.9869 | 5,246,718 B | `9cac22a8...` | **EXACT / PASS** (`1t==4t`) |
| `red-rocks` (2M, 13列+RGB) | `--stream --chunk 250000` + `info` | 20.9869 | 5,246,718 B | `9cac22a8...` | **EXACT / PASS** |
| `workshop` (2M, 10列) | `--chunk 250000 --eps 0.008` | 35.3320 | 8,833,010 B | `8dff75b2...` | **EXACT / PASS** |
| `KITTI 000000.bin` (生 `.bin`) | `--profile gpu` | 22.9774 | 347,576 B | `7288ef51...` | **EXACT / PASS** (元 `.bin` `c105962f...`) |

---

## 7. ビルドと再現手順

CUDA Toolkit（11.5 以降、CUB 同梱）がある環境では CMake に `-DENABLE_CUDA=ON` を渡すか、`nvcc` で直接ビルドできます：

```bash
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
ninja -C cpp/build pcc3 pcc3_bench_gpu

# 2M 点 AHN4 (全 3 階層 + CPU==GPU 厳密一致 + 全 17 列)
./cpp/build/pcc3_bench_gpu data/raw/ahn4/31HZ1_20.LAZ --max 2000000 --t1-chunk 16384 --full --verbose

# 4,929 万点フル AHN4 タイル
./cpp/build/pcc3_bench_gpu data/raw/ahn4/31HZ1_20.LAZ --skip-cpu --skip-t1 --full --verbose

# KITTI 全 108 フレーム連続検証
./cpp/build/pcc3_bench_gpu --kitti-dir data/raw/kitti/2011_09_26/2011_09_26_drive_0001_sync/velodyne_points/data
```
