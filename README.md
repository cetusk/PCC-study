# BitPCC (`PCC-study`) — 3D/4D 点群の完全可逆・純整数決定論的圧縮

実運用データ（航空 LiDAR・車載回転 LiDAR・地上型 TLS・RGB/法線スタジオ点群・動的 4D LiDAR／動的 4D カラー点群）を対象に、
外部学習重みゼロ・復号時 `libm` ゼロ・**6-Way SHA-256 ビット完全一致（GCC/Clang `x86-64`/`native` ≡ CUDA ≡ WASM32）** を保証する統一完全可逆点群コーデック **`BitPCC`**（コンテナ形式 `.pcc3`）と、再現検証コード・論文群を置いている。

指標の順は、可逆を前提に **サイズ → 速度 → メモリ**。

> **ブラウザ版 圧縮・復元＆再現性検証ラボ（GitHub Pages / WebAssembly）**: [https://cetusk.github.io/PCC-study/](https://cetusk.github.io/PCC-study/) — 実際の C++17 **`BitPCC`** コーデックを WebAssembly にコンパイルし、`.ply` / KITTI `.bin` / 非圧縮 `.las` / `.pcc3` のローカル圧縮・復元・3D プレビュー・SHA-256 ビット完全一致照合（WASM32 == x86-64 == CUDA）をブラウザ内で完結して検証できます。
>
> **ゼロ依存スタンドアロン再現検証（[REPRODUCE.md](REPRODUCE.md)）**: `cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPCC_STANDALONE=ON && cmake --build cpp/build -j && python3 scripts/verify_repro.py`

---

## 論文（単独フルペーパー ＋ 研究経緯アーカイブ）

最新手法 **`BitPCC`** と最新ベンチマーク結果のみを途中試行錯誤なしで簡潔に凝縮した **単独フルペーパー（`bitpcc_full_paper.pdf`, 6 頁, CI `0 Overfull / 0 Warning` 監査済）** を最上段に置いています。

| 編 / 時期 | 論文 | 内容 |
|---|---|---|
| **Full Paper (推薦)** | [**BitPCC: Zero-Weight, Pure-Integer Deterministic 3D/4D Point Cloud Compression on CPU, CUDA, and WebAssembly**](paper/bitpcc_full_paper.pdf) ([TeX](paper/bitpcc_full_paper.tex)) | **最新手法と最新実測結果のみの簡潔な単独フルペーパー（全 6 頁・途中経緯なし）**: `OctRG`（実空間くりこみ群 `RG-Flow`, 8iVFB 幾何 `0.6272 bpp` で CVPR'25 ニューラル `RENO` 突破）・`Lod-ARMA`（3-Ring 因果 3D 空間 ARMA＋DEC Coons＋24-knight 重調和＋`CfL-3D`＋`3D-LZ`, 7 点群平均 `−18.58%` vs G-PCC `v23`）・`BlockOT-4D`＋`Temporal-Coons`（4D KITTI 4/4 全勝・4D カラー最大 `−6.56%` 回帰ゼロ）・`SensorLattice`（ブラインド順序保存 KITTI `11.279 bpp` / `−26.44%`・T4 `145 Hz`）・`RCCD-MoE`（4,929 万点 AHN4 `−34.90%` / 478 MB RSS・T4 `2.69 s`）・純整数 CUDA rANS（7/7 GPU G-PCC 制覇・10.0–14.9 M/s）＆ **6-Way SHA-256 ビット完全一致** を 6 頁に凝縮 |
| 2026-09 | [Lossless Coding of Airborne LiDAR Attributes in a Geometry-Derived Order](paper/coding.pdf) | 容器が幾何を先に復号する性質を使い、座標だけで決まる順序と予測子を副情報なしで使う |
| 2026-09 | [A Representation Normalization Layer for Point Cloud Compression](paper/pcc.pdf) | 符号化の前段に置く可逆写像の族と、恒等写像を含む実測選択による非劣化保証（自前容器 PCC2 を含む） |
| 2026-09 | [Input Order Is an Uncontrolled Variable in Lossless Point Cloud Compression Benchmarks](paper/order.pdf) | 点の並びが可逆符号器の比較を左右することを、8 通りの順序・4 符号器・17 ファイルの 41 ブロック（計 324 行）で示す |
| 2026-12 | [Ray-Coupled Context Mixing and Physical-DAG Streaming for Bit-Exact Point Cloud Compression](paper/pcc3.pdf) | **PCC3 v4**: 純整数固定小数点ロジスティック文脈混合・光線結合条件付き座標復号（RCCD-MoE）・2 変数因果平面 RLS・アウトオブコアストリーミング＆3D BBox 空間索引・順序破棄（`--order-free`）・決定性マルチコア並列・高速プロファイル・誤差上限保証（`--eps`）の理論と全実測 |
| 2026-12 | [Breaking the Serial Entropy Wall: Pure-Integer Deterministic GPU Acceleration for Point Cloud Compression](paper/pcc3_gpu.pdf) | **PCC3 GPU（Tier 1–3）**: 直列レンジ符号のワープ発散壁の実証（Tier 1）・物理因果 DAG レジスタ予測＋128 レーン 11-bit Warp-Interleaved rANS と CLI 統合（`--profile gpu`, CPU↔CUDA SHA-256 完全一致, Tier 2）・100% GPU 並列 Order-Free 八分木（`MW-PNC`＋`GPU-IDCM`, Tier 3）の理論証明と Tesla T4 全実測 |
| 2026-12 | [PCC4: Breaking the Sensor, Neural, GPU, and Temporal Walls in Pure-Integer Deterministic Lossless Point Cloud Compression](paper/pcc4.pdf) | **PCC4（Tracks A–D）**: Track A（`SensorLattice` ブラインド順序保存 KITTI `−26.44%` / T4 `145 Hz`）・Track B（`OctV6+LoD-V3` 8iVFB 幾何 `0.6367 bpp` / G-PCC 7/7 勝利）・Track C（`OctGPU+RgbLodGPU` 双方向 T4 符号化 `14.1–21.4×` ＆ 復号 `12.6–13.2M pts/s`, CPU↔CUDA SHA-256 一致）・Track D（`Oct4D` 動的 4D KITTI `−6.42%/−6.43%` ＆ ローリングシャッター飽和限界の物理的解明） |
| 2026-12 | [PCC5: Breaking Human-Intuitive Priors in Pure-Integer Deterministic Lossless Point Cloud Compression](paper/pcc5.pdf) | **PCC5（全 7 頁）**: 非負凸包補間（$w_j \ge 0$）と連続場残差前提を打破する符号付き 24-knight 3D 重調和フィルタ（`SignedAffineBlend<6>`）・純整数 2×2 `CfL-3D`・`<2 ms` Morton プローブ付き 1-bit MDL `3D-LZ Cap-6`（`CM_RGB_LOD_P5`）。8iVFB `8.165 bpp`（`−11.18%`）・`dancer` `6.616`（`−21.04%`）・`ScanNet` `8.042`（`−43.05%`・RGB `−55.30%`）・`SensatUrban` `14.013`（`−9.18%`）。Macro-SDF 幾何・非局所 3D-IBC 位相エイリアシング等の棄却仮説も完全解剖 |
| 2026-12 | [PCC6: Beyond Point-Set Representations --- Six Mathematical Paradigms for Pure-Integer Deterministic Lossless Point Cloud Compression](paper/pcc6.pdf) | **PCC6（全 6 頁）**: 「点群＝点の集合」の枠を超えた 6 つの非・点群数学パラダイムを C++17 実符号化で全検証。(1) **実空間くりこみ群（`RG-Flow`, `OC6`）**で追加コストゼロのまま 10/10 幾何全勝（8iVFB 幾何 **`0.6272 bpp`** で CVPR'25 ニューラル `RENO` `0.630` を外部重みゼロで突破、KITTI 1cm **`−0.1232 bpp`**）、(2) **測度論・非剛体ブロック最適輸送（`BlockOT-4D`）**＋`RG-Flow` で 4D KITTI 全 4 解像度（10cm〜1cm）を **G-PCC v23 に 4/4 完全制覇**、(3) **離散外微分（DEC）ゼロ回転 4-cycle Coons プラケット（`CM_RGB_LOD_P6`）**で静止カラー 7/7 全件更新（8iVFB **`8.149 bpp` / `−11.36%`**・`ScanNet` **`8.031` / `−43.12%`**）。デジタル位相幾何（99%飽和）・2D Monge アトラス（敗北）・大域平面/$d_H$（冗長）・45°非架橋測地線色差逆転の正直な解析も収録 |
| 2026-12 | [PCC7: Causal 3D Spatial ARMA, Temporal-Difference Field Coding, and Parallel Integer GPU Acceleration for Lossless Point Cloud Compression](paper/pcc7.pdf) | **PCC7（最新）**: (1) **3-Ring 因果 3D 空間 ARMA（`CM_RGB_LOD_P7`）**＋密多様体ゲート Joint-Coons＋不一致度／符号イノベーション／2-expert 仮数混合で静止カラー 7/7 全勝更新（8iVFB RGB **`7.4369 bpp` (`−0.0811` vs PCC6)**、合計 **`8.0674 bpp` (`−12.25%` vs G-PCC)**、`loot` **`5.9919 bpp`** で 6.00 bpp 突破）、(2) **CUDA GPU 並列 RGB 刷新（`RgbLodGpuPcc7`, `CM_GPU_RGB_LOD_P7`）**で GPU 並列 3D-LZ Cap-6＋CUB 圧縮＋並列 3D ARMA＋純 `int64_t` 7×7 Ridge により 7 点群 GPU RGB 平均 **`7.9476 bpp` (`−0.8253` vs PCC4-GPU, `−12.52%` vs G-PCC)**・ScanNet **`−3.833 bpp`**・T4 **10.0–14.9 M pts/s** で **7/7 G-PCC 制覇**、(3) **4D 動的カラー（`dyn_color_4d.hpp`）**で `BlockOT-4D`＋`Temporal-Coons`＋時間差分場スプレッド `sp_td`＋1-bit 位相エイリアシングゲートにより 8iVFB v2 全 32 フレーム完全可逆（`soldier` **−6.56%**・`longdress` 回帰 0%）。6-way SHA-256 完全一致（GCC/Clang × x86-64/native ≡ CUDA ≡ WASM32）＆棄却仮説の定量解析も収録 |

---

## 主な結果（2026-12-26 最新）

すべての数値は **ヘッダ・コンテナ・メタデータまで完全保存したうえでの実測値** である（GCC 13.3 / Clang 18.1 / NVCC 13.0 / Emscripten LLVM, `-O3 -march=x86-64 -fwrapv -ffp-contract=off`、外部学習重みゼロ・復号時 `libm` ゼロ）。

### 1. 静止カラー 3D 点群（`--order-free`, PCC7-Max & PCC7-GPU vs 公式 MPEG G-PCC `tmc13 v23.0-rc2` CTC）

`OctRG`（`OC6`）＋ `LodCheckerboardRgbV5`（3-Ring 因果 3D 空間 ARMA＋密多様体ゲート Joint-Coons＋24-knight 辺認識重調和＋`BoundedAttrCoderP7`＋MDL ゲート `3D-LZ Cap-6`, `CM_RGB_LOD_P7`）、および GPU プロファイル `OctGPU`＋`RgbLodGpuPcc7`（GPU 並列 3D-LZ Cap-6＋並列 ARMA＋純 `int64_t` Per-Wave Ridge, `CM_GPU_RGB_LOD_P7`）によるエンドツーエンド `.pcc3` コンテナ実測（詳細: [docs/pcc7_arma_4d_gpu.md](docs/pcc7_arma_4d_gpu.md)）。全 7 データで **PCC6 超え・G-PCC 7/7 撃破（CPU & GPU 双方）・`7/7` マルチセット完全一致・6-way SHA-256 完全一致**。

| データセット | G-PCC `v23` | `PCC6` 計 | **PCC7 幾何** | **PCC7 RGB** | **PCC7 合計** | vs PCC6 RGB | **vs G-PCC** | **PCC7-GPU 計** *(T4 RGB)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `longdress_10` | 12.299 | 10.844 | 0.6201 | **10.1350** | **10.7582** | −0.0854 | **−12.53%** | **11.4328** *(14.3 M/s)* |
| `loot_10` | 6.769 | 6.065 | 0.5810 | **5.4076** | **5.9919** | −0.0720 | **−11.48%** | **6.6305** *(14.8 M/s)* |
| `redandblack_10` | 10.032 | 8.944 | 0.6964 | **8.1663** | **8.8663** | −0.0771 | **−11.62%** | **9.5302** *(12.0 M/s)* |
| `soldier_10` | 7.673 | 6.744 | 0.6121 | **6.0387** | **6.6533** | −0.0898 | **−13.29%** | **7.2932** *(13.6 M/s)* |
| **8iVFB v2 平均** | **9.193** | **8.149** | **0.6274** | **7.4369** | **8.0674** | **−0.0811** | **−12.25%** | **8.7217** *(−5.13%)* |
| `dancer_11` (2.59M) | 8.379 | 6.608 | 0.4859 | **6.0704** | **6.5574** | −0.0179 | **−21.74%** | **7.2050** *(14.9 M/s)* |
| `scannet_033` | 14.120 | 8.031 | 3.3105 | **4.7056** | **8.0207** | −0.0097 | **−43.20%** | **10.2501** *(14.1 M/s)* |
| `sensat_040` | 15.430 | 14.008 | 3.4787 | **10.4948** | **13.9775** | −0.0295 | **−9.41%** | **15.1966** *(10.0 M/s)* |
| **7 点群平均** | **10.672** | **8.749** | **1.3978** | **7.2883** | **8.6893** | **−0.0545** | **−18.58%** | **9.6483** *(−9.59%)* |

### 1b. 動的 4D カラー点群（8iVFB v2 4 系列 × 8 フレーム = 32 フレーム, `dyn_color_4d.hpp`）

$32^3$ ブロック体積最適輸送（`BlockOT-4D`）＋ `OctRG-4D` ＋ `Temporal-Coons` ＋ **時間差分場スプレッド（`sp_td`）**＋ 1-bit 時間整合ゲートにより、32/32 フレーム完全可逆・`gcc x86-64 ≡ clang native` ビット一致（`353b89b27eec7f90`）。

| 系列 (1I + 7P) | Intra 幾何 | Intra RGB | Intra 計 | 4D 幾何 | 4D RGB | **4D 合計** | 幾何削減 | **合計削減** | OT 重複 / tMAD | ゲート |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `soldier` | 0.6438 | 6.3554 | 6.9993 | 0.5932 | 5.9468 | **6.5399** | −7.87% | **−6.56%** | 75.5% / 3.43 | 7/7 |
| `loot` | 0.6577 | 5.5325 | 6.1902 | 0.6494 | 5.5008 | **6.1502** | −1.26% | **−0.65%** | 60.3% / 4.13 | 7/7 |
| `redandblack` | 0.8901 | 8.2218 | 9.1119 | 0.8865 | 8.2053 | **9.0918** | −0.40% | **−0.22%** | 44.9% / 4.63 | 7/7 |
| `longdress` | 0.6869 | 10.1358 | 10.8228 | 0.6869 | 10.1361 | **10.8230** | −0.00% | +0.00% | 48.2% / 13.09 | 0/7 |
| **4 系列平均 (32f)** | **0.7196** | **7.5614** | **8.2810** | **0.7040** | **7.4473** | **8.1512** | **−2.17%** | **−1.57%** | — | **32/32 EXACT** |

### 2. 動的 4D 車載 LiDAR（KITTI `drive_0001` 16f, PCC6 `RG-Flow` + `BlockOT-4D`）

ブラインド 6-DoF 剛体 ICP＋Horn 四元数（36 B Q16 純整数）に加え、$8\times 8\times 4\,\mathrm{m}$ ブロック単位の測度論的・非剛体離散最適輸送（`BlockFlow4D`, mode `2u`, 移動体と 100 ms ローリングシャッター歪みを同時吸収）と `RG-Flow` を統合。**公式 MPEG G-PCC `v23` CTC を全 4 解像度（10 cm〜1 cm）で 4/4 完全制覇**（64/64 フレーム完全一致・`x86-64 == native` FNV-1a ハッシュ一致）。

| 解像度 | ユニーク点数 (16f) | G-PCC `v23` | `PCC4-4D` | `RG-4D` | **`PCC6-4D`** | **vs G-PCC** | 1f 時間 (`native` OT/Enc/Dec) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **10 cm** | 1,028,050 | 3.8907 | 3.6372 | 3.6021 | **3.5553** | **−8.62%** | 0.13 / 0.39 / 0.38 s |
| **5 cm** | 1,500,989 | 5.1304 | 4.8086 | 4.7552 | **4.6877** | **−8.63%** | 0.20 / 0.76 / 0.75 s |
| **2 cm** | 1,889,403 | 7.3938 | 7.2821 | 7.1921 | **7.1095** | **−3.84%** | 0.38 / 1.32 / 1.29 s |
| **1 cm** | 1,949,137 | 9.8776 | 10.0121 | 9.8939 | **9.7985** | **−0.80%** | 0.39 / 1.73 / 1.73 s |

### 3. 車載回転 LiDAR 順序保存（`PCC4-SensorLattice`）& 地上型 TLS

- **車載 LiDAR（KITTI `drive_0001`, 108 frame / 13,178,862 点, [docs/pcc4_sensor_lattice.md](docs/pcc4_sensor_lattice.md)）**:
  - 100% ブラインド・工場校正メタデータゼロ・**点の入力順 100% 保存**の 2-Wave 偶奇チェッカーボード双方向射影補間＋ダイオード利得校正 2D 強度符号化。
  - `--profile max`: 幾何 **`6.899 bpp`**（18.0 Hz CPU 1c）・強度 **`4.380 bpp`**・フル `.bin` **`11.279 bpp`**（**11.35× 可逆圧縮**、生 `.bin` SHA-256 完全一致）。校正済み・順序破棄の公式 MPEG G-PCC `v23`（`PredGeom+Angular` = 幾何 `10.600` / 合計 `15.333 bpp`）に対し **幾何 −34.92%（3.1× 高速復号）・合計 −26.44%（3.0× 高速復号）**。
  - `--profile gpu`（128–512 ストリーム rANS）: 幾何 **`7.596–7.998 bpp`**、Tesla T4 で最大 **145.0 Hz（17.7 M pts/s）**、CPU↔CUDA SHA-256 完全一致。
- **地上型 TLS（`posidonia.laz` 258k 点、RGB 込み）**: 順序保存 **`78.78 bpp`**（LAZ `84.42 bpp` 比 `−6.68%`）、`--order-free` で **`62.64 bpp`（`−20.5%`）**。

### 4. 大規模航空 LiDAR（`PCC3 v4`：フル 4,929 万点 AHN4 ＆ 6 タイル完全可逆）

真のアウトオブコア・ストリーミング I/O（`LasChunkReader` / `LasChunkWriter`）により、全 49,292,437 点の往復検証を **ピーク RSS 411–478 MB（従来比 21–25× 削減）** で完走（詳細: [paper/pcc3.pdf](paper/pcc3.pdf), [docs/pcc3_theory_and_results.md](docs/pcc3_theory_and_results.md)）。

| モード（4,929 万点 AHN4, 元 LAZ `439.74 MB` = `71.369 bpp`） | サイズ | bpp | 元 LAZ 比 | 符号化 / 復号 | ピーク RSS |
|---|---:|---:|---:|---:|---:|
| **v4 `max-8t`（完全可逆, `chunk=500k`）** | **286.28 MB** | **46.463** | **−34.90% (−153.5 MB)** | 221.5s / 161.9s | **477.9 MB** (`pack+verify`) / **353.6 MB** (`unpack`) |
| **v4 `fast-8t`（完全可逆, `chunk=250k`）** | **303.26 MB** | **49.217** | **−31.04% (−136.5 MB)** | **99.7s / 68.8s** | **410.9 MB** (`pack+verify`) / **343.6 MB** (`unpack`) |
| `max-8t --eps 0.004..0.032`（4–32 mm, 属性可逆） | 253.2–**219.2 MB** | 41.09–**35.57** | −42.4%〜**−50.2%** | 70.4–64.9s | — |
| **`pcc3 info` / `unpack --bbox`（50×50m, 107,698 点）** | — | — | 11/99 チャンクのみ復号 | **3.9 ms** / **15.37s** (**10.5× 高速**) | < 10 MB / **353.3 MB** |

200 万点 × 6 ALS タイル完全可逆（全列・VLR/EVLR・ExtraBytes 込み、`max-8t`/`fast-8t` は `--chunk 250000 --threads 8`、全 24 条件 `VERIFY OK`・`1t == 8t` バイト一致）：

| タイル (2M 点) | LASzip | **PCC3 `max-1t`** (enc/dec) | **PCC3 `max-8t`** (enc/dec) | **PCC3 `fast-8t`** (enc/dec) | LAZ 比 (`max-1t`) | 復号高速化 |
|---|---:|---:|---:|---:|---:|---:|
| **`AHN4`** (17列+EB) | 71.250 | **46.453** (15.3s / 11.8s) | **47.018** (3.52s / 2.53s) | **48.966** (0.93s / **0.88s**) | **−34.80%** | **13.4×** |
| **`AHN3`** (14列) | 52.427 | **46.651** (13.5s / 10.0s) | **46.592** (2.85s / 2.20s) | **49.124** (0.86s / **0.80s**) | **−11.02%** | **12.5×** |
| **`AHN5`** (14列) | 56.370 | **49.237** (14.4s / 10.4s) | **49.714** (3.10s / 2.47s) | **52.974** (0.90s / **0.87s**) | **−12.65%** | **12.0×** |
| **`workshop`** (10列) | 34.505 | **27.852** (8.81s / 5.94s) | **27.963** (1.87s / 1.34s) | **29.337** (0.61s / **0.59s**) | **−19.28%** | **10.1×** |
| **`red-rocks`** (13列) | 20.857 | **18.404** (6.02s / 4.15s) | **18.525** (1.30s / 0.92s) | 19.097 (0.37s / **0.47s**) | **−11.76%** | **8.7×** |
| **`autzen-2023`** (13列) | 86.496 | **79.134** (11.1s / 11.1s) | **79.121** (2.86s / 2.47s) | 83.118 (1.01s / **0.94s**) | **−8.51%** | **11.8×** |

---

## GPU ハードウェアアクセラレーション（CUDA Tier 1–3 & PCC4 Track C・Tesla T4 実測）

純整数決定性（CPU↔CUDA SHA-256 完全一致）を維持した GPU アクセラレータ群を実装し、`--profile gpu` として統合（論文: [paper/pcc3_gpu.pdf](paper/pcc3_gpu.pdf)・[paper/pcc4.pdf](paper/pcc4.pdf)、詳細: [docs/pcc3_gpu_acceleration.md](docs/pcc3_gpu_acceleration.md)・[docs/pcc4_gpu_orderfree.md](docs/pcc4_gpu_orderfree.md)）。

| 階層 / トラック | 方式 (`cpp/include/pcc3/gpu_*`, `pcc4_sl_cuda.cuh`) | 圧縮率 (bpp) | T4 スループット | 備考 |
|---|---|---:|---|---|
| **Tier 1** | 既存 `v4 fast` のチャンク並列 CUDA 移植 | 18.273–18.458 *(AHN4 幾何)* | 1.12–2.21 M/s *(ワープ発散壁)* | 理論限界の実証 |
| **Tier 2** | 物理因果 DAG 予測＋**128-Lane 11-bit Warp rANS** | **20.014** *(AHN4 幾何)* | **99.0 M/s** (カーネル) / **54.8 M/s** (E2E) | 49.29M AHN4 全17列 `2.69 s` (`−20.2%` vs LAZ)・KITTI `97 Hz` |
| **Tier 3** | **GPU 並列 Order-Free 八分木** (`MW-PNC` + `GPU-IDCM`) | 26.201 *(autzen: **20.564**)* | **214.3 M/s** (カーネル) / **158.8 M/s** (49M) | KITTI `184 Hz` (5.44 ms/f) |
| **PCC4 Track A (GPU)** | 2-Wave **SensorLattice** 128–512 ストリーム rANS | **7.596–7.998** *(KITTI 幾何)* | **72.8–145.0 Hz** (**17.7 M/s**) | ブラインド順序保存・CPU↔CUDA 完全一致 |
| **PCC7 Track C (GPU)** | **GPU Order-Free 刷新** (`OctGPU` + `RgbLodGpuPcc7`: GPU 3D-LZ + ARMA + 純整数 Ridge) | **8.722** *(8iVFB計 `−5.13%`)* / **10.250** *(ScanNet `−27.41%`)* | RGB 復号 **10.0–14.9 M/s** (T4 カーネル) | **7/7 G-PCC 制覇**・7/7 6-way SHA-256 完全一致 |

```bash
# CUDA ビルド（CUDA Toolkit 11.5+ / CUB 同梱環境: pcc3 CLI と pcc3_bench_gpu を同時ビルド）
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON && ninja -C cpp/build pcc3 pcc3_bench_gpu
./cpp/build/pcc3 pack data/raw/ahn4/31HZ1_20.LAZ out.pcc3 --profile gpu --chunk 250000 --stream --verify
./cpp/build/pcc3_bench_gpu data/raw/ahn4/31HZ1_20.LAZ --max 2000000 --t1-chunk 16384 --full --verbose
```

---

## 仕組みの要約（PCC3–PCC6 統合アーキテクチャ）

- **順序破棄モード — PCC6 幾何＆RGB (`geom_octree_pcc4.hpp`, `attr_lod_pcc4.hpp`)**:
  - **幾何 (`OctRG`, `OC6` / `MAGIC_RG=0xCA`)**: 8 フェーズ市松八分木＋48 通り $O_h$ 対称 Steerable オンライン 3D 疎畳み込みに、実空間くりこみ群（**`RG-Flow`**）による Even/Odd 位相別クロススケール重み・KT 表継承を追加（追加ビット 0・追加計算時間 0）。4D 動的系列では `BlockFlow4D`（mode `2u`）による $8\times 8\times 4\,\mathrm{m}$ 非剛体ブロック最適輸送も同一レンジ符号器で純整数復号。
  - **RGB (`LodCheckerboardRgbV4/V5`, `CM_RGB_LOD_P6`/`P5`)**: Morton 3-Wave ハイブリッド LoD＋厳密有界 `YCoCg-R` に、(1) Wave-1 反対パリティ 24-knight 符号付き 3D 重調和フィルタ（`SignedAffineBlend`）、(2) 離散外微分（DEC）ゼロ回転 4-cycle Coons プラケット（密多様体自動ゲート）、(3) 純整数 2×2 正則化正規方程式 `CfL-3D`、(4) `<2 ms` Morton プローブ付き 1-bit MDL `3D-LZ Cap-6` を統合。
  - **100% 後方互換**: 旧 `PCC4`（`OC4` + `CM_RGB_LOD_P4`）・旧 `PCC5`（`OC4` + `CM_RGB_LOD_P5`）・`--profile fast`（`Octree-Mix`, `0xC3`）の全アーカイブを完全復号。
- **回転 LiDAR 順序保存 (`geom_sensor_lattice.hpp`)**: 64ch 回転 LiDAR を校正メタデータなしで自動同定し、2-Wave 偶奇チェッカーボード双方向射影補間＋ダイオード利得校正 2D 強度符号化で順序保存のまま高圧縮。
- **航空 LiDAR 因子分解文脈混合＆光線結合座標復号 (`mixer_coder.hpp`, `geom_rccd.hpp`)**: 残差を「0 判定・符号・桁数・上位仮数・デッドゾーン下位ビット」に分離し `LogisticMixer<6>`＋`SseTable` で符号化。ALS 複数戻りでは $Z\to(X,Y)$、純 `__int128` 2 変数因果平面 RLS・純整数 3-Shear 可逆回転 (`IntRot3`)・2 層 DSM/DTM 空間ハッシュをオンライン選択。
- **アウトオブコア・ストリーミング & 空間 BBox 索引 (`pcc3_container.hpp`, `las.cpp`, `frame.cpp`)**: v4 フッター形式によりチャンク別 3D BBox とオフセットを記録し、大規模 LAS/LAZ の 1 パス並列ストリーミング処理（ピーク RSS < 500 MB）・`pcc3 info`（3.9 ms）・`unpack --bbox` 空間部分復号・誤差上限保証（`--eps`）を提供。

---

## 検証と再現性

- **クロスコンパイラ・クロス ISA・WebAssembly 完全一致**:
  - **4-Way ネイティブ一致 (`python/verify_pcc3_suite.py`)**: GCC 13.3（`x86-64`, `native`）× Clang 18.1（`x86-64`, `native`）全 4 ビルドで SHA-256 完全一致（**22/22 PASS**）
  - **WASM32 (LLVM) ≡ Native x86-64 (GCC)**: `sample_0.ply` / `sample_1.bin` / `sample_2.las` / `loot_10` / `longdress_10` / `scannet_033` の **6/6 SHA-256 完全一致**、および Native・WASM 両環境での旧 **PCC4 / PCC5 後方互換復号 PASS**
  - **CPU ≡ CUDA**: `--profile gpu`（Tier 2 / Track A / Track C）全データセットで SHA-256 完全一致
  - **4D KITTI**: 全 4 解像度 × 16 フレーム（**64/64 EXACT**）・`x86-64 ≡ native` FNV-1a ストリームハッシュ完全一致
  - **スレッド独立性**: `--threads 1 == 4 == 8` で出力 SHA-256 完全一致
- **復号時 `libm` ゼロ**: すべての復号経路は純整数演算のみで、浮動小数点・標準数学ライブラリ・外部学習重みに一切依存しない。

---

## セットアップとビルド

```bash
bash scripts/setup.sh      # 冪等。ビルド依存・Python 環境・サンプルデータを用意する

cd cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build
export LD_LIBRARY_PATH=$HOME/tools/laszip-install/lib:$LD_LIBRARY_PATH

# クロスコンパイラ・クロス ISA 検証用ビルド
cmake -S . -B build_native -G Ninja -DCMAKE_BUILD_TYPE=Release -DPCC_MARCH=native && ninja -C build_native pcc3
cmake -S . -B build_clang  -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ && ninja -C build_clang pcc3

# WebAssembly ビルド（Emscripten 環境）
bash cpp/wasm/build_wasm.sh web/wasm
```

---

## 使い方

```bash
# 最高圧縮（大規模 LAS/LAZ は自動でアウトオブコア・ストリーミング実行・往復自己検証つき）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile max  --chunk 500000 --threads 8 --verify

# 高速プロファイル（省メモリ＆高速往復・完全可逆）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile fast --chunk 250000 --threads 8 --verify

# GPU プロファイル（CPU ビルド／CUDA ビルド間で .pcc3 SHA-256 完全一致）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile gpu  --chunk 250000 --stream --verify

# 順序破棄モード（PCC6: OctRG + DEC Coons-Biharmonic LoD-V5 + 3D-LZ、マルチセット完全可逆）
./cpp/build/pcc3 pack   input.ply output.pcc3 --order-free --verify

# 誤差上限保証モード（例: 全点 3D ユークリッド誤差 <= 8mm、属性は完全可逆）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile max  --chunk 500000 --threads 8 --eps 0.008 --verify

# O(1) 空間索引確認・BBox 部分復号・全点復号（LAS/LAZ/KITTI/PLY）・自動検証スイート
./cpp/build/pcc3 info   output.pcc3 --chunks
./cpp/build/pcc3 unpack output.pcc3 subset.laz --threads 8 --bbox xmin,ymin,zmin,xmax,ymax,zmax
./cpp/build/pcc3 unpack output.pcc3 restored.laz --threads 8
./cpp/build/pcc3 verify input.laz --profile fast --chunk 250000 --threads 8
python3 python/verify_pcc3_suite.py
```

主なオプション

| オプション | 内容 |
|---|---|
| `--profile max\|fast\|gpu` | `max`（既定）: 最高圧縮（PCC3/PCC4/PCC6） / `fast`: 軽量高速版 / `gpu`: CUDA 並列 rANS（CPU↔CUDA SHA-256 完全一致） |
| `--chunk N` | チャンク点数（`0` で単一チャンク、未指定時は大規模点群で自動分割） |
| `--threads T` | 並列スレッド数（出力ビット列は `T` によらず完全一致） |
| `--order-free` | 順序破棄モード（`max`: PCC6 `OctRG`＋`DEC Coons-Biharmonic LoD-V5 + 3D-LZ` / `fast`: `Octree-Mix` / `gpu`: `OctGPU+RgbLodGPU`、マルチセット完全一致） |
| `--eps M` | 3D ユークリッド誤差上限 [m]。属性・VLR/EVLR・ヘッダは完全可逆のまま保持 |
| `--bbox x0,y0,z0,x1,y1,z1` | `unpack` 時にフッターの 3D BBox 索引を使い交差チャンクのみ選択復号・厳密フィルタ |
| `--stream` / `--no-stream` | LAS/LAZ のアウトオブコア・ストリーミング I/O の強制有効化・無効化 |
| `--max N` | 先頭 `N` 点のみ処理（ベンチマーク・検証用） |
| `--verify` | `pack` 直後に復号し全列（または誤差上限＋属性／マルチセット）を照合する |

---

## ディレクトリ

```
cpp/
  include/pcc3/  PCC3–PCC7 本体（geom_octree_pcc4.hpp [OctRG/BlockFlow4D]・attr_lod_pcc4.hpp [LoD-V5 ARMA]・
                 gpu_attr_lod_pcc7.hpp [RgbLodGpuPcc7]・dyn_color_4d.hpp [4D Dynamic Color]・
                 geom_sensor_lattice.hpp・pcc4_ego_motion.hpp・geom_rccd.hpp・mixer_coder.hpp・CUDA GPU 実装）
  include/pcc/   共通 I/O・ストリーミング LAS/LAZ・PLY 書出・Frame・旧 PCC2 対照実装
  src/           CLI (`pcc3`, 対照用 `pccnorm`)・ベンチマーク実装 (`pcc7_bench_dyn4d` 等)
  wasm/          WebAssembly ビルド（pcc4_wasm.cpp・las_wasm.cpp・build_wasm.sh・deploy_gh_pages.sh）
  tests/fixtures/  回帰試験用データ
web/             GitHub Pages ブラウザ版 圧縮・復元＆再現性検証ラボ（index.html・app.js・worker.js・viewer3d.js）
paper/           論文 9 本（coding.pdf・pcc.pdf・order.pdf・pcc3.pdf・pcc3_gpu.pdf・pcc4.pdf・pcc5.pdf・pcc6.pdf・pcc7.pdf）
docs/            詳細検証記録 9 本（pcc3_theory_and_results.md・pcc3_gpu_acceleration.md・pcc4_sensor_lattice.md・
                 pcc4_orderfree_lod.md・pcc4_gpu_orderfree.md・pcc4_4d_dynamic.md・pcc5_nonhuman_paradigms.md・
                 pcc6_non_point_set.md・pcc7_arma_4d_gpu.md）
python/          自動検証スイート（verify_pcc3_suite.py）およびベンチマークスクリプト
scripts/         環境構築（setup.sh）
data/            サンプルデータ（git 管理外）
```

---

## ライセンス

[Apache License 2.0](LICENSE)。同梱・参照している第三者のコードとデータの出典は [NOTICE](NOTICE) にまとめてある。`cpp/include/pcc/nanoflann.hpp` は [nanoflann](https://github.com/jlblancoc/nanoflann)（BSD-2-Clause）。
