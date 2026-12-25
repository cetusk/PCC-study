# PCC-study — 3D 点群の可逆圧縮の研究と符号器 PCC3 の実装

実運用データ（航空 LiDAR・車載 LiDAR・地上型スキャナ・三角測量スキャナ・RGB/法線点群）を対象に、
「どこにビットが使われているか」を実測し、そこから設計した完全可逆・決定論的の点群符号器 **PCC3 v4** と、
研究の成果をまとめた論文 7 本を置いている。

指標の順は、可逆を前提に **サイズ → 速度 → メモリ**。

> **ブラウザ版 圧縮・復元＆再現性検証ラボ（GitHub Pages / WebAssembly）**: [https://cetusk.github.io/PCC-study/](https://cetusk.github.io/PCC-study/) — 実際の C++17 `PCC3`/`PCC4` コーデックを WebAssembly にコンパイルし、`.ply` / KITTI `.bin` / 非圧縮 `.las` / `.pcc3` のローカル圧縮・復元・3D プレビュー・SHA-256 ビット完全一致照合（WASM32 == x86-64 == CUDA）をブラウザ内で完結して検証できます。

---

## 論文（時系列順）

| 時期 | 論文 | 内容 |
|---|---|---|
| 2026-09 | [Lossless Coding of Airborne LiDAR Attributes in a Geometry-Derived Order](paper/coding.pdf) | 容器が幾何を先に復号する性質を使い、座標だけで決まる順序と予測子を副情報なしで使う |
| 2026-09 | [A Representation Normalization Layer for Point Cloud Compression](paper/pcc.pdf) | 符号化の前段に置く可逆写像の族と、恒等写像を含む実測選択による非劣化保証（自前容器 PCC2 を含む） |
| 2026-09 | [Input Order Is an Uncontrolled Variable in Lossless Point Cloud Compression Benchmarks](paper/order.pdf) | 点の並びが可逆符号器の比較を左右することを、8 通りの順序・4 符号器・17 ファイルの 41 ブロック（計 324 行）で示す |
| 2026-12 | [Ray-Coupled Context Mixing and Physical-DAG Streaming for Bit-Exact Point Cloud Compression](paper/pcc3.pdf) | **PCC3 v4**: 純整数固定小数点ロジスティック文脈混合・光線結合条件付き座標復号（RCCD-MoE）・2 変数因果平面 RLS・アウトオブコアストリーミング＆3D BBox 空間索引・順序破棄（`--order-free`）・決定性マルチコア並列・高速プロファイル・誤差上限保証（`--eps`）の理論と全実測 |
| 2026-12 | [Breaking the Serial Entropy Wall: Pure-Integer Deterministic GPU Acceleration for Point Cloud Compression](paper/pcc3_gpu.pdf) | **PCC3 GPU（Tier 1–3）**: 直列レンジ符号のワープ発散壁の実証（Tier 1）・物理因果 DAG レジスタ予測＋128 レーン 11-bit Warp-Interleaved rANS と CLI 統合（`--profile gpu`, CPU↔CUDA SHA-256 完全一致, Tier 2）・100% GPU 並列 Order-Free 八分木（`MW-PNC`＋`GPU-IDCM`, Tier 3）の理論証明と Tesla T4 全実測 |
| 2026-12 | [PCC6: Beyond Point-Set Representations --- Six Mathematical Paradigms for Pure-Integer Deterministic Lossless Point Cloud Compression](paper/pcc6.pdf) | **PCC6 独立論文（全 6 頁）**: 「点群＝点の集合」という前提を離れ 6 つの非・点群数学パラダイムを C++17 実符号化で全検証。(1) **実空間くりこみ群（`RG-Flow`, `OC6`）**で追加計算コストゼロのまま 10/10 幾何全勝（8iVFB 幾何 **`0.6272 bpp`**［容器込み `0.6274`］で CVPR'25 ニューラル `RENO` `0.630` を外部重みゼロで突破、KITTI 1cm **`−0.1232 bpp`**）、(2) **測度論・非剛体ブロック最適輸送（`BlockOT-4D`）**＋`RG-Flow` で 4D KITTI 全 4 解像度（10cm `−8.62%` / 5cm `−8.63%` / 2cm `−3.84%` / 1cm `9.7985 bpp` = **`−0.80%`**）を **G-PCC v23 に 4/4 完全制覇**（64/64 完全一致・`x86-64≡native`）、(3) **離散外微分（DEC）ゼロ回転 Coons プラケット（`CM_RGB_LOD_P6`）**で 8iVFB 合計 **`8.149 bpp`（`−11.36%`）**・`dancer` **`6.608 bpp`（`−21.14%`）**・`ScanNet` **`8.031 bpp`（`−43.12%`）**・`SensatUrban` **`14.008 bpp`（`−9.22%`）**、`6/6 WASM32≡x86-64` SHA-256 一致＋旧 PCC4/PCC5 完全後方互換。デジタル位相幾何（99%飽和）・2D Monge パッチアトラス（敗北）・大域平面/$d_H$（冗長）・45°非架橋測地線色差逆転の正直な解析も完全収録 |
| 2026-12 | [PCC5: Breaking Human-Intuitive Priors in Pure-Integer Deterministic Lossless Point Cloud Compression](paper/pcc5.pdf) | **PCC5 独立論文（全 7 頁）**: 非負凸包補間（$w_j \ge 0$）と連続場残差前提を打破する符号付き 24-knight 3D 重調和フィルタ（`SignedAffineBlend<6>` がゼロから理論値 $-1/4$ を自律学習しノイズ雲では正符号へ自動反転）・純整数 2×2 `CfL-3D`・`<2 ms` Morton プローブ付き 1-bit MDL `3D-LZ Cap-6` 辞書（`CM_RGB_LOD_P5`）を提案。8iVFB **`8.165 bpp`（G-PCC 比 `−11.18%`）**・Owlii `dancer` **`6.616 bpp`（`−21.04%`）**・`ScanNet` **`8.042 bpp`（`−43.05%`・RGB `−55.30%`）**・`SensatUrban` **`14.013 bpp`（`−9.18%`）**、`6/6 WASM32≡x86-64` SHA-256 完全一致。Macro-SDF 幾何・非局所 3D-IBC 位相エイリアシング・4 棄却仮説の完全解剖も収録 |
| 2026-12 | [PCC4: Breaking the Sensor, Neural, GPU, and Temporal Walls in Pure-Integer Deterministic Lossless Point Cloud Compression](paper/pcc4.pdf) | **PCC4 統合論文（Tracks A–D）**: 外部学習重みゼロ・復号時 `libm` ゼロ・CPU↔CUDA SHA-256 完全一致のまま 4 つの壁を突破 — Track A（`SensorLattice` ブラインド順序保存 KITTI `−26.44%` / T4 `145 Hz`）・Track B（`OctV6+LoD-V3` 8iVFB 幾何 `0.6367 bpp` / 公式 G-PCC 7/7 勝利）・Track C（`OctGPU+RgbLodGPU` 双方向 T4 符号化 `14.1–21.4×` & 復号 `12.6–13.2M pts/s`）・Track D（`Oct4D` 動的 4D KITTI `−6.42%/−6.43%` ＆ ローリングシャッター飽和限界の物理的解明） |

---

## 主な結果（PCC3 v4、2026-12-23）

すべての数値は **点の次元・ExtraBytes・VLR・EVLR・ヘッダまで完全保存したうえでの実測値** である（8 vCPU / 50 GB RAM / GCC 13.3 & Clang 18.1 / `-O3 -march=x86-64 -fwrapv -ffp-contract=off`、GPU・外部学習重みなし）。詳細および負の結果の記録は [paper/pcc3.pdf](paper/pcc3.pdf)・[docs/pcc3_theory_and_results.md](docs/pcc3_theory_and_results.md) を参照。

### フル 4,929 万点 AHN4 タイル（`439.74 MB` LAZ = `71.369 bpp`）— アウトオブコア＆空間部分復号

真のアウトオブコア・ストリーミング I/O（`LasChunkReader` / `LasChunkWriter`）により、全 49,292,437 点の往復検証を **ピーク RSS 411–478 MB（従来比 21–25× 削減）** で完走。

| モード | サイズ | bpp | 元 LAZ 比 | 符号化 / 復号 | ピーク RSS | 検証 |
|---|---:|---:|---:|---:|---:|---|
| **v4 `max-8t`（完全可逆, `chunk=500k`）** | **286.28 MB** | **46.463** | **−34.90% (−153.5 MB)** | 221.5s / 161.9s | **477.9 MB** (`pack+verify`) / **353.6 MB** (`unpack`) | `verified OK` |
| **v4 `fast-8t`（完全可逆, `chunk=250k`）** | **303.26 MB** | **49.217** | **−31.04% (−136.5 MB)** | **99.7s / 68.8s** | **410.9 MB** (`pack+verify`) / **343.6 MB** (`unpack`) | `verified OK` |
| `max-8t --eps 0.004..0.032` (4–32mm, 属性可逆) | 253.2–**219.2 MB** | 41.09–**35.57** | −42.4%〜**−50.2%** | 70.4–64.9s | — | `verified OK` |
| **`pcc3 info`（フッター BBox 索引読込）** | — | — | — | **3.9 ms** | < 10 MB | チャンク復号ゼロ |
| **`pcc3 unpack --bbox`（50×50m 空間抽出）** | 107,698 点 | — | — | **15.37s** (**10.5× 高速**) | **353.3 MB** | 11/99 チャンクのみ復号 |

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

### 車載 LiDAR・地上型 TLS・RGB/法線点群（順序保存 & `--order-free`）

- **車載 LiDAR（KITTI `drive_0001`, 108 frame / 13,178,862 点）— PCC4-SensorLattice（2026-12 ブレイクスルー）**:
  - 100% ブラインド・工場校正メタデータゼロ・**点の入力順 100% 保存**・復号時 `libm` ゼロの **2-Wave 偶奇チェッカーボード双方向射影補間＋ゼロゲート・ダイオード利得校正 2D 強度符号化** を `pcc3` に統合（詳細: [docs/pcc4_sensor_lattice.md](docs/pcc4_sensor_lattice.md)）。
  - **`--profile max`**: 幾何 **`6.899 bpp`**（18.0 Hz CPU 1c）・強度 **`4.380 bpp`**・フル `.bin` **`11.279 bpp`**（**11.35× 可逆圧縮**、従来 PCC3 v4 `19.230 bpp` 比 **−41.35%**、生 `.bin` SHA-256 完全一致）。
  - **MPEG G-PCC `tmc13 v23.0-rc2`（64ch 校正済み・順序破棄 `PredGeom+Angular` = 幾何 `10.600` / 合計 `15.333 bpp`）** に対し、ブラインド・順序保存のまま **幾何 −34.92%（3.1× 高速復号）・合計 −26.44%（3.0× 高速復号）** で圧勝。
  - **`--profile gpu`（2-Wave 128–512 ストリーム rANS）**: 幾何 **`7.596 bpp`**（128 st, CPU 1c **110.8 Hz** / T4 **72.8 Hz**）〜 **`7.998 bpp`**（512 st, T4 **145.0 Hz / 17.7 Mpts/s**）、CPU ビルドと CUDA ビルドで `.pcc3` アーカイブ SHA-256・クロス復号生 `.bin` SHA-256 完全一致。
- **地上型 TLS（Würzburg RIEGL VZ-400 `lecturehall`, 200 万点）**: 2 変数因果平面 RLS により単一チャンク **`42.619 bpp`**（ピーク RAM 200 MB）、8 チャンク並列 (`250k`, 8t) でも **`45.516 bpp`**（復号 `2.31s`）。
- **RGB＋強度付き公開 LiDAR（Zenodo）**: `flexigrobots_l1.laz`（2M 点・RGB+Int）**`57.448 bpp`**（LAZ 比 `−6.51%`）、`tava.laz`（2M 点・RGB+Int+NIR）**`79.408 bpp`**（LAZ 比 `−7.09%`）。
- **PCC6 非・点群 6 数学パラダイム統合（`--order-free`, `OctRG` + `CM_RGB_LOD_P6` + `BlockFlow4D`）**: 6 つの非・点群数学レンズ（デジタル位相幾何・2D Monge 多様体アトラス・離散外微分 DEC・実空間くりこみ群 RG・大域有理平面/$d_H$・測度論 4D 非剛体最適輸送）を全件 C++17 実符号化検証し、直交利得を出した 3 大ブレイクスルーを旧 PCC4/PCC5 完全後方互換で統合。(1) **`RG-Flow`（`OC6`, `MAGIC_RG=0xCA`）**: 八分木スケール間で $O_h$ 3D 疎畳み込みカーネル＆KT 表を Even/Odd 位相別に継承し、ヘッダ 0 bit・追加時間 0 ms で **10/10 幾何全勝**（8iVFB 幾何 **`0.6272 bpp`** で CVPR'25 ニューラル `RENO` `0.630` を突破、KITTI 1cm **`−0.1232 bpp`**）。(2) **`BlockOT-4D`（`encode_set_4d` mode `2u`）**: 4D LiDAR を $8\times 8\times 4\,\mathrm{m}$ ブロック単位の非剛体測度輸送として純整数符号化し、`RG-Flow` との合体で **4D KITTI 10cm/5cm/2cm/1cm を G-PCC v23 に 4/4 完全制覇**（10cm `3.5553` `−8.62%` / 5cm `4.6877` `−8.63%` / 2cm `7.1095` `−3.84%` / 1cm `9.7985` **`−0.80%`**, 64/64 完全一致・`x86-64≡native`）。(3) **DEC ゼロ回転 4-cycle Coons プラケット（`CM_RGB_LOD_P6`）**: 密多様体で 7/7 静止点群すべて PCC5 超え（8iVFB **`8.149 bpp` / `−11.36%`**・`dancer` **`6.608 bpp` / `−21.14%`**・`ScanNet` **`8.031 bpp` / `−43.12%`**・`SensatUrban` **`14.008 bpp` / `−9.22%`**、`6/6 WASM32≡x86-64` SHA-256 完全一致）。詳細は [paper/pcc6.pdf](paper/pcc6.pdf)。
- **PCC5 非人間パラダイム RGB ブレイクスルー（`--order-free`, `LodCheckerboardRgbV4` / `CM_RGB_LOD_P5`, PR #13）**: 既存コーデック（G-PCC / RAHT / PCC4 `LoD-V3`）の「非負凸包補間（$w_j \ge 0$）」と「連続場残差前提」を打ち破り、(1) Wave-1 反対パリティ 24-knight 外輪を用いる**符号付き負重み 3D 重調和フィルタ（$\Delta^2 f = 0$, `SignedAffineBlend<6>`）**、(2) 純整数 2×2 正則化正規方程式による精密 `CfL-3D` `(Y, Cg)→Co`、(3) 1-bit MDL ゲート付き **3D-LZ 完全近傍コピー辞書（`Cap-6`）**を完全純整数・ゼロ重み・後方互換（旧 `CM_RGB_LOD_P4` 復号維持）で統合。8iVFB v2 4 雲平均合計 **`8.165 bpp`**（公式 G-PCC 比 **`−11.18%`**・PCC4 比 **`−0.174 bpp`**）、Owlii 11-bit `dancer`（XYZ+RGB CTC）合計 **`6.616 bpp`**（G-PCC 比 **`−21.04%`**・PCC4 比 `−0.732 bpp`）、`ScanNet` 合計 **`8.042 bpp`**（G-PCC 比 **`−43.05%`**・RGB **`4.715 bpp` = G-PCC 比 `−55.30%`**）、`SensatUrban` **`14.013 bpp`**（G-PCC 比 **`−9.18%`**）。`7/7` 完全一致・`x86-64 == native == WASM32` SHA-256 完全一致。Macro-SDF 幾何・非局所 3D-IBC 位相エイリアシング等の否定的検証結果も含め [docs/pcc5_nonhuman_paradigms.md](docs/pcc5_nonhuman_paradigms.md) に全記録。
- **順序破棄モード（`--order-free`, PCC4 Track B: `OctreeCheckerboardV6`＋`LodCheckerboardRgbV3`）**: 48 通り $O_h$ 対称 Steerable オンライン 3D 疎畳み込み＋8 フェーズ市松八分木（`geom_octree_pcc4.hpp`）と 3-Wave ハイブリッド LoD 市松 RGB 符号器（`attr_lod_pcc4.hpp`）により、**外部学習重みゼロ・GPU 不要・復号 `libm` ゼロ**のまま公式 MPEG G-PCC (`tmc13 v23.0-rc2` CTC Lossless) を **7/7 全データセットで撃破**：8iVFB v2 4 雲平均 **幾何 `0.6367 bpp`（G-PCC 比 `−15.80%`、CVPR'22 `SparsePCGC` 超え・CVPR'25 `RENO` 並び）／合計 `8.3360 bpp`（G-PCC 比 `−9.33%`・旧 PCC3 比 `−24.43%`）**、Owlii 11-bit `dancer`（2.59M 点）**幾何 `−22.62%`・RGB `−11.51%`・合計 `−12.36%`**、`ScanNet` 合計 **`−13.08%`**、`SensatUrban` 合計 **`−8.81%`**（詳細: [docs/pcc4_orderfree_lod.md](docs/pcc4_orderfree_lod.md)）。`posidonia.laz` でも順序保存 `78.78 bpp` → **`62.64 bpp`（`−20.5%`）**、`--profile fast` で従来の高速 `Octree-Mix` も利用可能。
- **GPU 並列順序破棄モード（`--order-free --profile gpu`, PCC4 Track C: `OctGPU`＋`RgbLodGPU`）**: 8 フェーズ市松八分木＋厳密 $S_3$ 20 クラス×`24×__dp4a` 純整数疎畳み込み＋永続 256 ストリーム 11-bit rANS（`gpu_octree_pcc4.hpp`）と、ハッシュレス Morton 二分探索マルチスケール LoD＋5-Wave 市松＋`CfL-3D` RGB（`gpu_attr_lod_pcc4.hpp`）を CUDA `sm_75+`（`gpu_pcc4_cuda.cuh`）で実装。**外部学習重みゼロ・純整数決定性（CPU↔CUDA `.pcc3` SHA-256 完全一致）・100% GPU 並列**のまま公式 MPEG G-PCC `tmc13 v23.0-rc2` CTC（`PredT`）を **6/7 データセットで撃破**：8iVFB v2 4 雲平均 **`9.0081 bpp`**（G-PCC `PredT` 比 **`−2.02%`** / `RAHT` 比 **`−7.87%`** / 旧 PCC3 比 **`−18.34%`**、Tesla T4 幾何＋RGB 合計復号 **`80.5 ms` / `11.0 M pts/s`**）、Owlii 11-bit `dancer`（2.59M 点）**`7.9051 bpp`**（G-PCC 比 **`−5.66%`**、幾何 `−8.21%`・RGB `−5.45%`、T4 合計復号 **`203.7 ms` / `12.7 M pts/s`**、全 7 データセット `CPU == GPU EXACT`、詳細: [docs/pcc4_gpu_orderfree.md](docs/pcc4_gpu_orderfree.md)）。双方向 CUDA 符号化（PR #9）では転置ゼロアトミック純整数 Diagonal-Newton 学習により Tesla T4 符号化を **14.1–21.4× 高速化（`0.95–1.59 s`、`7/7 CPU == CUDA EXACT`）**。
- **動的 4D 点群フレーム間圧縮（PCC4 Track D: `PCC4-Oct4D`, PR #10）**: 外部オドメトリ・学習重みゼロのブラインド 6-DoF ICP＋Horn 四元数（36 B 純整数 Q16 変換）と非立方体マルチスケール参照ピラミッド＋因果移動体ゲートにより、動的 4D KITTI `drive_0001`（16f, GOP=16, 一致ユニークボクセル検証 `16/16 EXACT`）で公式 MPEG G-PCC `v23` Octree-Planar を **`10 cm` `−6.42%`・`5 cm` `−6.43%`・`2 cm` `−1.50%`** 上回り、ローリングシャッター LiDAR のセンサー格子空間における時間予測飽和限界（`1.8 cm` vs `5.8 cm`）も実証（詳細: [docs/pcc4_4d_dynamic.md](docs/pcc4_4d_dynamic.md)）。

---

## 仕組みの要約（PCC3 v4）

- **因子分解コンテキスト混合 (`mixer_coder.hpp`)**: 残差を「0 判定・符号・桁数 $k$・上位仮数部・デッドゾーン下位ビット」に分離し、純整数固定小数点の 6 入力 `LogisticMixer<6>`＋`SseTable`（`--profile max`）または軽量線形ブレンド（`--profile fast`）で符号化する。
- **光線結合条件付き座標復号＋2 変数平面 RLS (`geom_rccd.hpp`)**: ALS 複数戻りでは $Z \to (X, Y)$、回転 LiDAR では支配水平軸 $v_0 \to v_1 \to Z$ を予測。純 `__int128` 2 変数因果平面 RLS・純整数 3-Shear 可逆回転 (`IntRot3`)・軸別差分 GCD・2 層 DSM/DTM 空間ハッシュを対数ビットコスト EMA でオンライン選択する。
- **順序破棄モード (`geom_octree_pcc4.hpp`, `attr_lod_pcc4.hpp`, `geom_octree_mix.hpp`)**: `--order-free`（既定 `max` プロファイル）では 8 フェーズ市松八分木＋$O_h$ 対称 Steerable オンライン 3D 疎畳み込み（`PCC4-OctV6`）で幾何を符号化し、8-bit RGB 属性は Morton 3-Wave ハイブリッド LoD＋厳密有界 `Y→Cg→Co`＋Q4 多エキスパート LMS＋`CfL-3D`（`PCC4-LoD-V3`）で圧縮する（`--profile fast` は高速 `Octree-Mix`、旧 `0xC3` ストリームも完全後方互換復号）。
- **アウトオブコア・ストリーミング & 空間 BBox 索引 (`pcc3_container.hpp`, `las.cpp`, `frame.cpp`)**: v4 フッター形式により、チャンクごとの厳密 3D BBox とファイルオフセットを記録。大規模 LAS/LAZ の 1 パス並列ストリーミング圧縮・復号・検証（ピーク RSS < 500 MB）、`pcc3 info`（3.9 ms）、`unpack --bbox` 空間部分復号、`.ply` バイナリ出力、誤差上限保証（`--eps`）を一貫して提供する。

---

## 検証と再現性

- **自動検証スイート** `python/verify_pcc3_suite.py`:
  - **4-Way クロスコンパイラ＆ISA 独立性**: GCC 13.3（`x86-64`, `native`）× Clang 18.1（`x86-64`, `native`）の全 4 ビルドで SHA-256 完全一致（**22/22 PASS**）
  - **スレッド独立性（ストリーミング）**: `--threads 1 == 4 == 8` の出力 SHA-256 完全一致（`max`・`fast` とも **PASS**）
  - **空間 BBox 部分復号・`--order-free`・PLY・LAS/EVLR・KITTI `.bin`・`--eps`**: **ALL PASS**
- **復号時 `libm` ゼロ**: 復号経路は純整数演算のみで、浮動小数点や標準数学ライブラリに依存しない。既定の命令セットは `x86-64`。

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
```

---

## 使い方

```bash
# 最高圧縮（大規模 LAS/LAZ は自動でアウトオブコア・ストリーミング実行・往復自己検証つき）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile max  --chunk 500000 --threads 8 --verify

# 高速プロファイル（省メモリ＆高速往復・完全可逆）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile fast --chunk 250000 --threads 8 --verify

# GPU プロファイル（Tier 2 Warp-rANS: CPU ビルド／CUDA ビルド間で .pcc3 SHA-256 完全一致）
./cpp/build/pcc3 pack   input.laz output.pcc3 --profile gpu  --chunk 250000 --stream --verify

# 順序破棄モード（RGB/法線など時間属性のない空間点群に最適・マルチセット完全可逆）
./cpp/build/pcc3 pack   input.laz output.pcc3 --order-free --verify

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
| `--profile max\|fast\|gpu` | `max`（既定）: ロジスティック文脈混合＋SSE による最高圧縮 / `fast`: 軽量ブレンド高速版 / `gpu`: Tier 2 128-Lane 11-bit Warp-rANS（CPU/CUDA 間で SHA-256 完全一致） |
| `--chunk N` | チャンク点数（`0` で単一チャンク、未指定時は大規模点群で自動分割） |
| `--threads T` | 並列スレッド数（出力ビット列は `T` によらず完全一致） |
| `--order-free` | 順序破棄モード（`Octree-Mix` 幾何＋Morton 順属性、全点＋全属性マルチセット完全一致） |
| `--eps M` | 3D ユークリッド誤差上限 [m]。属性・VLR/EVLR・ヘッダは完全可逆のまま保持 |
| `--bbox x0,y0,z0,x1,y1,z1` | `unpack` 時にフッターの 3D BBox 索引を使い交差チャンクのみ選択復号・厳密フィルタ |
| `--stream` / `--no-stream` | LAS/LAZ のアウトオブコア・ストリーミング I/O の強制有効化・無効化 |
| `--max N` | 先頭 `N` 点のみ処理（ベンチマーク・検証用） |
| `--verify` | `pack` 直後に復号し全列（または誤差上限＋属性／マルチセット）を照合する |

---

## GPU ハードウェアアクセラレーション（CUDA Tier 1–3・Tesla T4 実測）

純整数決定性（CPU↔GPU ビット完全一致）を維持した 3 段階 CUDA アクセラレータを実装・検証し、Tier 2 を `pcc3 --profile gpu` として正式統合した（論文: [paper/pcc3_gpu.pdf](paper/pcc3_gpu.pdf)、詳細実測: [docs/pcc3_gpu_acceleration.md](docs/pcc3_gpu_acceleration.md)）。

| 階層 | 方式 (`cpp/include/pcc3/gpu_*`) | 2M AHN4 幾何 bpp | T4 復号 (カーネル / E2E) | 49.29M AHN4 復号 (全 17 列) | KITTI 108f 復号 |
|---|---|---:|---|---|---|
| **Tier 1** | 既存 `v4 fast` のチャンク並列 CUDA 移植 | 18.273–18.458 | 1.12–2.21 M/s *(ワープ発散壁)* | — | — |
| **Tier 2** | 物理因果 DAG 予測＋**128-Lane 11-bit Warp rANS** | **20.014** (`cpu==gpu=EXACT`) | **99.0 M/s** (20.2 ms) / 54.8 M/s | **1.22 s** (40.3 M/s) / 2.69 s (`−20.2%` vs LAZ) | **104 Hz** (幾何) / **97 Hz** (全列) |
| **Tier 3** | **GPU 並列 Order-Free 八分木** (`MW-PNC` + `GPU-IDCM`) | 26.201 *(autzen: **20.564**)* | **214.3 M/s** (9.3 ms) / 82.6 M/s | **0.31 s** (**158.8 M/s**, 幾何) | **184 Hz** (5.44 ms/f) |
| **PCC4 Track C** | **GPU 並列 Order-Free 幾何＋RGB** (`OctGPU` `24×__dp4a` + `RgbLodGPU` 256-st rANS) | **0.58–0.86** *(8i/Owlii 幾何)* / **6.83–11.86** *(計)* | **21–26 M/s** (幾何) / **19–25 M/s** (RGB) / **10–13 M/s** (計) | 8iVFB **`80.5 ms`** (`−2.0%` vs G-PCC) / Owlii **`203.7 ms`** (`−5.7%` vs G-PCC) | CPU↔CUDA SHA-256 完全一致 |

```bash
# CUDA ビルド（CUDA Toolkit 11.5+ / CUB 同梱環境: pcc3 CLI と pcc3_bench_gpu を同時ビルド）
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON && ninja -C cpp/build pcc3 pcc3_bench_gpu
./cpp/build/pcc3 pack data/raw/ahn4/31HZ1_20.LAZ out.pcc3 --profile gpu --chunk 250000 --stream --verify
./cpp/build/pcc3_bench_gpu data/raw/ahn4/31HZ1_20.LAZ --max 2000000 --t1-chunk 16384 --full --verbose
```

---

## ディレクトリ

```
cpp/
  include/pcc3/  PCC3 v4 本体＋CUDA GPU 3 階層（gpu_rans・gpu_tier1_chunk・gpu_tier2_*・gpu_tier3_octree）
  include/pcc/   共通 I/O・ストリーミング LAS/LAZ・PLY 書出・Frame・旧 PCC2 対照実装
  src/           CLI (`pcc3`, 対照用 `pccnorm`)・ベンチマーク実装
  tests/fixtures/  回帰試験用データ
paper/           論文 5 本（coding.pdf・pcc.pdf・order.pdf・pcc3.pdf・pcc3_gpu.pdf）
docs/            詳細検証記録（pcc3_theory_and_results.md・pcc3_gpu_acceleration.md・pcc4_sensor_lattice.md・pcc4_orderfree_lod.md・pcc4_gpu_orderfree.md）
python/          自動検証スイート（verify_pcc3_suite.py）およびベンチマークスクリプト
scripts/         環境構築（setup.sh）
data/            サンプルデータ（git 管理外）
```

---

## ライセンス

[Apache License 2.0](LICENSE)。同梱・参照している第三者のコードとデータの出典は [NOTICE](NOTICE) にまとめてある。`cpp/include/pcc/nanoflann.hpp` は [nanoflann](https://github.com/jlblancoc/nanoflann)（BSD-2-Clause）。
