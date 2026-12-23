# PCC4-SensorLattice: Blind Hardware-Lattice Inversion & 2-Wave Checkerboard Coding for Rotating LiDAR

## 1. 動機と第一原理（First-Principles Formulation）

従来の回転型 LiDAR 点群圧縮は、以下の二つの極端に分かれていた：

1. **汎用 3D/順序保存方式（LASzip・PCC3 RCCD・MPEG G-PCC Octree/PredGeom）**: センサ固有の放射構造を無視するか、あるいは G-PCC Angular モードのように **工場出荷時のレーザ角度・Z オフセット校正テーブルを外部メタデータとして事前供給** する必要があり、しかも **点の入力順を破棄** する。
2. **深層学習ベース SOTA（RENO 2025・OctFormer 2025・SPEM 2026 等）**: 1,000 万〜数千万パラメータの外部学習重みと GPU 推論を要し、復号速度は 0.4–2 Hz 程度、クロスプラットフォーム決定性や新規センサへのゼロショット汎化に課題がある。

**PCC4-SensorLattice** は、「回転 LiDAR 点群は 3 次元空間のランダム集合ではなく、**有限本のレーザダイオード（リング $b \in [0, R)$）× 離散エンコーダ刻み（方位角ティック $m \in [0, N_{\text{tick}})$）× 離散距離量子化 $q_r$** から決定論的に生成された 2 次元物理格子の 3D 射影である」という第一原理から出発する。

以下の 5 つの設計柱をすべて **外部重みゼロ・工場校正メタデータゼロ（100% ブラインド）・点の入力順 100% 保存・復号時 `libm` ゼロ（純整数決定論）** で統合した：

1. **完全ブラインド・ハードウェア格子逆同定 (`calibrate`)**: 入力整数座標 $(X, Y, Z)$ のみから、リング数 $R$・回転方向 `dir`・方位角ティック数 $N_{\text{tick}}$・距離量子化刻み $q_r$・リング別仰角 $\theta_b$・垂直オフセット $c_b$・水平接線パララックス $h_b$ をオンラインで自動推定する。非回転点群（航空 LiDAR・ランダム点群・平面グリッド）は厳密な幾何適合度チェックにより 0% 誤発動で拒否し、既存の PCC3 経路へ自動フォールバックする。
2. **純整数 Q30 CORDIC 順射影（Zero-`libm` 決定性）**: 復号器では浮動小数点三角関数を一切使用せず、固定小数点 Q30 CORDIC (`CordicQ30`) により $(\text{ring } b, \text{tick } m, \text{range } r) \mapsto (\hat{X}, \hat{Y}, \hat{Z})$ を計算し、格子丸め残差（snap 残差 $\delta_x, \delta_y, \delta_z$）のみを符号化する。これにより GCC / Clang、`-march=x86-64` / `-march=native`、および CPU / CUDA GPU 間で **完全ビット一致** を保証する。
3. **2-Wave 偶奇チェッカーボード双方向射影補間 (`SensorLatticeCheckerboardCodec`)**:
   - 従来の $0 \to R-1$ 逐次走査ではなく、**Wave 0（偶数リング）** を先に復号し、**Wave 1（奇数リング）** を上下の既知偶数リング $(b-1, b+1)$ から **純整数・双方向射影逆距離補間** で挟み込み予測する：
     $$R_{\text{interp}} = \frac{1024\, r_U\, r_D}{(1024 - \alpha)\, r_D + \alpha\, r_U}$$
   - 同一平面上では逆距離 $1/r$ が仰角 $\tan\theta$ に対して線形になる射影幾何の性質により、2 リング外挿に比べてノイズ分散を約 10 倍削減（奇数リングで −0.83 bit、上側壁予測比 −1.64 bit）し、物体の「上端・下端」双方のエッジに対応できる。復号結果は元配列のリング先頭位置 `Xout[rs[b]..]` へ直接書き込むため、**点の入力順は 100% 保存** される。
   - さらにエッジ検知時のみ発動する **Pre-Octave 4-Layer Palette**（直前同リング・上リング・下リング・平面/双方向補間の 4 候補を桁数 $k$ の前に選択）と正規化 `Mix4W` ロジスティック混合を組み合わせ、距離ストリームを極限まで圧縮する。
4. **ゼロゲート二峰性＋ダイオード利得校正・有界領域 2D 強度符号器 (`SensorGridAttrCheckerboardCodec`)**:
   - 実車載 LiDAR の反射強度には約 10% のゼロ欠落（特定リングでは最大 56%）とリング間のレーザダイオード利得差（例：Ring 50 非ゼロ平均 32.0 vs Ring 51 8.2）が存在する。
   - **ゼロゲート二峰性モデル**（ゼロ欠落に汚染されない `last_nz` 追跡）＋ **因果オンライン・リング別ダイオード利得校正** ＋ **Magnitude-First 有界領域 0-bit 強制符号化**（値域 `[v_lo, v_hi]` の境界付近で符号ビットと余分な桁を 0 bit 化）＋ **パララックス補正済み 2D 方位スロット上の双方向チェッカーボード予測** により、反射強度を **4.380 bpp** まで圧縮（MPEG G-PCC `PredT` `4.733 bpp` を −7.5% 上回る）。
5. **GPU 並列 2-Wave 128–512 ストリーム rANS (`slgpu::SensorLatticeGpuCodec` / `pcc4_sl_cuda.cuh`)**:
   - チェッカーボードの Wave 0 / Wave 1 は同一 Wave 内の全リング・全方位セグメントが互いに独立であるため、11-bit 静的 CDF rANS とゼロ 128-bit 除算カーネルで GPU 並列復号できる。CPU 実装と CUDA カーネルは **全 108 フレームでビット完全一致**。

---

## 2. ベンチマーク結果（完全可逆・実測）

### 2.1 KITTI `drive_0001` 全 108 フレーム（13,178,862 点, 1 mm 整数格子）

すべての `PCC4` モードは **100% ブラインド・入力順 100% 保存・復号時 `libm` ゼロ・108/108 `rt=OK`**。

| 符号器 / モード | 順序保存 | 工場校正 | 幾何 (bpp) | 強度 (bpp) | 合計 `.bin` (bpp) | 対 Raw 128bpp | 復号速度 | 備考 |
|---|:---:|:---:|---:|---:|---:|---:|---:|---|
| Raw KITTI `.bin` (`float32 × 4`) | Yes | — | 96.000 | 32.000 | 128.000 | 1.00× | — | 非圧縮 |
| **MPEG G-PCC `tmc13 v23.0` Octree CTC** | No | No | 20.942 | — | — | — | 4.6 Hz (CPU 1c) | 11 frame 公式 CTC |
| **MPEG G-PCC `tmc13 v23.0` PredGeom** | No | No | 19.622 | — | — | — | 5.3 Hz (CPU 1c) | 11 frame Morton |
| **PCC3 v4 (`RCCD-MoE` + Spatial Attr)** | **Yes** | **No** | 14.470 | 4.760 | 19.230 | 6.66× | 6.0 Hz (CPU 1c) | 108 frame 従来自社版 |
| **MPEG G-PCC `tmc13 v23.0` Octree+Angular** | No | **Yes (64ch)** | 14.186 | — | — | — | 4.4 Hz (CPU 1c) | 校正済み `-c_b` 最適符号 |
| **MPEG G-PCC `tmc13 v23.0` PredGeom+Angular** | No | **Yes (64ch)** | 10.600 | 4.733 (`PredT`) | 15.333 | 8.35× | 5.8 / 4.1 Hz (CPU 1c) | 公式 CTC 最強可逆設定 |
| *(参考)* **SPEM (arXiv:2611.16212, 2026)** | No | No (13.9M重み) | *8.576* (Ford 1mm) | — | — | — | ~0.4 Hz (GPU) | 学習済 NN・別データセット |
| **`PCC4-SensorLattice-GPU` (8 seg, 512 st)** | **Yes** | **No** | **7.998** | — | — | — | **145.0 Hz** (T4 kernel) / **131.2 Hz** (E2E) | `17.7 Mpts/s`, CPU==GPU |
| **`PCC4-SensorLattice-GPU` (2 seg, 128 st)** | **Yes** | **No** | **7.596** | 5.152 | **12.748** | **10.04×** | **110.8 Hz** (CPU 1c geom) / **72.8 Hz** (T4) | `--profile gpu`, CPU==GPU |
| **`PCC4-Checkerboard FAST`** | **Yes** | **No** | **6.938** | **4.380** | **11.318** | **11.31×** | **24.4 Hz** (CPU 1c geom) | `--profile fast` |
| **`PCC4-Checkerboard MAX`** | **Yes** | **No** | **6.899** | **4.380** | **11.279** | **11.35×** | **18.0 Hz** (CPU 1c geom) / **12.0 Hz** (full) | `--profile max` |

> **MPEG G-PCC `tmc13 v23.0-rc2` 同条件比較（11 均等フレーム `0, 10, ..., 100`・1,344,551 点・1 mm 厳密整数）**:
> - `tmc3` には 64 レーザすべての実測仰角と Z オフセットを与え、さらに `tmc3` 仕様の `-c_b` 符号反転まで検証して理論上限（`PredGeom+Angular` = **`10.600 bpp`**, `+PredT Reflectance` = **`15.333 bpp`**）を引き出した上で比較した。
> - **100% ブラインドかつ順序保存** の **`PCC4-Checkerboard MAX`** は、工場校正済み・順序破棄の `G-PCC v23 PredGeom+Angular` に対し **幾何 −34.92%（3.1× 高速復号）・強度 −7.47%（2.7× 高速復号）・合計 −26.44%（3.0× 高速復号）** で圧勝。
> - **`PCC4-SensorLattice-GPU`**（2 seg）も `G-PCC PredGeom+Angular` を **−28.34%** 上回りつつ、単コア CPU で **19.1× 高速（110.8 Hz）**、Tesla T4 GPU（8 seg）では **25.0× 高速（145.0 Hz）** を達成。

#### 幾何ビット内訳（`PCC4-Checkerboard MAX`・108 フレーム平均 = `6.8989 bpp`）
- ヘッダ（ブラインド校正パラメータ `R, N_ticks, q_r, theta_b, c_b, h_b`）：**`0.111 bpp`**
- 方位角ティック差分 `Δm`：**`0.273 bpp`**
- 距離残差 `Δr`（2-Wave 双方向チェッカーボード＋Pre-Octave 4-Layer Palette＋`Mix4W`）：**`6.356 bpp`**
- 3D 整数格子丸め残差（CORDIC Q30 snap）：**`0.159 bpp`**

---

### 2.2 ブラインド・クロスセンサ汎化＆非回転点群拒否テスト

Velodyne HDL-64E 以外の多様な回転 LiDAR 物理仕様（リング数 16–128、回転方向 `±1`、刻み 1800–3600、距離分解能 1–2 mm）を 100% ブラインドで自動同定できること、および非回転点群で誤発動しないことを確認した（`bench_cross_sensor.cpp`）：

| テスト対象 | 真の仕様 | ブラインド同定結果 | Snap L1 | 幾何 (bpp) | 判定 / 往復 |
|---|---|---|---:|---:|---|
| **Ouster OS1-128** | 128r, 2048t, 1mm, dir=−1 | 128r, 2048t, 1mm, dir=−1 | 0.0515 | 5.822 | PASS (`rt=OK`) |
| **Velodyne VLP-16** | 16r, 1800t, 2mm, dir=+1 | 16r, 1800t, 2mm, dir=+1 | 0.0243 | 4.829 | PASS (`rt=OK`) |
| **Velodyne HDL-32E** | 32r, 2160t, 2mm, dir=+1 | 32r, 2160t, 2mm, dir=+1 | 0.0320 | 4.739 | PASS (`rt=OK`) |
| **Hesai Pandar-64** | 64r, 3600t (step 2), 2mm, dir=−1 | 64r, 1800t (基本格子), 2mm, dir=−1 | 0.0277 | 4.770 | PASS (`rt=OK`) |
| **ALS Zigzag Swath** | 非回転（航空スワス） | 拒否 → `RCCD` フォールバック | — | — | **誤発動ゼロ** |
| **Random 3D Cloud** | 非回転（乱数） | 拒否 → `RCCD` フォールバック | — | — | **誤発動ゼロ** |
| **2D Planar Grid** | 非回転（平面格子） | 拒否 → `RCCD` フォールバック | — | — | **誤発動ゼロ** |

---

### 2.3 エンドツーエンド CLI 検証・決定性 CI（x86-64 / native / CUDA Tesla T4）

`pcc3` コンテナ（`CM_SENSOR_2D`, `"SL4\x01"` マジック・`is_orig == 2` GPU 経路）統合後の全自動検証結果：

1. **クロス ISA 決定性（ローカル WSL2）**: `-march=x86-64` ビルドと `-march=native` ビルドで、KITTI (`max`, `fast`, `gpu`) および ALS フォールバック (`max`, `gpu`) の全 5 ケースで **アーカイブ FNV-1a ハッシュ完全一致**。
2. **CPU vs CUDA クロス復号＆生 `.bin` バイト完全一致（Colab Tesla T4, CUDA 13.0, GCC 13.3）**:
   - `0000000000.bin` (`max: 11.3690 bpp`, `fast: 11.4116 bpp`, `gpu: 12.8432 bpp`)
   - `0000000050.bin` (`max: 11.1907 bpp`, `fast: 11.2275 bpp`, `gpu: 12.6685 bpp`)
   - `0000000100.bin` (`max: 11.3107 bpp`, `fast: 11.3511 bpp`, `gpu: 12.7986 bpp`)
   - 全フレーム × 全 3 プロファイルで **CPU ビルドと CUDA ビルドの `.pcc3` アーカイブ SHA-256 が完全一致** し、さらに **CPU 圧縮 → Tesla T4 復号** / **CUDA 圧縮 → CPU 復号** の双方で元の生 KITTI `.bin`（IEEE-754 `-0.0f` ビットマスク含む）と **SHA-256 完全一致**。
   - 非回転 LAS/LAZ（`simple1_4.las`, `plane.laz`, `autzen_trim.laz`）の 9/9 条件で `VERIFY OK / det=OK`、誤発動ゼロ。

---

## 3. 棄却した仮説と負の知見（Negative Results）

1. **12 点逆距離 WLS / Dual-Atlas 3D WLS 予測**: 多リングに跨る 12 点平面 WLS は、リング固有の距離オフセットや車両エゴモーション歪みにより逆に残差エントロピーが悪化（`7.21–7.59 bpp` vs 2D 多エキスパートチェッカーボード `6.94 bpp`）。
2. **Post-Octave エスケープ型レイヤジャンプ**: 桁数 $k$（8 bit 接頭辞）を払ってからレイヤジャンプを発動すると `6.953 bpp` へ悪化。エッジ検知による **Pre-Octave 4-Layer Palette** へ置換して `6.914 → 6.899 bpp` を達成。
3. **パララックス補正スロット `ws_par` の幾何側への適用**: `ws_par` は距離依存の非単調衝突を起こし幾何 `prev1_R` を乱す（`6.929 → 6.974 bpp`）。幾何側は厳密単調な `ws_raw` を保ち、強度の 2D 隣接参照のみに `ws_par` を供給する分離設計が最適であった。

---

## 4. 実装ファイル構成

- `cpp/include/pcc3/geom_sensor_lattice.hpp`: `CordicQ30`・`SensorLatticeCodec`・`SensorLatticeCheckerboardCodec`・`SensorGridAttrCheckerboardCodec`・`slgpu::SensorLatticeGpuCodec`（ヘッダ完結・`-Wall -Wextra -fwrapv -ffp-contract=off` 警告ゼロ）
- `cpp/include/pcc3/pcc4_sl_cuda.cuh`: 2-Wave 128–512 ストリーム CUDA 復号カーネル（ゼロ 128-bit 除算）
- `cpp/include/pcc3/gpu_t2_host.hpp` & `cpp/src/pcc3_gpu_dispatch.cu`: `cuda_sl_gpu_decode` ホスト/デバイスディスパッチ
- `cpp/include/pcc3/pcc3_container.hpp`: `CM_SENSOR_2D`・`SL4\x01`・GPU `is_orig == 2` 統合（`--profile max|fast|gpu` 自動適用・非回転点群自動フォールバック）

```bash
# 回転 LiDAR（KITTI .bin 等）への自動適用（既存 CLI のまま追加オプション不要）
./build/pcc3 pack   0000000000.bin out_max.pcc3  --profile max   # 11.37 bpp (11.3x)
./build/pcc3 pack   0000000000.bin out_fast.pcc3 --profile fast  # 11.41 bpp (高速)
./build/pcc3 pack   0000000000.bin out_gpu.pcc3  --profile gpu   # 12.84 bpp (CPU==CUDA 並列)
./build/pcc3 unpack out_gpu.pcc3   rec.bin                       # 生 .bin と SHA-256 完全一致
```
