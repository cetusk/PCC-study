# PCC6: Beyond Point-Set Representations — RG-Flow Octree, BlockOT-4D, and DEC Coons-Plaquette RGB

> **Summary**: PCC6 systematically evaluates six non-point-set mathematical paradigms for pure-integer deterministic lossless 3D/4D point cloud compression (zero external trained weights, zero floating-point or `libm` calls on decode, and bit-exact cross-ISA / WASM32 determinism). Three orthogonal paradigms survive end-to-end serialization and are integrated into production C++17 and WebAssembly with 100% backward compatibility for legacy PCC4/PCC5 archives:
>
> 1. **Real-Space Renormalization Group Cross-Scale Weight Flow (`RG-Flow`, `OctRG`, `OC6` / `MAGIC_RG=0xCA`)**: Improves geometry bitrate on **10/10 datasets** at zero extra header bits and zero runtime overhead — lowering 8iVFB v2 average geometry to **`0.6272 bpp`** (`0.6274 bpp` in-container, below CVPR'25 neural `RENO` `0.630 bpp` without external weights or GPU) and reducing sparse KITTI 1 cm geometry by **`−0.1232 bpp`**.
> 2. **Measure-Theoretic Non-Rigid Block Optimal Transport (`BlockOT-4D`, mode `2u`) + `RG-Flow`**: Outperforms official MPEG G-PCC `tmc13 v23.0-rc2` CTC across **all four 4D KITTI resolutions** (`10 cm`: `3.5553 bpp / −8.62%`, `5 cm`: `4.6877 / −8.63%`, `2 cm`: `7.1095 / −3.84%`, `1 cm`: `9.7985 / −0.80%`; `64/64` frames bit-exact).
> 3. **Discrete Exterior Calculus (DEC) Zero-Curl 4-Cycle Coons Plaquette (`CM_RGB_LOD_P6`)**: Adds a causal zero-curl parallelogram/MED cochain slot on dense manifolds, improving **7/7** end-to-end colored benchmarks over PCC5 (8iVFB v2 **`8.149 bpp / −11.36%`** vs G-PCC, Owlii `dancer_11` **`6.608 / −21.14%`**, `scannet_033` **`8.031 / −43.12%`**, `sensat_040` **`14.008 / −9.22%`**) with `6/6` `WASM32 ≡ x86-64` SHA-256 identity.

See [`paper/pcc6.pdf`](../paper/pcc6.pdf) for the full 6-page paper, propositions, and figures.

---

## 1. Production Architecture (`PCC6`)

### 1.1 Track 4: Real-Space Renormalization Group Flow (`RG-Flow`, `MAGIC_RG = 0xCA`)
Implemented in [`cpp/include/pcc3/geom_octree_pcc4.hpp`](../cpp/include/pcc3/geom_octree_pcc4.hpp) and serialized in [`cpp/include/pcc3/pcc3_container.hpp`](../cpp/include/pcc3/pcc3_container.hpp) under tag `'O','C','6',1`:

- Rather than resetting online `OctV6` weights at every octree refinement level $d+1 \to d$ (which pays cold-start regret proportional to $\|w^{*(d)}\|_2^2/(2\eta)$ anew on every level), `OctRG` maintains two lightweight parity-split snapshots at the end of Even (`ph = 3`) and Odd (`ph = 7`) checkerboard waves:
  - $O_h$-equivariant 3D sparse-convolution weights `conv_oh[10]` ($10 \times 180$) carried to `ph ∈ {0, 4}` of level $d-1$ via `soft_warm(256)`.
  - Oriented 3D sparse-convolution weights `conv_ori[8]` ($8 \times 180$) carried across both scales and intra-level phases via `soft_warm(256)`.
  - $O_h$-symmetric Krichevsky–Trofimov tables `t_oh` (16K) and `t_oh2` (4K) carried across scales with integer right-shift decay `soft_decay(2)` ($\times 1/4$).
- Raw non-$O_h$ context tables `t0..t6` are still reset per phase to avoid diluting fine-scale specificity.
- Overhead: `~250 KB` RAM, `0` header bits, `0.0 ms` added runtime, and 100% backward-compatible decoding of legacy `MAGIC = 0xC9` (`OC4`) streams.

### 1.2 Track 6: Measure-Theoretic Non-Rigid Block Optimal Transport (`BlockOT-4D`)
Implemented in `OctreeCheckerboardV6::encode_set_4d` / `decode_set_4d` (mode byte `2u`):

- Models frame $t-1$ as a discrete empirical measure $\mu_{t-1} = \sum_i \delta_{p_i}$ pushed forward by a piecewise-constant transport map $T = T_{\text{block}} \circ T_{\text{rigid}}$:
  $$T(p) = \tilde{p} + \Delta v_{b(\tilde{p})} \cdot s_{\text{mm}}, \qquad \tilde{p} = \lfloor (R_{Q16} p + 2^{15}) / 2^{16} \rfloor + t_{\text{mm}}$$
  over deterministic $8 \times 8 \times 4\,\text{m}$ spatial blocks with shift unit $s_{\text{mm}} = \max(q_{\text{mm}}, 20)\,\text{mm}$.
- Block indices follow strictly ascending Morton/lexicographic order of occupied blocks of $\{\tilde{p}_i\}$ with zero floating-point operations and zero hash-order dependence.
- Encoder optimizes a 3-scale discrete occupancy overlap objective ($g_0 = q_{\text{mm}}$, $g_1 = \max(2q_{\text{mm}}, 80)\,\text{mm}$, $g_2 = \max(4q_{\text{mm}}, 200)\,\text{mm}$) over $\pm 600\,\text{mm}$ in $(x,y)$ and $\pm 100\,\text{mm}$ in $z$, accepting nonzero block transport only when overlap gain meets an MDL-safe threshold ($\ge 18$ full-voxel matches).
- Flow flags and signed unary–binary shifts $(\Delta v_x, \Delta v_y, \Delta v_z)$ are coded directly in the same adaptive range coder (`~0.011–0.019 bpp`), absorbing both moving traffic and 100 ms Velodyne rolling-shutter distortion.

### 1.3 Track 3: DEC Zero-Curl 4-Cycle Coons Plaquette (`CM_RGB_LOD_P6`)
Implemented in [`cpp/include/pcc3/attr_lod_pcc4.hpp`](../cpp/include/pcc3/attr_lod_pcc4.hpp) as `LodCheckerboardRgbV5` (`CM_RGB_LOD_P6`):

- On a dense 2D cubical surface complex, zero discrete curl $(d^2 f)(\square_{a,b}) = 0$ yields the causal parallelogram invariant $\hat{f}_{\text{para}}(x) = f(x+e_a) + f(x+e_b) - f(x+e_a+e_b)$ across all 12 edge directions where $(x+e_a, x+e_b, x+e_a+e_b)$ are already decoded.
- Blended with its edge-clamped median-edge detector $\hat{f}_{\text{MED}}$ weighted by $w_e = \lfloor 256 / (4 + |f_a - f_d| + |f_b - f_d|) \rfloor$ and fed as the 7th slot of `SignedAffineBlend<7>`.
- Gated by a `< 1 ms` pure-integer `is_dense_manifold` probe so sparse clouds retain the leaner 6-slot `CM_RGB_LOD_P5`, guaranteeing non-negative gain across all 7 colored benchmarks.

---

## 2. Verified Experimental Results

All bitrates are full serialized measurements compiled with GCC 13.3 (`-O3 -std=c++17 -fwrapv -ffp-contract=off`) on `-march=x86-64` and `-march=native`, plus Emscripten/LLVM (`em++ 7.0.5`) to `WASM32`, and verified against official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless.

### 2.1 Track 4 (`RG-Flow`) Standalone Geometry Across 10 Datasets (`10/10` Exact)

| Dataset | G-PCC `v23` | `PCC4 OctV6` | **`PCC6 OctRG`** | $\Delta$ vs. `OctV6` |
|---|---:|---:|---:|---:|
| `longdress_10` | 0.742 | 0.6286 | **0.6199** | −0.0087 |
| `loot_10` | 0.697 | 0.5908 | **0.5808** | −0.0100 |
| `redandblack_10` | 0.833 | 0.7058 | **0.6963** | −0.0095 |
| `soldier_10` | 0.752 | 0.6217 | **0.6120** | −0.0097 |
| **8iVFB v2 Avg** | **0.7565** | **0.6367** | **0.6272** | **−0.0095** *(vs RENO 0.630)* |
| `dancer_11` | 0.635 | 0.4913 | **0.4859** | −0.0054 |
| `scannet_033` | 3.571 | 3.3210 | **3.3103** | −0.0107 |
| `sensat_040` | — | 3.4848 | **3.4785** | −0.0063 |
| `kitti_5cm` | — | 5.0066 | **4.9444** | −0.0621 |
| `kitti_2cm` | — | 7.4299 | **7.3366** | −0.0933 |
| `kitti_1cm` | — | 10.1617 | **10.0385** | **−0.1232** |

### 2.2 Production 4D KITTI (`drive_0001`, 16 Frames, `64/64` Exact, `x86-64 ≡ native`)

| Resolution | G-PCC `v23` | `PCC4-4D` | `RG-4D` (Rigid) | **`PCC6-4D`** | **vs. G-PCC** | Per-Frame (`x86-64` OT/Enc/Dec) |
|---|---:|---:|---:|---:|---:|---:|
| **10 cm** | 3.8907 | 3.6372 | 3.6021 | **3.5553** | **−8.62%** | 0.12 / 0.56 / 0.55 s |
| **5 cm** | 5.1304 | 4.8086 | 4.7552 | **4.6877** | **−8.63%** | 0.20 / 1.10 / 1.06 s |
| **2 cm** | 7.3938 | 7.2821 | 7.1921 | **7.1095** | **−3.84%** | 0.37 / 1.84 / 1.82 s |
| **1 cm** | 9.8776 | 10.0121 | 9.8939 | **9.7985** | **−0.80%** | 0.37 / 2.38 / 2.36 s |

### 2.3 End-to-End `.pcc3` Container Results (`7/7` Exact, `7/7` Cross-ISA, `6/6` `WASM32 ≡ x86-64`)

| Dataset | G-PCC `v23` | `PCC5` | **PCC6 Geom** | **PCC6 RGB** | **PCC6 Total** | vs. `PCC5` | **vs. G-PCC** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `longdress_10` | 12.299 | 10.859 | 0.6201 | 10.2204 | **10.844** | −0.015 | **−11.83%** |
| `loot_10` | 6.769 | 6.077 | 0.5810 | 5.4796 | **6.065** | −0.013 | **−10.41%** |
| `redandblack_10` | 10.032 | 8.958 | 0.6964 | 8.2434 | **8.944** | −0.014 | **−10.84%** |
| `soldier_10` | 7.673 | 6.757 | 0.6121 | 6.1285 | **6.744** | −0.013 | **−12.11%** |
| **8iVFB v2 Avg** | **9.193** | **8.165** | **0.6274** | **7.5180** | **8.149** | **−0.016** | **−11.36%** |
| `dancer_11` | 8.379 | 6.616 | 0.5047 | 6.1013 | **6.608** | −0.008 | **−21.14%** |
| `scannet_033` | 14.120 | 8.042 | 3.3105 | 4.7153 | **8.031** | −0.011 | **−43.12%** |
| `sensat_040` | 15.430 | 14.013 | 3.4787 | 10.5243 | **14.008** | −0.005 | **−9.22%** |

Cross-architecture SHA-256 verification (`WASM32 LLVM ≡ Native x86-64 GCC`) passes `6/6` (`sample_0.ply`, `sample_1.bin`, `sample_2.las`, `loot_10.ply`, `longdress_10.ply`, `scannet_033.ply`), and legacy PCC4 (`OC4 + CM_RGB_LOD_P4`) and PCC5 (`OC4 + CM_RGB_LOD_P5`) archives decode bit-identically on both native and WebAssembly builds.

---

## 3. Honest Negative & Saturated Findings

| Track | Paradigm | Result vs. `OctV6` / `PCC5` | Root Cause |
|---|---|---|---|
| **Track 1** | Local Digital Topology & Cubical Homology ($T_{26}, T_6, \Delta\chi$, $2^3$ forbidden blocks) | `−0.0003` to `−0.0014 bpp` (6/6 surfaces), `+0.0017` to `+0.0038 bpp` (KITTI) | `OctV6`'s 48-way $O_h$ lookup tables already implicitly encode `~99%` of local 3D digital-manifold homology constraints. |
| **Track 2** | Non-Octree 2D Manifold Monge Height-Field Atlas ($z = h(u,v)$) | `+0.95` to `+2.05 bpp` worse | Pays a 2D binary domain-mask boundary tax on every chart silhouette and suffers from one-sided $180^\circ$ raster causality vs. the $360^\circ$ bilateral 8-phase octree. |
| **Track 5** | Explicit Global Rational Planes (integer RANSAC) & Local Hausdorff $d_H$ Tables | `+0.0003` to `+0.0092 bpp` | Redundant once `RG-Flow` carries learned $5\times 5\times 5$ $O_h$ and oriented sparse-conv kernels across scales. |
| **Track 3b** | Anisotropic Structure-Tensor 24-Knight Weighting | `+0.001` (`scannet`) / `+0.003` (`sensat`) | Dilutes `SignedAffineBlend` adaptation on sparse clouds; keeping only the single lean `CoonsPl` slot is strictly superior. |
| **Observation** | $45^\circ$ No-Bridge Geodesic Color Inversion | `6.7%–20.1%` lower luma MAD for unbridged $d^2=2$ pairs on **6/6** real clouds | Smooth 1-voxel-thin surfaces tilted at $45^\circ$ connect exclusively via unbridged diagonals, whereas 6-bridged diagonals concentrate along $90^\circ$ creases/folds. |
