# PCC4 Track B: Order-Free 3D Geometry & Spatial LoD Attribute Compression

**Zero External Learned Weights · Pure Integer Determinism · Zero `libm` on Decode · Surpassing Official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless**

---

## 1. Motivation & Problem Statement

Standard MPEG G-PCC (`tmc13 v23.0-rc2`, Lossless CTC) compresses order-free 3D point clouds via a Morton-ordered sequential octree (`Octree` + planar/IDCM) paired with Lifting/Predicting Transform (`PredT`) or Region-Adaptive Hierarchical Transform (`RAHT`) in `YCgCo-R`. Meanwhile, recent deep neural codecs (`SparsePCGC` CVPR'22, `RENO` CVPR'25) beat G-PCC geometry by ~15% but require 5–10M externally trained float32 parameters, GPU inference, and carry cross-hardware float determinism risks.

**PCC4 Track B** breaks both barriers simultaneously from **first principles** — with **zero external learned weights**, **zero GPU requirement**, **zero `libm` calls on decode**, and **bit-identical cross-ISA (`-march=x86-64` == `-march=native`) determinism**:

1. **Geometry (`pcc4::OctreeCheckerboardV6`, `cpp/include/pcc3/geom_octree_pcc4.hpp`)**:
   - **8-Phase Global Checkerboard Octant Order**: Processes even-parity octants `{0, 3, 5, 6}` globally across the entire level before odd-parity octants `{1, 2, 4, 7}`. Unlike sequential Morton octrees (blind to `+X/+Y/+Z` child neighbors), odd phases see **all 6 direct child faces, all 8 child corners, and all 24 knight's-move `(±2, ±1, 0)` even voxels in 360°**.
   - **Zero-Hash `5×5×5` Child Receptive Field**: Because every child offset `dc ∈ {-2..+2}` from `ox ∈ {0,1}` satisfies `floor((ox + dc) / 2) ∈ {-1, 0, +1}`, **all 124 `5×5×5` child-resolution neighbors** are resolved directly inside the precomputed `3×3×3` parent array (`pnb[i * 26]`) with **zero hash lookups** across all 8 phases.
   - **48-Way Octahedral Group ($O_h$) Steerable Equivariance**: Canonicalizes all 64 parent face-neighborhood topologies into **10 unique canonical equivalence classes** via precomputed $O_h$ permutations (`perm26`, `perm24`, `perm30`, `perm_p5`). This gives up to **48× sample efficiency** for 10 steerable 180-feature online 3D sparse-convolution kernels (`OctAdaConv3D<180>`), 8 orientation-regime kernels, and dual $O_h$-symmetry Krichevsky-Trofimov (KT) probability tables.
   - **Symmetric-Rounding Integer `OctCleanMixer` + SSE**: Eliminates the subtle C++ negative arithmetic right-shift drift (`(-1) >> k == -1` for all `|err| < 2^k`) that previously biased logistic mixer updates by `+0.25 bpp`.

2. **Lossless RGB Attributes (`pcc4::LodCheckerboardRgbV3`, `cpp/include/pcc3/attr_lod_pcc4.hpp`)**:
   - **Morton-Sorted 3-Wave Hybrid Octree-LoD + 3D Even/Odd Checkerboard**: Auto-detects dense surfaces (`≥ 60%` have a 1-voxel face neighbor) and bypasses the coarse `2×2×2` `L_1` bottleneck (which otherwise wastes ~28% of points at `d² ≥ 4`), coding coarse `shift ≥ 2` (~7%) → `Wave 0 Even` (~46%, `d² = 2` + 360° coarse lookahead) → `Wave 1 Odd` (~47%, all 6 `d² = 1` faces + 12 edges). On sparse clouds (`ScanNet`, `SensatUrban`), adapts seamlessly to `shift ≥ 1` with an auto-growing 2-slot multi-scale spatial hash (`AttrPtGrid2`).
   - **Exact Reversible `Y → Cg → Co` Order & Tight Algebraic Bounds**: Decoding `Cg` before `Co` yields exact tight integer bounds:
     $$C_g \in [\max(-2Y-1,\, 2(Y-255)),\; \min(2(255-Y),\, 2Y+1)], \quad t = Y - \lfloor C_g / 2 \rfloor$$
     $$C_o \in [\max(-2t-1,\, 2(t-255)),\; \min(2(255-t),\, 2t+1)]$$
     Exhaustively verified bit-exact across all **16,777,216 / 16,777,216** 8-bit RGB triples, enabling 0-bit forced-sign coding near gamut boundaries.
   - **Multi-Expert Q4 Online LMS Blending + `CfL-3D` + Sharp-Squared Joint-Bilateral + Fractional Sign Bias**: Retains sub-integer Q4 prediction remainders to bias sign probabilities, performs local 3D Chroma-from-Luma (`CfL-3D`) regression from decoded 3D neighbors, sharpens texture edges via `1 / (4 + ΔY²)` Joint-Y Bilateral weighting, and conditions entropy coding on local neighbor spread `σ_nb` and 3D spatial neighbor residual energy.

---

## 2. Official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless Comparison

All MPEG G-PCC baselines were measured locally with **exact official GitHub `release-v23.0-rc2` CTC lossless configs** (`octree-predt-ctc-lossless-geom-lossless-attrs.yaml` and `octree-raht-ctc-lossless-geom-lossless-attrs.yaml`, `colourMatrix=8` YCgCo-R, `levelOfDetailCount=12`, `attribute=color` last, `planarEnabled=0` on Cat1-solid, `1` on sparse). All PCC4 results are **100% lossless multiset-exact** (`rt=OK`) with **zero external learned weights**.

### 2.1 Full End-to-End Geometry + RGB (Total bpp)

| Dataset | Points | Bits | `PCC3 v4` (Old) | `G-PCC v23` RAHT | `G-PCC v23` PredT CTC | **`PCC4 Track B`** | **vs G-PCC CTC** | **vs `PCC3 v4`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `longdress_vox10_1300` | 857,966 | 10-bit | 14.4561 | 12.5042 | 12.3000 | **11.1283** | **−9.53%** | **−23.02%** |
| `loot_vox10_1200` | 805,285 | 10-bit | 8.2224 | 7.7008 | 6.7693 | **6.2021** | **−8.38%** | **−24.57%** |
| `redandblack_vox10_1550` | 757,691 | 10-bit | 12.0836 | 10.4709 | 10.0331 | **9.1091** | **−9.21%** | **−24.62%** |
| `soldier_vox10_0690` | 1,089,091 | 10-bit | 9.3618 | 8.4336 | 7.6738 | **6.9045** | **−10.03%** | **−26.25%** |
| **8iVFB v2 4-Cloud Avg** | **877,508** | **10-bit** | **11.0310** | **9.7774** | **9.1941** | **8.3360** | **−9.33%** | **−24.43%** |
| `dancer_vox11_00000001` (Owlii) | 2,592,758 | 11-bit | 9.5487 | — | 8.3795 | **7.3439** | **−12.36%** | **−23.09%** |
| `scannet_test_033` (Indoor) | 583,854 | 11-bit | 12.7664 | 14.4663 | 14.1210 | **12.2740** | **−13.08%** | **−3.86%** |
| `sensat_urban_test_040` (Urban) | 668,500 | 11-bit | 15.8448 | 15.8366 | 15.4303 | **14.0703** | **−8.81%** | **−11.20%** |

### 2.2 Geometry-Only Breakdown (bpp)

| Dataset | `PCC3 v4` | `G-PCC v23` CTC | **`PCC4-OctV6`** | **vs G-PCC CTC** | **vs `PCC3 v4`** |
|---|---:|---:|---:|---:|---:|
| `longdress_vox10_1300` | 1.1757 | 0.7457 | **0.6286** | **−15.70%** | **−46.53%** |
| `loot_vox10_1200` | 1.1262 | 0.7076 | **0.5908** | **−16.51%** | **−47.54%** |
| `redandblack_vox10_1550` | 1.2648 | 0.8285 | **0.7058** | **−14.81%** | **−44.20%** |
| `soldier_vox10_0690` | 1.2059 | 0.7428 | **0.6217** | **−16.30%** | **−48.45%** |
| **8iVFB v2 4-Cloud Avg** | **1.1932** | **0.7562** | **0.6367** | **−15.80%** | **−46.64%** |
| `dancer_vox11_00000001` (Owlii 11-bit) | 0.9813 | 0.6349 | **0.4913** | **−22.62%** | **−49.93%** |
| `scannet_test_033` (Indoor) | 3.9733 | 3.5711 | **3.3210** | **−7.00%** | **−16.42%** |
| `sensat_urban_test_040` (Urban) | 3.8089 | 3.8807 | **3.4848** | **−10.20%** | **−8.51%** |
| `bun_zipper` (Stanford 11-bit, geom-only) | 12.2921 | **10.7808** | 10.8284 | +0.44% | **−11.91%** |

> **Comparison with Deep Neural Geometry SOTA (8iVFB v2 avg)**:
> `PCC4-OctV6` achieves **0.6367 bpp** on 8iVFB v2 with **0 external parameters**, surpassing CVPR'22 `SparsePCGC` (~0.64 bpp, ~5M params) and matching CVPR'25 `RENO` (~0.63 bpp, ~10M params, GPU required).

### 2.3 Lossless RGB Attribute Breakdown (bpp)

| Dataset | `PCC3 v4` | `G-PCC v23` RAHT | `G-PCC v23` PredT | **`PCC4-LoD-V3`** | **vs G-PCC PredT** | **vs G-PCC RAHT** |
|---|---:|---:|---:|---:|---:|---:|
| `longdress_vox10_1300` | 13.2804 | 11.7580 | 11.5537 | **10.4997** | **−9.12%** | **−10.70%** |
| `loot_vox10_1200` | 7.0962 | 6.9926 | 6.0610 | **5.6113** | **−7.42%** | **−19.75%** |
| `redandblack_vox10_1550` | 10.8188 | 9.6418 | 9.2038 | **8.4033** | **−8.70%** | **−12.85%** |
| `soldier_vox10_0690` | 8.1559 | 7.6903 | 6.9305 | **6.2828** | **−9.35%** | **−18.30%** |
| **8iVFB v2 4-Cloud Avg** | **9.8378** | **9.0207** | **8.4373** | **7.6993** | **−8.75%** | **−14.65%** |
| `dancer_vox11_00000001` (Owlii 11-bit) | 8.5674 | — | 7.7442 | **6.8526** | **−11.51%** | — |
| `scannet_test_033` (Indoor) | 8.7930 | 10.8942 | 10.5489 | **8.9530** | **−15.13%** | **−17.82%** |
| `sensat_urban_test_040` (Urban) | 12.0358 | 11.9551 | 11.5488 | **10.5855** | **−8.34%** | **−11.46%** |

---

## 3. Key Negative Findings & Engineering Lessons

1. **Online 2-Layer MLP (`OnlineResMLP3D`) Instability**: Adding a hidden nonlinear MLP layer (`NF -> 16 -> 1`) on online streaming bits suffered weight explosion (`0.869 → 1.086 bpp` on `longdress`). Replacing it with **$O_h$-steerable piecewise-linear sparse convolutions (`OctAdaConv3D<180>`)** conditioned on the 10 canonical face topologies + 8 orientation regimes proved strictly superior (`0.6286 bpp`), convex, and 2× faster.
2. **Negative Arithmetic Right-Shift Drift in Logistic Mixers**: Standard C++ `err >> shift` rounds negative integers toward `-∞` (`(-1) >> k == -1`), causing persistent negative bias when `|err| < 2^k`. Symmetric rounding `(v >= 0 ? (v >> sh) : -((-v) >> sh))` alone recovered **−0.20 to −0.25 bpp** on `OctreeCheckerboardV6`.
3. **Aggressive Early IDCM Hurts Sparse Surfaces**: Enabling IDCM at `d ≥ 2` with `pcnt26 ≤ 8` degraded `bun_zipper` from `10.83` to `11.62 bpp` by breaking smooth surface prediction continuity; restricting IDCM to truly isolated cells (`pcnt26 == 0`) preserves both dense and sparse efficiency.

---

## 4. Usage & Container Integration

`PCC4 Track B` activates automatically in `Pcc3Container` for `--order-free --profile max` (default profile):

```bash
# Maximum order-free compression (PCC4-OctV6 geometry + PCC4-LoD-V3 RGB)
./pcc3 pack longdress_vox10_1300.ply longdress.pcc3 --order-free

# Fast order-free profile (legacy Octree-Mix + fast YCoCg-R, ~6x faster)
./pcc3 pack longdress_vox10_1300.ply longdress_fast.pcc3 --order-free --profile fast

# Exact multiset decode (auto-dispatches 'OC4\x01' vs legacy '0xC3', and CM_RGB_LOD_P4 vs CM_RGB_GRP)
./pcc3 unpack longdress.pcc3 longdress_dec.ply
```

- **Backward compatibility**: Legacy `0xC3` (`Octree-Mix`) geometry chunks and `CM_RGB_GRP` attribute chunks remain 100% decodable alongside the new `'OC4\x01'` and `CM_RGB_LOD_P4` modes.
- **Cross-ISA Determinism**: Verified byte-identical (`FNV-1a` exact match) between `-march=x86-64` and `-march=native` builds under `-O3 -std=c++17 -Wall -Wextra -fwrapv -ffp-contract=off`.
