# PCC4 Track D: Pure-Integer 4D Dynamic Point Cloud Inter-Frame Compression (`PCC4-Oct4D`)

**Zero External Learned Weights · Zero External Odometry/IMU · Pure-Integer Deterministic Decode (Zero `libm`, Zero Floats) · 100% Lossless Round-Trip Verification**

---

## 1. Motivation & First-Principles Architecture

Dynamic 4D point cloud streams (autonomous driving LiDAR sweeps, volumetric video sequences) exhibit strong temporal redundancy across consecutive frames $F_{t-1} \to F_t$. Existing neural 4D codecs require millions of trained `float32` parameters and external odometry, whereas MPEG G-PCC `tmc13 v23.0-rc2` CTC operates purely intra-frame.

**PCC4 Track D (`PCC4-Oct4D`)** adds pure-integer temporal inter-frame prediction directly onto `PCC4-OctV6` (`cpp/include/pcc3/geom_octree_pcc4.hpp` + `cpp/include/pcc3/pcc4_ego_motion.hpp`):

1. **Blind 36-Byte Pure-Integer Q16 6-DoF Rigid Ego-Motion (`estimate_ego_motion_blind`)**:
   - Encoder runs a coarse-to-fine 3D voxel-hashed ICP with Horn's closed-form unit-quaternion eigensolver (`det(R) = +1`), requiring zero external odometry or sensor calibration.
   - Quantizes the resulting rigid transform to 36 bytes (`int32_t R_q16[9], t_mm[3]`, ~0.002 bpp). Decoder executes **zero floating-point or `libm` operations**.
2. **Non-Cubic Multi-Scale Warped Temporal Reference Pyramid (`Oct4DRefPyramid`)**:
   - Warps decoded integer points of $F_{t-1}$ into $F_t$'s exact quantized coordinate grid via exact 64-bit Q16 multiply-shift, handling arbitrary non-cubic bounding boxes `(bx, by, bz)` (e.g., LiDAR `11 × 11 × 7`).
   - Builds sorted Morton parent-to-8-bit-occupancy tables at every octree level $d = 0 \dots d_{\max}-1$.
3. **Causal Moving-Object Gating + 14-Expert Temporal-Spatial Context Mixing**:
   - At each level $d$, looks up the parent's warped reference occupancy `r_self` and 6 face-neighbor occupancies `r_nb6[0..5]` once per parent node (`O(1)` bit extraction across all 8 checkerboard phases).
   - Computes causal sibling agreement `t_agree = popcount((dec_occ ^ r_self) & coded_mask)` to automatically detect moving objects/disocclusions vs static background with zero side-information bits.
   - Feeds 3 dedicated temporal experts (`OctAdaConv3D<32>` temporal-spatial cross-convolution + 4096-entry temporal KT + 8192-entry joint temporal×spatial KT) into `OctCleanMixer<14>` + `SseTable`.

---

## 2. Dynamic 4D KITTI `drive_0001` Benchmark (Apples-to-Apples Unique Voxels, GOP=16)

All measurements use 16 consecutive frames (`0000000000.bin .. 0000000015.bin`, 1 I-frame + 15 P-frames) of KITTI `drive_0001`, quantized to standard MPEG G-PCC dynamic LiDAR voxel resolutions (`10 cm`, `5 cm`, `2 cm`, `1 cm`) and deduplicated to the **exact same unique voxel set** (matching `tmc3` behavior, which merges duplicate voxels by default).

| Resolution | Unique Voxels (16f) | `G-PCC v23` Octree-Planar | `PCC4-OctV6` (Intra) | **`PCC4-Oct4D` (`W=1`)** | **vs G-PCC v23** | **vs Intra `OctV6`** | `PCC4-Oct4D` (`W=4` Map) | Round-Trip |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **10 cm** | 1,027,938 | 3.8907 | 3.7599 | **3.6411** | **−6.42%** | **−3.16%** | 3.6878 *(−5.22%)* | `16/16 EXACT` |
| **5 cm** | 1,500,979 | 5.1304 | 4.9154 | **4.8006** | **−6.43%** | **−2.34%** | 4.8424 *(−5.61%)* | `16/16 EXACT` |
| **2 cm** | 1,889,621 | 7.3938 | 7.3743 | **7.2832** | **−1.50%** | **−1.23%** | 7.3168 *(−1.04%)* | `16/16 EXACT` |
| **1 cm** | 1,949,282 | **9.8776** | 10.0998 | 10.0121 | +1.36% | **−0.87%** | — | `16/16 EXACT` |

---

## 3. Crucial Negative Findings & Physical Limits

1. **Rolling-Shutter LiDAR Saturation in `SensorLattice` Space (`SensorLattice-4D` Experiment)**:
   - We built a full pure-integer 4D ego-motion warped 2-layer polar `RefAtlas` (using exact `cordic_atan2_q32` with `0.000001°` precision and `100.00%` / `0.00 cm` self-projection accuracy) inside `SensorLatticeCheckerboardCodec` across all 108 KITTI frames (13.18M points, `108/108 EXACT`).
   - **Result**: Verified 3D surface correspondence improved intensity (`4.3796 → 4.3623 bpp`, **−0.0173 bpp**), but geometry degraded slightly (`6.8989 → 6.9078 bpp`, `+0.0089 bpp`).
   - **Physical Cause**: Track A's intra-frame 2-Wave Checkerboard already interpolates smooth surfaces within a single 100 ms scan to **`1.8 cm` median error**, whereas inter-frame ego-motion warped range hits a **`5.8 cm` physical floor** due to Velodyne HDL-64E rolling-shutter distortion, `±0.5`-tick inter-frame azimuth phase drift, and $\sqrt{2}\,\sigma_{\text{shot}}$ independent pulse range noise. Thus rolling-shutter LiDAR saturates intra-frame in native sensor-lattice space, whereas discrete 3D voxel octrees (`PCC4-Oct4D`) benefit substantially from temporal warping.
2. **Multi-Frame Sliding-Window Map (`W=4`) vs Single-Frame Reference (`W=1`)**:
   - Unioning the last `W=4` warped frames into a denser local map degraded bitrate by `+0.034 to +0.047 bpp` across all resolutions (`3.6878` vs `3.6411` at 10 cm), because accumulating 4 sweeps inflates reference voxel density relative to frame $t$'s single 64-ring sheet and introduces false-positive occupancy priors and moving-object ghost trails.
3. **MPEG G-PCC Silent Duplicate-Point Merging**:
   - On quantized KITTI (`10 cm`), official `tmc3` silently collapses `121,015 → 63,637` points (dropping 47.4% duplicate multiplicities). Evaluating raw-input `bpp` without matching output point counts biases comparisons by nearly 2×; all benchmarks above use strictly matched unique voxel sets.
