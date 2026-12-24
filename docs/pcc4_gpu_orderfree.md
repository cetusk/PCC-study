# PCC4 Track C: GPU-Native Order-Free 3D Geometry & Lossless RGB Compression

**100% GPU-Parallel Decode · Zero External Learned Weights · Pure Integer Determinism (Zero `libm`, Zero Floats) · CPU ↔ CUDA SHA-256 Bit-Exact · Surpassing Official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless at 10–13 M pts/s on Tesla T4**

---

## 1. Motivation & Core Breakthrough

Existing lossless order-free point cloud codecs force an uncomfortable binary trade-off:
- **Sequential CPU codecs** (MPEG G-PCC `tmc13`, PCC4 Track B `OctV6 + LoD-V3`) achieve strong compression ratios via sequential per-node/per-point adaptive probability updates and CABAC/range coding, which inherently stall on GPUs due to serial data dependencies (warp divergence wall).
- **Prior GPU octree codecs** (PCC3 Tier 3 `MW-PNC`, neural GPU codecs) either sacrifice significant compression ratio (`+2–4 bpp` vs G-PCC) or rely on 5–10M externally trained `float32` neural weights with cross-hardware floating-point non-determinism.

**PCC4 Track C (`--order-free --profile gpu`)** resolves this trade-off from first principles: it is a **100% GPU-parallel, pure-integer deterministic, zero-external-weight** geometry + lossless RGB codec that **simultaneously outperforms official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless in total bpp** while decoding **geometry + lossless RGB end-to-end at 10.1–12.7 M pts/s (`69–204 ms`) on a single NVIDIA Tesla T4 (`sm_75`)** with **100% bit-exact CPU ↔ CUDA SHA-256 identity**.

### 1.1 Engine 1: `PCC4-OctGPU` (`cpp/include/pcc3/gpu_octree_pcc4.hpp`, tag `'O','G','4',1`)

1. **8-Phase Global Checkerboard Octree + 2-Color Parent-Parity Sub-Waves**:
   - Processes even octants `{0, 3, 5, 6}` before odd octants `{1, 2, 4, 7}` across the entire octree level, giving every odd phase full 360° access to all 6 child faces, 8 child corners, and 24 knight's-move `(±2, ±1, 0)` neighbors — resolved with **zero hash lookups** inside the `3×3×3` parent neighborhood array.
   - Splits each phase into 2 independent spatial sub-waves `(px ^ py ^ pz) & 1` so sibling cells within a sub-wave have zero write-after-read hazards and execute in parallel across GPU warps.
2. **Exact $S_3$ (6-Axis-Permutation) Face-Topology Equivariance + `24 × __dp4a` Integer Sparse Convolution**:
   - Canonicalizes all 64 parent face-neighborhood topologies under the exact 6-element axis-permutation group $S_3$ into **20 exact equivalence classes**, preserving the critical distinction between touching (`+1`, 1-voxel-away) and opposite (`-1`, 2-voxel-away) parent faces.
   - Each class evaluates a quantized `int8_t` 96-feature (`OCT_NF = 96`, 4-byte aligned for **`24 × __dp4a`** hardware INT8 dot-product instructions on `sm_61+`) sparse 3D kernel plus a 2-stage pure-integer nonlinear calibration LUT (`nl1[512] + nl2[128]`), trained per level on-the-fly with a **pure-integer damped Diagonal-Newton optimizer** (zero floats, zero `libm` on both encode and decode) and packed with compact Rice-$k{=}2$ coding (`0.03–0.06 bpp` model overhead).
3. **Persistent 256-Stream (8-Warp) 11-Bit Binary rANS + Parallel GPU-IDCM**:
   - Instead of flushing rANS streams per octree phase/level (which previously added `+1.66 bpp` header overhead), a single persistent 256-stream (8-warp) 11-bit Binary rANS engine spans the entire octree across all 80 phases, reducing total flush overhead to **`0.005–0.022 bpp`** while keeping 8 full GPU warps active in parallel.
   - Isolated parent cells (`pcnt26 == 0`) bypass octree phases via parallel GPU-IDCM; duplicate coordinates are preserved losslessly via multiplicity streams.

### 1.2 Engine 2: `PCC4-LoD-RGB-GPU` (`cpp/include/pcc3/gpu_attr_lod_pcc4.hpp`, `CM_GPU_RGB_LOD = 24`)

1. **Zero-Hash Morton Binary-Search Multi-Scale LoD + 5-Wave 3D Parity Checkerboard**:
   - Eliminates GPU hash tables completely by querying sorted unique Morton keys (`ukeys`) directly via register-only binary search in `__host__ __device__` kernels.
   - Decodes coarse multi-scale levels (`s = 5..min_s`) followed by a **5-wave 3D parity checkerboard** (`E0, E1, E2, E3` even sub-lattices, then `Odd` 47.5% with all 6 `d² = 1` faces + 12 `d² = 2` edges simultaneously available in parallel).
2. **Exact Reversible `Y → Cg → Co` with Tight Algebraic Bounds + Edge-Aware Joint-Bilateral & `CfL-3D`**:
   - Reuses the exhaustively verified exact `Y → Cg → Co` tight integer gamut bounds (bit-exact across all `16,777,216` 8-bit RGB triples) with folded bounded symbol tokens.
   - Predicts `Y` via pure-integer edge-aware bilateral weighting and `Cg / Co` via **Sharp-Squared Joint-Bilateral** (`1 / (4 + ΔY²)`) + **local 3D Chroma-from-Luma (`CfL-3D`)** regression from already-decoded 3D neighbors, with cross-channel `|eY| / |eCg|` context conditioning.
3. **Shared 3-Channel 32-Context 56-Symbol Persistent 256-Stream 11-Bit rANS**:
   - Shares just three compact `RgbSymTable32` frequency tables (`Y`, `Cg`, `Co`, `0.02–0.08 bpp` total header) across all LoD & checkerboard waves inside one persistent 256-stream 11-bit rANS bitstream, loaded into `__constant__` memory on CUDA for single-cycle LUT lookups.

---

## 2. Official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless & Tesla T4 Benchmark

- **GPU Hardware**: NVIDIA Tesla T4 (`sm_75`, 40 SMs, 15,360 MiB), Driver `580.82.07`, CUDA `13.0 (V13.0.88)`.
- **Timing Protocol**: Median of 3 timed runs after 1 warm-up run (`bench_track_c_cuda.cu`, full device decode including H2D/D2H transfers for each engine).
- **Baselines**: Official GitHub MPEG G-PCC `release-v23.0-rc2` CTC lossless configs (`PredT` & `RAHT`, `YCgCo-R`, `LoD=12`), `PCC3 v4` (old `--order-free`), and `PCC4 Track B` (CPU max `--order-free`).
- **Verification**: Every single point `(x, y, z, r, g, b)` asserted **100% bit-identical (`CPU == GPU == Original`)** on all 7 datasets (`7/7 EXACT`).

### 2.1 End-to-End Total Compression (bpp) & Tesla T4 Decode Throughput

| Dataset | Points | `PCC3 v4` (Old) | `G-PCC v23` RAHT | `G-PCC v23` PredT CTC | `PCC4 Track B` (CPU Max) | **`PCC4 Track C` (GPU)** | **vs G-PCC PredT** | **vs G-PCC RAHT** | **T4 Total Decode** | **T4 Speed** | `CPU==GPU` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `longdress_vox10_1300` | 857,966 | 14.4561 | 12.5042 | 12.2994 | 11.1283 | **11.8624** | **−3.55%** | **−5.13%** | **75.39 ms** | **11.4 M/s** (13.3 FPS) | `EXACT` |
| `loot_vox10_1200` | 805,285 | 8.2224 | 7.7008 | 6.7686 | 6.2021 | **6.8335** | +0.96% | **−11.26%** | **69.64 ms** | **11.6 M/s** (14.4 FPS) | `EXACT` |
| `redandblack_vox10_1550` | 757,691 | 12.0836 | 10.4709 | 10.0323 | 9.1091 | **9.7511** | **−2.80%** | **−6.87%** | **69.26 ms** | **10.9 M/s** (14.4 FPS) | `EXACT` |
| `soldier_vox10_0690` | 1,089,091 | 9.3618 | 8.4336 | 7.6733 | 6.9045 | **7.5854** | **−1.15%** | **−10.06%** | **107.54 ms** | **10.1 M/s** (9.3 FPS) | `EXACT` |
| **8iVFB v2 4-Cloud Avg** | **877,508** | **11.0310** | **9.7774** | **9.1934** | **8.3360** | **9.0081** | **−2.02%** | **−7.87%** | **80.46 ms** | **11.0 M/s** (12.4 FPS) | `4/4 EXACT` |
| **`dancer_vox11` (Owlii 11-bit)** | **2,592,758** | 9.5487 | — | 8.3791 | 7.3439 | **7.9051** | **−5.66%** | — | **203.69 ms** | **12.7 M/s** (4.9 FPS) | `EXACT` |
| `scannet_test_033` (Indoor) | 583,854 | 12.7664 | 14.4663 | 14.1200 | 12.2740 | **14.0785** | **−0.29%** | **−2.68%** | **103.80 ms** | **5.6 M/s** | `EXACT` |
| `sensat_urban_test_040` (Urban) | 668,500 | 15.8448 | 15.8366 | 15.4295 | 14.0703 | **15.2768** | **−0.99%** | **−3.53%** | **111.35 ms** | **6.0 M/s** | `EXACT` |

> **Key Takeaway**: Despite being **100% GPU-parallel** with zero sequential per-point context adaptation and zero external weights, `PCC4 Track C` beats official MPEG G-PCC `tmc13 v23.0-rc2` CTC Lossless (`PredT`) on **6 of 7 datasets** (`−2.02%` on 8iVFB v2 average, **`−5.66%` on 2.59M-point 11-bit `dancer_vox11`**), beats G-PCC `RAHT` on **6/6 tested datasets (`−7.87%` on 8iVFB v2)**, and slashes old `PCC3 v4` size by **−18.34%** while decoding dense volumetric frames at **10.1–12.7 M pts/s** on Tesla T4.

### 2.2 Per-Engine Breakdown: `OctGPU` (Geometry) vs `RgbGPU` (Lossless RGB)

| Dataset | `G-PCC` Geom | **`OctGPU` bpp** | **T4 `OctGPU` ms (M/s)** | `G-PCC` PredT RGB | **`RgbGPU` bpp** | **T4 `RgbGPU` ms (M/s)** |
|---|---:|---:|---:|---:|---:|---:|
| `longdress_vox10_1300` | 0.7457 | 0.7748 | **37.90 ms** (**22.6 M/s**) | 11.5537 | **11.0876** *(−4.03%)* | **37.49 ms** (**22.9 M/s**) |
| `loot_vox10_1200` | 0.7076 | 0.7390 | **36.54 ms** (**22.0 M/s**) | 6.0610 | 6.0945 *(+0.55%)* | **33.10 ms** (**24.3 M/s**) |
| `redandblack_vox10_1550` | 0.8285 | 0.8573 | **34.31 ms** (**22.1 M/s**) | 9.2038 | **8.8938** *(−3.37%)* | **34.95 ms** (**21.7 M/s**) |
| `soldier_vox10_0690` | 0.7428 | 0.7537 | **50.86 ms** (**21.4 M/s**) | 6.9305 | **6.8316** *(−1.43%)* | **56.68 ms** (**19.2 M/s**) |
| **`dancer_vox11` (Owlii 11-bit)** | 0.6349 | **0.5828** *(−8.21%)* | **101.71 ms** (**25.5 M/s**) | 7.7442 | **7.3222** *(−5.45%)* | **101.98 ms** (**25.4 M/s**) |
| `scannet_test_033` | 3.5711 | 4.2038 | **78.76 ms** (**7.4 M/s**) | 10.5489 | **9.8747** *(−6.39%)* | **25.04 ms** (**23.3 M/s**) |
| `sensat_urban_test_040` | 3.8807 | 3.9706 | **71.38 ms** (**9.4 M/s**) | 11.5488 | **11.3062** *(−2.10%)* | **39.98 ms** (**16.7 M/s**) |

---


### 2.3 Bidirectional CUDA GPU Encode (`gpu_pcc4_cuda_enc.cuh`) vs Single-Core CPU Encode

Both `OctGPU` (transposed zero-atomic shared-memory pure-integer Diagonal-Newton trainer + exact 3-pass 20-class stable GPU partition + 256-stream 8-warp Binary rANS encode) and `RgbLodGPU` (parallel wave neighbor/prediction/atomic histogram + 256-stream 8-warp Symbol rANS encode) execute on Tesla T4 (`sm_75`) with **100.000% bit-for-bit identical output (`gblob`, `perm`, `rblob`, `chY` exact match)** to the CPU encoders across all 7 datasets:

| Dataset | Points | CPU Encode (1c) | **T4 `OctGPU` Enc** | **T4 `RgbGPU` Enc** | **T4 Total Enc** | **Enc Speedup** | **T4 Total Dec (M/s)** | `Enc==CPU` / `Dec==CPU` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `longdress_vox10_1300` | 857,966 | 15,817.3 ms | 984.3 ms | **139.4 ms** | **1,123.8 ms** | **14.1×** | **68.11 ms (12.6 M/s)** | `EXACT` / `EXACT` |
| `loot_vox10_1200` | 805,285 | 14,766.3 ms | 937.9 ms | **83.4 ms** | **1,021.4 ms** | **14.5×** | **61.00 ms (13.2 M/s)** | `EXACT` / `EXACT` |
| `redandblack_vox10_1550` | 757,691 | 14,755.8 ms | 870.2 ms | **81.5 ms** | **951.7 ms** | **15.5×** | **59.17 ms (12.8 M/s)** | `EXACT` / `EXACT` |
| `soldier_vox10_0690` | 1,089,091 | 19,243.3 ms | 1,093.4 ms | **134.9 ms** | **1,228.2 ms** | **15.7×** | **85.31 ms (12.8 M/s)** | `EXACT` / `EXACT` |
| **`dancer_vox11` (11-bit)** | **2,592,758** | **34,140.0 ms** | 1,306.1 ms | **287.1 ms** | **1,593.2 ms** | **21.4×** | **205.32 ms (12.6 M/s)** | `EXACT` / `EXACT` |
| `scannet_test_033` | 583,854 | 21,469.3 ms | 1,253.4 ms | **67.2 ms** | **1,320.6 ms** | **16.3×** | **100.85 ms (5.8 M/s)** | `EXACT` / `EXACT` |
| `sensat_urban_test_040` | 668,500 | 24,313.5 ms | 1,224.0 ms | **117.7 ms** | **1,341.7 ms** | **18.1×** | **101.85 ms (6.6 M/s)** | `EXACT` / `EXACT` |

> **Why CPU Encode == CUDA Encode Bit-for-Bit**: Because two's-complement 64-bit integer addition (`int64_t`) is strictly associative and commutative, the transposed shared-memory Diagonal-Newton gradient/Hessian sums and `nl1/nl2` calibration histograms on Tesla T4 produce bit-for-bit identical integers to sequential CPU summation across all 28 iterations and all 20 $S_3$ classes.

---

## 3. End-to-End `Pcc3Container` CPU ↔ CUDA Cross-Decode & SHA-256 Parity

Compiled twice from the exact same `pcc3_container.hpp` source (once with `g++ -march=x86-64` CPU-only, once with `-DPCC3_USE_CUDA` + `nvcc -arch=sm_75 pcc3_gpu_dispatch.cu`):

| Dataset | Archive Size (bpp) | Archive SHA-256 (CPU Build == CUDA Build) | CPU `unpack(CUDA .pcc3)` | CUDA `unpack(CPU .pcc3)` *(cold E2E)* | Parity |
|---|---:|---|---:|---:|:---:|
| `longdress_vox10_1300.ply` | 1,272,564 B (`11.8659`) | `b2454b225b66e66361d41d4c644f93d3e9c2d9229ae324f53cb54f1a6f5a39cb` | 5,212.6 ms (`EXACT`) | **501.6 ms** (**10.4×**) (`EXACT`) | **SHA-256 MATCH** |
| `scannet_test_033.ply` | 1,027,839 B (`14.0835`) | `6fc6febc3f49ec06576ad0acfe12e7b22e8f152540abeb0d710132b2587109b0` | 6,285.0 ms (`EXACT`) | **503.5 ms** (**12.5×**) (`EXACT`) | **SHA-256 MATCH** |

- **Cross-ISA CPU Determinism (`-march=x86-64` == `-march=native`)**: 5/5 E2E tests (`edge_dups_of_gpu`, `edge_empty_octgpu`, `longdress_of_gpu`, `longdress_of_max_regr`, `scannet_of_gpu`) pass with identical FNV-1a hashes and **zero compiler warnings** under `-O3 -std=c++17 -Wall -Wextra -fwrapv -ffp-contract=off`.

---

## 4. Key Negative Findings & Ablation Lessons

1. **Per-Phase rANS Stream Flushing (`+1.66 bpp` Penalty)**: Flushing 256 rANS states at every octree phase/level inflated `longdress` geometry from `~0.77` to `2.69 bpp`. Switching to a **single persistent 256-stream (8-warp) rANS bitstream** across all 80 phases eliminated `99%` of flush overhead (`0.005–0.022 bpp`).
2. **Full 48-Way $O_h$ vs Exact 6-Way $S_3$ Symmetry (`+0.09 bpp` Penalty)**: Applying full $O_h$ reflections in `OctGPU` scrambled touching (`+1`, 1-voxel-away) and opposite (`-1`, 2-voxel-away) parent faces relative to a child octant's corner inside its parent. Restricting to the true symmetry group **$S_3$ (order 6)** yielded **20 exact face-topology classes** and immediately recovered `−0.09 bpp`.
3. **4-Superclass Popcount Collapse Ablation (`+0.121 bpp` Regression)**: Attempting to shrink model side-information by collapsing the 20 $S_3$ classes into 4 popcount classes degraded `longdress` payload by `+0.121 bpp`, because opposing-face bridges and adjacent-face corners require opposite convolutional kernels. Keeping all 20 $S_3$ classes with `NF = 96` + Rice-$k{=}2$ weight packing proved strictly superior (`0.03–0.06 bpp` total model cost).
4. **Damped Diagonal-Newton Stability**: With `NF = 96` correlated binary neighborhood features (`λ_max ≈ 40 × diag`), naive diagonal Newton (`damp = 0.25`) diverged catastrophically (`12.07 bpp` at `d = 0`). Pure-integer fixed-point damping (`~0.025–0.030`) with `184/256` momentum guaranteed monotone convergence on all 7 datasets.

---

## 5. Usage & Container Integration

`PCC4 Track C` activates automatically in `Pcc3Container` for `--order-free --profile gpu`:

```bash
# Build with CUDA (sm_75+, pcc3 CLI dispatches CUDA decode automatically)
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
ninja -C cpp/build pcc3

# Encode & self-verify with PCC4 Track C (OctGPU + RgbLodGPU, CPU == CUDA SHA-256 bit-exact)
./cpp/build/pcc3 pack longdress_vox10_1300.ply longdress_gpu.pcc3 --order-free --profile gpu --verify

# Decode (auto-dispatches 'OG4\x01' + CM_GPU_RGB_LOD on GPU when built with CUDA, or bit-exact CPU fallback)
./cpp/build/pcc3 unpack longdress_gpu.pcc3 longdress_dec.ply
```

- **Full Backward Compatibility**: Existing Track B (`'OC4'` / `CM_RGB_LOD_P4`), legacy order-free (`0xC3` / `CM_RGB_GRP`), and ordered Tier 2 (`--profile gpu` without `--order-free`) bitstreams remain 100% unaffected and decodable.
