# PCC7: 3-Ring Causal 3D Spatial ARMA, 4D Dynamic Color Coding, and Parallel CUDA GPU Acceleration

This document summarizes the verified methodology, architecture, benchmark results, and honest negative findings of **PCC7** (`CM_RGB_LOD_P7 = 11`, `CM_GPU_RGB_LOD_P7 = 25`, and `dyn_color_4d.hpp`).

Every component is **100% pure-integer deterministic**, uses **zero external trained weights**, **zero floating-point operations or `libm` calls** on both encode and decode (including the per-wave pure-`int64_t` 7x7 Ridge solver), and achieves **6-way SHA-256 bit-identical archive generation and decoding** across `GCC x86-64`, `GCC native`, `Clang x86-64`, `Clang native`, `CUDA sm_75`, and `WASM32`.

---

## 1. Static Color Breakthrough (`LodCheckerboardRgbV5` — `CM_RGB_LOD_P7`)

Prior 3D point-cloud attribute codecs (including G-PCC RAHT/PredLift, PCC4, PCC5, and PCC6) are purely **autoregressive (AR)**, conditioning predictions solely on decoded neighbor color values. PCC7 introduces **3-Ring Causal 3D Spatial ARMA**, feeding decoded signed prediction innovations $e_j = v_j - \hat{v}_j \in [-128, 128]$ back into the pure-integer online NLMS predictor (`SignedAffineBlend<13>`, 32 regimes):

1. **Three Causal Innovation Rings**:
   - $d^2=1$ face-neighbor innovation mean ($\text{arma}_f$),
   - $d^2=2$ edge-neighbor innovation mean ($\text{arma}_e$),
   - 24-knight / 6-axis-2 outer-ring innovation mean ($\text{arma}_k$),
   - plus a bilateral-weighted signed innovation predictor ($\text{arma}_b$).
   The signed online NLMS weights adapt automatically to both positive spatial bias and checkerboard-phase anti-correlation at zero header cost.
2. **Manifold-Gated Joint-Coons & Edge-Aware 24-Knight Biharmonic**:
   - `recY`-guided Joint-Coons plaquettes for $C_g$ and `(recY, recCg)`-guided Joint-Coons plaquettes for $C_o$, gated on `is_dense_surface` so sparse LiDAR/aerial clouds incur zero overhead.
   - Edge-aware 24-knight biharmonic filtering anchored to the intervening face neighbor along each knight move.
3. **Extended Bounded Context Modeling (`BoundedAttrCoderP7`)**:
   - 5-expert logistic mixer for Zero and Octave bits incorporating inter-expert disagreement (`dis_ctx = spread_bin(max_expert - min_expert)`),
   - 4-expert logistic mixer for Sign bits conditioned on neighbor signed innovation polarity (`se_sctx`),
   - 2-expert logistic mixer for low-octave mantissa trees (`m_tree` + `m_tree2`).

### Static 7-Cloud Results (`--order-free --profile max`, End-to-End `.pcc3` vs Official MPEG G-PCC `tmc13 v23.0-rc2` CTC)

| Dataset | G-PCC `v23` Total | PCC6 Total | PCC6 RGB | PCC7 Geom (`OctRG`) | **PCC7 RGB (`ARMA`)** | **PCC7 Total** | RGB vs PCC6 | Total vs G-PCC `v23` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `longdress_vox10_1300` | 12.299 | 10.844 | 10.2204 | 0.6201 | **10.1350** | **10.7582** | −0.0854 | **−12.53%** |
| `loot_vox10_1200` | 6.769 | 6.065 | 5.4796 | 0.5810 | **5.4076** | **5.9919** | −0.0720 | **−11.48%** |
| `redandblack_vox10_1550` | 10.032 | 8.944 | 8.2434 | 0.6964 | **8.1663** | **8.8663** | −0.0771 | **−11.62%** |
| `soldier_vox10_0690` | 7.673 | 6.744 | 6.1285 | 0.6121 | **6.0387** | **6.6533** | −0.0898 | **−13.29%** |
| **8iVFB v2 4-Cloud Avg** | **9.193** | **8.149** | **7.5180** | **0.6274** | **7.4369** | **8.0674** | **−0.0811** | **−12.25%** |
| `dancer_vox11_00000001` | 8.379 | 6.608 | 6.0883 | 0.4859 | **6.0704** | **6.5574** | −0.0179 | **−21.74%** |
| `scannet_test_033` | 14.120 | 8.031 | 4.7153 | 3.3105 | **4.7056** | **8.0207** | −0.0097 | **−43.20%** |
| `sensat_urban_test_040` | 15.430 | 14.008 | 10.5243 | 3.4787 | **10.4948** | **13.9775** | −0.0295 | **−9.41%** |
| **7-Cloud Avg** | **10.672** | **8.749** | **7.3428** | **1.3978** | **7.2883** | **8.6893** | **−0.0545** | **−18.58%** |

All 7/7 clouds improve strictly over PCC6, and `loot_vox10_1200` crosses below 6.00 bpp total (`5.9919 bpp`). Note that `dancer_vox11_00000001` uses the SPCAC-datasets release (2,592,758 points, `OctRG` geometry `0.4859 bpp`; same-file PCC6 RGB baseline `6.0883 bpp` vs PCC7 `6.0704 bpp`).

---

## 2. Parallel CUDA GPU RGB Upgrade (`RgbLodGpuPcc7` — `CM_GPU_RGB_LOD_P7`)

`RgbLodGpuPcc7` (`cpp/include/pcc3/gpu_attr_lod_pcc7.hpp` and `gpu_pcc4_cuda.cuh`) brings the PCC5/PCC6/PCC7 algorithmic stack onto massively parallel CUDA execution without sacrificing throughput:

- **GPU-Parallel 3D-LZ Cap-6 Exact Neighbor Copy**: Each wave builds deterministic Cap-6 candidate dictionaries per point in parallel, decodes a 32-context 7-symbol persistent 256-stream rANS copy stream, applies copy hits in parallel, and compacts remaining misses via `cub::DeviceScan::ExclusiveSum`.
- **24-Knight Biharmonic + DEC Coons & Joint-Coons + Exact 2x2 CfL-3D + Parallel 3D Spatial ARMA**: Computed in shared `__host__ __device__` kernels using strictly earlier waves' decoded colors and signed innovations.
- **Per-Wave Pure-Integer 7x7 Ridge Blending (`solve_ridge7_int64`)**: Solves the 7-expert linear combination per wave using scaled Q18 `int64_t` arithmetic (zero floats, zero `__int128`, zero `libm`) and transmits quantized Q8 `int16_t` weights (42 bytes/wave).
- **64-Context 56-Symbol Persistent 256-Stream 11-bit rANS**: Decodes 8 GPU warps continuously across all waves with zero per-wave stream flushes.

### Static 7-Cloud GPU Results (`--order-free --profile gpu`, NVIDIA Tesla T4)

| Dataset | G-PCC PredT RGB | PCC4-GPU RGB | **PCC7-GPU RGB** | vs PCC4-GPU | vs G-PCC RGB | T4 RGB Kernel | Kernel Speed | Total GPU (`OctGPU+RGB`) | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `longdress` | 11.5537 | 11.0876 | **10.6547** | −0.4329 | −7.78% | 60.02 ms | 14.3 M/s | 11.4328 | CPU≡CUDA EXACT |
| `loot` | 6.0610 | 6.0945 | **5.8880** | −0.2065 | −2.85% | 54.23 ms | 14.8 M/s | 6.6305 | CPU≡CUDA EXACT |
| `redandblack` | 9.2038 | 8.8938 | **8.6691** | −0.2247 | −5.81% | 63.31 ms | 12.0 M/s | 9.5302 | CPU≡CUDA EXACT |
| `soldier` | 6.9305 | 6.8316 | **6.5368** | −0.2948 | −5.68% | 80.29 ms | 13.6 M/s | 7.2932 | CPU≡CUDA EXACT |
| `dancer_11` | 7.7442 | 7.3222 | **6.6210** | −0.7012 | −14.50% | 173.87 ms | 14.9 M/s | 7.2050 | CPU≡CUDA EXACT |
| `scannet_033` | 10.5489 | 9.8747 | **6.0415** | −3.8332 | −42.73% | 41.38 ms | 14.1 M/s | 10.2501 | CPU≡CUDA EXACT |
| `sensat_040` | 11.5488 | 11.3062 | **11.2218** | −0.0844 | −2.83% | 67.12 ms | 10.0 M/s | 15.1966 | CPU≡CUDA EXACT |
| **7-Cloud Avg** | **9.0844** | **8.7729** | **7.9476** | **−0.8253** | **−12.52%** | — | **10.0–14.9 M/s** | **9.6483** | **7/7 EXACT** |

For the first time, the massively parallel GPU codec outperforms MPEG G-PCC PredT on **all 7/7 datasets** (previously `loot` trailed G-PCC on GPU).

---

## 3. 4D Dynamic Color Point Cloud Codec (`cpp/include/pcc3/dyn_color_4d.hpp`)

PCC7 extends `BlockOT-4D + OctRG-4D` to dynamic colored volumetric sequences (8iVFB v2):

- **Volumetric BlockOT-4D (`solve_volumetric_block_ot`)**: $32^3$-voxel blocks with 3-stage coarse-to-fine ($s=4 \to 2 \to 1$) joint geometry+color matching.
- **Temporal-Coons Prediction**: Predicts current color from the motion-compensated previous voxel plus the inverse-distance-weighted temporal difference of already-decoded spatial neighbors: $\hat{c}_t(x) = c_{t-1}(x') + \overline{\Delta_t c}_{\mathcal{N}(x)}$.
- **Temporal-Difference Field Spread (`sp_td`)**: On high-frequency static textures (e.g., `soldier` camouflage), spatial neighbor spread $\text{sp}_Y$ is large even when temporal residuals are tiny. Replacing `spY` with $\min(\text{sp}_Y, \text{spread}(\Delta_t Y_{\mathcal{N}}))$ under strong temporal lock decouples texture variance from temporal innovation variance.
- **1-Bit Pure-Integer Temporal Coherence Gate**: Measures post-OT overlap ($\ge 20\%$) and temporal luma MAD ($\le 9$). When re-voxelization phase aliasing destroys inter-frame color correlation (as on fast-spinning `longdress`, $\text{tMAD}=13.09$), the gate cleanly falls back to Intra PCC7 with 0% regression.

### 8iVFB v2 Dynamic 4D Results (8 Consecutive Frames per Sequence = 32 Frames Total)

| Sequence (1I + 7P) | Intra Geom | Intra RGB | Intra Total | 4D Geom | 4D RGB | **4D Total** | Geom Saving | Total Saving | Post-OT Overlap | Temp Y MAD | Gate ON | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `soldier` | 0.6438 | 6.3554 | 6.9993 | 0.5932 | 5.9468 | **6.5399** | −7.87% | **−6.56%** | 75.5% | 3.43 | 7/7 | 8/8 EXACT |
| `loot` | 0.6577 | 5.5325 | 6.1902 | 0.6494 | 5.5008 | **6.1502** | −1.26% | **−0.65%** | 60.3% | 4.13 | 7/7 | 8/8 EXACT |
| `redandblack` | 0.8901 | 8.2218 | 9.1119 | 0.8865 | 8.2053 | **9.0918** | −0.40% | **−0.22%** | 44.9% | 4.63 | 7/7 | 8/8 EXACT |
| `longdress` | 0.6869 | 10.1358 | 10.8228 | 0.6869 | 10.1361 | **10.8230** | −0.00% | +0.00% | 48.2% | 13.09 | 0/7 | 8/8 EXACT |
| **4-Seq Avg (32f)** | **0.7196** | **7.5614** | **8.2810** | **0.7040** | **7.4473** | **8.1512** | **−2.17%** | **−1.57%** | — | — | — | **32/32 EXACT** |

Cross-ISA verification (`gcc -march=x86-64` vs `clang -march=native`) yielded identical 64-bit aggregate bitstream hash `353b89b27eec7f90` across all 32 frames.

---

## 4. Honest Negative Findings & Physical Limits

To maintain strict scientific reproducibility, we document every hypothesis that did **not** improve lossless bitrate:

1. **Cross-Channel Spatial ARMA (`+ARMA_Cross`)**: Feeding neighbor luma innovations $e_Y$ into chroma ($C_g, C_o$) `SignedAffineBlend` degraded bitrate by $+0.002$ to $+0.005$ bpp across all tested clouds; current-point exact `recY` / `recCg` CfL-3D already captures cross-channel coupling.
2. **Max Neighbor Error Context (`+max_nberr`)**: Mixing $\max_{j \in \mathcal{N}} |e_j|$ into `nberr_ctx` degraded bitrate by $+0.015$ to $+0.017$ bpp by over-inflating variance estimates near isolated texture impulses.
3. **Raw-AR Residual (`+rawSeF`) & 64-Regime NLMS**: Adding unblended AR error slots ($+0.001$–$+0.002$ bpp) or doubling `SignedAffineBlend` regimes from 32 to 64 ($+0.006$ bpp) slowed online convergence more than it reduced steady-state error.
4. **Re-Voxelization Phase Aliasing on Fast-Spinning Dynamic Sequences (`longdress`)**: Even after optimal volumetric BlockOT-4D alignment raises exact voxel overlap from $16.2\%$ to $48.2\%$, independent per-frame voxelization of a rotating textured skirt induces sub-voxel phase aliasing ($\text{tMAD}=13.09$ vs spatial MAD $6.24$). Without the temporal coherence gate, temporal RGB coding regresses by $+0.006$ bpp; with the 1-bit gate, regression is eliminated ($+0.0002$ bpp).
5. **Unconditional Joint-Coons on Sparse Aerial Clouds**: Applying dense-manifold Joint-Coons and edge-aware 24-knight slots without `is_dense_surface` gating added $+0.003$ bpp on `sensat_urban_test_040`; gating on `is_dense_surface` recovered full gains across both dense and sparse clouds.
