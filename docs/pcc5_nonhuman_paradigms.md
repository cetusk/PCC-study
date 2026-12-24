# PCC5: Non-Human-Paradigm Exploration — Signed Biharmonic Filtering & 3D-LZ Exact Neighbor Copy

> **TL;DR**: Stepping outside human-intuitive priors baked into existing lossless 3D point cloud codecs (non-negative convex interpolation, independent channel residuals, smooth-field assumptions) led us to test **three unconventional pure-integer zero-weight tracks** across 7 standard RGB+Geometry benchmarks and 3 KITTI LiDAR scales. Two mechanisms in Track 1 — **Signed Negative-Weight 3D Biharmonic Outer-Ring Filtering ($\Delta^2 f = 0$)** and **MDL-Gated 3D-LZ Exact Neighbor Copy** — are now integrated into `PCC5` (`LodCheckerboardRgbV4`, `CM_RGB_LOD_P5 = 9`) with **100% backward compatibility** for legacy `CM_RGB_LOD_P4` (`LoD-V3`) archives, **zero floats / zero `libm`**, and **bit-exact cross-ISA + WASM32 SHA-256 parity**:
>
> - **8iVFB v2 (4-cloud average)**: **`8.165 bpp`** total (**−11.18%** vs official MPEG G-PCC `tmc13 v23.0-rc2` CTC `9.193 bpp`, **−0.174 bpp** vs `PCC4 LoD-V3`).
> - **Owlii 11-bit `dancer_vox11` (2.59M pts, XYZ+RGB CTC)**: **`6.616 bpp`** total (**−21.04%** vs G-PCC `8.379 bpp`, **−0.732 bpp** vs `PCC4`).
> - **ScanNet `scannet_test_033` (584k pts)**: **`8.042 bpp`** total (**−43.05%** vs G-PCC `14.120 bpp`, **−4.257 bpp** vs `PCC4`, RGB **`4.715 bpp`** = **−55.30%** vs G-PCC!).
> - **SensatUrban `sensat_urban_test_040` (669k pts)**: **`14.013 bpp`** total (**−9.18%** vs G-PCC `15.430 bpp`).

---

## 1. Motivation: Breaking Human-Intuitive Priors in 3D Codecs

Every classical order-free 3D attribute codec — MPEG G-PCC `PredT`, `RAHT`, and our own `PCC4 LoD-V3` (`AttrOnlineBlend4`, which clamped $w_j \ge 32$) — implicitly enforces three "common-sense" constraints:

1. **Convex-hull interpolation ($w_j \ge 0, \sum w_j = 1$)**: A voxel's predicted color can never overshoot its immediate neighbors. Yet on any curved intensity surface or periodic textile/grain pattern, the discrete **biharmonic PDE** ($\Delta^2 f = 0$) requires **negative outer-ring weights** ($\hat{f}_0 \approx \frac{5}{4}\bar{f}_{\text{inner}} - \frac{1}{4}\bar{f}_{\text{outer}}$).
2. **Smooth-field residual bias**: Treating every voxel as a sample of a continuous signal wastes 10–15 bits encoding `(eY, eCg, eCo)` jumps at sharp boundaries of mesh-baked / piecewise-constant 3D scans (`ScanNet`, `Owlii`), even when the exact 24-bit RGB triple already exists at an adjacent decoded neighbor.
3. **Approximate cross-channel regression**: `PCC4 LoD-V3` estimated `(Y, Cg) -> Co` with damped scalar covariances rather than exact 2×2 normal equations.

We empirically prototyped **all three** non-human directions we hypothesized — **Track 1 (Biharmonic + 2×2 CfL-3D + 3D-LZ Copy)**, **Track 2 (Cross-Scale 3×3 Adjugate Macro-SDF Octree)**, and **Track 3 (Non-Local 3D Manifold Texture Patch Dictionary / 3D-IBC)** — plus four auxiliary structural probes (Spherical-Harmonic normal lighting, multiplicative albedo-ray, global 1D color-line, and Morton LRU color cache). Below we report **every exact serialized measurement, both breakthroughs and honest negative findings**.

---

## 2. Production Integration: `LodCheckerboardRgbV4` (`CM_RGB_LOD_P5 = 9`)

Implemented in [`cpp/include/pcc3/attr_lod_pcc4.hpp`](../cpp/include/pcc3/attr_lod_pcc4.hpp) and wired into [`cpp/include/pcc3/pcc3_container.hpp`](../cpp/include/pcc3/pcc3_container.hpp) as `ColMode::CM_RGB_LOD_P5 = 9` (while preserving full decode support for legacy `ColMode::CM_RGB_LOD_P4 = 8`):

### 2.1 Signed Negative-Weight 3D Biharmonic Outer-Ring Filter
On `Wave-1` (odd-parity voxels at finest scale `shift = 0`), **all 24 knight-move neighbors** $(x \pm 2, y \pm 1, z)$ and permutations have **opposite (even) parity** — meaning **100% of them are already decoded** in the 3D checkerboard schedule! On `Wave-0` (even parity), the 6 axis-2 neighbors $(x \pm 2, y, z)$ provide an outer ring and ray extrapolation $2f(x+e) - f(x+2e)$.

Replacing the non-negative `AttrOnlineBlend4` with pure-integer `SignedAffineBlend<6>` (weights clamped to `[-2048, +3072]` in Q10 around the inner face-mean base) lets online NLMS directly learn the universal biharmonic negative weight ($w_{\text{knight}} \approx -0.22\text{ to }-0.25$) without any external model or floating-point math.

### 2.2 Exact Pure-Integer 2×2 Regularized Normal Equations (`(Y, Cg) -> Co`)
Instead of independent damped scalar slopes, `LodCheckerboardRgbV4` solves the exact 2×2 integer regularized normal equations for `(Y, Cg) -> Co`:
$$A = \frac{\text{Var}(Y) + \lambda}{256},\quad B = \frac{\text{Cov}(Y, C_g)}{256},\quad C = \frac{\text{Var}(C_g) + \lambda}{256},\quad D = AC - B^2$$
with Q8 Cramér slopes $\beta_Y, \beta_{C_g} \in [-384, +384]$ clamped purely in `int64_t`.

### 2.3 1-Bit Header MDL-Gated 3D-LZ Exact Neighbor Copy (Cap-6 Spatial Dictionary)
When `use_3dlz_copy = 1` and a voxel's decoded spatial neighborhood contains $\ge 2$ distinct colors, `LodCheckerboardRgbV4` ranks up to `cap_c = 6` unique neighbor `(Y, Cg, Co)` triples by `(min_d2, -freq, |y - predY|)` and codes a single KT-adapted copy flag plus a short unary slot index (`0..cap_c-1`). On a hit, all three residual channels `(eY, eCg, eCo)` are skipped completely.

**Fast Zero-Overhead Encoder Mode Selector (`probe_copy_mode`)**:
A single `< 2 ms` linear scan over Morton-sorted RGB triples measures adjacent exact equality (`m_adj`) and 4-point window equality (`m_w4`):

| Dataset | Morton `m_adj%` | Morton `m_w4%` | Selected Mode | Single-Pass? |
| :--- | ---: | ---: | :--- | :---: |
| `longdress_vox10_1300` | `1.1%` | `2.7%` | `Biharmonic` (`copy=0`) | Yes |
| `sensat_urban_test_040` | `1.8%` | `4.1%` | `Biharmonic` (`copy=0`) | Yes |
| `redandblack_vox10_1550` | `4.4%` | `9.7%` | `Biharmonic` (`copy=0`) | Yes |
| `soldier_vox10_0690` | `5.5%` | `12.8%` | `Biharmonic` (`copy=0`) | Yes |
| `loot_vox10_1200` | `8.5%` | `19.1%` | `Biharmonic` (`copy=0`) | Yes |
| `dancer_vox11_00000001` | **`14.5%`** | **`30.5%`** | **`Biharmonic+3DLZ` (`copy=1`)** | Yes |
| `scannet_test_033` | **`36.8%`** | **`56.3%`** | **`Biharmonic+3DLZ` (`copy=1`)** | Yes |

- `m_adj >= 12% && m_w4 >= 25%` → `copy = 1` (single pass).
- `m_adj <= 9% && m_w4 <= 21%` → `copy = 0` (single pass).
- Only in the narrow borderline gray zone (`9% < m_adj < 12%` or `21% < m_w4 < 25%`) does the encoder run a 2-mode MDL trial and emit the strictly shorter bitstream.

---

## 3. Verified End-to-End Serialized Results (`Pcc3Container --order-free`)

All numbers below are **full serialized `.pcc3` archive bitrates** (including container headers/footers, `OctV6` geometry, and `PCC5` RGB), verified **7/7 multiset bit-exact**, **7/7 `-march=x86-64 == -march=native` SHA-256 identical**, and **6/6 `WASM32 (LLVM) == Native x86-64 (GCC)` SHA-256 identical** (plus legacy `CM_RGB_LOD_P4` decode verified exact on both Native and WASM32).

| Dataset | Points | G-PCC v23 CTC Total | PCC4 (`LoD-V3`) Total | **PCC5 Total (Geom + RGB)** | **PCC5 vs PCC4** | **PCC5 vs G-PCC** | RGB Mode | Enc / Dec (1T) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `longdress_vox10_1300` | 857,966 | 12.299 | 11.130 | **10.861** *(0.629 + 10.229)* | **−0.269** | **−11.69%** | `Biharmonic` | 4.8s / 4.3s |
| `loot_vox10_1200` | 805,285 | 6.769 | 6.204 | **6.079** *(0.591 + 5.484)* | **−0.125** | **−10.19%** | `Biharmonic` | 4.1s / 3.8s |
| `redandblack_vox10_1550` | 757,691 | 10.032 | 9.113 | **8.960** *(0.706 + 8.249)* | **−0.153** | **−10.69%** | `Biharmonic` | 4.2s / 3.9s |
| `soldier_vox10_0690` | 1,089,091 | 7.673 | 6.908 | **6.758** *(0.622 + 6.133)* | **−0.150** | **−11.92%** | `Biharmonic` | 5.8s / 5.3s |
| **8iVFB v2 Average** | 877,508 | **9.193** | **8.339** | **8.165** *(0.637 + 7.524)* | **−0.174** | **−11.18%** | `Biharmonic` | 4.7s / 4.3s |
| `dancer_vox11` *(XYZ+RGB CTC)* | 2,592,758 | 8.379 | 7.348 | **6.616** *(0.513 + 6.101)* | **−0.732** | **−21.04%** | `Biharm+3DLZ` | 12.5s / 11.3s |
| `scannet_test_033` | 583,854 | 14.120 | 12.299 | **8.042** *(3.321 + 4.715)* | **−4.257** | **−43.05%** | `Biharm+3DLZ` | 7.2s / 6.8s |
| `sensat_urban_test_040` | 668,500 | 15.430 | 14.071 | **14.013** *(3.485 + 10.523)* | **−0.058** | **−9.18%** | `Biharmonic` | 8.5s / 8.1s |

*(Note: `dancer_vox11_00000001.ply` also ships with float32 `nx, ny, nz` + `alpha`; when preserving all 10 raw PLY properties end-to-end, `Pcc3Container` also passes `EXACT` and `x86-64 == native` parity at `71.576 bpp`.)*

---

## 4. Tracks 2 & 3 + Falsified Hypotheses (Complete Scientific Record)

To avoid survivorship bias, we report all additional non-human paradigms we built and measured with exact serialized/causal tests:

### 4.1 Track 2: Cross-Scale Pure-Integer 3×3 Adjugate Macro-SDF Octree (Bounded Win, Not Merged)
We augmented `OctreeCheckerboardV6` with an exact integer 3×3 covariance adjugate plane-normal estimator on the parent 3×3×3 neighborhood, computing signed distance from each child voxel to the macro-plane (`10/10 EXACT` round-trip):
- **`scannet_033` (sparse planar indoor)**: `3.3210 → 3.2947 bpp` (**−0.0264 bpp**, −7.74% vs G-PCC `3.5710`).
- **`sensat_040` (sparse urban)**: `3.4848 → 3.4821 bpp` (**−0.0027 bpp**).
- **`dancer_11`**: `0.4913 → 0.4909 bpp` (**−0.0004 bpp**).
- **Dense 8iVFB (4 clouds)**: `+0.0002 to +0.0004 bpp` (neutral — `OctAdaConv3D<180>` already spans the dense 5×5×5 planar tangent).
- **KITTI 1cm / 2cm / 5cm**: `+0.0059 to +0.0134 bpp` (negative — 64-ring LiDAR scans are 1D ring curves, not 2D planes).
- **Decision**: Kept `OctV6` untouched in production to avoid geometry bitstream format churn for a `0.000–0.026 bpp` sparse-only delta.

### 4.2 Track 3: Non-Local 3D Manifold Texture Patch Dictionary / 3D-IBC (Structural Negative Finding)
Inspired by HEVC/VVC Intra Block Copy (IBC) on 3D tangent patches:
- **Oracle upper bound** (4×4 tangent patches, 8,000-block dictionary × 4 rotations, separation $\ge 16$ voxels): local MAD drops `4.38 → 2.52` on `longdress` (`41.9%` of blocks beat local by > 1.5) and `5.24 → 3.55` on `sensat` (`42.6%`).
- **Explicit block pointer**: Addressing 32,000 rotated candidates costs `~15 bits / 14 voxels ≈ 1.07 bpp`, erasing the oracle MAD gain.
- **Strictly causal zero-bit retrieval** (matching top-5 3D patches using ONLY already-decoded Wave-0 even-parity voxels to predict Wave-1 odd-parity voxels): `longdress +0.030 bpp`, `loot +0.018 bpp`, `redandblack +0.031 bpp`, `soldier -0.006 bpp`, `sensat +0.075 bpp`.
- **Single-voxel 6-neighbor pattern hash**: `+0.004 to +0.021 bpp`.
- **Physical root cause**: Zero-bit retrieval from only the 8 even voxels suffers from **sub-voxel texture phase aliasing** (matching the low-pass even grid fails to lock the high-frequency odd-voxel phase). This explains why **local exact-copy `3D-LZ`** succeeds dramatically (`−4.26 bpp` on `scannet`, `−0.77 bpp` on `dancer`), whereas non-local continuous patch copy does not beat local `Biharmonic` filtering.

### 4.3 Additional Falsified Priors
- **Global Spherical-Harmonic Normal → Luminance shading**: Measured `R² = 0.02%–1.53%`, `corr(eY, dSH_normal) = 0.000` across all 6 clouds (multi-camera studio relighting + high-frequency albedo dominate shading residuals).
- **Global Multiplicative Albedo-Ray (`Cg * Y_i / Y_nbr`)**: Strictly worse than additive `YCoCg-R` on all 6 clouds (`+0.01 to +0.41 bpp`) because albedo edges break constant-chromaticity ratios.
- **Global Per-Voxel 1D Color-Line replacing `YCoCg-R`**: Helped high-chroma textures (`longdress −0.032`, `sensat −0.081`) but severely hurt low-chroma clouds (`loot +0.468`, `soldier +0.343`) because `YCoCg-R`'s 2:1 green-weighted luminance suppresses integer quantization noise on near-grayscale surfaces.
- **8-Slot Morton LRU Color Cache + Excluded-Mean Copy**: Plain spatial `Cap-6` (`dancer 6.089`, `scannet 4.715`) strictly beat both `Cap-8+LRU4` (`6.125`, `4.725`), `Cap-10+LRU8` (`6.144`, `4.726`), and excluded-mean copy (`6.137`, `5.109`).
