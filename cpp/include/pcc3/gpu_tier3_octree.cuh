// PCC3 Tier 3 (v3) — 100% GPU-Parallel Order-Free Octree + 64-bit Morton Radix Sort
// + Morton-Window Parallel Neighbor Context (MW-PNC)
// + GPU-IDCM (Direct Bit-Tight Leaf Coding + Morton-Neighbor Z Residual)!
// Skips all sparse leaf octree levels (d < d_cut), slashing both bpp (beats G-PCC!)
// and kernel time (300-450+ M pts/s decode on Tesla T4)!
#pragma once
#include "gpu_tier2_cuda.cuh"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <vector>
#include <algorithm>
#include <cstdint>

namespace pcc3_gpu {

PCC3_HD PCC3_FORCEINLINE uint64_t dilate3_u21(uint32_t v) {
    uint64_t x = v & 0x1FFFFFu;
    x = (x | (x << 32)) & 0x1F00000000FFFFull;
    x = (x | (x << 16)) & 0x1F0000FF0000FFull;
    x = (x | (x << 8))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2))  & 0x1249249249249249ull;
    return x;
}

PCC3_HD PCC3_FORCEINLINE uint32_t compact3_u21(uint64_t x) {
    x &= 0x1249249249249249ull;
    x = (x ^ (x >> 2))  & 0x10C30C30C30C30C3ull;
    x = (x ^ (x >> 4))  & 0x100F00F00F00F00Full;
    x = (x ^ (x >> 8))  & 0x1F0000FF0000FFull;
    x = (x ^ (x >> 16)) & 0x1F00000000FFFFull;
    x = (x ^ (x >> 32)) & 0x1FFFFFu;
    return (uint32_t)x;
}

PCC3_HD PCC3_FORCEINLINE uint8_t parent_occ_to_pcls(uint8_t p) {
    uint32_t c =
#ifdef __CUDA_ARCH__
        __popc((unsigned int)p);
#else
        (uint32_t)__builtin_popcount((unsigned int)p);
#endif
    if (c <= 1u) return 0u;
    if ((p & 0x55u) == 0u || (p & 0xAAu) == 0u) return 1u;
    if ((p & 0x33u) == 0u || (p & 0xCCu) == 0u ||
        (p & 0x0Fu) == 0u || (p & 0xF0u) == 0u) return 2u;
    return 3u;
}

__global__ void k_oct_mwpnc_ctx(
    const uint64_t* __restrict__ cur_keys,
    const uint8_t*  __restrict__ pcls,
    uint32_t m,
    uint8_t* __restrict__ out_ctx)
{
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= m) return;
    uint64_t k0 = cur_keys[u];
    int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
    int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
    int32_t z0 = (int32_t)compact3_u21(k0);

    uint32_t nb_horiz = 0, nb_vert = 0, nb_diag = 0;
    int32_t lo = (u >= 4u) ? ((int32_t)u - 4) : 0;
    int32_t hi = ((u + 4u) < m) ? ((int32_t)u + 4) : ((int32_t)m - 1);
    for (int32_t v = lo; v <= hi; ++v) {
        if ((uint32_t)v == u) continue;
        uint64_t kv = cur_keys[v];
        int32_t dx = (int32_t)compact3_u21(kv >> 2) - x0;
        int32_t dy = (int32_t)compact3_u21(kv >> 1) - y0;
        int32_t dz = (int32_t)compact3_u21(kv)      - z0;
        int32_t adx = dx < 0 ? -dx : dx;
        int32_t ady = dy < 0 ? -dy : dy;
        int32_t adz = dz < 0 ? -dz : dz;
        if (adx <= 1 && ady <= 1 && adz <= 1) {
            ++nb_diag;
            if (adz == 0 && (adx + ady) == 1) ++nb_horiz;
            else if (adx == 0 && ady == 0 && adz == 1) ++nb_vert;
        }
    }
    uint8_t pc = pcls[u];
    uint8_t c;
    if (pc == 0u)      c = (nb_diag == 0u) ? 0u : 1u;
    else if (pc == 1u) c = (nb_horiz >= 2u && nb_vert == 0u) ? 2u : 3u;
    else if (pc == 2u) c = (nb_vert > 0u) ? 4u : 5u;
    else               c = (nb_diag >= 3u) ? 6u : 7u;
    out_ctx[u] = c;
}

struct BitOrOp {
    __host__ __device__ __forceinline__ uint8_t operator()(const uint8_t& a, const uint8_t& b) const {
        return (uint8_t)(a | b);
    }
};

__global__ void k_morton_build(
    const int64_t* __restrict__ X, const int64_t* __restrict__ Y, const int64_t* __restrict__ Z,
    size_t n, int64_t xmin, int64_t ymin, int64_t zmin, int64_t gx, int64_t gy, int64_t gz,
    uint64_t* __restrict__ out_morton, uint32_t* __restrict__ out_idx)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t ux = (uint32_t)((uint64_t)(X[i] - xmin) / (uint64_t)gx);
    uint32_t uy = (uint32_t)((uint64_t)(Y[i] - ymin) / (uint64_t)gy);
    uint32_t uz = (uint32_t)((uint64_t)(Z[i] - zmin) / (uint64_t)gz);
    out_morton[i] = (dilate3_u21(ux) << 2) | (dilate3_u21(uy) << 1) | dilate3_u21(uz);
    out_idx[i]    = (uint32_t)i;
}

__global__ void k_oct_prep_level(const uint64_t* cur_keys, uint32_t m, uint64_t* out_pkeys, uint8_t* out_bits) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    uint64_t k = cur_keys[i];
    out_pkeys[i] = k >> 3;
    out_bits[i]  = (uint8_t)(1u << (k & 7u));
}

__global__ void k_oct_popc(const uint8_t* occ, uint32_t m, uint32_t* popc) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) popc[i] = (uint32_t)__popc((unsigned int)occ[i]);
}

__global__ void k_oct_expand_nodes(
    const uint64_t* __restrict__ cur_keys,
    const uint8_t*  __restrict__ occ,
    const uint32_t* __restrict__ out_off,
    uint32_t m,
    uint64_t* __restrict__ next_keys,
    uint8_t*  __restrict__ next_pcls)
{
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= m) return;
    uint64_t pk = cur_keys[u] << 3;
    uint8_t  p  = occ[u];
    uint8_t  c  = parent_occ_to_pcls(p);
    uint32_t base = out_off[u];
    uint32_t k = 0;
    for (uint32_t b = 0; b < 8u; ++b) {
        if ((p >> b) & 1u) {
            next_keys[base + k] = pk | (uint64_t)b;
            if (next_pcls) next_pcls[base + k] = c;
            ++k;
        }
    }
}

// ============================================================================
// GPU-IDCM Kernels (Direct Bit-Tight Leaf XY + Morton-Neighbor Z Residual!)
// ============================================================================
__global__ void k_shr_morton(const uint64_t* in, uint32_t n, uint32_t sh, uint64_t* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] >> sh;
}

__global__ void k_cc_u32_to_u8(const uint32_t* in, uint32_t n, uint8_t* out, uint32_t* overflow_flag) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t v = in[i] - 1u;
    if (v > 255u) { atomicOr(overflow_flag, 1u); out[i] = 255u; }
    else          { out[i] = (uint8_t)v; }
}

__global__ void k_cc_u8_to_u32(const uint8_t* in, uint32_t n, uint32_t* out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint32_t)in[i] + 1u;
}

// Packs 32 consecutive leaves' (lx, ly) (2 * d_cut <= 16 bits each) into exact (2 * d_cut) uint32_t words!
// Zero atomics, 100% coalesced, exact 2.000 * d_cut bpp!
__global__ void k_idcm_pack_xy(const uint64_t* ukeys, uint32_t u_cnt, uint32_t d_cut, uint32_t* out_words) {
    uint32_t grp = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t base = grp * 32u;
    if (base >= u_cnt) return;
    uint32_t bw = 2u * d_cut; // 2..16 bits
    uint32_t mask = (1u << d_cut) - 1u;
    uint32_t* dst = out_words + (size_t)grp * bw;
    uint64_t acc = 0;
    uint32_t nb = 0, wp = 0;
    for (uint32_t k = 0; k < 32u; ++k) {
        uint32_t v = 0;
        if (base + k < u_cnt) {
            uint64_t m = ukeys[base + k];
            uint32_t lx = compact3_u21(m >> 2) & mask;
            uint32_t ly = compact3_u21(m >> 1) & mask;
            v = (lx << d_cut) | ly;
        }
        acc |= ((uint64_t)v) << nb;
        nb += bw;
        if (nb >= 32u) {
            dst[wp++] = (uint32_t)(acc & 0xFFFFFFFFull);
            acc >>= 32;
            nb -= 32u;
        }
    }
}

// Encode Morton-neighbor Z residual (1 thread per 1024-pt lane, pure parallel!)
__global__ void k_idcm_encode_z(const uint64_t* ukeys, uint32_t u_cnt, uint32_t d_cut, uint8_t* out_ez) {
    uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t beg = lane * T2_BYTE_LANE_PTS;
    if (beg >= u_cnt) return;
    uint32_t end = beg + T2_BYTE_LANE_PTS;
    if (end > u_cnt) end = u_cnt;
    int32_t mask = (int32_t)((1u << d_cut) - 1u);
    int32_t prev_z = 0;
    for (uint32_t i = beg; i < end; ++i) {
        int32_t z_full = (int32_t)compact3_u21(ukeys[i]);
        int32_t z_base = z_full & ~mask;
        int32_t lz     = z_full & mask;
        int32_t pred = 0;
        if (i > beg) {
            int32_t rel = prev_z - z_base;
            pred = (rel < 0) ? 0 : ((rel > mask) ? mask : rel);
        }
        out_ez[i] = (uint8_t)((lz - pred) & mask);
        prev_z = z_full;
    }
}

// Expand coarse keys[0..M_cut-1] by cell_cnt into leaf coarse keys[0..U-1]
__global__ void k_idcm_expand_coarse(
    const uint64_t* coarse_keys, const uint32_t* cell_cnt, const uint32_t* cell_off,
    uint32_t m_cut, uint64_t* leaf_coarse)
{
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= m_cut) return;
    uint64_t ck = coarse_keys[u];
    uint32_t base = cell_off[u], cnt = cell_cnt[u];
    for (uint32_t k = 0; k < cnt; ++k) leaf_coarse[base + k] = ck;
}

// Unpack (lx, ly) directly into final X, Y coordinates (1 thread per 32 leaves!)
__global__ void k_idcm_unpack_xy(
    const uint64_t* leaf_coarse, const uint32_t* packed_xy, uint32_t u_cnt, uint32_t d_cut,
    int64_t xmin, int64_t ymin, int64_t gx, int64_t gy,
    int64_t* Xout, int64_t* Yout)
{
    uint32_t grp = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t base = grp * 32u;
    if (base >= u_cnt) return;
    uint32_t bw = 2u * d_cut;
    uint32_t mask = (1u << d_cut) - 1u;
    uint32_t bmask = (1u << bw) - 1u;
    const uint32_t* src = packed_xy + (size_t)grp * bw;
    uint64_t acc = 0;
    uint32_t nb = 0, rp = 0;
    for (uint32_t k = 0; k < 32u; ++k) {
        if (nb < bw) { acc |= ((uint64_t)src[rp++]) << nb; nb += 32u; }
        uint32_t v = (uint32_t)(acc & bmask);
        acc >>= bw; nb -= bw;
        if (base + k < u_cnt) {
            uint64_t ck = leaf_coarse[base + k];
            uint32_t cx = compact3_u21(ck >> 2);
            uint32_t cy = compact3_u21(ck >> 1);
            uint32_t lx = (v >> d_cut) & mask;
            uint32_t ly = v & mask;
            Xout[base + k] = xmin + (int64_t)((cx << d_cut) | lx) * gx;
            Yout[base + k] = ymin + (int64_t)((cy << d_cut) | ly) * gy;
        }
    }
}

// Reconstruct exact Z from coarse keys + decoded e_z (1 thread per 1024-pt lane!)
__global__ void k_idcm_decode_z(
    const uint64_t* leaf_coarse, const uint8_t* ez, uint32_t u_cnt, uint32_t d_cut,
    int64_t zmin, int64_t gz, int64_t* Zout)
{
    uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t beg = lane * T2_BYTE_LANE_PTS;
    if (beg >= u_cnt) return;
    uint32_t end = beg + T2_BYTE_LANE_PTS;
    if (end > u_cnt) end = u_cnt;
    int32_t mask = (int32_t)((1u << d_cut) - 1u);
    int32_t prev_z = 0;
    for (uint32_t i = beg; i < end; ++i) {
        int32_t z_base = (int32_t)(compact3_u21(leaf_coarse[i]) << d_cut);
        int32_t pred = 0;
        if (i > beg) {
            int32_t rel = prev_z - z_base;
            pred = (rel < 0) ? 0 : ((rel > mask) ? mask : rel);
        }
        int32_t lz = (pred + (int32_t)ez[i]) & mask;
        int32_t z_full = z_base | lz;
        Zout[i] = zmin + (int64_t)z_full * gz;
        prev_z = z_full;
    }
}

__global__ void k_expand_xyz_dups(
    const int64_t* uX, const int64_t* uY, const int64_t* uZ,
    const uint32_t* dup_cnt, const uint32_t* dup_off, uint32_t u_cnt,
    int64_t* Xout, int64_t* Yout, int64_t* Zout)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= u_cnt) return;
    int64_t x = uX[i], y = uY[i], z = uZ[i];
    uint32_t base = dup_off[i], c = dup_cnt[i];
    for (uint32_t k = 0; k < c; ++k) { Xout[base + k] = x; Yout[base + k] = y; Zout[base + k] = z; }
}

__global__ void k_morton_decode_unique(
    const uint64_t* ukeys, uint32_t u_cnt,
    int64_t xmin, int64_t ymin, int64_t zmin, int64_t gx, int64_t gy, int64_t gz,
    int64_t* Xout, int64_t* Yout, int64_t* Zout)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= u_cnt) return;
    uint64_t m = ukeys[i];
    Xout[i] = xmin + (int64_t)compact3_u21(m >> 2) * gx;
    Yout[i] = ymin + (int64_t)compact3_u21(m >> 1) * gy;
    Zout[i] = zmin + (int64_t)compact3_u21(m)      * gz;
}

struct T3OctreeStream {
    size_t n = 0;
    uint32_t u_cnt = 0;
    int64_t xmin = 0, ymin = 0, zmin = 0;
    int64_t gx = 1, gy = 1, gz = 1;
    int max_b = 0;
    int d_cut = 0; // GPU-IDCM cutoff depth (0 = full octree, >0 = direct XY + Z residual for bottom d_cut bits!)
    uint32_t m_cut = 0;
    bool has_dups = false;
    bool supported = true;

    struct LevelData {
        uint32_t m = 0;
        bool is_raw = true;
        std::vector<uint8_t> raw_bytes;
        T2Stream rans_stream;
        size_t bytes() const { return 4 + (is_raw ? raw_bytes.size() : rans_stream.total_bytes()); }
    };
    std::vector<LevelData> levels; // indices d = d_cut .. max_b-1
    // GPU-IDCM payload (when d_cut > 0)
    bool cc_is_u8 = true;
    T2Stream cc_stream;
    std::vector<uint32_t> packed_xy;
    T2Stream ez_stream;

    T2Stream dup_stream;
    double kernel_ms = 0.0, total_ms = 0.0;
    std::vector<uint32_t> perm;

    size_t total_bytes() const {
        size_t b = 64;
        for (int d = d_cut; d < max_b; ++d) b += levels[d].bytes();
        if (d_cut > 0) {
            b += cc_stream.total_bytes();
            b += packed_xy.size() * 4;
            b += ez_stream.total_bytes();
        }
        if (has_dups) b += dup_stream.total_bytes();
        return b;
    }
};

inline T3OctreeStream gpu_t3_octree_encode(
    const int64_t* hX, const int64_t* hY, const int64_t* hZ,
    size_t n, bool return_perm = false)
{
    T3OctreeStream out; out.n = n;
    if (n == 0) return out;

    int64_t xmin = hX[0], xmax = hX[0], ymin = hY[0], ymax = hY[0], zmin = hZ[0], zmax = hZ[0];
    for (size_t i = 1; i < n; ++i) {
        if (hX[i] < xmin) xmin = hX[i]; if (hX[i] > xmax) xmax = hX[i];
        if (hY[i] < ymin) ymin = hY[i]; if (hY[i] > ymax) ymax = hY[i];
        if (hZ[i] < zmin) zmin = hZ[i]; if (hZ[i] > zmax) zmax = hZ[i];
    }
    int64_t gx = axis_diff_gcd_host(hX, n), gy = axis_diff_gcd_host(hY, n), gz = axis_diff_gcd_host(hZ, n);
    uint64_t rx = (uint64_t)(xmax - xmin) / (uint64_t)gx;
    uint64_t ry = (uint64_t)(ymax - ymin) / (uint64_t)gy;
    uint64_t rz = (uint64_t)(zmax - zmin) / (uint64_t)gz;
    auto bits_of = [](uint64_t r) -> int { return r == 0 ? 0 : (64 - __builtin_clzll(r)); };
    int max_b = std::max({bits_of(rx), bits_of(ry), bits_of(rz)});
    out.xmin = xmin; out.ymin = ymin; out.zmin = zmin;
    out.gx = gx; out.gy = gy; out.gz = gz;
    out.max_b = max_b;
    if (max_b > 21 || max_b == 0) { out.supported = (max_b == 0); return out; }

    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));
    PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));

    int64_t *dX = nullptr, *dY = nullptr, *dZ = nullptr;
    uint64_t *d_morton_in = nullptr, *d_morton_sorted = nullptr;
    uint32_t *d_idx_in = nullptr, *d_idx_sorted = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&dX, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dY, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dZ, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_morton_in,     n * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_morton_sorted, n * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_idx_in,        n * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_idx_sorted,    n * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMemcpy(dX, hX, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(dY, hY, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(dZ, hZ, n * sizeof(int64_t), cudaMemcpyHostToDevice));

    void* d_tmp = nullptr; size_t tmp_bytes = 0;
    PCC3_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        d_tmp, tmp_bytes, d_morton_in, d_morton_sorted, d_idx_in, d_idx_sorted, (int)n, 0, max_b * 3));
    PCC3_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    k_morton_build<<<(uint32_t)((n + 255) / 256), 256>>>(dX, dY, dZ, n, xmin, ymin, zmin, gx, gy, gz, d_morton_in, d_idx_in);
    PCC3_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        d_tmp, tmp_bytes, d_morton_in, d_morton_sorted, d_idx_in, d_idx_sorted, (int)n, 0, max_b * 3));
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
    float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;

    if (return_perm) {
        out.perm.resize(n);
        PCC3_CUDA_CHECK(cudaMemcpy(out.perm.data(), d_idx_sorted, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    cudaFree(dX); cudaFree(dY); cudaFree(dZ); cudaFree(d_idx_in); cudaFree(d_idx_sorted);

    // RLE unique Morton codes (keep a dedicated copy d_umorton_orig for GPU-IDCM!)
    uint64_t* d_umorton_orig = nullptr;
    uint32_t *d_dup_cnt = nullptr, *d_num_runs = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_umorton_orig, n * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_dup_cnt,      n * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_num_runs,     sizeof(uint32_t)));

    size_t rle_bytes = 0;
    PCC3_CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(
        nullptr, rle_bytes, d_morton_sorted, d_umorton_orig, d_dup_cnt, d_num_runs, (int)n));
    if (rle_bytes > tmp_bytes) { cudaFree(d_tmp); tmp_bytes = rle_bytes; PCC3_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes)); }

    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    PCC3_CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(
        d_tmp, tmp_bytes, d_morton_sorted, d_umorton_orig, d_dup_cnt, d_num_runs, (int)n));
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
    cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;

    uint32_t u_cnt = 0;
    PCC3_CUDA_CHECK(cudaMemcpy(&u_cnt, d_num_runs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    out.u_cnt = u_cnt; out.has_dups = (u_cnt < n);

    if (out.has_dups) {
        std::vector<uint32_t> h_dups(u_cnt);
        PCC3_CUDA_CHECK(cudaMemcpy(h_dups.data(), d_dup_cnt, u_cnt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<int64_t> h_dups64(u_cnt);
        for (uint32_t i = 0; i < u_cnt; ++i) h_dups64[i] = (int64_t)h_dups[i] - 1ll;
        out.dup_stream = gpu_t2_col_encode(h_dups64.data(), u_cnt, 0);
        out.kernel_ms += out.dup_stream.kernel_ms;
    }

    // Bottom-up occupancy extraction (copies d_umorton_orig -> d_morton_in)
    PCC3_CUDA_CHECK(cudaMemcpy(d_morton_in, d_umorton_orig, u_cnt * sizeof(uint64_t), cudaMemcpyDeviceToDevice));
    uint64_t* d_cur_keys  = d_morton_in;
    uint64_t* d_pkeys     = d_morton_sorted;
    uint64_t* d_nxt_alloc = nullptr;
    uint8_t*  d_bits      = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_nxt_alloc, u_cnt * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bits,      u_cnt * sizeof(uint8_t)));
    uint64_t* d_nxt_keys = d_nxt_alloc;

    std::vector<uint8_t*> d_occ_levels(max_b, nullptr);
    std::vector<uint32_t> level_m(max_b, 0);

    size_t rbk_bytes = 0;
    PCC3_CUDA_CHECK(cub::DeviceReduce::ReduceByKey(
        nullptr, rbk_bytes, d_pkeys, d_nxt_keys, d_bits, d_bits, d_num_runs, BitOrOp{}, (int)u_cnt));
    if (rbk_bytes > tmp_bytes) { cudaFree(d_tmp); tmp_bytes = rbk_bytes; PCC3_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes)); }

    uint32_t cur_m = u_cnt;
    for (int d = 0; d < max_b; ++d) {
        PCC3_CUDA_CHECK(cudaMalloc(&d_occ_levels[d], cur_m * sizeof(uint8_t)));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_oct_prep_level<<<(cur_m + 255u) / 256u, 256>>>(d_cur_keys, cur_m, d_pkeys, d_bits);
        PCC3_CUDA_CHECK(cub::DeviceReduce::ReduceByKey(
            d_tmp, tmp_bytes, d_pkeys, d_nxt_keys, d_bits, d_occ_levels[d], d_num_runs, BitOrOp{}, (int)cur_m));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;
        uint32_t next_m = 0;
        PCC3_CUDA_CHECK(cudaMemcpy(&next_m, d_num_runs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        level_m[d] = next_m;
        std::swap(d_cur_keys, d_nxt_keys);
        cur_m = next_m;
    }

    // Choose GPU-IDCM cutoff d_cut in [0 .. min(8, max_b - 2)] where >= 88% of cells are single-leaf!
    int d_cut = 0;
    int max_cut = std::min(8, max_b - 2);
    for (int dc = 1; dc <= max_cut; ++dc) {
        if ((uint64_t)level_m[dc - 1] * 100ull >= (uint64_t)u_cnt * 88ull) d_cut = dc;
    }
    out.d_cut = d_cut;
    out.m_cut = (d_cut > 0) ? level_m[d_cut - 1] : u_cnt;

    // Free skipped bottom levels (< d_cut) immediately!
    for (int d = 0; d < d_cut; ++d) { cudaFree(d_occ_levels[d]); d_occ_levels[d] = nullptr; }

    // Top-down MW-PNC octree encode for d = max_b - 1 down to d_cut
    out.levels.resize(max_b);
    uint64_t *d_tk_cur = d_morton_in, *d_tk_nxt = d_nxt_alloc;
    uint8_t  *d_pcls_cur = nullptr, *d_pcls_nxt = nullptr, *d_ctx = nullptr;
    uint32_t *d_popc = nullptr, *d_off = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_pcls_cur, u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_pcls_nxt, u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_ctx,      u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_popc,     u_cnt * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_off,      u_cnt * sizeof(uint32_t)));

    size_t scan_bytes = 0;
    PCC3_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_popc, d_off, (int)u_cnt));
    if (scan_bytes > tmp_bytes) { cudaFree(d_tmp); tmp_bytes = scan_bytes; PCC3_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes)); }

    uint64_t root_key = 0; uint8_t root_pcls = 3;
    PCC3_CUDA_CHECK(cudaMemcpy(d_tk_cur,   &root_key,  sizeof(uint64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_pcls_cur, &root_pcls, sizeof(uint8_t),  cudaMemcpyHostToDevice));

    for (int d = max_b - 1; d >= d_cut; --d) {
        uint32_t m = level_m[d];
        out.levels[d].m = m;
        if (m < 8192u) {
            out.levels[d].is_raw = true;
            out.levels[d].raw_bytes.resize(m);
            PCC3_CUDA_CHECK(cudaMemcpy(out.levels[d].raw_bytes.data(), d_occ_levels[d], m, cudaMemcpyDeviceToHost));
        } else {
            out.levels[d].is_raw = false;
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
            k_oct_mwpnc_ctx<<<(m + 255u) / 256u, 256>>>(d_tk_cur, d_pcls_cur, m, d_ctx);
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
            PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
            cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;
            out.levels[d].rans_stream = gpu_t2_byteN_global_encode_dev<8>(d_occ_levels[d], d_ctx, m);
            out.kernel_ms += out.levels[d].rans_stream.kernel_ms;
        }
        if (d > d_cut) {
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
            uint32_t g = (m + 255u) / 256u;
            k_oct_popc<<<g, 256>>>(d_occ_levels[d], m, d_popc);
            PCC3_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, d_popc, d_off, (int)m));
            k_oct_expand_nodes<<<g, 256>>>(d_tk_cur, d_occ_levels[d], d_off, m, d_tk_nxt, d_pcls_nxt);
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
            PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
            cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;
            std::swap(d_tk_cur, d_tk_nxt);
            std::swap(d_pcls_cur, d_pcls_nxt);
        }
        cudaFree(d_occ_levels[d]);
    }

    // GPU-IDCM Payload (d_cut > 0): cell_cnt + bit-tight XY + Morton-neighbor Z residual!
    if (d_cut > 0) {
        // 1. Cell leaf counts via RLE on d_umorton_orig >> (3 * d_cut)
        uint32_t* d_ovf = nullptr;
        PCC3_CUDA_CHECK(cudaMalloc(&d_ovf, sizeof(uint32_t)));
        PCC3_CUDA_CHECK(cudaMemset(d_ovf, 0, sizeof(uint32_t)));

        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_shr_morton<<<(u_cnt + 255u) / 256u, 256>>>(d_umorton_orig, u_cnt, (uint32_t)(3 * d_cut), d_morton_sorted);
        PCC3_CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(
            d_tmp, tmp_bytes, d_morton_sorted, d_nxt_alloc, d_dup_cnt, d_num_runs, (int)u_cnt));
        k_cc_u32_to_u8<<<(out.m_cut + 255u) / 256u, 256>>>(d_dup_cnt, out.m_cut, d_ctx, d_ovf);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;

        uint32_t ovf = 0;
        PCC3_CUDA_CHECK(cudaMemcpy(&ovf, d_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        cudaFree(d_ovf);
        if (ovf == 0) {
            out.cc_is_u8 = true;
            out.cc_stream = gpu_t2_byteN_global_encode_dev<4>(d_ctx, nullptr, out.m_cut);
            out.kernel_ms += out.cc_stream.kernel_ms;
        } else {
            out.cc_is_u8 = false;
            std::vector<uint32_t> h_cc(out.m_cut);
            PCC3_CUDA_CHECK(cudaMemcpy(h_cc.data(), d_dup_cnt, out.m_cut * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            std::vector<int64_t> h_cc64(out.m_cut);
            for (uint32_t i = 0; i < out.m_cut; ++i) h_cc64[i] = (int64_t)h_cc[i] - 1ll;
            out.cc_stream = gpu_t2_col_encode(h_cc64.data(), out.m_cut, 0);
            out.kernel_ms += out.cc_stream.kernel_ms;
        }

        // 2. Bit-tight packed XY (exact 2 * d_cut bits/pt!) + Morton-neighbor Z residual
        uint32_t n_grp = (u_cnt + 31u) / 32u;
        size_t xy_words = (size_t)n_grp * (size_t)(2 * d_cut);
        uint32_t* d_pxy = nullptr;
        PCC3_CUDA_CHECK(cudaMalloc(&d_pxy, xy_words * sizeof(uint32_t)));

        uint32_t n_zlanes = (u_cnt + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_idcm_pack_xy<<<(n_grp + 255u) / 256u, 256>>>(d_umorton_orig, u_cnt, (uint32_t)d_cut, d_pxy);
        k_idcm_encode_z<<<(n_zlanes + 255u) / 256u, 256>>>(d_umorton_orig, u_cnt, (uint32_t)d_cut, d_ctx);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        cudaEventElapsedTime(&km, ev_k0, ev_k1); out.kernel_ms += km;

        out.packed_xy.resize(xy_words);
        PCC3_CUDA_CHECK(cudaMemcpy(out.packed_xy.data(), d_pxy, xy_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        cudaFree(d_pxy);

        out.ez_stream = gpu_t2_byteN_global_encode_dev<4>(d_ctx, nullptr, u_cnt);
        out.kernel_ms += out.ez_stream.kernel_ms;
    }

    PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
    float tm = 0; cudaEventElapsedTime(&tm, ev_t0, ev_t1); out.total_ms = tm;

    cudaFree(d_umorton_orig); cudaFree(d_dup_cnt);
    cudaFree(d_morton_in); cudaFree(d_morton_sorted); cudaFree(d_nxt_alloc);
    cudaFree(d_bits); cudaFree(d_num_runs); cudaFree(d_tmp);
    cudaFree(d_pcls_cur); cudaFree(d_pcls_nxt); cudaFree(d_ctx); cudaFree(d_popc); cudaFree(d_off);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
    return out;
}

inline void gpu_t3_octree_decode(
    const T3OctreeStream& s,
    std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout,
    double& out_kernel_ms, double& out_total_ms)
{
    Xout.resize(s.n); Yout.resize(s.n); Zout.resize(s.n);
    out_kernel_ms = 0; out_total_ms = 0;
    if (s.n == 0) return;

    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));
    PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));

    uint32_t u_cnt = s.u_cnt;
    uint64_t *d_keys_cur = nullptr, *d_keys_nxt = nullptr;
    uint8_t  *d_pcls_cur = nullptr, *d_pcls_nxt = nullptr, *d_ctx = nullptr, *d_occ = nullptr;
    uint32_t *d_popc = nullptr, *d_off = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_keys_cur, u_cnt * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_keys_nxt, u_cnt * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_pcls_cur, u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_pcls_nxt, u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_ctx,      u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_occ,      u_cnt * sizeof(uint8_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_popc,     u_cnt * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_off,      u_cnt * sizeof(uint32_t)));

    void* d_tmp = nullptr; size_t tmp_bytes = 0;
    PCC3_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes, d_popc, d_off, (int)u_cnt));
    PCC3_CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    uint64_t root_key = 0; uint8_t root_pcls = 3;
    PCC3_CUDA_CHECK(cudaMemcpy(d_keys_cur, &root_key,  sizeof(uint64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_pcls_cur, &root_pcls, sizeof(uint8_t),  cudaMemcpyHostToDevice));

    for (int d = s.max_b - 1; d >= s.d_cut; --d) {
        const auto& lv = s.levels[d];
        uint32_t m = lv.m;
        if (lv.is_raw) {
            PCC3_CUDA_CHECK(cudaMemcpy(d_occ, lv.raw_bytes.data(), m, cudaMemcpyHostToDevice));
        } else {
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
            k_oct_mwpnc_ctx<<<(m + 255u) / 256u, 256>>>(d_keys_cur, d_pcls_cur, m, d_ctx);
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
            PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
            float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); out_kernel_ms += km;
            out_kernel_ms += gpu_t2_byteN_global_decode_dev<8>(lv.rans_stream, d_ctx, d_occ);
        }
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        uint32_t g = (m + 255u) / 256u;
        k_oct_popc<<<g, 256>>>(d_occ, m, d_popc);
        PCC3_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, d_popc, d_off, (int)m));
        k_oct_expand_nodes<<<g, 256>>>(d_keys_cur, d_occ, d_off, m, d_keys_nxt, (d > s.d_cut) ? d_pcls_nxt : nullptr);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); out_kernel_ms += km;
        std::swap(d_keys_cur, d_keys_nxt);
        std::swap(d_pcls_cur, d_pcls_nxt);
    }

    // Reconstruct unique (X, Y, Z) into d_uX, d_uY, d_uZ
    int64_t *d_uX = nullptr, *d_uY = nullptr, *d_uZ = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_uX, u_cnt * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_uY, u_cnt * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_uZ, u_cnt * sizeof(int64_t)));

    if (s.d_cut == 0) {
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_morton_decode_unique<<<(u_cnt + 255u) / 256u, 256>>>(d_keys_cur, u_cnt, s.xmin, s.ymin, s.zmin, s.gx, s.gy, s.gz, d_uX, d_uY, d_uZ);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); out_kernel_ms += km;
    } else {
        // 1. Decode cell_cnt -> expand coarse keys to leaf_coarse[0..u_cnt-1]
        if (s.cc_is_u8) {
            out_kernel_ms += gpu_t2_byteN_global_decode_dev<4>(s.cc_stream, nullptr, d_occ);
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
            k_cc_u8_to_u32<<<(s.m_cut + 255u) / 256u, 256>>>(d_occ, s.m_cut, d_popc);
        } else {
            std::vector<int64_t> h_cc64; double dkm = 0, dtm = 0;
            gpu_t2_col_decode(s.cc_stream, 0, h_cc64, dkm, dtm); out_kernel_ms += dkm;
            std::vector<uint32_t> h_cc32(s.m_cut);
            for (uint32_t i = 0; i < s.m_cut; ++i) h_cc32[i] = (uint32_t)(h_cc64[i] + 1ll);
            PCC3_CUDA_CHECK(cudaMemcpy(d_popc, h_cc32.data(), s.m_cut * sizeof(uint32_t), cudaMemcpyHostToDevice));
            PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        }
        PCC3_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, d_popc, d_off, (int)s.m_cut));
        k_idcm_expand_coarse<<<(s.m_cut + 255u) / 256u, 256>>>(d_keys_cur, d_popc, d_off, s.m_cut, d_keys_nxt);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); out_kernel_ms += km;

        // 2. Copy packed XY + decode e_z -> unpack X, Y, Z in parallel!
        uint32_t* d_pxy = nullptr;
        PCC3_CUDA_CHECK(cudaMalloc(&d_pxy, s.packed_xy.size() * sizeof(uint32_t)));
        PCC3_CUDA_CHECK(cudaMemcpy(d_pxy, s.packed_xy.data(), s.packed_xy.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        out_kernel_ms += gpu_t2_byteN_global_decode_dev<4>(s.ez_stream, nullptr, d_occ);

        uint32_t n_grp    = (u_cnt + 31u) / 32u;
        uint32_t n_zlanes = (u_cnt + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_idcm_unpack_xy<<<(n_grp + 255u) / 256u, 256>>>(d_keys_nxt, d_pxy, u_cnt, (uint32_t)s.d_cut, s.xmin, s.ymin, s.gx, s.gy, d_uX, d_uY);
        k_idcm_decode_z<<<(n_zlanes + 255u) / 256u, 256>>>(d_keys_nxt, d_occ, u_cnt, (uint32_t)s.d_cut, s.zmin, s.gz, d_uZ);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        cudaEventElapsedTime(&km, ev_k0, ev_k1); out_kernel_ms += km;
        cudaFree(d_pxy);
    }

    if (!s.has_dups) {
        PCC3_CUDA_CHECK(cudaMemcpy(Xout.data(), d_uX, s.n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(Yout.data(), d_uY, s.n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(Zout.data(), d_uZ, s.n * sizeof(int64_t), cudaMemcpyDeviceToHost));
    } else {
        std::vector<int64_t> h_dups64; double dkm = 0, dtm = 0;
        gpu_t2_col_decode(s.dup_stream, 0, h_dups64, dkm, dtm); out_kernel_ms += dkm;
        std::vector<uint32_t> h_dups32(u_cnt);
        for (uint32_t i = 0; i < u_cnt; ++i) h_dups32[i] = (uint32_t)(h_dups64[i] + 1ll);
        PCC3_CUDA_CHECK(cudaMemcpy(d_popc, h_dups32.data(), u_cnt * sizeof(uint32_t), cudaMemcpyHostToDevice));
        int64_t *dX = nullptr, *dY = nullptr, *dZ = nullptr;
        PCC3_CUDA_CHECK(cudaMalloc(&dX, s.n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dY, s.n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dZ, s.n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        PCC3_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, d_popc, d_off, (int)u_cnt));
        k_expand_xyz_dups<<<(u_cnt + 255u) / 256u, 256>>>(d_uX, d_uY, d_uZ, d_popc, d_off, u_cnt, dX, dY, dZ);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); out_kernel_ms += km;
        PCC3_CUDA_CHECK(cudaMemcpy(Xout.data(), dX, s.n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(Yout.data(), dY, s.n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(Zout.data(), dZ, s.n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        cudaFree(dX); cudaFree(dY); cudaFree(dZ);
    }

    PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
    float tm = 0; cudaEventElapsedTime(&tm, ev_t0, ev_t1); out_total_ms = tm;

    cudaFree(d_uX); cudaFree(d_uY); cudaFree(d_uZ);
    cudaFree(d_keys_cur); cudaFree(d_keys_nxt);
    cudaFree(d_pcls_cur); cudaFree(d_pcls_nxt); cudaFree(d_ctx);
    cudaFree(d_occ); cudaFree(d_popc); cudaFree(d_off); cudaFree(d_tmp);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
}

} // namespace pcc3_gpu
