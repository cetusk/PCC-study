// PCC3 Tier 2 (v2) — Complete CUDA + Bit-Exact CPU Reference Engine
// Upgrades in v2:
//   - 11-bit rANS (RANS_M = 2048): 12 tables (3 axes x 4 cross-axis contexts) in 24 KB shmem!
//   - Block-relative t=0 anchor (X0, Y0, Z0) stored once per 32,768-pt block (0.006 bpp)
//   - Causal pulse-step gps_time predictor with optional ret_num pointer
//   - Global-table 8-context 256-symbol byte rANS (ZERO repeated per-block tables for Tier 3!)
#pragma once
#include "gpu_tier2_codec.hpp"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>

namespace pcc3_gpu {

#define PCC3_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static constexpr uint32_t MAX_LANE_RANS_GEOM = 768;
static constexpr uint32_t MAX_LANE_RAW_GEOM  = 1728;
static constexpr uint32_t MAX_LANE_RANS_COL  = 256;
static constexpr uint32_t MAX_LANE_RAW_COL   = 580;
static constexpr uint32_t MAX_LANE_RANS_BYTE = T2_BYTE_LANE_PTS; // 1024

inline int64_t gcd_i64_host(int64_t a, int64_t b) {
    uint64_t ua = a < 0 ? ((uint64_t)(-(a + 1)) + 1ull) : (uint64_t)a;
    uint64_t ub = b < 0 ? ((uint64_t)(-(b + 1)) + 1ull) : (uint64_t)b;
    while (ub) { uint64_t t = ua % ub; ua = ub; ub = t; }
    return (int64_t)ua;
}

inline int64_t axis_diff_gcd_host(const int64_t* v, size_t n) {
    if (n < 2) return 1;
    int64_t g = 0;
    for (size_t i = 1; i < n; ++i) {
        int64_t d = v[i] - v[i - 1];
        if (d != 0) { g = gcd_i64_host(g, d); if (g == 1) return 1; }
    }
    return g > 0 ? g : 1;
}

template <uint32_t S>
__device__ inline uint32_t dev_pack_freq_table(const uint16_t* freq, uint8_t* dst) {
    constexpr uint32_t NW = S / 64;
    uint32_t pos = 0;
    uint16_t vals[S];
    uint32_t nnz = 0;
    for (uint32_t w = 0; w < NW; ++w) {
        uint64_t mask = 0;
        for (uint32_t b = 0; b < 64; ++b) {
            uint32_t s = w * 64 + b;
            if (freq[s] > 0) { mask |= (1ull << b); vals[nnz++] = (uint16_t)(freq[s] - 1u); }
        }
        for (int k = 0; k < 8; ++k) dst[pos++] = (uint8_t)((mask >> (k * 8)) & 0xFFu);
    }
    uint32_t i = 0;
    for (; i + 1 < nnz; i += 2) {
        uint32_t a = vals[i] & 0xFFFu, b = vals[i + 1] & 0xFFFu;
        dst[pos++] = (uint8_t)(a & 0xFFu);
        dst[pos++] = (uint8_t)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
        dst[pos++] = (uint8_t)((b >> 4) & 0xFFu);
    }
    if (i < nnz) {
        uint32_t a = vals[i] & 0xFFFu;
        dst[pos++] = (uint8_t)(a & 0xFFu);
        dst[pos++] = (uint8_t)((a >> 8) & 0x0Fu);
    }
    return pos;
}

// ============================================================================
// TIER 2 (v2) GEOMETRY — 12 TABLES (3 axes x 4 cross-axis contexts), 24 KB LUT!
// ============================================================================
__global__ void k_t2_geom_encode(
    const int64_t* __restrict__ X,
    const int64_t* __restrict__ Y,
    const int64_t* __restrict__ Z,
    size_t n, T2GeomAux aux,
    uint8_t*  __restrict__ scratch_sym_ctx,
    uint8_t*  __restrict__ scratch_cont,
    uint16_t* __restrict__ scratch_rans,
    uint32_t* __restrict__ scratch_raw,
    uint16_t* __restrict__ out_freq,        // num_blocks * 12 * 64
    int64_t*  __restrict__ out_anchors,     // num_blocks * 3
    uint32_t* __restrict__ out_states,
    uint16_t* __restrict__ out_rans_cnt,
    uint16_t* __restrict__ out_raw_cnt,
    uint32_t* __restrict__ out_block_bytes)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
    if (blk_beg >= n) return;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BLOCK_PTS) ? (n - blk_beg) : T2_BLOCK_PTS);
    uint32_t lane_off = lane * T2_LANE_PTS;
    uint32_t lane_len = (lane_off < blk_pts) ? ((blk_pts - lane_off < T2_LANE_PTS) ? (blk_pts - lane_off) : T2_LANE_PTS) : 0u;

    __shared__ uint32_t sh_hist[12 * 64]; // 3 KB
    __shared__ uint16_t sh_freq[12 * 64]; // 1.5 KB
    __shared__ uint16_t sh_cdf[12 * 64];  // 1.5 KB
    __shared__ uint32_t sh_sum_rans, sh_sum_raw;
    __shared__ int64_t  sh_anc[3];

    for (uint32_t i = lane; i < 12 * 64; i += T2_LANES) sh_hist[i] = 0;
    if (lane == 0) {
        sh_sum_rans = 0; sh_sum_raw = 0;
        sh_anc[0] = X[blk_beg]; sh_anc[1] = Y[blk_beg]; sh_anc[2] = Z[blk_beg];
        out_anchors[(size_t)blk * 3 + 0] = sh_anc[0];
        out_anchors[(size_t)blk * 3 + 1] = sh_anc[1];
        out_anchors[(size_t)blk * 3 + 2] = sh_anc[2];
    }
    __syncthreads();

    size_t glane = (size_t)blk * T2_LANES + lane;
    uint8_t*  my_sc   = scratch_sym_ctx + glane * (3u * T2_LANE_PTS);
    uint8_t*  my_cont = scratch_cont    + glane * T2_LANE_PTS;
    uint16_t* my_rans = scratch_rans    + glane * MAX_LANE_RANS_GEOM;
    uint32_t* my_raw  = scratch_raw     + glane * MAX_LANE_RAW_GEOM;

    uint32_t n_raw = 0;
    if (lane_len > 0) {
        n_raw = t2_geom_lane_predict(
            X, Y, Z, blk_beg + lane_off, lane_len,
            sh_anc[0], sh_anc[1], sh_anc[2],
            aux, my_sc, my_cont, my_raw, nullptr);
        for (uint32_t t = 0; t < lane_len; ++t) {
            uint8_t p0 = my_sc[3u * t + 0u];
            uint8_t p1 = my_sc[3u * t + 1u];
            uint8_t p2 = my_sc[3u * t + 2u];
            if (my_cont[t]) {
                atomicAdd(&sh_hist[2 * 256 + (p0 >> 6) * 64 + (p0 & 63u)], 1u);
                atomicAdd(&sh_hist[0 * 256 + (p1 >> 6) * 64 + (p1 & 63u)], 1u);
                atomicAdd(&sh_hist[1 * 256 + (p2 >> 6) * 64 + (p2 & 63u)], 1u);
            } else {
                atomicAdd(&sh_hist[0 * 256 + (p0 >> 6) * 64 + (p0 & 63u)], 1u);
                atomicAdd(&sh_hist[1 * 256 + (p1 >> 6) * 64 + (p1 & 63u)], 1u);
                atomicAdd(&sh_hist[2 * 256 + (p2 >> 6) * 64 + (p2 & 63u)], 1u);
            }
        }
    }
    __syncthreads();

    if (lane < 12) normalize_freqs_4096<64>(sh_hist + lane * 64, sh_freq + lane * 64, sh_cdf + lane * 64);
    __syncthreads();

    for (uint32_t i = lane; i < 12 * 64; i += T2_LANES) out_freq[(size_t)blk * 12 * 64 + i] = sh_freq[i];

    uint32_t final_st = RANS_L, n_rans = 0;
    if (lane_len > 0) {
        n_rans = t2_geom_lane_rans_enc(lane_len, my_sc, my_cont, sh_freq, sh_cdf, my_rans, final_st);
    }
    out_states[glane]   = final_st;
    out_rans_cnt[glane] = (uint16_t)n_rans;
    out_raw_cnt[glane]  = (uint16_t)n_raw;
    atomicAdd(&sh_sum_rans, n_rans);
    atomicAdd(&sh_sum_raw, n_raw);
    __syncthreads();

    if (lane == 0) {
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        uint8_t tmp[128];
        uint32_t tb = 24; // 3 x int64_t block anchors!
        for (int k = 0; k < 12; ++k) tb += dev_pack_freq_table<64>(sh_freq + k * 64, tmp);
        uint32_t hdr    = (tb + 3u) & ~3u;
        uint32_t meta   = n_active * 8u;
        uint32_t rans_b = ((sh_sum_rans * 2u) + 3u) & ~3u;
        uint32_t raw_b  = sh_sum_raw * 4u;
        out_block_bytes[blk] = hdr + meta + rans_b + raw_b;
    }
}

__global__ void k_t2_geom_compact(
    size_t n, uint32_t num_blocks,
    const uint16_t* __restrict__ in_freq,
    const int64_t*  __restrict__ in_anchors,
    const uint32_t* __restrict__ in_states,
    const uint16_t* __restrict__ in_rans_cnt,
    const uint16_t* __restrict__ in_raw_cnt,
    const uint16_t* __restrict__ scratch_rans,
    const uint32_t* __restrict__ scratch_raw,
    const uint32_t* __restrict__ block_offsets,
    uint8_t*        __restrict__ out_stream)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    if (blk >= num_blocks) return;
    size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BLOCK_PTS) ? (n - blk_beg) : T2_BLOCK_PTS);
    uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
    uint8_t* dst = out_stream + block_offsets[blk];

    __shared__ uint32_t sh_hdr, sh_rans_off[T2_LANES + 1], sh_raw_off[T2_LANES + 1];
    size_t glane = (size_t)blk * T2_LANES + lane;
    uint32_t my_rc = (lane < n_active) ? in_rans_cnt[glane] : 0u;
    uint32_t my_wc = (lane < n_active) ? in_raw_cnt[glane]  : 0u;
    sh_rans_off[lane] = my_rc; sh_raw_off[lane] = my_wc;
    __syncthreads();

    if (lane == 0) {
        // Store 3 x int64_t block anchors first (aligned 24 B)
        for (int a = 0; a < 3; ++a) {
            uint64_t v = (uint64_t)in_anchors[(size_t)blk * 3 + a];
            for (int k = 0; k < 8; ++k) dst[a * 8 + k] = (uint8_t)((v >> (k * 8)) & 0xFFu);
        }
        uint32_t pos = 24;
        const uint16_t* bf = in_freq + (size_t)blk * 12 * 64;
        for (int k = 0; k < 12; ++k) pos += dev_pack_freq_table<64>(bf + k * 64, dst + pos);
        while (pos & 3u) dst[pos++] = 0;
        sh_hdr = pos;

        uint32_t ar = 0, aw = 0;
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t tr = sh_rans_off[i], tw = sh_raw_off[i];
            sh_rans_off[i] = ar; sh_raw_off[i] = aw;
            ar += tr; aw += tw;
        }
        sh_rans_off[n_active] = ar; sh_raw_off[n_active] = aw;
    }
    __syncthreads();

    uint32_t hdr = sh_hdr;
    uint32_t* st_dst = reinterpret_cast<uint32_t*>(dst + hdr);
    uint16_t* rc_dst = reinterpret_cast<uint16_t*>(dst + hdr + n_active * 4u);
    uint16_t* wc_dst = reinterpret_cast<uint16_t*>(dst + hdr + n_active * 6u);
    uint32_t rans_base  = hdr + n_active * 8u;
    uint32_t rans_bytes = ((sh_rans_off[n_active] * 2u) + 3u) & ~3u;
    uint32_t raw_base   = rans_base + rans_bytes;

    if (lane < n_active) {
        st_dst[lane] = in_states[glane];
        rc_dst[lane] = (uint16_t)my_rc;
        wc_dst[lane] = (uint16_t)my_wc;
        const uint16_t* sr = scratch_rans + glane * MAX_LANE_RANS_GEOM;
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + rans_base) + sh_rans_off[lane];
        for (uint32_t i = 0; i < my_rc; ++i) dr[i] = sr[i];
        const uint32_t* sw = scratch_raw + glane * MAX_LANE_RAW_GEOM;
        uint32_t* dw = reinterpret_cast<uint32_t*>(dst + raw_base) + sh_raw_off[lane];
        for (uint32_t i = 0; i < my_wc; ++i) dw[i] = sw[i];
    }
    if (lane == 0 && (sh_rans_off[n_active] & 1u)) {
        reinterpret_cast<uint16_t*>(dst + rans_base)[sh_rans_off[n_active]] = 0;
    }
}

__global__ void k_t2_geom_decode(
    const uint8_t*  __restrict__ in_stream,
    const uint32_t* __restrict__ block_offsets,
    size_t n, uint32_t num_blocks, T2GeomAux aux,
    int64_t* __restrict__ Xout,
    int64_t* __restrict__ Yout,
    int64_t* __restrict__ Zout)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    if (blk >= num_blocks) return;
    size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BLOCK_PTS) ? (n - blk_beg) : T2_BLOCK_PTS);
    uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
    const uint8_t* src = in_stream + block_offsets[blk];

    __shared__ uint8_t  sh_lut[12 * RANS_M]; // 24 KB!
    __shared__ uint16_t sh_freq[12 * 64];    // 1.5 KB
    __shared__ uint16_t sh_cdf[12 * 64];     // 1.5 KB
    __shared__ int64_t  sh_anc[3];
    __shared__ uint32_t sh_hdr, sh_rans_off[T2_LANES + 1], sh_raw_off[T2_LANES + 1];

    if (lane == 0) {
        for (int a = 0; a < 3; ++a) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v |= ((uint64_t)src[a * 8 + k]) << (k * 8);
            sh_anc[a] = (int64_t)v;
        }
        uint32_t pos = 24;
        for (int k = 0; k < 12; ++k) pos += unpack_freq_table<64>(src + pos, sh_freq + k * 64, sh_cdf + k * 64);
        pos = (pos + 3u) & ~3u;
        sh_hdr = pos;
        const uint16_t* rc_src = reinterpret_cast<const uint16_t*>(src + pos + n_active * 4u);
        const uint16_t* wc_src = reinterpret_cast<const uint16_t*>(src + pos + n_active * 6u);
        uint32_t ar = 0, aw = 0;
        for (uint32_t i = 0; i < n_active; ++i) {
            sh_rans_off[i] = ar; sh_raw_off[i] = aw;
            ar += rc_src[i]; aw += wc_src[i];
        }
        sh_rans_off[n_active] = ar; sh_raw_off[n_active] = aw;
    }
    __syncthreads();

    for (uint32_t idx = lane; idx < 12 * 64; idx += T2_LANES) {
        uint32_t tbl = idx >> 6, s = idx & 63u;
        uint32_t f = sh_freq[idx], c = sh_cdf[idx];
        uint8_t* dl = sh_lut + tbl * RANS_M;
        for (uint32_t j = 0; j < f; ++j) dl[c + j] = (uint8_t)s;
    }
    __syncthreads();

    if (lane < n_active) {
        uint32_t lane_off = lane * T2_LANE_PTS;
        uint32_t lane_len = (blk_pts - lane_off < T2_LANE_PTS) ? (blk_pts - lane_off) : T2_LANE_PTS;
        uint32_t hdr = sh_hdr;
        const uint32_t* st_src = reinterpret_cast<const uint32_t*>(src + hdr);
        const uint16_t* rc_src = reinterpret_cast<const uint16_t*>(src + hdr + n_active * 4u);
        uint32_t rans_base  = hdr + n_active * 8u;
        uint32_t rans_bytes = ((sh_rans_off[n_active] * 2u) + 3u) & ~3u;
        uint32_t raw_base   = rans_base + rans_bytes;
        const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + rans_base) + sh_rans_off[lane];
        const uint32_t* mw = reinterpret_cast<const uint32_t*>(src + raw_base)  + sh_raw_off[lane];
        t2_geom_lane_decode(
            blk_beg + lane_off, lane_len, sh_anc[0], sh_anc[1], sh_anc[2], aux,
            sh_lut, sh_freq, sh_cdf, st_src[lane], mr, rc_src[lane], mw, Xout, Yout, Zout);
    }
}

// ============================================================================
// TIER 2 (v2) SINGLE-COLUMN RESIDUAL (4-ctx 64-sym, 8 KB LUT, optional ret_num)
// ============================================================================
__global__ void k_t2_col_encode(
    const int64_t* __restrict__ V,
    const uint8_t* __restrict__ ret_num_opt,
    size_t n, uint8_t pred_mode,
    uint8_t*  __restrict__ scratch_sym,
    uint8_t*  __restrict__ scratch_ctx,
    uint16_t* __restrict__ scratch_rans,
    uint32_t* __restrict__ scratch_raw,
    uint16_t* __restrict__ out_freq,
    int64_t*  __restrict__ out_anchor,
    uint32_t* __restrict__ out_states,
    uint16_t* __restrict__ out_rans_cnt,
    uint16_t* __restrict__ out_raw_cnt,
    uint32_t* __restrict__ out_block_bytes)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
    if (blk_beg >= n) return;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BLOCK_PTS) ? (n - blk_beg) : T2_BLOCK_PTS);
    uint32_t lane_off = lane * T2_LANE_PTS;
    uint32_t lane_len = (lane_off < blk_pts) ? ((blk_pts - lane_off < T2_LANE_PTS) ? (blk_pts - lane_off) : T2_LANE_PTS) : 0u;

    __shared__ uint32_t sh_hist[4 * 64];
    __shared__ uint16_t sh_freq[4 * 64];
    __shared__ uint16_t sh_cdf[4 * 64];
    __shared__ uint32_t sh_sum_rans, sh_sum_raw;
    __shared__ int64_t  sh_anc;

    for (uint32_t i = lane; i < 4 * 64; i += T2_LANES) sh_hist[i] = 0;
    if (lane == 0) { sh_sum_rans = 0; sh_sum_raw = 0; sh_anc = V[blk_beg]; out_anchor[blk] = sh_anc; }
    __syncthreads();

    size_t glane = (size_t)blk * T2_LANES + lane;
    uint8_t*  my_sym  = scratch_sym  + glane * T2_LANE_PTS;
    uint8_t*  my_ctx  = scratch_ctx  + glane * T2_LANE_PTS;
    uint16_t* my_rans = scratch_rans + glane * MAX_LANE_RANS_COL;
    uint32_t* my_raw  = scratch_raw  + glane * MAX_LANE_RAW_COL;

    uint32_t n_raw = 0;
    if (lane_len > 0) {
        n_raw = t2_col_lane_predict(V, ret_num_opt, blk_beg + lane_off, lane_len, pred_mode, sh_anc, my_sym, my_ctx, my_raw, nullptr);
        for (uint32_t t = 0; t < lane_len; ++t) atomicAdd(&sh_hist[(uint32_t)my_ctx[t] * 64u + (uint32_t)my_sym[t]], 1u);
    }
    __syncthreads();

    if (lane < 4) normalize_freqs_4096<64>(sh_hist + lane * 64, sh_freq + lane * 64, sh_cdf + lane * 64);
    __syncthreads();

    for (uint32_t i = lane; i < 4 * 64; i += T2_LANES) out_freq[(size_t)blk * 4 * 64 + i] = sh_freq[i];

    uint32_t final_st = RANS_L, n_rans = 0;
    if (lane_len > 0) n_rans = t2_col_lane_rans_enc(lane_len, my_sym, my_ctx, sh_freq, sh_cdf, my_rans, final_st);
    out_states[glane]   = final_st;
    out_rans_cnt[glane] = (uint16_t)n_rans;
    out_raw_cnt[glane]  = (uint16_t)n_raw;
    atomicAdd(&sh_sum_rans, n_rans);
    atomicAdd(&sh_sum_raw, n_raw);
    __syncthreads();

    if (lane == 0) {
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        uint8_t tmp[128];
        uint32_t tb = 8; // 8B block anchor
        for (int k = 0; k < 4; ++k) tb += dev_pack_freq_table<64>(sh_freq + k * 64, tmp);
        uint32_t hdr    = (tb + 3u) & ~3u;
        uint32_t meta   = n_active * 8u;
        uint32_t rans_b = ((sh_sum_rans * 2u) + 3u) & ~3u;
        uint32_t raw_b  = sh_sum_raw * 4u;
        out_block_bytes[blk] = hdr + meta + rans_b + raw_b;
    }
}

__global__ void k_t2_col_compact(
    size_t n, uint32_t num_blocks,
    const uint16_t* __restrict__ in_freq,
    const int64_t*  __restrict__ in_anchor,
    const uint32_t* __restrict__ in_states,
    const uint16_t* __restrict__ in_rans_cnt,
    const uint16_t* __restrict__ in_raw_cnt,
    const uint16_t* __restrict__ scratch_rans,
    const uint32_t* __restrict__ scratch_raw,
    const uint32_t* __restrict__ block_offsets,
    uint8_t*        __restrict__ out_stream)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    if (blk >= num_blocks) return;
    size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BLOCK_PTS) ? (n - blk_beg) : T2_BLOCK_PTS);
    uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
    uint8_t* dst = out_stream + block_offsets[blk];

    __shared__ uint32_t sh_hdr, sh_rans_off[T2_LANES + 1], sh_raw_off[T2_LANES + 1];
    size_t glane = (size_t)blk * T2_LANES + lane;
    uint32_t my_rc = (lane < n_active) ? in_rans_cnt[glane] : 0u;
    uint32_t my_wc = (lane < n_active) ? in_raw_cnt[glane]  : 0u;
    sh_rans_off[lane] = my_rc; sh_raw_off[lane] = my_wc;
    __syncthreads();

    if (lane == 0) {
        uint64_t av = (uint64_t)in_anchor[blk];
        for (int k = 0; k < 8; ++k) dst[k] = (uint8_t)((av >> (k * 8)) & 0xFFu);
        uint32_t pos = 8;
        const uint16_t* bf = in_freq + (size_t)blk * 4 * 64;
        for (int k = 0; k < 4; ++k) pos += dev_pack_freq_table<64>(bf + k * 64, dst + pos);
        while (pos & 3u) dst[pos++] = 0;
        sh_hdr = pos;
        uint32_t ar = 0, aw = 0;
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t tr = sh_rans_off[i], tw = sh_raw_off[i];
            sh_rans_off[i] = ar; sh_raw_off[i] = aw;
            ar += tr; aw += tw;
        }
        sh_rans_off[n_active] = ar; sh_raw_off[n_active] = aw;
    }
    __syncthreads();

    uint32_t hdr = sh_hdr;
    uint32_t* st_dst = reinterpret_cast<uint32_t*>(dst + hdr);
    uint16_t* rc_dst = reinterpret_cast<uint16_t*>(dst + hdr + n_active * 4u);
    uint16_t* wc_dst = reinterpret_cast<uint16_t*>(dst + hdr + n_active * 6u);
    uint32_t rans_base  = hdr + n_active * 8u;
    uint32_t rans_bytes = ((sh_rans_off[n_active] * 2u) + 3u) & ~3u;
    uint32_t raw_base   = rans_base + rans_bytes;

    if (lane < n_active) {
        st_dst[lane] = in_states[glane];
        rc_dst[lane] = (uint16_t)my_rc;
        wc_dst[lane] = (uint16_t)my_wc;
        const uint16_t* sr = scratch_rans + glane * MAX_LANE_RANS_COL;
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + rans_base) + sh_rans_off[lane];
        for (uint32_t i = 0; i < my_rc; ++i) dr[i] = sr[i];
        const uint32_t* sw = scratch_raw + glane * MAX_LANE_RAW_COL;
        uint32_t* dw = reinterpret_cast<uint32_t*>(dst + raw_base) + sh_raw_off[lane];
        for (uint32_t i = 0; i < my_wc; ++i) dw[i] = sw[i];
    }
    if (lane == 0 && (sh_rans_off[n_active] & 1u)) {
        reinterpret_cast<uint16_t*>(dst + rans_base)[sh_rans_off[n_active]] = 0;
    }
}

__global__ void k_t2_col_decode(
    const uint8_t*  __restrict__ in_stream,
    const uint32_t* __restrict__ block_offsets,
    const uint8_t*  __restrict__ ret_num_opt,
    size_t n, uint32_t num_blocks, uint8_t pred_mode,
    int64_t* __restrict__ Vout)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    if (blk >= num_blocks) return;
    size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BLOCK_PTS) ? (n - blk_beg) : T2_BLOCK_PTS);
    uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
    const uint8_t* src = in_stream + block_offsets[blk];

    __shared__ uint8_t  sh_lut[4 * RANS_M]; // 8 KB!
    __shared__ uint16_t sh_freq[4 * 64];
    __shared__ uint16_t sh_cdf[4 * 64];
    __shared__ int64_t  sh_anc;
    __shared__ uint32_t sh_hdr, sh_rans_off[T2_LANES + 1], sh_raw_off[T2_LANES + 1];

    if (lane == 0) {
        uint64_t av = 0;
        for (int k = 0; k < 8; ++k) av |= ((uint64_t)src[k]) << (k * 8);
        sh_anc = (int64_t)av;
        uint32_t pos = 8;
        for (int k = 0; k < 4; ++k) pos += unpack_freq_table<64>(src + pos, sh_freq + k * 64, sh_cdf + k * 64);
        pos = (pos + 3u) & ~3u;
        sh_hdr = pos;
        const uint16_t* rc_src = reinterpret_cast<const uint16_t*>(src + pos + n_active * 4u);
        const uint16_t* wc_src = reinterpret_cast<const uint16_t*>(src + pos + n_active * 6u);
        uint32_t ar = 0, aw = 0;
        for (uint32_t i = 0; i < n_active; ++i) {
            sh_rans_off[i] = ar; sh_raw_off[i] = aw;
            ar += rc_src[i]; aw += wc_src[i];
        }
        sh_rans_off[n_active] = ar; sh_raw_off[n_active] = aw;
    }
    __syncthreads();

    for (uint32_t idx = lane; idx < 4 * 64; idx += T2_LANES) {
        uint32_t tbl = idx >> 6, s = idx & 63u;
        uint32_t f = sh_freq[idx], c = sh_cdf[idx];
        uint8_t* dl = sh_lut + tbl * RANS_M;
        for (uint32_t j = 0; j < f; ++j) dl[c + j] = (uint8_t)s;
    }
    __syncthreads();

    if (lane < n_active) {
        uint32_t lane_off = lane * T2_LANE_PTS;
        uint32_t lane_len = (blk_pts - lane_off < T2_LANE_PTS) ? (blk_pts - lane_off) : T2_LANE_PTS;
        uint32_t hdr = sh_hdr;
        const uint32_t* st_src = reinterpret_cast<const uint32_t*>(src + hdr);
        const uint16_t* rc_src = reinterpret_cast<const uint16_t*>(src + hdr + n_active * 4u);
        uint32_t rans_base  = hdr + n_active * 8u;
        uint32_t rans_bytes = ((sh_rans_off[n_active] * 2u) + 3u) & ~3u;
        uint32_t raw_base   = rans_base + rans_bytes;
        const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + rans_base) + sh_rans_off[lane];
        const uint32_t* mw = reinterpret_cast<const uint32_t*>(src + raw_base)  + sh_raw_off[lane];
        t2_col_lane_decode(ret_num_opt, blk_beg + lane_off, lane_len, pred_mode, sh_anc,
                           sh_lut, sh_freq, sh_cdf, st_src[lane], mr, rc_src[lane], mw, Vout);
    }
}

// ============================================================================
// GLOBAL-TABLE 8-CONTEXT 256-SYMBOL BYTE STREAM (ZERO repeated per-block tables!)
// 1 shared 8x256 table for the entire stream -> 16 KB shmem LUT on decode!
// Ideal for Tier 3 Octree Levels & Classification/BitFields!
// ============================================================================
template <uint32_t NCTX>
__global__ void k_t2_byteN_hist(
    const uint8_t* __restrict__ syms,
    const uint8_t* __restrict__ ctxs,
    size_t n, uint32_t* __restrict__ g_hist)
{
    __shared__ uint32_t sh_h[NCTX * 256];
    for (uint32_t i = threadIdx.x; i < NCTX * 256; i += blockDim.x) sh_h[i] = 0;
    __syncthreads();

    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
    if (blk_beg < n) {
        uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BYTE_BLOCK_PTS) ? (n - blk_beg) : T2_BYTE_BLOCK_PTS);
        uint32_t lane_off = lane * T2_BYTE_LANE_PTS;
        if (lane_off < blk_pts) {
            uint32_t lane_len = (blk_pts - lane_off < T2_BYTE_LANE_PTS) ? (blk_pts - lane_off) : T2_BYTE_LANE_PTS;
            size_t lb = blk_beg + lane_off;
            for (uint32_t t = 0; t < lane_len; ++t) {
                size_t gi = lb + t;
                uint32_t s = syms[gi];
                uint32_t c = ctxs ? (ctxs[gi] & (NCTX - 1u)) : ((t == 0) ? 0u : (syms[gi - 1] & (NCTX - 1u)));
                atomicAdd(&sh_h[c * 256u + s], 1u);
            }
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < NCTX * 256; i += blockDim.x) {
        if (sh_h[i]) atomicAdd(&g_hist[i], sh_h[i]);
    }
}

template <uint32_t NCTX>
__global__ void k_t2_byteN_norm(const uint32_t* g_hist, uint16_t* g_freq, uint16_t* g_cdf) {
    uint32_t c = threadIdx.x;
    if (c < NCTX) normalize_freqs_4096<256>(g_hist + c * 256u, g_freq + c * 256u, g_cdf + c * 256u);
}

template <uint32_t NCTX>
__global__ void k_t2_byteN_encode_global(
    const uint8_t*  __restrict__ syms,
    const uint8_t*  __restrict__ ctxs,
    size_t n,
    const uint16_t* __restrict__ g_freq,
    const uint16_t* __restrict__ g_cdf,
    uint16_t* __restrict__ scratch_rans,
    uint32_t* __restrict__ out_states,
    uint16_t* __restrict__ out_rans_cnt,
    uint32_t* __restrict__ out_block_bytes)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
    if (blk_beg >= n) return;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BYTE_BLOCK_PTS) ? (n - blk_beg) : T2_BYTE_BLOCK_PTS);
    uint32_t lane_off = lane * T2_BYTE_LANE_PTS;
    uint32_t lane_len = (lane_off < blk_pts) ? ((blk_pts - lane_off < T2_BYTE_LANE_PTS) ? (blk_pts - lane_off) : T2_BYTE_LANE_PTS) : 0u;

    __shared__ uint16_t sh_freq[NCTX * 256];
    __shared__ uint16_t sh_cdf[NCTX * 256];
    __shared__ uint32_t sh_sum_rans;
    for (uint32_t i = lane; i < NCTX * 256; i += T2_LANES) { sh_freq[i] = g_freq[i]; sh_cdf[i] = g_cdf[i]; }
    if (lane == 0) sh_sum_rans = 0;
    __syncthreads();

    size_t glane = (size_t)blk * T2_LANES + lane;
    uint16_t* my_rans = scratch_rans + glane * MAX_LANE_RANS_BYTE;
    uint32_t final_st = RANS_L, n_rans = 0;
    if (lane_len > 0) {
        n_rans = t2_byteN_lane_rans_enc<NCTX>(syms, ctxs, blk_beg + lane_off, lane_len, sh_freq, sh_cdf, my_rans, final_st);
    }
    out_states[glane]   = final_st;
    out_rans_cnt[glane] = (uint16_t)n_rans;
    atomicAdd(&sh_sum_rans, n_rans);
    __syncthreads();

    if (lane == 0) {
        uint32_t n_active = (blk_pts + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
        uint32_t meta   = ((n_active * 6u) + 3u) & ~3u;
        uint32_t rans_b = ((sh_sum_rans * 2u) + 3u) & ~3u;
        out_block_bytes[blk] = meta + rans_b; // ZERO per-block freq table!
    }
}

__global__ void k_t2_byteN_compact_global(
    size_t n, uint32_t num_blocks,
    const uint32_t* __restrict__ in_states,
    const uint16_t* __restrict__ in_rans_cnt,
    const uint16_t* __restrict__ scratch_rans,
    const uint32_t* __restrict__ block_offsets,
    uint8_t*        __restrict__ out_stream)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    if (blk >= num_blocks) return;
    size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BYTE_BLOCK_PTS) ? (n - blk_beg) : T2_BYTE_BLOCK_PTS);
    uint32_t n_active = (blk_pts + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
    uint8_t* dst = out_stream + block_offsets[blk];

    __shared__ uint32_t sh_rans_off[T2_LANES + 1];
    size_t glane = (size_t)blk * T2_LANES + lane;
    uint32_t my_rc = (lane < n_active) ? in_rans_cnt[glane] : 0u;
    sh_rans_off[lane] = my_rc;
    __syncthreads();
    if (lane == 0) {
        uint32_t ar = 0;
        for (uint32_t i = 0; i < n_active; ++i) { uint32_t tr = sh_rans_off[i]; sh_rans_off[i] = ar; ar += tr; }
        sh_rans_off[n_active] = ar;
    }
    __syncthreads();

    uint32_t* st_dst = reinterpret_cast<uint32_t*>(dst);
    uint16_t* rc_dst = reinterpret_cast<uint16_t*>(dst + n_active * 4u);
    uint32_t rans_base = ((n_active * 6u) + 3u) & ~3u;
    if (lane < n_active) {
        st_dst[lane] = in_states[glane];
        rc_dst[lane] = (uint16_t)my_rc;
        const uint16_t* sr = scratch_rans + glane * MAX_LANE_RANS_BYTE;
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + rans_base) + sh_rans_off[lane];
        for (uint32_t i = 0; i < my_rc; ++i) dr[i] = sr[i];
    }
    if (lane == 0 && (sh_rans_off[n_active] & 1u)) {
        reinterpret_cast<uint16_t*>(dst + rans_base)[sh_rans_off[n_active]] = 0;
    }
}

template <uint32_t NCTX>
__global__ void k_t2_byteN_decode_global(
    const uint8_t*  __restrict__ in_stream,
    const uint32_t* __restrict__ block_offsets,
    const uint16_t* __restrict__ g_freq,
    const uint16_t* __restrict__ g_cdf,
    const uint8_t*  __restrict__ ctxs,
    size_t n, uint32_t num_blocks,
    uint8_t* __restrict__ out_syms)
{
    uint32_t blk = blockIdx.x, lane = threadIdx.x;
    if (blk >= num_blocks) return;
    size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
    uint32_t blk_pts = (uint32_t)((n - blk_beg < T2_BYTE_BLOCK_PTS) ? (n - blk_beg) : T2_BYTE_BLOCK_PTS);
    uint32_t n_active = (blk_pts + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
    const uint8_t* src = in_stream + block_offsets[blk];

    __shared__ uint8_t  sh_lut[NCTX * RANS_M]; // 16 KB for NCTX=8, 8 KB for NCTX=4!
    __shared__ uint16_t sh_freq[NCTX * 256];
    __shared__ uint16_t sh_cdf[NCTX * 256];
    __shared__ uint32_t sh_rans_off[T2_LANES + 1];

    for (uint32_t idx = lane; idx < NCTX * 256; idx += T2_LANES) {
        uint16_t f = g_freq[idx], c = g_cdf[idx];
        sh_freq[idx] = f; sh_cdf[idx] = c;
        uint32_t tbl = idx >> 8, s = idx & 255u;
        uint8_t* dl = sh_lut + tbl * RANS_M;
        for (uint32_t j = 0; j < f; ++j) dl[c + j] = (uint8_t)s;
    }
    if (lane == 0) {
        const uint16_t* rc_src = reinterpret_cast<const uint16_t*>(src + n_active * 4u);
        uint32_t ar = 0;
        for (uint32_t i = 0; i < n_active; ++i) { sh_rans_off[i] = ar; ar += rc_src[i]; }
        sh_rans_off[n_active] = ar;
    }
    __syncthreads();

    if (lane < n_active) {
        uint32_t lane_off = lane * T2_BYTE_LANE_PTS;
        uint32_t lane_len = (blk_pts - lane_off < T2_BYTE_LANE_PTS) ? (blk_pts - lane_off) : T2_BYTE_LANE_PTS;
        const uint32_t* st_src = reinterpret_cast<const uint32_t*>(src);
        const uint16_t* rc_src = reinterpret_cast<const uint16_t*>(src + n_active * 4u);
        uint32_t rans_base = ((n_active * 6u) + 3u) & ~3u;
        const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + rans_base) + sh_rans_off[lane];
        t2_byteN_lane_decode<NCTX>(ctxs, blk_beg + lane_off, lane_len, sh_lut, sh_freq, sh_cdf,
                                   st_src[lane], mr, rc_src[lane], out_syms);
    }
}

__global__ void k_ycocg_fwd(const int64_t* R, const int64_t* G, const int64_t* B,
                            int64_t* Y, int64_t* Co, int64_t* Cg, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t r = R[i], g = G[i], b = B[i];
    int64_t co = r - b, t = b + (co >> 1), cg = g - t, y = t + (cg >> 1);
    Y[i] = y; Co[i] = co; Cg[i] = cg;
}
__global__ void k_ycocg_inv(const int64_t* Y, const int64_t* Co, const int64_t* Cg,
                            int64_t* R, int64_t* G, int64_t* B, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t y = Y[i], co = Co[i], cg = Cg[i];
    int64_t t = y - (cg >> 1), g = cg + t, b = t - (co >> 1), r = b + co;
    R[i] = r; G[i] = g; B[i] = b;
}

// ============================================================================
// Stream Containers & Exact CPU Reference Mirrors
// ============================================================================
struct T2Stream {
    std::vector<uint32_t> block_offsets;
    std::vector<uint8_t>  global_tbl; // non-empty for global-table byte streams
    std::vector<uint8_t>  payload;
    size_t n = 0;
    double kernel_ms = 0.0, total_ms = 0.0;
    size_t total_bytes() const {
        return 16 + global_tbl.size() + block_offsets.size() * 4 + payload.size();
    }
};

// Exact CPU Reference Encode for Tier 2 (v2) Geometry (100% SHA-256 identical to GPU!)
inline T2Stream cpu_t2_geom_encode(
    const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n, const T2GeomAux& aux)
{
    T2Stream out; out.n = n;
    if (n == 0) return out;
    uint32_t num_blocks = (uint32_t)((n + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
    out.block_offsets.resize(num_blocks + 1, 0);

    std::vector<uint8_t> sc(T2_LANES * 3 * T2_LANE_PTS);
    std::vector<uint8_t> ct(T2_LANES * T2_LANE_PTS);
    std::vector<uint16_t> rb(T2_LANES * MAX_LANE_RANS_GEOM);
    std::vector<uint32_t> wb(T2_LANES * MAX_LANE_RAW_GEOM);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BLOCK_PTS, n - blk_beg);
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        int64_t ax0 = X[blk_beg], ay0 = Y[blk_beg], az0 = Z[blk_beg];

        uint32_t hist[12 * 64]{};
        uint16_t freq[12 * 64]{}, cdf[12 * 64]{};
        uint32_t states[T2_LANES]{};
        uint16_t rc[T2_LANES]{}, wc[T2_LANES]{};

        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            wc[lane] = (uint16_t)t2_geom_lane_predict(
                X, Y, Z, blk_beg + lane_off, lane_len, ax0, ay0, az0, aux,
                sc.data() + lane * 3 * T2_LANE_PTS, ct.data() + lane * T2_LANE_PTS,
                wb.data() + lane * MAX_LANE_RAW_GEOM, hist);
        }
        for (int k = 0; k < 12; ++k) normalize_freqs_4096<64>(hist + k * 64, freq + k * 64, cdf + k * 64);

        uint32_t sum_r = 0, sum_w = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            rc[lane] = (uint16_t)t2_geom_lane_rans_enc(
                lane_len, sc.data() + lane * 3 * T2_LANE_PTS, ct.data() + lane * T2_LANE_PTS,
                freq, cdf, rb.data() + lane * MAX_LANE_RANS_GEOM, states[lane]);
            sum_r += rc[lane]; sum_w += wc[lane];
        }

        uint8_t tbl_buf[1600];
        int64_t ancs[3] = {ax0, ay0, az0};
        for (int a = 0; a < 3; ++a) {
            uint64_t v = (uint64_t)ancs[a];
            for (int k = 0; k < 8; ++k) tbl_buf[a * 8 + k] = (uint8_t)((v >> (k * 8)) & 0xFFu);
        }
        uint32_t pos = 24;
        for (int k = 0; k < 12; ++k) pos += pack_freq_table<64>(freq + k * 64, tbl_buf + pos);
        while (pos & 3u) tbl_buf[pos++] = 0;

        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        uint32_t raw_bytes  = sum_w * 4u;
        uint32_t blk_bytes  = pos + n_active * 8u + rans_bytes + raw_bytes;

        size_t base = out.payload.size();
        out.block_offsets[blk] = (uint32_t)base;
        out.payload.resize(base + blk_bytes, 0);
        uint8_t* dst = out.payload.data() + base;
        std::memcpy(dst, tbl_buf, pos);
        std::memcpy(dst + pos, states, n_active * 4u);
        std::memcpy(dst + pos + n_active * 4u, rc, n_active * 2u);
        std::memcpy(dst + pos + n_active * 6u, wc, n_active * 2u);
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + pos + n_active * 8u);
        uint32_t ro = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dr + ro, rb.data() + lane * MAX_LANE_RANS_GEOM, rc[lane] * 2u);
            ro += rc[lane];
        }
        uint32_t* dw = reinterpret_cast<uint32_t*>(dst + pos + n_active * 8u + rans_bytes);
        uint32_t wo = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dw + wo, wb.data() + lane * MAX_LANE_RAW_GEOM, wc[lane] * 4u);
            wo += wc[lane];
        }
    }
    out.block_offsets[num_blocks] = (uint32_t)out.payload.size();
    return out;
}

inline void cpu_t2_geom_decode(
    const T2Stream& s, const T2GeomAux& aux,
    std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout)
{
    Xout.resize(s.n); Yout.resize(s.n); Zout.resize(s.n);
    if (s.n == 0) return;
    uint32_t num_blocks = (uint32_t)s.block_offsets.size() - 1u;
    std::vector<uint8_t> lut(12 * RANS_M);
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BLOCK_PTS, s.n - blk_beg);
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        const uint8_t* src = s.payload.data() + s.block_offsets[blk];
        int64_t ancs[3];
        for (int a = 0; a < 3; ++a) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v |= ((uint64_t)src[a * 8 + k]) << (k * 8);
            ancs[a] = (int64_t)v;
        }
        uint16_t freq[12 * 64]{}, cdf[12 * 64]{};
        uint32_t pos = 24;
        for (int k = 0; k < 12; ++k) {
            pos += unpack_freq_table<64>(src + pos, freq + k * 64, cdf + k * 64);
            build_sym_lut<64>(freq + k * 64, cdf + k * 64, lut.data() + k * RANS_M);
        }
        pos = (pos + 3u) & ~3u;
        const uint32_t* st = reinterpret_cast<const uint32_t*>(src + pos);
        const uint16_t* rc = reinterpret_cast<const uint16_t*>(src + pos + n_active * 4u);
        const uint16_t* wc = reinterpret_cast<const uint16_t*>(src + pos + n_active * 6u);
        uint32_t sum_r = 0;
        for (uint32_t i = 0; i < n_active; ++i) sum_r += rc[i];
        uint32_t rans_base  = pos + n_active * 8u;
        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        uint32_t raw_base   = rans_base + rans_bytes;
        uint32_t ro = 0, wo = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + rans_base) + ro;
            const uint32_t* mw = reinterpret_cast<const uint32_t*>(src + raw_base) + wo;
            t2_geom_lane_decode(blk_beg + lane_off, lane_len, ancs[0], ancs[1], ancs[2], aux,
                                lut.data(), freq, cdf, st[lane], mr, rc[lane], mw,
                                Xout.data(), Yout.data(), Zout.data());
            ro += rc[lane]; wo += wc[lane];
        }
    }
}

// ============================================================================
// GPU Wave-Batched Drivers for Geometry, Residual Columns, and Global-Table Bytes
// ============================================================================
inline T2Stream gpu_t2_geom_encode(
    const int64_t* hX, const int64_t* hY, const int64_t* hZ, size_t n, const T2GeomAux& hAux)
{
    T2Stream out; out.n = n;
    if (n == 0) return out;
    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));

    constexpr size_t WAVE_BLOCKS = 128;
    constexpr size_t WAVE_PTS    = WAVE_BLOCKS * T2_BLOCK_PTS;
    uint32_t total_blocks = (uint32_t)((n + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
    out.block_offsets.resize(total_blocks + 1, 0);

    size_t alloc_pts = std::min(n, WAVE_PTS);
    size_t alloc_blks = (alloc_pts + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS;
    size_t alloc_lanes = alloc_blks * T2_LANES;

    int64_t *dX = nullptr, *dY = nullptr, *dZ = nullptr, *d_gps = nullptr, *d_anc = nullptr;
    uint8_t *d_rn = nullptr, *d_nr = nullptr, *d_sc = nullptr, *d_ct = nullptr, *d_out = nullptr;
    uint16_t *d_rb = nullptr, *d_freq = nullptr, *d_rc = nullptr, *d_wc = nullptr;
    uint32_t *d_wb = nullptr, *d_st = nullptr, *d_bbytes = nullptr, *d_boff = nullptr;
    size_t d_out_cap = 0;

    PCC3_CUDA_CHECK(cudaMalloc(&dX, alloc_pts * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dY, alloc_pts * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dZ, alloc_pts * sizeof(int64_t)));
    if (hAux.ret_num)  PCC3_CUDA_CHECK(cudaMalloc(&d_rn,  alloc_pts));
    if (hAux.num_ret)  PCC3_CUDA_CHECK(cudaMalloc(&d_nr,  alloc_pts));
    if (hAux.gps_time) PCC3_CUDA_CHECK(cudaMalloc(&d_gps, alloc_pts * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_sc,     alloc_lanes * 3 * T2_LANE_PTS));
    PCC3_CUDA_CHECK(cudaMalloc(&d_ct,     alloc_lanes * T2_LANE_PTS));
    PCC3_CUDA_CHECK(cudaMalloc(&d_rb,     alloc_lanes * MAX_LANE_RANS_GEOM * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_wb,     alloc_lanes * MAX_LANE_RAW_GEOM  * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_freq,   alloc_blks * 12 * 64 * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_anc,    alloc_blks * 3 * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_st,     alloc_lanes * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_rc,     alloc_lanes * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_wc,     alloc_lanes * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bbytes, alloc_blks * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_boff,   (alloc_blks + 1) * sizeof(uint32_t)));

    std::vector<uint32_t> h_bbytes(alloc_blks), h_boff(alloc_blks + 1);
    uint32_t blk_done = 0;
    for (size_t off = 0; off < n; off += WAVE_PTS) {
        size_t wn = std::min(WAVE_PTS, n - off);
        uint32_t wblks = (uint32_t)((wn + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));
        PCC3_CUDA_CHECK(cudaMemcpy(dX, hX + off, wn * sizeof(int64_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(dY, hY + off, wn * sizeof(int64_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(dZ, hZ + off, wn * sizeof(int64_t), cudaMemcpyHostToDevice));
        if (d_rn)  PCC3_CUDA_CHECK(cudaMemcpy(d_rn,  hAux.ret_num  + off, wn, cudaMemcpyHostToDevice));
        if (d_nr)  PCC3_CUDA_CHECK(cudaMemcpy(d_nr,  hAux.num_ret  + off, wn, cudaMemcpyHostToDevice));
        if (d_gps) PCC3_CUDA_CHECK(cudaMemcpy(d_gps, hAux.gps_time + off, wn * sizeof(int64_t), cudaMemcpyHostToDevice));
        T2GeomAux dAux{d_rn, d_nr, d_gps, hAux.is_orig};

        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_t2_geom_encode<<<wblks, T2_LANES>>>(dX, dY, dZ, wn, dAux, d_sc, d_ct, d_rb, d_wb, d_freq, d_anc, d_st, d_rc, d_wc, d_bbytes);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        float km1 = 0; cudaEventElapsedTime(&km1, ev_k0, ev_k1);

        PCC3_CUDA_CHECK(cudaMemcpy(h_bbytes.data(), d_bbytes, wblks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t acc = 0;
        for (uint32_t b = 0; b < wblks; ++b) { h_boff[b] = acc; acc += h_bbytes[b]; }
        h_boff[wblks] = acc;
        if (acc > d_out_cap) {
            if (d_out) cudaFree(d_out);
            d_out_cap = acc + (acc >> 3) + 4096;
            PCC3_CUDA_CHECK(cudaMalloc(&d_out, d_out_cap));
        }
        PCC3_CUDA_CHECK(cudaMemcpy(d_boff, h_boff.data(), (wblks + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_t2_geom_compact<<<wblks, T2_LANES>>>(wn, wblks, d_freq, d_anc, d_st, d_rc, d_wc, d_rb, d_wb, d_boff, d_out);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));

        size_t base = out.payload.size();
        out.payload.resize(base + acc);
        PCC3_CUDA_CHECK(cudaMemcpy(out.payload.data() + base, d_out, acc, cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
        float km2 = 0, tm = 0;
        cudaEventElapsedTime(&km2, ev_k0, ev_k1); cudaEventElapsedTime(&tm, ev_t0, ev_t1);
        out.kernel_ms += km1 + km2; out.total_ms += tm;

        for (uint32_t b = 0; b < wblks; ++b) out.block_offsets[blk_done + b] = (uint32_t)(base + h_boff[b]);
        blk_done += wblks;
    }
    out.block_offsets[total_blocks] = (uint32_t)out.payload.size();

    if (d_out) cudaFree(d_out);
    cudaFree(dX); cudaFree(dY); cudaFree(dZ);
    if (d_rn) cudaFree(d_rn); if (d_nr) cudaFree(d_nr); if (d_gps) cudaFree(d_gps);
    cudaFree(d_sc); cudaFree(d_ct); cudaFree(d_rb); cudaFree(d_wb);
    cudaFree(d_freq); cudaFree(d_anc); cudaFree(d_st); cudaFree(d_rc); cudaFree(d_wc);
    cudaFree(d_bbytes); cudaFree(d_boff);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
    return out;
}

inline void gpu_t2_geom_decode(
    const T2Stream& s, const T2GeomAux& hAux,
    std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout,
    double& out_kernel_ms, double& out_total_ms)
{
    Xout.resize(s.n); Yout.resize(s.n); Zout.resize(s.n);
    out_kernel_ms = 0; out_total_ms = 0;
    if (s.n == 0) return;
    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));

    constexpr size_t WAVE_BLOCKS = 256;
    constexpr size_t WAVE_PTS    = WAVE_BLOCKS * T2_BLOCK_PTS;
    size_t alloc_pts = std::min(s.n, WAVE_PTS);
    size_t alloc_blks = (alloc_pts + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS;

    int64_t *dX = nullptr, *dY = nullptr, *dZ = nullptr, *d_gps = nullptr;
    uint8_t *d_rn = nullptr, *d_nr = nullptr, *d_in = nullptr;
    uint32_t *d_boff = nullptr;
    size_t d_in_cap = 0;

    PCC3_CUDA_CHECK(cudaMalloc(&dX, alloc_pts * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dY, alloc_pts * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dZ, alloc_pts * sizeof(int64_t)));
    if (hAux.ret_num)  PCC3_CUDA_CHECK(cudaMalloc(&d_rn,  alloc_pts));
    if (hAux.num_ret)  PCC3_CUDA_CHECK(cudaMalloc(&d_nr,  alloc_pts));
    if (hAux.gps_time) PCC3_CUDA_CHECK(cudaMalloc(&d_gps, alloc_pts * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_boff, (alloc_blks + 1) * sizeof(uint32_t)));

    uint32_t total_blocks = (uint32_t)s.block_offsets.size() - 1u;
    std::vector<uint32_t> rel_off(alloc_blks + 1);
    for (uint32_t b0 = 0; b0 < total_blocks; b0 += (uint32_t)WAVE_BLOCKS) {
        uint32_t wb = std::min<uint32_t>((uint32_t)WAVE_BLOCKS, total_blocks - b0);
        size_t off = (size_t)b0 * T2_BLOCK_PTS;
        size_t wn  = std::min(s.n - off, (size_t)wb * T2_BLOCK_PTS);
        uint32_t bb = s.block_offsets[b0], bl = s.block_offsets[b0 + wb] - bb;
        for (uint32_t i = 0; i <= wb; ++i) rel_off[i] = s.block_offsets[b0 + i] - bb;
        if (bl > d_in_cap) { if (d_in) cudaFree(d_in); d_in_cap = bl + 4096; PCC3_CUDA_CHECK(cudaMalloc(&d_in, d_in_cap)); }

        PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));
        PCC3_CUDA_CHECK(cudaMemcpy(d_in, s.payload.data() + bb, bl, cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(d_boff, rel_off.data(), (wb + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (d_rn)  PCC3_CUDA_CHECK(cudaMemcpy(d_rn,  hAux.ret_num  + off, wn, cudaMemcpyHostToDevice));
        if (d_nr)  PCC3_CUDA_CHECK(cudaMemcpy(d_nr,  hAux.num_ret  + off, wn, cudaMemcpyHostToDevice));
        if (d_gps) PCC3_CUDA_CHECK(cudaMemcpy(d_gps, hAux.gps_time + off, wn * sizeof(int64_t), cudaMemcpyHostToDevice));
        T2GeomAux dAux{d_rn, d_nr, d_gps, hAux.is_orig};

        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_t2_geom_decode<<<wb, T2_LANES>>>(d_in, d_boff, wn, wb, dAux, dX, dY, dZ);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));

        PCC3_CUDA_CHECK(cudaMemcpy(Xout.data() + off, dX, wn * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(Yout.data() + off, dY, wn * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(Zout.data() + off, dZ, wn * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
        float km = 0, tm = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); cudaEventElapsedTime(&tm, ev_t0, ev_t1);
        out_kernel_ms += km; out_total_ms += tm;
    }
    if (d_in) cudaFree(d_in);
    cudaFree(dX); cudaFree(dY); cudaFree(dZ);
    if (d_rn) cudaFree(d_rn); if (d_nr) cudaFree(d_nr); if (d_gps) cudaFree(d_gps);
    cudaFree(d_boff);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
}

inline T2Stream gpu_t2_col_encode(const int64_t* hV, size_t n, uint8_t pred_mode, const uint8_t* h_ret_num = nullptr) {
    T2Stream out; out.n = n;
    if (n == 0) return out;
    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));

    constexpr size_t WAVE_BLOCKS = 128;
    constexpr size_t WAVE_PTS    = WAVE_BLOCKS * T2_BLOCK_PTS;
    uint32_t total_blocks = (uint32_t)((n + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
    out.block_offsets.resize(total_blocks + 1, 0);
    size_t alloc_pts = std::min(n, WAVE_PTS);
    size_t alloc_blks = (alloc_pts + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS;
    size_t alloc_lanes = alloc_blks * T2_LANES;

    int64_t *dV = nullptr, *d_anc = nullptr;
    uint8_t *d_rn = nullptr, *d_sym = nullptr, *d_ctx = nullptr, *d_out = nullptr;
    uint16_t *d_rb = nullptr, *d_freq = nullptr, *d_rc = nullptr, *d_wc = nullptr;
    uint32_t *d_wb = nullptr, *d_st = nullptr, *d_bb = nullptr, *d_bo = nullptr;
    size_t d_out_cap = 0;

    PCC3_CUDA_CHECK(cudaMalloc(&dV,     alloc_pts * sizeof(int64_t)));
    if (h_ret_num) PCC3_CUDA_CHECK(cudaMalloc(&d_rn, alloc_pts));
    PCC3_CUDA_CHECK(cudaMalloc(&d_sym,  alloc_lanes * T2_LANE_PTS));
    PCC3_CUDA_CHECK(cudaMalloc(&d_ctx,  alloc_lanes * T2_LANE_PTS));
    PCC3_CUDA_CHECK(cudaMalloc(&d_rb,   alloc_lanes * MAX_LANE_RANS_COL * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_wb,   alloc_lanes * MAX_LANE_RAW_COL  * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_freq, alloc_blks * 4 * 64 * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_anc,  alloc_blks * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_st,   alloc_lanes * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_rc,   alloc_lanes * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_wc,   alloc_lanes * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bb,   alloc_blks * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bo,   (alloc_blks + 1) * sizeof(uint32_t)));

    std::vector<uint32_t> h_bb(alloc_blks), h_bo(alloc_blks + 1);
    uint32_t blk_done = 0;
    for (size_t off = 0; off < n; off += WAVE_PTS) {
        size_t wn = std::min(WAVE_PTS, n - off);
        uint32_t wb = (uint32_t)((wn + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));
        PCC3_CUDA_CHECK(cudaMemcpy(dV, hV + off, wn * sizeof(int64_t), cudaMemcpyHostToDevice));
        if (d_rn) PCC3_CUDA_CHECK(cudaMemcpy(d_rn, h_ret_num + off, wn, cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_t2_col_encode<<<wb, T2_LANES>>>(dV, d_rn, wn, pred_mode, d_sym, d_ctx, d_rb, d_wb, d_freq, d_anc, d_st, d_rc, d_wc, d_bb);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
        float km1 = 0; cudaEventElapsedTime(&km1, ev_k0, ev_k1);

        PCC3_CUDA_CHECK(cudaMemcpy(h_bb.data(), d_bb, wb * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t acc = 0;
        for (uint32_t b = 0; b < wb; ++b) { h_bo[b] = acc; acc += h_bb[b]; }
        h_bo[wb] = acc;
        if (acc > d_out_cap) { if (d_out) cudaFree(d_out); d_out_cap = acc + 4096; PCC3_CUDA_CHECK(cudaMalloc(&d_out, d_out_cap)); }
        PCC3_CUDA_CHECK(cudaMemcpy(d_bo, h_bo.data(), (wb + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_t2_col_compact<<<wb, T2_LANES>>>(wn, wb, d_freq, d_anc, d_st, d_rc, d_wc, d_rb, d_wb, d_bo, d_out);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));

        size_t base = out.payload.size();
        out.payload.resize(base + acc);
        PCC3_CUDA_CHECK(cudaMemcpy(out.payload.data() + base, d_out, acc, cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
        float km2 = 0, tm = 0; cudaEventElapsedTime(&km2, ev_k0, ev_k1); cudaEventElapsedTime(&tm, ev_t0, ev_t1);
        out.kernel_ms += km1 + km2; out.total_ms += tm;

        for (uint32_t b = 0; b < wb; ++b) out.block_offsets[blk_done + b] = (uint32_t)(base + h_bo[b]);
        blk_done += wb;
    }
    out.block_offsets[total_blocks] = (uint32_t)out.payload.size();

    if (d_out) cudaFree(d_out); if (d_rn) cudaFree(d_rn);
    cudaFree(dV); cudaFree(d_sym); cudaFree(d_ctx); cudaFree(d_rb); cudaFree(d_wb);
    cudaFree(d_freq); cudaFree(d_anc); cudaFree(d_st); cudaFree(d_rc); cudaFree(d_wc); cudaFree(d_bb); cudaFree(d_bo);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
    return out;
}

inline void gpu_t2_col_decode(const T2Stream& s, uint8_t pred_mode, std::vector<int64_t>& Vout,
                              double& out_kernel_ms, double& out_total_ms, const uint8_t* h_ret_num = nullptr) {
    Vout.resize(s.n); out_kernel_ms = 0; out_total_ms = 0;
    if (s.n == 0) return;
    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));

    constexpr size_t WAVE_BLOCKS = 256;
    constexpr size_t WAVE_PTS    = WAVE_BLOCKS * T2_BLOCK_PTS;
    size_t alloc_pts = std::min(s.n, WAVE_PTS);
    size_t alloc_blks = (alloc_pts + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS;
    int64_t* dV = nullptr; uint32_t* d_bo = nullptr; uint8_t *d_in = nullptr, *d_rn = nullptr;
    size_t d_in_cap = 0;
    PCC3_CUDA_CHECK(cudaMalloc(&dV, alloc_pts * sizeof(int64_t)));
    if (h_ret_num) PCC3_CUDA_CHECK(cudaMalloc(&d_rn, alloc_pts));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bo, (alloc_blks + 1) * sizeof(uint32_t)));

    uint32_t total_blocks = (uint32_t)s.block_offsets.size() - 1u;
    std::vector<uint32_t> rel_off(alloc_blks + 1);
    for (uint32_t b0 = 0; b0 < total_blocks; b0 += (uint32_t)WAVE_BLOCKS) {
        uint32_t wb = std::min<uint32_t>((uint32_t)WAVE_BLOCKS, total_blocks - b0);
        size_t off = (size_t)b0 * T2_BLOCK_PTS;
        size_t wn  = std::min(s.n - off, (size_t)wb * T2_BLOCK_PTS);
        uint32_t bb = s.block_offsets[b0], bl = s.block_offsets[b0 + wb] - bb;
        for (uint32_t i = 0; i <= wb; ++i) rel_off[i] = s.block_offsets[b0 + i] - bb;
        if (bl > d_in_cap) { if (d_in) cudaFree(d_in); d_in_cap = bl + 4096; PCC3_CUDA_CHECK(cudaMalloc(&d_in, d_in_cap)); }

        PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));
        PCC3_CUDA_CHECK(cudaMemcpy(d_in, s.payload.data() + bb, bl, cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(d_bo, rel_off.data(), (wb + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (d_rn) PCC3_CUDA_CHECK(cudaMemcpy(d_rn, h_ret_num + off, wn, cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
        k_t2_col_decode<<<wb, T2_LANES>>>(d_in, d_bo, d_rn, wn, wb, pred_mode, dV);
        PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
        PCC3_CUDA_CHECK(cudaMemcpy(Vout.data() + off, dV, wn * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
        PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
        float km = 0, tm = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1); cudaEventElapsedTime(&tm, ev_t0, ev_t1);
        out_kernel_ms += km; out_total_ms += tm;
    }
    if (d_in) cudaFree(d_in); if (d_rn) cudaFree(d_rn);
    cudaFree(dV); cudaFree(d_bo);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
}

// Global-table NCTX-context 256-symbol byte stream encode/decode (NCTX = 4 or 8)
template <uint32_t NCTX>
inline T2Stream gpu_t2_byteN_global_encode_dev(const uint8_t* d_syms, const uint8_t* d_ctxs, size_t n) {
    T2Stream out; out.n = n;
    if (n == 0) return out;
    cudaEvent_t ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));

    uint32_t nb = (uint32_t)((n + T2_BYTE_BLOCK_PTS - 1) / T2_BYTE_BLOCK_PTS);
    size_t lanes = (size_t)nb * T2_LANES;
    uint32_t *d_hist = nullptr, *d_st = nullptr, *d_bb = nullptr, *d_bo = nullptr;
    uint16_t *d_freq = nullptr, *d_cdf = nullptr, *d_rb = nullptr, *d_rc = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_hist, NCTX * 256 * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMemset(d_hist, 0, NCTX * 256 * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_freq, NCTX * 256 * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_cdf,  NCTX * 256 * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_rb,   lanes * MAX_LANE_RANS_BYTE * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_st,   lanes * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_rc,   lanes * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bb,   nb * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bo,   (nb + 1) * sizeof(uint32_t)));

    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    k_t2_byteN_hist<NCTX><<<nb, T2_LANES>>>(d_syms, d_ctxs, n, d_hist);
    k_t2_byteN_norm<NCTX><<<1, NCTX>>>(d_hist, d_freq, d_cdf);
    k_t2_byteN_encode_global<NCTX><<<nb, T2_LANES>>>(d_syms, d_ctxs, n, d_freq, d_cdf, d_rb, d_st, d_rc, d_bb);
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
    float km1 = 0; cudaEventElapsedTime(&km1, ev_k0, ev_k1);

    // Pack the ONE global NCTX x 256 freq table on host (< 10 us)
    std::vector<uint16_t> h_freq(NCTX * 256);
    PCC3_CUDA_CHECK(cudaMemcpy(h_freq.data(), d_freq, NCTX * 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    out.global_tbl.resize(NCTX * 450);
    uint32_t tpos = 0;
    for (uint32_t c = 0; c < NCTX; ++c) tpos += pack_freq_table<256>(h_freq.data() + c * 256, out.global_tbl.data() + tpos);
    out.global_tbl.resize(tpos);

    std::vector<uint32_t> h_bb(nb);
    out.block_offsets.resize(nb + 1);
    PCC3_CUDA_CHECK(cudaMemcpy(h_bb.data(), d_bb, nb * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t acc = 0;
    for (uint32_t b = 0; b < nb; ++b) { out.block_offsets[b] = acc; acc += h_bb[b]; }
    out.block_offsets[nb] = acc;

    uint8_t* d_out = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_out, std::max<uint32_t>(acc, 16u)));
    PCC3_CUDA_CHECK(cudaMemcpy(d_bo, out.block_offsets.data(), (nb + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));

    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    k_t2_byteN_compact_global<<<nb, T2_LANES>>>(n, nb, d_st, d_rc, d_rb, d_bo, d_out);
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
    float km2 = 0; cudaEventElapsedTime(&km2, ev_k0, ev_k1);
    out.kernel_ms = km1 + km2;

    out.payload.resize(acc);
    if (acc > 0) PCC3_CUDA_CHECK(cudaMemcpy(out.payload.data(), d_out, acc, cudaMemcpyDeviceToHost));

    cudaFree(d_out); cudaFree(d_hist); cudaFree(d_freq); cudaFree(d_cdf);
    cudaFree(d_rb); cudaFree(d_st); cudaFree(d_rc); cudaFree(d_bb); cudaFree(d_bo);
    cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
    return out;
}

template <uint32_t NCTX>
inline double gpu_t2_byteN_global_decode_dev(const T2Stream& s, const uint8_t* d_ctxs, uint8_t* d_out_syms) {
    if (s.n == 0) return 0.0;
    uint32_t nb = (uint32_t)s.block_offsets.size() - 1u;

    std::vector<uint16_t> h_freq(NCTX * 256), h_cdf(NCTX * 256);
    uint32_t tpos = 0;
    for (uint32_t c = 0; c < NCTX; ++c) {
        tpos += unpack_freq_table<256>(s.global_tbl.data() + tpos, h_freq.data() + c * 256, h_cdf.data() + c * 256);
    }
    uint16_t *d_freq = nullptr, *d_cdf = nullptr;
    uint8_t* d_in = nullptr; uint32_t* d_bo = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_freq, NCTX * 256 * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_cdf,  NCTX * 256 * sizeof(uint16_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_in,   std::max<size_t>(s.payload.size(), 16u)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_bo,   (nb + 1) * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMemcpy(d_freq, h_freq.data(), NCTX * 256 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_cdf,  h_cdf.data(),  NCTX * 256 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    if (!s.payload.empty()) PCC3_CUDA_CHECK(cudaMemcpy(d_in, s.payload.data(), s.payload.size(), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_bo, s.block_offsets.data(), (nb + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    k_t2_byteN_decode_global<NCTX><<<nb, T2_LANES>>>(d_in, d_bo, d_freq, d_cdf, d_ctxs, s.n, nb, d_out_syms);
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));
    float km = 0; cudaEventElapsedTime(&km, ev_k0, ev_k1);

    cudaFree(d_freq); cudaFree(d_cdf); cudaFree(d_in); cudaFree(d_bo);
    cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
    return (double)km;
}

} // namespace pcc3_gpu
