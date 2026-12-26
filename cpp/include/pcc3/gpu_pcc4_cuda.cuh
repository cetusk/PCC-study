// PCC4 Track C — CUDA (sm_75+) Hardware-Accelerated Decoders for OctGpuPcc4 & RgbLodGpuPcc4
//   - 100% Pure-Integer Deterministic (zero libm, zero floats)
//   - Bit-exact identical output to CPU reference (OctGpuPcc4::decode_cpu & RgbLodGpuPcc4::decode_cpu)
//   - Uses hardware 4-way int8 __dp4a (24 ops/node) + 256-Stream (8-Warp) Persistent 11-bit rANS
#pragma once
#include "gpu_octree_pcc4.hpp"
#include "gpu_attr_lod_pcc4.hpp"
#include "gpu_attr_lod_pcc7.hpp"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <chrono>
#include <cstdio>
#include <vector>

namespace pcc4_gpu {

__constant__ OctS3Tables   c_oct_s3;
__constant__ uint16_t      c_oct_sig[1025];
__constant__ OctGroupModel c_oct_gm;

// ============================================================================
// PART 1: OctGpuPcc4 CUDA Kernels (8-Phase Checkerboard + __dp4a + 256-Stream rANS)
// ============================================================================
__global__ void k_oct_brans_init(
    const uint8_t* __restrict__ rans_bytes,
    const uint32_t* __restrict__ stream_off,
    uint32_t* __restrict__ state,
    uint32_t* __restrict__ ptr)
{
    uint32_t s = threadIdx.x;
    if (s >= BRANS_S) return;
    uint32_t p = stream_off[s];
    state[s] = ((uint32_t)rans_bytes[p] << 24) | ((uint32_t)rans_bytes[p + 1] << 16)
             | ((uint32_t)rans_bytes[p + 2] << 8) | (uint32_t)rans_bytes[p + 3];
    ptr[s] = p + 4u;
}

__global__ void k_oct_build_pnb(
    const uint64_t* __restrict__ keys, uint32_t M,
    int32_t* __restrict__ pnb, uint8_t* __restrict__ ppar, uint8_t* __restrict__ pcnt26)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    uint64_t k0 = keys[i];
    int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
    int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
    int32_t z0 = (int32_t)compact3_u21(k0);
    ppar[i] = (uint8_t)((x0 + y0 + z0) & 1);
    int32_t* row = pnb + (size_t)i * 26;
    uint8_t cnt = 0;
    #pragma unroll
    for (int nb = 0; nb < 26; ++nb) {
        int32_t nx = x0 + c_oct_s3.nb26[nb][0];
        int32_t ny = y0 + c_oct_s3.nb26[nb][1];
        int32_t nz = z0 + c_oct_s3.nb26[nb][2];
        int32_t j = -1;
        if (nx >= 0 && ny >= 0 && nz >= 0) {
            j = find_morton_sorted(keys, M, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), i);
        }
        row[nb] = j;
        if (j >= 0) ++cnt;
    }
    pcnt26[i] = cnt;
}

__global__ void k_oct_mark_iso(const uint8_t* pcnt26, uint32_t M, uint8_t max_nb, uint32_t* flags) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) flags[i] = (pcnt26[i] <= max_nb) ? 1u : 0u;
}

__global__ void k_oct_gather_idx(const uint32_t* flags, const uint32_t* off, uint32_t M, uint32_t* out_idx) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M && flags[i]) out_idx[off[i]] = i;
}

__global__ void k_oct_brans_step_const(
    const uint8_t* __restrict__ rans_bytes,
    uint32_t* __restrict__ state, uint32_t* __restrict__ ptr,
    uint16_t p1, uint32_t cnt, uint8_t* __restrict__ out_bits)
{
    uint32_t s = threadIdx.x;
    if (s >= BRANS_S || s >= cnt) return;
    uint32_t x = state[s], p = ptr[s];
    uint32_t p0 = BRANS_M - p1;
    uint32_t k_max = (cnt - 1u - s) / BRANS_S;
    for (uint32_t k = 0; k <= k_max; ++k) {
        uint32_t idx = k * BRANS_S + s;
        uint32_t slot = x & BRANS_MASK;
        uint32_t bit = (slot >= p0) ? 1u : 0u;
        uint32_t freq = bit ? p1 : p0;
        uint32_t start = bit ? p0 : 0u;
        out_bits[idx] = (uint8_t)bit;
        x = freq * (x >> BRANS_BITS) + (slot - start);
        while (x < BRANS_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
    }
    state[s] = x;
    ptr[s] = p;
}

__global__ void k_oct_unpack_idcm(
    const uint32_t* __restrict__ iso_idx,
    const uint8_t*  __restrict__ iso_bits,
    const uint32_t* __restrict__ idcm_off,
    uint32_t n_iso,
    const uint64_t* __restrict__ cur_keys,
    const uint8_t*  __restrict__ raw_buf,
    size_t raw_bit_base,
    int rx, int ry, int rz,
    uint8_t*  __restrict__ was_idcm,
    uint64_t* __restrict__ out_idcm_keys)
{
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_iso || !iso_bits[j]) return;
    uint32_t i = iso_idx[j];
    was_idcm[i] = 1;
    uint32_t slot = idcm_off[j];
    size_t bpos = raw_bit_base + (size_t)slot * (size_t)(rx + ry + rz);
    auto read_b = [&](int k) -> uint32_t {
        uint32_t v = 0;
        for (int t = 0; t < k; ++t) {
            uint32_t b = (raw_buf[bpos >> 3] >> (bpos & 7u)) & 1u;
            v = (v << 1) | b;
            ++bpos;
        }
        return v;
    };
    uint64_t k0 = cur_keys[i];
    uint32_t cx = compact3_u21(k0 >> 2);
    uint32_t cy = compact3_u21(k0 >> 1);
    uint32_t cz = compact3_u21(k0);
    uint32_t fx = rx ? ((cx << rx) | read_b(rx)) : cx;
    uint32_t fy = ry ? ((cy << ry) | read_b(ry)) : cy;
    uint32_t fz = rz ? ((cz << rz) | read_b(rz)) : cz;
    out_idcm_keys[slot] = morton3_u21(fx, fy, fz);
}

__global__ void k_oct_mark_active_and_force(
    const uint8_t* __restrict__ was_idcm,
    const uint8_t* __restrict__ ppar,
    uint8_t* __restrict__ dec_occ,
    uint32_t M, int sub, int n_sub, uint8_t o, bool is_last,
    uint32_t* __restrict__ flags)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    if (was_idcm[i] || (n_sub == 2 && ppar[i] != (uint8_t)sub)) {
        flags[i] = 0u;
        return;
    }
    if (is_last && dec_occ[i] == 0u) {
        dec_occ[i] |= (uint8_t)(1u << o);
        flags[i] = 0u;
        return;
    }
    flags[i] = 1u;
}

__global__ void k_oct_eval_probs(
    const uint32_t* __restrict__ act_idx, uint32_t n_act,
    int ph, int sub, int n_sub, uint8_t o,
    const int32_t* __restrict__ pnb,
    const uint8_t* __restrict__ ppar,
    const uint8_t* __restrict__ dec_occ,
    uint16_t* __restrict__ out_probs)
{
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_act) return;
    uint32_t i = act_idx[j];
    if (c_oct_gm.mode == 0) {
        out_probs[j] = c_oct_gm.p_const;
        return;
    }
    alignas(4) int8_t f[OCT_NF];
    uint8_t cid = 0, nl2 = 0;
    uint16_t nl1 = 0;
    oct_build_feat_hd(c_oct_s3, i, ph, sub, n_sub, o, pnb, ppar, dec_occ, f, cid, nl1, nl2);
    out_probs[j] = oct_eval_prob_hd(c_oct_gm, c_oct_sig, cid, nl1, nl2, f);
}

__global__ void k_oct_brans_step(
    const uint8_t*  __restrict__ rans_bytes,
    uint32_t*       __restrict__ state,
    uint32_t*       __restrict__ ptr,
    const uint16_t* __restrict__ probs,
    uint32_t cnt,
    uint8_t*        __restrict__ out_bits)
{
    uint32_t s = threadIdx.x;
    if (s >= BRANS_S || s >= cnt) return;
    uint32_t x = state[s], p = ptr[s];
    uint32_t k_max = (cnt - 1u - s) / BRANS_S;
    for (uint32_t k = 0; k <= k_max; ++k) {
        uint32_t idx = k * BRANS_S + s;
        uint32_t p1 = probs[idx];
        uint32_t p0 = BRANS_M - p1;
        uint32_t slot = x & BRANS_MASK;
        uint32_t bit = (slot >= p0) ? 1u : 0u;
        uint32_t freq = bit ? p1 : p0;
        uint32_t start = bit ? p0 : 0u;
        out_bits[idx] = (uint8_t)bit;
        x = freq * (x >> BRANS_BITS) + (slot - start);
        while (x < BRANS_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
    }
    state[s] = x;
    ptr[s] = p;
}

__global__ void k_oct_commit_bits(
    const uint32_t* __restrict__ act_idx,
    const uint8_t*  __restrict__ bits,
    uint32_t n_act, uint8_t o,
    uint8_t* __restrict__ dec_occ)
{
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_act && bits[j]) dec_occ[act_idx[j]] |= (uint8_t)(1u << o);
}

__global__ void k_oct_popc_active(
    const uint8_t* __restrict__ was_idcm, const uint8_t* __restrict__ dec_occ,
    uint32_t M, uint32_t* __restrict__ out_popc)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) out_popc[i] = was_idcm[i] ? 0u : (uint32_t)__popc((unsigned int)dec_occ[i]);
}

__global__ void k_oct_expand_keys(
    const uint64_t* __restrict__ cur_keys,
    const uint8_t*  __restrict__ was_idcm,
    const uint8_t*  __restrict__ dec_occ,
    const uint32_t* __restrict__ off,
    uint32_t M,
    uint64_t* __restrict__ nxt_keys)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M || was_idcm[i]) return;
    uint64_t pk = cur_keys[i] << 3;
    uint8_t occ = dec_occ[i];
    uint32_t pos = off[i];
    for (uint32_t o = 0; o < 8u; ++o) {
        if ((occ >> o) & 1u) nxt_keys[pos++] = pk | (uint64_t)o;
    }
}

__global__ void k_oct_keys_to_xyz(
    const uint64_t* __restrict__ keys, uint32_t n,
    int64_t xmin, int64_t ymin, int64_t zmin,
    uint64_t gx, uint64_t gy, uint64_t gz,
    int64_t* __restrict__ X, int64_t* __restrict__ Y, int64_t* __restrict__ Z)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t k = keys[i];
    X[i] = xmin + (int64_t)((uint64_t)compact3_u21(k >> 2) * gx);
    Y[i] = ymin + (int64_t)((uint64_t)compact3_u21(k >> 1) * gy);
    Z[i] = zmin + (int64_t)((uint64_t)compact3_u21(k)      * gz);
}

inline bool pcc4_oct_cuda_decode_impl(
    const uint8_t* data, size_t len,
    std::vector<int64_t>& X, std::vector<int64_t>& Y, std::vector<int64_t>& Z,
    double* out_kernel_ms = nullptr)
{
    X.clear(); Y.clear(); Z.clear();
    OctGpuParsed P;
    if (!OctGpuPcc4::parse(data, len, P)) return false;
    if (P.n_pts == 0) return true;
    int max_b = std::max({P.bx, P.by, P.bz});
    if (max_b == 0) {
        X.assign(P.n_pts, P.xmin); Y.assign(P.n_pts, P.ymin); Z.assign(P.n_pts, P.zmin);
        return true;
    }

    static bool const_init = false;
    if (!const_init) {
        cudaMemcpyToSymbol(c_oct_s3, &oct_s3_tables(), sizeof(OctS3Tables));
        cudaMemcpyToSymbol(c_oct_sig, oct_sig_lut().sig, sizeof(uint16_t) * 1025);
        const_init = true;
    }

    const size_t cap = std::max<size_t>(P.n_pts + 64, 1024);
    uint8_t  *d_rans = nullptr, *d_idcm_raw = nullptr;
    uint32_t *d_soff = nullptr, *d_state = nullptr, *d_ptr = nullptr;
    uint64_t *d_cur_k = nullptr, *d_nxt_k = nullptr, *d_idcm_k = nullptr;
    int32_t  *d_pnb = nullptr;
    uint8_t  *d_ppar = nullptr, *d_pcnt = nullptr, *d_widcm = nullptr, *d_occ = nullptr, *d_bits = nullptr;
    uint32_t *d_flags = nullptr, *d_off = nullptr, *d_act = nullptr, *d_u32_tmp = nullptr;
    uint16_t *d_probs = nullptr;
    void     *d_cub = nullptr;
    size_t    cub_bytes = 0;

    cudaMalloc(&d_rans, std::max<size_t>(1, P.rans_len));
    cudaMalloc(&d_idcm_raw, std::max<size_t>(1, P.idcm_raw_bytes));
    cudaMalloc(&d_soff, sizeof(uint32_t) * (BRANS_S + 1));
    cudaMalloc(&d_state, sizeof(uint32_t) * BRANS_S);
    cudaMalloc(&d_ptr, sizeof(uint32_t) * BRANS_S);
    cudaMalloc(&d_cur_k, sizeof(uint64_t) * cap);
    cudaMalloc(&d_nxt_k, sizeof(uint64_t) * cap);
    cudaMalloc(&d_idcm_k, sizeof(uint64_t) * cap);
    cudaMalloc(&d_pnb, sizeof(int32_t) * cap * 26);
    cudaMalloc(&d_ppar, cap);
    cudaMalloc(&d_pcnt, cap);
    cudaMalloc(&d_widcm, cap);
    cudaMalloc(&d_occ, cap);
    cudaMalloc(&d_bits, cap);
    cudaMalloc(&d_flags, sizeof(uint32_t) * (cap + 1));
    cudaMalloc(&d_off, sizeof(uint32_t) * (cap + 1));
    cudaMalloc(&d_act, sizeof(uint32_t) * cap);
    cudaMalloc(&d_u32_tmp, sizeof(uint32_t) * cap);
    cudaMalloc(&d_probs, sizeof(uint16_t) * cap);
    cub::DeviceScan::ExclusiveSum(nullptr, cub_bytes, d_flags, d_off, (int)cap);
    cudaMalloc(&d_cub, std::max<size_t>(256, cub_bytes));

    cudaMemcpy(d_rans, P.rans_bytes, P.rans_len, cudaMemcpyHostToDevice);
    if (P.idcm_raw_bytes > 0) cudaMemcpy(d_idcm_raw, P.idcm_raw_ptr, P.idcm_raw_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_soff, P.stream_off, sizeof(uint32_t) * (BRANS_S + 1), cudaMemcpyHostToDevice);
    uint64_t root_k = 0;
    cudaMemcpy(d_cur_k, &root_k, sizeof(uint64_t), cudaMemcpyHostToDevice);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (out_kernel_ms) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    k_oct_brans_init<<<1, BRANS_S>>>(d_rans, d_soff, d_state, d_ptr);

    uint32_t M = 1;
    uint32_t n_idcm_total = 0;
    size_t raw_bit_pos = 0;
    const auto& T = oct_s3_tables();

    auto scan_count = [&](const uint32_t* in_f, uint32_t cnt, uint32_t* out_o) -> uint32_t {
        if (cnt == 0) return 0;
        cub::DeviceScan::ExclusiveSum(d_cub, cub_bytes, in_f, out_o, (int)cnt);
        uint32_t last_f = 0, last_o = 0;
        cudaMemcpy(&last_f, in_f + (cnt - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&last_o, out_o + (cnt - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost);
        return last_o + last_f;
    };

    for (int idx = 0; idx < max_b; ++idx) {
        int d = max_b - 1 - idx;
        const auto& lv = P.levels[(size_t)idx];
        uint32_t blk = (M + 255u) / 256u;
        k_oct_build_pnb<<<blk, 256>>>(d_cur_k, M, d_pnb, d_ppar, d_pcnt);
        cudaMemset(d_widcm, 0, M);
        cudaMemset(d_occ, 0, M);

        if (d >= 2 && M >= 32) {
            uint8_t max_nb = (d >= 3) ? P.sparse_idcm_max_nb : 0;
            k_oct_mark_iso<<<blk, 256>>>(d_pcnt, M, max_nb, d_flags);
            uint32_t n_iso = scan_count(d_flags, M, d_off);
            if (n_iso > 0) {
                k_oct_gather_idx<<<blk, 256>>>(d_flags, d_off, M, d_act);
                k_oct_brans_step_const<<<1, BRANS_S>>>(d_rans, d_state, d_ptr, lv.idcm_prob, n_iso, d_bits);
                // Convert uint8 d_bits -> uint32 d_flags for ExclusiveSum
                // Reuse k_oct_mark_iso trick: copy bit==1 -> 1u via tiny lambda kernel? Use simple host-less flag copy!
                // Wait: d_bits is 0/1 uint8; let's use k_oct_popc_active(d_widcm=0, d_bits)!
                cudaMemset(d_u32_tmp, 0, n_iso); // zero dummy was_idcm
                k_oct_popc_active<<<(n_iso + 255u) / 256u, 256>>>((const uint8_t*)d_u32_tmp, d_bits, n_iso, d_flags);
                uint32_t n_hit = scan_count(d_flags, n_iso, d_off);
                if (n_hit > 0) {
                    int rx = std::min(d + 1, P.bx), ry = std::min(d + 1, P.by), rz = std::min(d + 1, P.bz);
                    k_oct_unpack_idcm<<<(n_iso + 255u) / 256u, 256>>>(
                        d_act, d_bits, d_off, n_iso, d_cur_k, d_idcm_raw, raw_bit_pos,
                        rx, ry, rz, d_widcm, d_idcm_k + n_idcm_total);
                    n_idcm_total += n_hit;
                    raw_bit_pos += (size_t)n_hit * (size_t)(rx + ry + rz);
                }
            }
        }

        int ax = (d < P.bx), ay = (d < P.by), az = (d < P.bz);
        int act[8], na = 0;
        for (int ph = 0; ph < 8; ++ph) {
            uint8_t o = T.phase_oct[ph];
            if (!ax && ((o >> 2) & 1)) continue;
            if (!ay && ((o >> 1) & 1)) continue;
            if (!az && (o & 1)) continue;
            act[na++] = ph;
        }
        for (int grp = 0; grp < lv.n_grp; ++grp) {
            cudaMemcpyToSymbol(c_oct_gm, &lv.grp[grp], sizeof(OctGroupModel));
            for (int pi = 0; pi < na; ++pi) {
                int ph = act[pi];
                int pgrp = (lv.n_grp == 3) ? ((ph == 0) ? 0 : (ph < 4 ? 1 : 2)) : (ph < 4 ? 0 : 1);
                if (pgrp != grp) continue;
                uint8_t o = T.phase_oct[ph];
                bool is_last = (pi == na - 1);
                int n_sub = (M >= 16384 && (ph < 4 || d == 0)) ? 2 : 1;
                for (int sub = 0; sub < n_sub; ++sub) {
                    k_oct_mark_active_and_force<<<blk, 256>>>(d_widcm, d_ppar, d_occ, M, sub, n_sub, o, is_last, d_flags);
                    uint32_t n_act = scan_count(d_flags, M, d_off);
                    if (n_act == 0) continue;
                    k_oct_gather_idx<<<blk, 256>>>(d_flags, d_off, M, d_act);
                    uint32_t ablk = (n_act + 255u) / 256u;
                    k_oct_eval_probs<<<ablk, 256>>>(d_act, n_act, ph, sub, n_sub, o, d_pnb, d_ppar, d_occ, d_probs);
                    k_oct_brans_step<<<1, BRANS_S>>>(d_rans, d_state, d_ptr, d_probs, n_act, d_bits);
                    k_oct_commit_bits<<<ablk, 256>>>(d_act, d_bits, n_act, o, d_occ);
                }
            }
        }

        k_oct_popc_active<<<blk, 256>>>(d_widcm, d_occ, M, d_flags);
        uint32_t next_M = scan_count(d_flags, M, d_off);
        if (next_M > 0) k_oct_expand_keys<<<blk, 256>>>(d_cur_k, d_widcm, d_occ, d_off, M, d_nxt_k);
        std::swap(d_cur_k, d_nxt_k);
        M = next_M;
    }

    uint32_t n_uniq = n_idcm_total + M;
    int64_t *d_X = nullptr, *d_Y = nullptr, *d_Z = nullptr;
    if (!P.has_dups) {
        cudaMalloc(&d_X, sizeof(int64_t) * std::max<uint32_t>(1, n_uniq));
        cudaMalloc(&d_Y, sizeof(int64_t) * std::max<uint32_t>(1, n_uniq));
        cudaMalloc(&d_Z, sizeof(int64_t) * std::max<uint32_t>(1, n_uniq));
        if (n_idcm_total > 0)
            k_oct_keys_to_xyz<<<(n_idcm_total + 255u) / 256u, 256>>>(
                d_idcm_k, n_idcm_total, P.xmin, P.ymin, P.zmin, P.gx, P.gy, P.gz, d_X, d_Y, d_Z);
        if (M > 0)
            k_oct_keys_to_xyz<<<(M + 255u) / 256u, 256>>>(
                d_cur_k, M, P.xmin, P.ymin, P.zmin, P.gx, P.gy, P.gz,
                d_X + n_idcm_total, d_Y + n_idcm_total, d_Z + n_idcm_total);
    }

    if (out_kernel_ms) {
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        *out_kernel_ms = (double)ms;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    if (!P.has_dups) {
        X.resize(n_uniq); Y.resize(n_uniq); Z.resize(n_uniq);
        if (n_uniq > 0) {
            cudaMemcpy(X.data(), d_X, sizeof(int64_t) * n_uniq, cudaMemcpyDeviceToHost);
            cudaMemcpy(Y.data(), d_Y, sizeof(int64_t) * n_uniq, cudaMemcpyDeviceToHost);
            cudaMemcpy(Z.data(), d_Z, sizeof(int64_t) * n_uniq, cudaMemcpyDeviceToHost);
        }
        cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Z);
    } else {
        std::vector<uint64_t> keys(n_uniq);
        if (n_idcm_total > 0) cudaMemcpy(keys.data(), d_idcm_k, sizeof(uint64_t) * n_idcm_total, cudaMemcpyDeviceToHost);
        if (M > 0) cudaMemcpy(keys.data() + n_idcm_total, d_cur_k, sizeof(uint64_t) * M, cudaMemcpyDeviceToHost);
        BitBufR dup_br{P.dup_ptr, P.dup_bytes, 0, true};
        X.reserve(P.n_pts); Y.reserve(P.n_pts); Z.reserve(P.n_pts);
        for (uint64_t k : keys) {
            int64_t px = P.xmin + (int64_t)((uint64_t)compact3_u21(k >> 2) * P.gx);
            int64_t py = P.ymin + (int64_t)((uint64_t)compact3_u21(k >> 1) * P.gy);
            int64_t pz = P.zmin + (int64_t)((uint64_t)compact3_u21(k)      * P.gz);
            uint32_t cnt = dup_br.get_rice_u32(1) + 1u;
            for (uint32_t c = 0; c < cnt; ++c) { X.push_back(px); Y.push_back(py); Z.push_back(pz); }
        }
    }

    cudaFree(d_rans); cudaFree(d_idcm_raw); cudaFree(d_soff); cudaFree(d_state); cudaFree(d_ptr);
    cudaFree(d_cur_k); cudaFree(d_nxt_k); cudaFree(d_idcm_k);
    cudaFree(d_pnb); cudaFree(d_ppar); cudaFree(d_pcnt); cudaFree(d_widcm); cudaFree(d_occ); cudaFree(d_bits);
    cudaFree(d_flags); cudaFree(d_off); cudaFree(d_act); cudaFree(d_u32_tmp); cudaFree(d_probs); cudaFree(d_cub);
    return X.size() == P.n_pts;
}

// ============================================================================
// PART 2: RgbLodGpuPcc4 CUDA Kernels (Multi-Scale LoD + 5-Wave Parity + 256-Stream rANS)
// ============================================================================
struct DevCoarsePtrs {
    const uint64_t* ck[RGB_N_SC];
    const uint32_t* cr[RGB_N_SC];
    uint32_t sz[RGB_N_SC];
};

__global__ void k_rgb_srans_step(
    const uint8_t*       __restrict__ rans_bytes,
    uint32_t*            __restrict__ state,
    uint32_t*            __restrict__ ptr,
    const RgbSymTable32* __restrict__ tbl,
    const uint8_t*       __restrict__ ctx,
    uint32_t cnt,
    uint32_t*            __restrict__ out_u)
{
    uint32_t s = threadIdx.x;
    if (s >= RGB_SR_S || s >= cnt) return;
    uint32_t x = state[s], p = ptr[s];
    uint32_t k_max = (cnt - 1u - s) / RGB_SR_S;
    for (uint32_t k = 0; k <= k_max; ++k) {
        uint32_t idx = k * RGB_SR_S + s;
        uint8_t c = ctx[idx];
        uint32_t slot = x & RGB_SR_MASK;
        uint8_t sy = tbl->sym_lut[c][slot];
        uint32_t freq  = tbl->freq[c][sy];
        uint32_t start = tbl->cdf[c][sy];
        x = freq * (x >> RGB_SR_BITS) + (slot - start);
        while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
        uint8_t nb = utok_nbits_hd(sy);
        uint16_t ex = 0;
        if (nb > 0) {
            uint32_t sl2 = x & RGB_SR_MASK;
            ex = (uint16_t)(sl2 >> (RGB_SR_BITS - nb));
            uint32_t f2 = 1u << (RGB_SR_BITS - nb);
            uint32_t st2 = (uint32_t)ex << (RGB_SR_BITS - nb);
            x = f2 * (x >> RGB_SR_BITS) + (sl2 - st2);
            while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
        }
        out_u[idx] = dec_utok_hd(sy, ex);
    }
    state[s] = x;
    ptr[s] = p;
}

__global__ void k_rgb_wave0_unfold(
    const uint32_t* wpts, uint32_t M,
    const uint32_t* uY, const uint32_t* uCg, const uint32_t* uCo,
    int16_t* decY, int16_t* decCg, int16_t* decCo, uint8_t* decoded)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int64_t pY = 128, pCg = 0, pCo = 0;
    for (uint32_t k = 0; k < M; ++k) {
        uint32_t idx = wpts[k];
        int64_t y = unfold_bounded_hd(uY[k], pY, 0, 255);
        int64_t loCg, hiCg; cg_bounds_hd(y, loCg, hiCg);
        int64_t cg = unfold_bounded_hd(uCg[k], pCg, loCg, hiCg);
        int64_t loCo, hiCo; co_bounds_hd(y - (cg >> 1), loCo, hiCo);
        int64_t co = unfold_bounded_hd(uCo[k], pCo, loCo, hiCo);
        decY[idx] = (int16_t)y; decCg[idx] = (int16_t)cg; decCo[idx] = (int16_t)co;
        decoded[idx] = 1;
        pY = y; pCg = cg; pCo = co;
    }
}

__global__ void k_rgb_nbs_pred_Y(
    const uint64_t* __restrict__ ukeys, uint32_t N, const uint8_t* __restrict__ decoded,
    DevCoarsePtrs cp, bool is_dense, int min_s,
    const uint32_t* __restrict__ wpts, uint32_t M, int shift, int tier,
    const int16_t* __restrict__ decY,
    RgbNb* __restrict__ all_nbs, uint8_t* __restrict__ nb_cnt,
    int16_t* __restrict__ pred, int16_t* __restrict__ meanY, uint8_t* __restrict__ ctx)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    RgbNb* my_nbs = all_nbs + (size_t)k * 16;
    int nc = rgb_find_3d_nbs_hd(c_oct_s3.nb26, ukeys, N, decoded, cp.ck, cp.cr, cp.sz, is_dense, min_s, wpts[k], shift, my_nbs);
    nb_cnt[k] = (uint8_t)nc;
    int64_t pY = 128, mY = 128; uint8_t cY = 0;
    rgb_predict_Y_hd(my_nbs, nc, decY, 128, tier, pY, mY, cY);
    pred[k] = (int16_t)pY; meanY[k] = (int16_t)mY; ctx[k] = cY;
}

__global__ void k_rgb_unfold_Y(
    const uint32_t* wpts, uint32_t M, const uint32_t* u, const int16_t* pred,
    int16_t* decY, int16_t* eY_out)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    int64_t y = unfold_bounded_hd(u[k], pred[k], 0, 255);
    decY[wpts[k]] = (int16_t)y;
    eY_out[k] = (int16_t)(y - pred[k]);
}

__global__ void k_rgb_pred_Cg(
    const uint32_t* wpts, uint32_t M, int tier,
    const RgbNb* all_nbs, const uint8_t* nb_cnt,
    const int16_t* decY, const int16_t* decCg, const int16_t* meanY, const int16_t* eY,
    int16_t* pred, int16_t* meanCg, uint8_t* ctx)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    int64_t pCg = 0, mCg = 0; uint8_t cCg = 0;
    rgb_predict_Cg_hd(all_nbs + (size_t)k * 16, nb_cnt[k], decY, decCg,
                      decY[wpts[k]], meanY[k], eY[k], 0, tier, pCg, mCg, cCg);
    pred[k] = (int16_t)pCg; meanCg[k] = (int16_t)mCg; ctx[k] = cCg;
}

__global__ void k_rgb_unfold_Cg(
    const uint32_t* wpts, uint32_t M, const uint32_t* u, const int16_t* pred,
    const int16_t* decY, int16_t* decCg, int16_t* eCg_out)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    int64_t lo, hi; cg_bounds_hd(decY[wpts[k]], lo, hi);
    int64_t cg = unfold_bounded_hd(u[k], pred[k], lo, hi);
    decCg[wpts[k]] = (int16_t)cg;
    eCg_out[k] = (int16_t)(cg - pred[k]);
}

__global__ void k_rgb_pred_Co(
    const uint32_t* wpts, uint32_t M, int tier,
    const RgbNb* all_nbs, const uint8_t* nb_cnt,
    const int16_t* decY, const int16_t* decCg, const int16_t* decCo,
    const int16_t* meanY, const int16_t* meanCg, const int16_t* eY, const int16_t* eCg,
    int16_t* pred, uint8_t* ctx)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    int64_t pCo = 0; uint8_t cCo = 0;
    rgb_predict_Co_hd(all_nbs + (size_t)k * 16, nb_cnt[k], decY, decCg, decCo,
                      decY[wpts[k]], decCg[wpts[k]], meanY[k], meanCg[k], eY[k], eCg[k],
                      0, tier, pCo, cCo);
    pred[k] = (int16_t)pCo; ctx[k] = cCo;
}

__global__ void k_rgb_unfold_Co(
    const uint32_t* wpts, uint32_t M, const uint32_t* u, const int16_t* pred,
    const int16_t* decY, const int16_t* decCg, int16_t* decCo, uint8_t* decoded)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    uint32_t idx = wpts[k];
    int64_t lo, hi; co_bounds_hd(decY[idx] - (decCg[idx] >> 1), lo, hi);
    decCo[idx] = (int16_t)unfold_bounded_hd(u[k], pred[k], lo, hi);
    decoded[idx] = 1;
}

__global__ void k_rgb_scatter_out(
    const uint32_t* order, const int16_t* decY, const int16_t* decCg, const int16_t* decCo, uint32_t N,
    int64_t* dR, int64_t* dG, int64_t* dB, int64_t* outY)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t oi = order[i];
    int64_t r, g, b;
    ycgco_to_rgb_hd(decY[i], decCg[i], decCo[i], r, g, b);
    dR[oi] = r; dG[oi] = g; dB[oi] = b; outY[oi] = decY[i];
}

inline bool pcc4_rgb_lod_cuda_decode_impl(
    const uint8_t* data, size_t len,
    const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
    std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
    std::vector<int64_t>& outY,
    double* out_kernel_ms = nullptr)
{
    dR.assign(n, 0); dG.assign(n, 0); dB.assign(n, 0); outY.assign(n, 0);
    if (n == 0) return true;
    RgbGpuParsed GP;
    if (!RgbLodGpuPcc4::parse(data, len, GP)) return false;

    static bool const_init = false;
    if (!const_init) {
        cudaMemcpyToSymbol(c_oct_s3, &oct_s3_tables(), sizeof(OctS3Tables));
        cudaMemcpyToSymbol(c_oct_sig, oct_sig_lut().sig, sizeof(uint16_t) * 1025);
        const_init = true;
    }

    RgbWavePlan P = RgbLodGpuPcc4::build_plan(X, Y, Z, n);
    size_t max_M = 1;
    for (const auto& w : P.waves) max_M = std::max(max_M, w.pts.size());

    uint64_t *d_ukeys = nullptr;
    uint32_t *d_order = nullptr, *d_soff = nullptr, *d_state = nullptr, *d_ptr = nullptr;
    uint8_t  *d_rans = nullptr, *d_decoded = nullptr, *d_ctx = nullptr, *d_nb_cnt = nullptr;
    RgbSymTable32 *d_tbls = nullptr;
    int16_t  *d_decY = nullptr, *d_decCg = nullptr, *d_decCo = nullptr;
    int16_t  *d_pred = nullptr, *d_meanY = nullptr, *d_meanCg = nullptr, *d_eY = nullptr, *d_eCg = nullptr;
    uint32_t *d_wpts = nullptr, *d_u = nullptr, *d_u1 = nullptr, *d_u2 = nullptr;
    RgbNb    *d_nbs = nullptr;
    int64_t  *d_R = nullptr, *d_G = nullptr, *d_B = nullptr, *d_Yout = nullptr;

    DevCoarsePtrs cp{};
    uint64_t* d_ck[RGB_N_SC]{};
    uint32_t* d_cr[RGB_N_SC]{};
    for (int s = 0; s < RGB_N_SC; ++s) {
        cp.sz[s] = (uint32_t)P.c_keys[s].size();
        if (cp.sz[s] > 0) {
            cudaMalloc(&d_ck[s], sizeof(uint64_t) * cp.sz[s]);
            cudaMalloc(&d_cr[s], sizeof(uint32_t) * cp.sz[s]);
            cudaMemcpy(d_ck[s], P.c_keys[s].data(), sizeof(uint64_t) * cp.sz[s], cudaMemcpyHostToDevice);
            cudaMemcpy(d_cr[s], P.c_rep[s].data(),  sizeof(uint32_t) * cp.sz[s], cudaMemcpyHostToDevice);
        }
        cp.ck[s] = d_ck[s]; cp.cr[s] = d_cr[s];
    }

    cudaMalloc(&d_ukeys, sizeof(uint64_t) * n);
    cudaMalloc(&d_order, sizeof(uint32_t) * n);
    cudaMalloc(&d_soff, sizeof(uint32_t) * (RGB_SR_S + 1));
    cudaMalloc(&d_state, sizeof(uint32_t) * RGB_SR_S);
    cudaMalloc(&d_ptr, sizeof(uint32_t) * RGB_SR_S);
    cudaMalloc(&d_rans, std::max<size_t>(1, GP.rans_len));
    cudaMalloc(&d_tbls, sizeof(RgbSymTable32) * 3);
    cudaMalloc(&d_decoded, n);
    cudaMalloc(&d_decY, sizeof(int16_t) * n);
    cudaMalloc(&d_decCg, sizeof(int16_t) * n);
    cudaMalloc(&d_decCo, sizeof(int16_t) * n);
    cudaMalloc(&d_wpts, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_u, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_u1, sizeof(uint32_t) * std::max<size_t>(1, P.waves[0].pts.size()));
    cudaMalloc(&d_u2, sizeof(uint32_t) * std::max<size_t>(1, P.waves[0].pts.size()));
    cudaMalloc(&d_ctx, max_M);
    cudaMalloc(&d_nb_cnt, max_M);
    cudaMalloc(&d_pred, sizeof(int16_t) * max_M);
    cudaMalloc(&d_meanY, sizeof(int16_t) * max_M);
    cudaMalloc(&d_meanCg, sizeof(int16_t) * max_M);
    cudaMalloc(&d_eY, sizeof(int16_t) * max_M);
    cudaMalloc(&d_eCg, sizeof(int16_t) * max_M);
    cudaMalloc(&d_nbs, sizeof(RgbNb) * max_M * 16);
    cudaMalloc(&d_R, sizeof(int64_t) * n);
    cudaMalloc(&d_G, sizeof(int64_t) * n);
    cudaMalloc(&d_B, sizeof(int64_t) * n);
    cudaMalloc(&d_Yout, sizeof(int64_t) * n);

    cudaMemcpy(d_ukeys, P.ukeys.data(), sizeof(uint64_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_order, P.order.data(), sizeof(uint32_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_soff, GP.stream_off, sizeof(uint32_t) * (RGB_SR_S + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rans, GP.rans_bytes, GP.rans_len, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tbls, GP.tbls, sizeof(RgbSymTable32) * 3, cudaMemcpyHostToDevice);
    cudaMemset(d_decoded, 0, n);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (out_kernel_ms) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    k_oct_brans_init<<<1, RGB_SR_S>>>(d_rans, d_soff, d_state, d_ptr);

    for (size_t wi = 0; wi < P.waves.size(); ++wi) {
        const auto& W = P.waves[wi];
        uint32_t M = (uint32_t)W.pts.size();
        cudaMemcpy(d_wpts, W.pts.data(), sizeof(uint32_t) * M, cudaMemcpyHostToDevice);
        if (wi == 0) {
            cudaMemset(d_ctx, 6, M);
            k_rgb_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 0, d_ctx, M, d_u);
            cudaMemset(d_ctx, 12, M);
            k_rgb_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 1, d_ctx, M, d_u1);
            k_rgb_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 2, d_ctx, M, d_u2);
            k_rgb_wave0_unfold<<<1, 1>>>(d_wpts, M, d_u, d_u1, d_u2, d_decY, d_decCg, d_decCo, d_decoded);
        } else {
            uint32_t blk = (M + 255u) / 256u;
            k_rgb_nbs_pred_Y<<<blk, 256>>>(d_ukeys, (uint32_t)n, d_decoded, cp, P.is_dense, P.min_s,
                                           d_wpts, M, W.shift, W.tier, d_decY, d_nbs, d_nb_cnt, d_pred, d_meanY, d_ctx);
            k_rgb_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 0, d_ctx, M, d_u);
            k_rgb_unfold_Y<<<blk, 256>>>(d_wpts, M, d_u, d_pred, d_decY, d_eY);

            k_rgb_pred_Cg<<<blk, 256>>>(d_wpts, M, W.tier, d_nbs, d_nb_cnt, d_decY, d_decCg, d_meanY, d_eY, d_pred, d_meanCg, d_ctx);
            k_rgb_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 1, d_ctx, M, d_u);
            k_rgb_unfold_Cg<<<blk, 256>>>(d_wpts, M, d_u, d_pred, d_decY, d_decCg, d_eCg);

            k_rgb_pred_Co<<<blk, 256>>>(d_wpts, M, W.tier, d_nbs, d_nb_cnt, d_decY, d_decCg, d_decCo, d_meanY, d_meanCg, d_eY, d_eCg, d_pred, d_ctx);
            k_rgb_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 2, d_ctx, M, d_u);
            k_rgb_unfold_Co<<<blk, 256>>>(d_wpts, M, d_u, d_pred, d_decY, d_decCg, d_decCo, d_decoded);
        }
    }
    k_rgb_scatter_out<<<((uint32_t)n + 255u) / 256u, 256>>>(d_order, d_decY, d_decCg, d_decCo, (uint32_t)n, d_R, d_G, d_B, d_Yout);

    if (out_kernel_ms) {
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        *out_kernel_ms = (double)ms;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    cudaMemcpy(dR.data(), d_R, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(dG.data(), d_G, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(dB.data(), d_B, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(outY.data(), d_Yout, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);

    for (int s = 0; s < RGB_N_SC; ++s) { if (d_ck[s]) cudaFree(d_ck[s]); if (d_cr[s]) cudaFree(d_cr[s]); }
    cudaFree(d_ukeys); cudaFree(d_order); cudaFree(d_soff); cudaFree(d_state); cudaFree(d_ptr);
    cudaFree(d_rans); cudaFree(d_tbls); cudaFree(d_decoded); cudaFree(d_decY); cudaFree(d_decCg); cudaFree(d_decCo);
    cudaFree(d_wpts); cudaFree(d_u); cudaFree(d_u1); cudaFree(d_u2); cudaFree(d_ctx); cudaFree(d_nb_cnt);
    cudaFree(d_pred); cudaFree(d_meanY); cudaFree(d_meanCg); cudaFree(d_eY); cudaFree(d_eCg); cudaFree(d_nbs);
    cudaFree(d_R); cudaFree(d_G); cudaFree(d_B); cudaFree(d_Yout);
    return true;
}

// ============================================================================
// PART 3: RgbLodGpuPcc7 CUDA Kernels (3D-LZ Cap-6 + ARMA + Joint-Coons + Ridge)
// ============================================================================
__constant__ P7WaveWeights c_p7_ww;

__global__ void k_p7_srans64_step(
    const uint8_t* __restrict__ rans_bytes, uint32_t* __restrict__ state, uint32_t* __restrict__ ptr,
    const P7SymTable64* __restrict__ tbl, const uint8_t* __restrict__ ctx, uint32_t cnt, uint32_t* __restrict__ out_u)
{
    uint32_t s = threadIdx.x; if (s >= RGB_SR_S || s >= cnt) return;
    uint32_t x = state[s], p = ptr[s];
    uint32_t k_max = (cnt - 1u - s) / RGB_SR_S;
    for (uint32_t k = 0; k <= k_max; ++k) {
        uint32_t idx = k * RGB_SR_S + s;
        uint8_t c = ctx[idx];
        uint32_t slot = x & RGB_SR_MASK;
        uint8_t sy = tbl->sym_lut[c][slot];
        uint32_t freq = tbl->freq[c][sy], start = tbl->cdf[c][sy];
        x = freq * (x >> RGB_SR_BITS) + (slot - start);
        while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
        uint8_t nb = utok_nbits_hd(sy); uint16_t ex = 0;
        if (nb > 0) {
            uint32_t sl2 = x & RGB_SR_MASK;
            ex = (uint16_t)(sl2 >> (RGB_SR_BITS - nb));
            uint32_t f2 = 1u << (RGB_SR_BITS - nb), st2 = (uint32_t)ex << (RGB_SR_BITS - nb);
            x = f2 * (x >> RGB_SR_BITS) + (sl2 - st2);
            while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
        }
        out_u[idx] = dec_utok_hd(sy, ex);
    }
    state[s] = x; ptr[s] = p;
}

__global__ void k_p7_copy_srans_step(
    const uint8_t* __restrict__ rans_bytes, uint32_t* __restrict__ state, uint32_t* __restrict__ ptr,
    const P7CopyTable32* __restrict__ tbl, const uint8_t* __restrict__ ctx, uint32_t cnt, uint8_t* __restrict__ out_sym)
{
    uint32_t s = threadIdx.x; if (s >= RGB_SR_S || s >= cnt) return;
    uint32_t x = state[s], p = ptr[s];
    uint32_t k_max = (cnt - 1u - s) / RGB_SR_S;
    for (uint32_t k = 0; k <= k_max; ++k) {
        uint32_t idx = k * RGB_SR_S + s;
        uint8_t c = ctx[idx];
        uint32_t slot = x & RGB_SR_MASK;
        uint8_t sy = tbl->sym_lut[c][slot];
        uint32_t freq = tbl->freq[c][sy], start = tbl->cdf[c][sy];
        x = freq * (x >> RGB_SR_BITS) + (slot - start);
        while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)rans_bytes[p++]; }
        out_sym[idx] = sy;
    }
    state[s] = x; ptr[s] = p;
}

__global__ void k_p7_wave0_unfold(
    const uint32_t* wpts, uint32_t M, const uint32_t* uY, const uint32_t* uCg, const uint32_t* uCo,
    int16_t* decY, int16_t* decCg, int16_t* decCo, int16_t* seY, int16_t* seCg, int16_t* seCo, uint8_t* decoded)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int64_t pY = 128, pCg = 0, pCo = 0;
    for (uint32_t k = 0; k < M; ++k) {
        uint32_t idx = wpts[k];
        int64_t y = unfold_bounded_hd(uY[k], pY, 0, 255);
        int64_t loCg, hiCg; cg_bounds_hd(y, loCg, hiCg);
        int64_t cg = unfold_bounded_hd(uCg[k], pCg, loCg, hiCg);
        int64_t loCo, hiCo; co_bounds_hd(y - (cg >> 1), loCo, hiCo);
        int64_t co = unfold_bounded_hd(uCo[k], pCo, loCo, hiCo);
        decY[idx] = (int16_t)y; decCg[idx] = (int16_t)cg; decCo[idx] = (int16_t)co;
        seY[idx]  = (int16_t)i64_clamp(y - pY, -128, 128);
        seCg[idx] = (int16_t)i64_clamp(cg - pCg, -128, 128);
        seCo[idx] = (int16_t)i64_clamp(co - pCo, -128, 128);
        decoded[idx] = 1; pY = y; pCg = cg; pCo = co;
    }
}

__global__ void k_p7_find_nbs_and_copy(
    const uint64_t* ukeys, uint32_t N, const uint8_t* decoded, DevCoarsePtrs cp, bool is_dense, int min_s,
    const uint32_t* wpts, uint32_t M, int shift, int tier, bool use_3dlz,
    const int16_t* decY, const int16_t* decCg, const int16_t* decCo,
    P7NbExt* all_nbs, P7CopyCands* all_cc, uint8_t* cp_ctx)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= M) return;
    p7_find_nbs_hd(c_oct_s3.nb26, ukeys, N, decoded, cp.ck, cp.cr, cp.sz, decY, decCg, decCo,
                   is_dense, min_s, wpts[k], shift, tier, all_nbs[k]);
    if (use_3dlz) {
        p7_build_copy_cands_hd(all_nbs[k], decY, decCg, decCo, tier, all_cc[k]);
        cp_ctx[k] = all_cc[k].ctx;
    }
}

__global__ void k_p7_apply_copy_and_flag_miss(
    const uint32_t* wpts, uint32_t M, const uint8_t* cp_sym, const P7CopyCands* all_cc,
    int16_t* decY, int16_t* decCg, int16_t* decCo, int16_t* seY, int16_t* seCg, int16_t* seCo,
    uint8_t* decoded, uint32_t* miss_flags)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= M) return;
    uint8_t sy = cp_sym[k];
    if (sy > 0) {
        uint32_t idx = wpts[k];
        int slot = (int)sy - 1;
        decY[idx] = all_cc[k].y[slot]; decCg[idx] = all_cc[k].cg[slot]; decCo[idx] = all_cc[k].co[slot];
        seY[idx] = 0; seCg[idx] = 0; seCo[idx] = 0;
        decoded[idx] = 1;
        miss_flags[k] = 0u;
    } else {
        miss_flags[k] = 1u;
    }
}

__global__ void k_p7_gather_miss(const uint32_t* flags, const uint32_t* off, uint32_t M, uint32_t* miss_k) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < M && flags[k]) miss_k[off[k]] = k;
}

__global__ void k_p7_pred_Y(
    const uint32_t* wpts, const uint32_t* miss_k, uint32_t n_act, bool use_miss, int tier,
    const P7NbExt* all_nbs, const int16_t* decY, const int16_t* seY,
    int16_t* pred, int16_t* meanY, uint8_t* ctx)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n_act) return;
    uint32_t k = use_miss ? miss_k[a] : a;
    (void)wpts;
    int64_t bq = 0, pq[P7_NW], mY = 128; uint8_t cY = 0;
    p7_feats_Y_hd(all_nbs[k], decY, seY, tier, bq, pq, mY, cY);
    pred[a] = (int16_t)i64_clamp(blend7_q4_hd(bq, pq, c_p7_ww.wY), 0, 255);
    meanY[a] = (int16_t)mY; ctx[a] = cY;
}

__global__ void k_p7_unfold_Y(
    const uint32_t* wpts, const uint32_t* miss_k, uint32_t n_act, bool use_miss,
    const uint32_t* u, const int16_t* pred, int16_t* decY, int16_t* seY, int16_t* eY_out)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n_act) return;
    uint32_t idx = wpts[use_miss ? miss_k[a] : a];
    int64_t y = unfold_bounded_hd(u[a], pred[a], 0, 255);
    int64_t e = y - pred[a];
    decY[idx] = (int16_t)y; seY[idx] = (int16_t)i64_clamp(e, -128, 128); eY_out[a] = (int16_t)e;
}

__global__ void k_p7_pred_Cg(
    const uint32_t* wpts, const uint32_t* miss_k, uint32_t n_act, bool use_miss, int tier,
    const P7NbExt* all_nbs, const int16_t* decY, const int16_t* decCg, const int16_t* seCg,
    const int16_t* meanY, const int16_t* eY, int16_t* pred, int16_t* meanCg, uint8_t* ctx)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n_act) return;
    uint32_t k = use_miss ? miss_k[a] : a;
    uint32_t idx = wpts[k];
    int64_t bq = 0, pq[P7_NW], mCg = 0; uint8_t cCg = 0;
    p7_feats_Cg_hd(all_nbs[k], decY, decCg, seCg, decY[idx], meanY[a], eY[a], tier, bq, pq, mCg, cCg);
    int64_t lo, hi; cg_bounds_hd(decY[idx], lo, hi);
    pred[a] = (int16_t)i64_clamp(blend7_q4_hd(bq, pq, c_p7_ww.wCg), lo, hi);
    meanCg[a] = (int16_t)mCg; ctx[a] = cCg;
}

__global__ void k_p7_unfold_Cg(
    const uint32_t* wpts, const uint32_t* miss_k, uint32_t n_act, bool use_miss,
    const uint32_t* u, const int16_t* pred, const int16_t* decY, int16_t* decCg, int16_t* seCg, int16_t* eCg_out)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n_act) return;
    uint32_t idx = wpts[use_miss ? miss_k[a] : a];
    int64_t lo, hi; cg_bounds_hd(decY[idx], lo, hi);
    int64_t cg = unfold_bounded_hd(u[a], pred[a], lo, hi);
    int64_t e = cg - pred[a];
    decCg[idx] = (int16_t)cg; seCg[idx] = (int16_t)i64_clamp(e, -128, 128); eCg_out[a] = (int16_t)e;
}

__global__ void k_p7_pred_Co(
    const uint32_t* wpts, const uint32_t* miss_k, uint32_t n_act, bool use_miss, int tier,
    const P7NbExt* all_nbs, const int16_t* decY, const int16_t* decCg, const int16_t* decCo, const int16_t* seCo,
    const int16_t* meanY, const int16_t* meanCg, const int16_t* eY, const int16_t* eCg,
    int16_t* pred, uint8_t* ctx)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n_act) return;
    uint32_t k = use_miss ? miss_k[a] : a;
    uint32_t idx = wpts[k];
    int64_t bq = 0, pq[P7_NW]; uint8_t cCo = 0;
    p7_feats_Co_hd(all_nbs[k], decY, decCg, decCo, seCo, decY[idx], decCg[idx], meanY[a], meanCg[a], eY[a], eCg[a], tier, bq, pq, cCo);
    int64_t lo, hi; co_bounds_hd(decY[idx] - (decCg[idx] >> 1), lo, hi);
    pred[a] = (int16_t)i64_clamp(blend7_q4_hd(bq, pq, c_p7_ww.wCo), lo, hi);
    ctx[a] = cCo;
}

__global__ void k_p7_unfold_Co(
    const uint32_t* wpts, const uint32_t* miss_k, uint32_t n_act, bool use_miss,
    const uint32_t* u, const int16_t* pred, const int16_t* decY, const int16_t* decCg,
    int16_t* decCo, int16_t* seCo, uint8_t* decoded)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n_act) return;
    uint32_t idx = wpts[use_miss ? miss_k[a] : a];
    int64_t lo, hi; co_bounds_hd(decY[idx] - (decCg[idx] >> 1), lo, hi);
    int64_t co = unfold_bounded_hd(u[a], pred[a], lo, hi);
    decCo[idx] = (int16_t)co;
    seCo[idx] = (int16_t)i64_clamp(co - pred[a], -128, 128);
    decoded[idx] = 1;
}

inline bool pcc7_rgb_lod_cuda_decode_impl(
    const uint8_t* data, size_t len,
    const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
    std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
    std::vector<int64_t>& outY,
    double* out_kernel_ms = nullptr)
{
    dR.assign(n, 0); dG.assign(n, 0); dB.assign(n, 0); outY.assign(n, 0);
    if (n == 0) return true;
    RgbGpuP7Parsed GP;
    if (!RgbLodGpuPcc7::parse(data, len, GP)) return false;

    static bool const_init = false;
    if (!const_init) {
        cudaMemcpyToSymbol(c_oct_s3, &oct_s3_tables(), sizeof(OctS3Tables));
        cudaMemcpyToSymbol(c_oct_sig, oct_sig_lut().sig, sizeof(uint16_t) * 1025);
        const_init = true;
    }

    RgbWavePlan P = RgbLodGpuPcc4::build_plan(X, Y, Z, n);
    if (P.waves.size() != GP.ww.size()) return false;
    size_t max_M = 1;
    for (const auto& w : P.waves) max_M = std::max(max_M, w.pts.size());

    DevCoarsePtrs cp{};
    uint64_t* d_ck[RGB_N_SC]{};
    uint32_t* d_cr[RGB_N_SC]{};
    for (int s = 0; s < RGB_N_SC; ++s) {
        cp.sz[s] = (uint32_t)P.c_keys[s].size();
        if (cp.sz[s] > 0) {
            cudaMalloc(&d_ck[s], sizeof(uint64_t) * cp.sz[s]);
            cudaMalloc(&d_cr[s], sizeof(uint32_t) * cp.sz[s]);
            cudaMemcpy(d_ck[s], P.c_keys[s].data(), sizeof(uint64_t) * cp.sz[s], cudaMemcpyHostToDevice);
            cudaMemcpy(d_cr[s], P.c_rep[s].data(),  sizeof(uint32_t) * cp.sz[s], cudaMemcpyHostToDevice);
        }
        cp.ck[s] = d_ck[s]; cp.cr[s] = d_cr[s];
    }

    uint64_t *d_ukeys = nullptr;
    uint32_t *d_order = nullptr, *d_soff = nullptr, *d_state = nullptr, *d_ptr = nullptr;
    uint32_t *d_wpts = nullptr, *d_u = nullptr, *d_u1 = nullptr, *d_u2 = nullptr;
    uint32_t *d_mflags = nullptr, *d_moff = nullptr, *d_mk = nullptr;
    uint8_t  *d_rans = nullptr, *d_dec = nullptr, *d_ctx = nullptr, *d_cpsym = nullptr;
    int16_t  *d_dY = nullptr, *d_dCg = nullptr, *d_dCo = nullptr;
    int16_t  *d_seY = nullptr, *d_seCg = nullptr, *d_seCo = nullptr;
    int16_t  *d_pred = nullptr, *d_mY = nullptr, *d_mCg = nullptr, *d_eY = nullptr, *d_eCg = nullptr;
    P7NbExt  *d_nbs = nullptr;
    P7CopyCands *d_cc = nullptr;
    P7SymTable64 *d_tbls = nullptr;
    P7CopyTable32 *d_cptbl = nullptr;
    int64_t  *d_R = nullptr, *d_G = nullptr, *d_B = nullptr, *d_Yout = nullptr;
    void* d_cub = nullptr; size_t cub_sz = 0;

    cudaMalloc(&d_ukeys, sizeof(uint64_t) * n);
    cudaMalloc(&d_order, sizeof(uint32_t) * n);
    cudaMalloc(&d_soff, sizeof(uint32_t) * (RGB_SR_S + 1));
    cudaMalloc(&d_state, sizeof(uint32_t) * RGB_SR_S);
    cudaMalloc(&d_ptr, sizeof(uint32_t) * RGB_SR_S);
    cudaMalloc(&d_rans, std::max<size_t>(1, GP.rans_len));
    cudaMalloc(&d_tbls, sizeof(P7SymTable64) * 3);
    cudaMalloc(&d_cptbl, sizeof(P7CopyTable32));
    cudaMalloc(&d_dec, n);
    cudaMalloc(&d_dY, sizeof(int16_t) * n);
    cudaMalloc(&d_dCg, sizeof(int16_t) * n);
    cudaMalloc(&d_dCo, sizeof(int16_t) * n);
    cudaMalloc(&d_seY, sizeof(int16_t) * n);
    cudaMalloc(&d_seCg, sizeof(int16_t) * n);
    cudaMalloc(&d_seCo, sizeof(int16_t) * n);
    cudaMalloc(&d_wpts, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_u, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_u1, sizeof(uint32_t) * std::max<size_t>(1, P.waves[0].pts.size()));
    cudaMalloc(&d_u2, sizeof(uint32_t) * std::max<size_t>(1, P.waves[0].pts.size()));
    cudaMalloc(&d_ctx, max_M);
    cudaMalloc(&d_cpsym, max_M);
    cudaMalloc(&d_mflags, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_moff, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_mk, sizeof(uint32_t) * max_M);
    cudaMalloc(&d_pred, sizeof(int16_t) * max_M);
    cudaMalloc(&d_mY, sizeof(int16_t) * max_M);
    cudaMalloc(&d_mCg, sizeof(int16_t) * max_M);
    cudaMalloc(&d_eY, sizeof(int16_t) * max_M);
    cudaMalloc(&d_eCg, sizeof(int16_t) * max_M);
    cudaMalloc(&d_nbs, sizeof(P7NbExt) * max_M);
    cudaMalloc(&d_cc, sizeof(P7CopyCands) * (GP.use_3dlz ? max_M : 1));
    cudaMalloc(&d_R, sizeof(int64_t) * n);
    cudaMalloc(&d_G, sizeof(int64_t) * n);
    cudaMalloc(&d_B, sizeof(int64_t) * n);
    cudaMalloc(&d_Yout, sizeof(int64_t) * n);
    cub::DeviceScan::ExclusiveSum(nullptr, cub_sz, d_mflags, d_moff, (int)max_M);
    cudaMalloc(&d_cub, std::max<size_t>(1, cub_sz));

    cudaMemcpy(d_ukeys, P.ukeys.data(), sizeof(uint64_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_order, P.order.data(), sizeof(uint32_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_soff, GP.stream_off, sizeof(uint32_t) * (RGB_SR_S + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rans, GP.rans_bytes, GP.rans_len, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tbls, GP.tbls, sizeof(P7SymTable64) * 3, cudaMemcpyHostToDevice);
    if (GP.use_3dlz) cudaMemcpy(d_cptbl, &GP.cptbl, sizeof(P7CopyTable32), cudaMemcpyHostToDevice);
    cudaMemset(d_dec, 0, n);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (out_kernel_ms) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    k_oct_brans_init<<<1, RGB_SR_S>>>(d_rans, d_soff, d_state, d_ptr);

    for (size_t wi = 0; wi < P.waves.size(); ++wi) {
        const auto& W = P.waves[wi];
        uint32_t M = (uint32_t)W.pts.size();
        cudaMemcpy(d_wpts, W.pts.data(), sizeof(uint32_t) * M, cudaMemcpyHostToDevice);
        if (wi == 0) {
            cudaMemset(d_ctx, 12, M);
            k_p7_srans64_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 0, d_ctx, M, d_u);
            k_p7_srans64_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 1, d_ctx, M, d_u1);
            k_p7_srans64_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 2, d_ctx, M, d_u2);
            k_p7_wave0_unfold<<<1, 1>>>(d_wpts, M, d_u, d_u1, d_u2, d_dY, d_dCg, d_dCo, d_seY, d_seCg, d_seCo, d_dec);
        } else {
            cudaMemcpyToSymbol(c_p7_ww, &GP.ww[wi], sizeof(P7WaveWeights));
            uint32_t blk = (M + 255u) / 256u;
            k_p7_find_nbs_and_copy<<<blk, 256>>>(d_ukeys, (uint32_t)n, d_dec, cp, P.is_dense, P.min_s,
                                                 d_wpts, M, W.shift, W.tier, GP.use_3dlz, d_dY, d_dCg, d_dCo,
                                                 d_nbs, d_cc, d_ctx);
            uint32_t n_act = M;
            if (GP.use_3dlz) {
                k_p7_copy_srans_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_cptbl, d_ctx, M, d_cpsym);
                k_p7_apply_copy_and_flag_miss<<<blk, 256>>>(d_wpts, M, d_cpsym, d_cc, d_dY, d_dCg, d_dCo,
                                                            d_seY, d_seCg, d_seCo, d_dec, d_mflags);
                cub::DeviceScan::ExclusiveSum(d_cub, cub_sz, d_mflags, d_moff, (int)M);
                uint32_t lf = 0, lo = 0;
                cudaMemcpy(&lf, d_mflags + (M - 1), 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&lo, d_moff + (M - 1), 4, cudaMemcpyDeviceToHost);
                n_act = lf + lo;
                if (n_act > 0) k_p7_gather_miss<<<blk, 256>>>(d_mflags, d_moff, M, d_mk);
            }
            if (n_act > 0) {
                uint32_t ablk = (n_act + 255u) / 256u;
                k_p7_pred_Y<<<ablk, 256>>>(d_wpts, d_mk, n_act, GP.use_3dlz, W.tier, d_nbs, d_dY, d_seY, d_pred, d_mY, d_ctx);
                k_p7_srans64_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 0, d_ctx, n_act, d_u);
                k_p7_unfold_Y<<<ablk, 256>>>(d_wpts, d_mk, n_act, GP.use_3dlz, d_u, d_pred, d_dY, d_seY, d_eY);

                k_p7_pred_Cg<<<ablk, 256>>>(d_wpts, d_mk, n_act, GP.use_3dlz, W.tier, d_nbs, d_dY, d_dCg, d_seCg, d_mY, d_eY, d_pred, d_mCg, d_ctx);
                k_p7_srans64_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 1, d_ctx, n_act, d_u);
                k_p7_unfold_Cg<<<ablk, 256>>>(d_wpts, d_mk, n_act, GP.use_3dlz, d_u, d_pred, d_dY, d_dCg, d_seCg, d_eCg);

                k_p7_pred_Co<<<ablk, 256>>>(d_wpts, d_mk, n_act, GP.use_3dlz, W.tier, d_nbs, d_dY, d_dCg, d_dCo, d_seCo, d_mY, d_mCg, d_eY, d_eCg, d_pred, d_ctx);
                k_p7_srans64_step<<<1, RGB_SR_S>>>(d_rans, d_state, d_ptr, d_tbls + 2, d_ctx, n_act, d_u);
                k_p7_unfold_Co<<<ablk, 256>>>(d_wpts, d_mk, n_act, GP.use_3dlz, d_u, d_pred, d_dY, d_dCg, d_dCo, d_seCo, d_dec);
            }
        }
    }
    k_rgb_scatter_out<<<((uint32_t)n + 255u) / 256u, 256>>>(d_order, d_dY, d_dCg, d_dCo, (uint32_t)n, d_R, d_G, d_B, d_Yout);

    if (out_kernel_ms) {
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        *out_kernel_ms = (double)ms;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    cudaMemcpy(dR.data(), d_R, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(dG.data(), d_G, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(dB.data(), d_B, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(outY.data(), d_Yout, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);

    for (int s = 0; s < RGB_N_SC; ++s) { if (d_ck[s]) cudaFree(d_ck[s]); if (d_cr[s]) cudaFree(d_cr[s]); }
    cudaFree(d_ukeys); cudaFree(d_order); cudaFree(d_soff); cudaFree(d_state); cudaFree(d_ptr);
    cudaFree(d_rans); cudaFree(d_tbls); cudaFree(d_cptbl);
    cudaFree(d_dec); cudaFree(d_dY); cudaFree(d_dCg); cudaFree(d_dCo);
    cudaFree(d_seY); cudaFree(d_seCg); cudaFree(d_seCo);
    cudaFree(d_wpts); cudaFree(d_u); cudaFree(d_u1); cudaFree(d_u2);
    cudaFree(d_ctx); cudaFree(d_cpsym); cudaFree(d_mflags); cudaFree(d_moff); cudaFree(d_mk);
    cudaFree(d_pred); cudaFree(d_mY); cudaFree(d_mCg); cudaFree(d_eY); cudaFree(d_eCg);
    cudaFree(d_nbs); cudaFree(d_cc);
    cudaFree(d_R); cudaFree(d_G); cudaFree(d_B); cudaFree(d_Yout); cudaFree(d_cub);
    return true;
}

} // namespace pcc4_gpu

#include "gpu_pcc4_cuda_enc.cuh"
