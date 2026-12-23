// PCC4-SensorLattice-GPU CUDA Decoder Kernel (2-Wave Checkerboard 128-Stream 11-Bit rANS)
// Bit-for-bit identical to pcc3::slgpu::SensorLatticeGpuCodec::decode_cpu (ZERO libm!).
#pragma once
#include "pcc3/geom_sensor_lattice.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace pcc3_gpu {

struct SlGpuRingMeta {
    int32_t cos_t_q30, sin_t_q30, c_b_q16, h_b_q16, d0_b_q16;
    int32_t cos_off, sin_off, off_s;
    int64_t ratio_U_q24, ratio_D_q24, alpha_q10;
    int32_t has_D;
};

struct SlGpuSegMeta {
    uint32_t ring_b, start_pos, len, stream_off, stream_len;
    int32_t  m0, k0;
};

__device__ __forceinline__ int sl_d_ilog2_abs(int64_t v) {
    uint64_t a = (v < 0) ? (uint64_t)(-(v + 1)) + 1ull : (uint64_t)v;
    return a ? (64 - __clzll((long long)a)) : 0;
}
__device__ __forceinline__ int64_t sl_d_bit_cost_q8(int64_t v) {
    uint64_t a = (v < 0) ? (uint64_t)(-(v + 1)) + 1ull : (uint64_t)v;
    if (a == 0) return 0;
    int k = 63 - __clzll((long long)a);
    int top4 = (k >= 4) ? (int)((a >> (k - 4)) & 15u) : (int)((a << (4 - k)) & 15u);
    return ((int64_t)(k + 1) << 8) + ((int64_t)top4 << 4);
}
__device__ __forceinline__ int64_t sl_d_lookup_even_R(const int64_t* arrR, uint32_t NT, int32_t ws) {
    int64_t r0 = arrR[ws];
    if (r0 > 0) return r0;
    for (int d = 1; d <= 3; ++d) {
        int32_t sl = ws - d; if (sl < 0) sl += (int32_t)NT;
        if (arrR[sl] > 0) return arrR[sl];
        int32_t sr = ws + d; if (sr >= (int32_t)NT) sr -= (int32_t)NT;
        if (arrR[sr] > 0) return arrR[sr];
    }
    return -1;
}
__device__ __forceinline__ int64_t sl_d_round_and_bin(int64_t v_q16, int& fbin) {
    int64_t r = (v_q16 + 32768LL) >> 16;
    int64_t frac = v_q16 - (r << 16);
    fbin = (int)((frac + 32768LL) >> 12);
    if (fbin < 0) fbin = 0; else if (fbin > 15) fbin = 15;
    return r;
}

__global__ inline void pcc4_sl_wave_kernel(
    int wave, uint32_t n_segs, uint32_t NT, int32_t QR, int32_t dir,
    const SlGpuRingMeta* __restrict__ rings,
    const SlGpuSegMeta*  __restrict__ segs,
    const int32_t*       __restrict__ cos_tab,
    const int32_t*       __restrict__ sin_tab,
    const uint8_t*       __restrict__ streams,
    const uint16_t*      __restrict__ az_freq,
    const uint16_t*      __restrict__ az_cum,
    const uint8_t*       __restrict__ az_lut,
    const uint16_t*      __restrict__ rng_freq,
    const uint16_t*      __restrict__ rng_cum,
    const uint8_t*       __restrict__ rng_lut,
    const uint16_t*      __restrict__ snap_freq,
    const uint16_t*      __restrict__ snap_cum,
    const uint8_t*       __restrict__ snap_lut,
    int64_t*             __restrict__ even_R,
    int64_t*             __restrict__ Xout,
    int64_t*             __restrict__ Yout,
    int64_t*             __restrict__ Zout)
{
    uint32_t si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_segs) return;
    const SlGpuSegMeta sm = segs[si];
    uint32_t b = sm.ring_b;
    const SlGpuRingMeta rh = rings[b];
    const int64_t* rowU = (wave == 1) ? &even_R[((b - 1) / 2) * NT] : nullptr;
    const int64_t* rowD = (wave == 1 && rh.has_D) ? &even_R[((b + 1) / 2) * NT] : nullptr;
    int64_t* rowCur = (wave == 0) ? &even_R[(b / 2) * NT] : nullptr;

    const uint8_t* ptr = streams + sm.stream_off;
    const uint8_t* end = ptr + sm.stream_len;
    uint32_t state = ((uint32_t)ptr[0] << 24) | ((uint32_t)ptr[1] << 16)
                   | ((uint32_t)ptr[2] << 8)  | (uint32_t)ptr[3];
    ptr += 4;

    auto dec_sym = [&](const uint16_t* f, const uint16_t* c, const uint8_t* lut) -> uint8_t {
        uint32_t slot = state & 2047u;
        uint8_t sym = __ldg(lut + slot);
        state = (uint32_t)__ldg(f + sym) * (state >> 11) + slot - (uint32_t)__ldg(c + sym);
        while (state < (1u << 23) && ptr < end) { state = (state << 8) | *ptr++; }
        return sym;
    };
    auto dec_raw = [&](int nb) -> uint32_t {
        uint32_t v = state & ((1u << nb) - 1u);
        state >>= nb;
        while (state < (1u << 23) && ptr < end) { state = (state << 8) | *ptr++; }
        return v;
    };

    int32_t cur_m = sm.m0, cur_k = sm.k0, prev_k = sm.k0;
    int run_twos = 0, lk = 4;
    int32_t loc_ema[6] = {1600, 1600, 1600, 1500, 1500, 1350};

    for (uint32_t idx = 0; idx < sm.len; ++idx) {
        uint32_t pos = sm.start_pos + idx;
        if (idx > 0) {
            int actx = (run_twos <= 4) ? run_twos : 5;
            uint8_t asym = dec_sym(az_freq + actx * 8, az_cum + actx * 9, az_lut + actx * 2048);
            int32_t dm_v = 2;
            if (asym == 0) dm_v = 2;
            else if (asym == 1) dm_v = 1;
            else if (asym <= 6) dm_v = asym + 1;
            else {
                uint32_t lo = dec_raw(8), hi = dec_raw(8);
                uint32_t zz = lo | (hi << 8);
                dm_v = (int32_t)((zz >> 1) ^ (uint32_t)(-(int32_t)(zz & 1u)));
            }
            cur_m += dm_v * dir;
            run_twos = (dm_v == 2) ? (run_twos < 15 ? run_twos + 1 : 15) : 0;

            int32_t ws = (cur_m + rh.off_s) % (int32_t)NT; if (ws < 0) ws += (int32_t)NT;
            int64_t rU = rowU ? sl_d_lookup_even_R(rowU, NT, ws) : -1;
            int64_t rD = rowD ? sl_d_lookup_even_R(rowD, NT, ws) : -1;

            int32_t dk1 = cur_k - prev_k;
            int32_t adk1 = (dk1 < 0) ? -dk1 : dk1;
            int32_t cands[6]; bool av[6];
            cands[0] = cur_k; av[0] = true;
            cands[1] = cur_k + (dk1 >> 1); av[1] = true;
            cands[2] = (idx >= 2 && adk1 < 30) ? ((2 * cur_k + prev_k + 1) / 3) : cur_k;
            av[2] = (idx >= 2 && adk1 < 30);
            cands[3] = cur_k; av[3] = false;
            cands[4] = cur_k; av[4] = false;
            cands[5] = cur_k; av[5] = false;

            int nexp = (wave == 0) ? 3 : 6;
            if (wave == 1) {
                if (rU > 0 && rh.ratio_U_q24 > 0) {
                    int64_t Rw = (int64_t)(((__int128)rU * rh.ratio_U_q24) >> 24);
                    cands[3] = (int32_t)((Rw - rh.d0_b_q16 + (QR >> 1)) / QR);
                    av[3] = true;
                }
                if (rD > 0 && rh.ratio_D_q24 > 0) {
                    int64_t Rd = (int64_t)(((__int128)rD * rh.ratio_D_q24) >> 24);
                    cands[4] = (int32_t)((Rd - rh.d0_b_q16 + (QR >> 1)) / QR);
                    av[4] = true;
                }
                if (rU > 0 && rD > 0) {
                    uint64_t u_s = (uint64_t)(rU >> 10);
                    uint64_t d_s = (uint64_t)(rD >> 10);
                    uint64_t den = (uint64_t)(1024 - rh.alpha_q10) * d_s + (uint64_t)rh.alpha_q10 * u_s;
                    if (den > 0) {
                        uint64_t Ri_s = (1024ULL * u_s * d_s) / den;
                        int64_t Ri = (int64_t)(Ri_s << 10);
                        cands[5] = (int32_t)((Ri - rh.d0_b_q16 + (QR >> 1)) / QR);
                        av[5] = true;
                    }
                }
            }
            int best = 0; int32_t bsc = loc_ema[0];
            for (int e = 1; e < nexp; ++e) if (av[e] && loc_ema[e] < bsc) { bsc = loc_ema[e]; best = e; }
            int64_t pk = cands[best];

            int rctx = (lk >> 1); if (rctx > 7) rctx = 7;
            int rbase = wave * 8 + rctx;
            uint8_t rsym = dec_sym(rng_freq + rbase * 60, rng_cum + rbase * 61, rng_lut + rbase * 2048);
            int64_t ek = 0;
            if (rsym == 0) ek = 0;
            else if (rsym <= 15) ek = (int64_t)rsym;
            else if (rsym <= 30) ek = -(int64_t)(rsym - 15);
            else if (rsym <= 58) {
                int neg = (rsym >= 45) ? 1 : 0;
                int k = (neg ? (rsym - 45) : (rsym - 31)) + 4;
                uint32_t rem = 0;
                if (k <= 10) rem = dec_raw(k);
                else { uint32_t hi = dec_raw(k - 10), lo = dec_raw(10); rem = (hi << 10) | lo; }
                int64_t mag = (1LL << k) | (int64_t)rem;
                ek = neg ? -mag : mag;
            } else {
                uint32_t b0 = dec_raw(8), b1 = dec_raw(8), b2 = dec_raw(8);
                uint32_t zz = b0 | (b1 << 8) | (b2 << 16);
                ek = (int64_t)((zz >> 1) ^ (uint32_t)(-(int32_t)(zz & 1u)));
            }
            int32_t new_k = (int32_t)(pk + ek);
            for (int e = 0; e < nexp; ++e) if (av[e]) {
                loc_ema[e] = (int32_t)((loc_ema[e] * 7 + sl_d_bit_cost_q8((int64_t)new_k - cands[e])) >> 3);
            }
            prev_k = cur_k; cur_k = new_k;
            lk = (lk * 3 + sl_d_ilog2_abs(ek)) >> 2;
        }

        int32_t slot = cur_m % (int32_t)NT; if (slot < 0) slot += (int32_t)NT;
        int64_t cm = cos_tab[slot], sm_v = sin_tab[slot];
        int64_t cphi = (int64_t)(((__int128)cm * rh.cos_off - (__int128)sm_v * rh.sin_off) >> 30);
        int64_t sphi = (int64_t)(((__int128)sm_v * rh.cos_off + (__int128)cm * rh.sin_off) >> 30);
        int64_t R_q16   = (int64_t)cur_k * (int64_t)QR + (int64_t)rh.d0_b_q16;
        int64_t rxy_q16 = (int64_t)(((__int128)R_q16 * rh.cos_t_q30) >> 30);
        int64_t Xf_q16  = (int64_t)(((__int128)rxy_q16 * cphi - (__int128)rh.h_b_q16 * sphi) >> 30);
        int64_t Yf_q16  = (int64_t)(((__int128)rxy_q16 * sphi + (__int128)rh.h_b_q16 * cphi) >> 30);
        int64_t Zf_q16  = (int64_t)(((__int128)R_q16 * rh.sin_t_q30) >> 30) + (int64_t)rh.c_b_q16;
        int fbx, fby, fbz;
        int64_t Xh = sl_d_round_and_bin(Xf_q16, fbx);
        int64_t Yh = sl_d_round_and_bin(Yf_q16, fby);
        int64_t Zh = sl_d_round_and_bin(Zf_q16, fbz);

        int fbs[3] = { fbx, fby, fbz };
        int64_t es[3] = {0, 0, 0};
        for (int ax = 0; ax < 3; ++ax) {
            int sbase = ax * 16 + fbs[ax];
            uint8_t ss = dec_sym(snap_freq + sbase * 5, snap_cum + sbase * 6, snap_lut + sbase * 2048);
            if (ss == 0) es[ax] = 0;
            else if (ss == 1) es[ax] = 1;
            else if (ss == 2) es[ax] = -1;
            else {
                uint32_t lo = dec_raw(8), hi = dec_raw(8);
                int64_t mag = 2 + (int64_t)(lo | (hi << 8));
                es[ax] = (ss == 3) ? mag : -mag;
            }
        }
        Xout[pos] = Xh + es[0];
        Yout[pos] = Yh + es[1];
        Zout[pos] = Zh + es[2];

        if (rowCur) {
            int32_t ws = (cur_m + rh.off_s) % (int32_t)NT; if (ws < 0) ws += (int32_t)NT;
            rowCur[ws] = R_q16;
        }
    }
}

inline bool pcc4_sl_cuda_decode_impl(
    const uint8_t* data, size_t len, size_t n,
    std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout)
{
    pcc3::slgpu::SensorLatticeGpuCodec::DecodedMeta dm;
    if (!pcc3::slgpu::SensorLatticeGpuCodec::parse_header(data, len, dm)) return false;
    Xout.resize(n); Yout.resize(n); Zout.resize(n);
    if (n == 0) return true;

    const uint32_t NT = dm.hdr.n_ticks;
    const size_t R = dm.hdr.rings.size();
    std::vector<int32_t> h_cos(NT), h_sin(NT);
    for (uint32_t t = 0; t < NT; ++t)
        pcc3::CordicQ30::sincos_q32((uint32_t)(((uint64_t)t << 32) / NT), h_cos[t], h_sin[t]);

    std::vector<SlGpuRingMeta> h_rings(R);
    for (size_t b = 0; b < R; ++b) {
        const auto& rh = dm.hdr.rings[b];
        auto& g = h_rings[b];
        g.cos_t_q30 = rh.cos_t_q30; g.sin_t_q30 = rh.sin_t_q30;
        g.c_b_q16 = rh.c_b_q16; g.h_b_q16 = rh.h_b_q16; g.d0_b_q16 = rh.d0_b_q16;
        pcc3::CordicQ30::sincos_q32(rh.off_q32, g.cos_off, g.sin_off);
        g.off_s = (int32_t)((((uint64_t)rh.off_q32 * NT) + (1ULL << 31)) >> 32);
        int32_t cos_U = (b > 0) ? dm.hdr.rings[b - 1].cos_t_q30 : 1073741824;
        int32_t cos_D = (b + 1 < R) ? dm.hdr.rings[b + 1].cos_t_q30 : 1073741824;
        g.ratio_U_q24 = (b > 0 && rh.cos_t_q30 > 100000) ? (((int64_t)cos_U << 24) / rh.cos_t_q30) : 0;
        g.ratio_D_q24 = (b + 1 < R && rh.cos_t_q30 > 100000) ? (((int64_t)cos_D << 24) / rh.cos_t_q30) : 0;
        g.has_D = (b + 1 < R) ? 1 : 0;
        g.alpha_q10 = 512;
        if ((b & 1u) && b + 1 < R) {
            int64_t tu = (int64_t)(((__int128)dm.hdr.rings[b - 1].sin_t_q30 << 20) / std::max<int32_t>(1, cos_U));
            int64_t tb = (int64_t)(((__int128)rh.sin_t_q30 << 20) / std::max<int32_t>(1, rh.cos_t_q30));
            int64_t td = (int64_t)(((__int128)dm.hdr.rings[b + 1].sin_t_q30 << 20) / std::max<int32_t>(1, cos_D));
            if (std::abs(td - tu) > 100) g.alpha_q10 = std::clamp<int64_t>(((__int128)(tb - tu) << 10) / (td - tu), 102, 922);
        }
    }

    std::vector<SlGpuSegMeta> h_segs;
    h_segs.reserve(dm.segs.size());
    size_t tot_str = 0;
    uint32_t n_w0 = 0, n_w1 = 0;
    for (int wv = 0; wv < 2; ++wv) {
        for (size_t s = 0; s < dm.segs.size(); ++s) {
            if ((int)(dm.segs[s].ring_b & 1u) != wv) continue;
            h_segs.push_back({ dm.segs[s].ring_b, dm.segs[s].start_pos, dm.segs[s].len,
                               dm.segs[s].stream_off, dm.segs[s].stream_len, dm.segs[s].m0, dm.segs[s].k0 });
            tot_str = std::max<size_t>(tot_str, dm.segs[s].stream_off + dm.segs[s].stream_len);
            if (wv == 0) ++n_w0; else ++n_w1;
        }
    }

    uint16_t az_f[6*8], az_c[6*9], rng_f[16*60], rng_c[16*61], sn_f[48*5], sn_c[48*6];
    uint8_t  az_l[6*2048], rng_l[16*2048], sn_l[48*2048];
    for (int c = 0; c < 6; ++c) {
        std::memcpy(az_f + c*8, dm.az_tab[c].freq.data(), 16);
        std::memcpy(az_c + c*9, dm.az_tab[c].cum.data(), 18);
        std::memcpy(az_l + c*2048, dm.az_tab[c].lut.data(), 2048);
    }
    for (int w = 0; w < 2; ++w) for (int c = 0; c < 8; ++c) {
        int idx = w*8 + c;
        std::memcpy(rng_f + idx*60, dm.rng_tab[w][c].freq.data(), 120);
        std::memcpy(rng_c + idx*61, dm.rng_tab[w][c].cum.data(), 122);
        std::memcpy(rng_l + idx*2048, dm.rng_tab[w][c].lut.data(), 2048);
    }
    for (int ax = 0; ax < 3; ++ax) for (int c = 0; c < 16; ++c) {
        int idx = ax*16 + c;
        std::memcpy(sn_f + idx*5, dm.snap_tab[ax][c].freq.data(), 10);
        std::memcpy(sn_c + idx*6, dm.snap_tab[ax][c].cum.data(), 12);
        std::memcpy(sn_l + idx*2048, dm.snap_tab[ax][c].lut.data(), 2048);
    }

    SlGpuRingMeta* d_rings = nullptr; SlGpuSegMeta* d_segs = nullptr;
    int32_t *d_cos = nullptr, *d_sin = nullptr;
    uint8_t *d_streams = nullptr;
    uint16_t *d_az_f = nullptr, *d_az_c = nullptr, *d_rng_f = nullptr, *d_rng_c = nullptr, *d_sn_f = nullptr, *d_sn_c = nullptr;
    uint8_t  *d_az_l = nullptr, *d_rng_l = nullptr, *d_sn_l = nullptr;
    int64_t  *d_even_R = nullptr, *d_X = nullptr, *d_Y = nullptr, *d_Z = nullptr;
    size_t ev_bytes = ((R + 1) / 2) * NT * sizeof(int64_t);

    cudaMalloc(&d_rings, R * sizeof(SlGpuRingMeta));
    cudaMalloc(&d_segs,  h_segs.size() * sizeof(SlGpuSegMeta));
    cudaMalloc(&d_cos,   NT * sizeof(int32_t));
    cudaMalloc(&d_sin,   NT * sizeof(int32_t));
    cudaMalloc(&d_streams, std::max<size_t>(1, tot_str));
    cudaMalloc(&d_az_f,  sizeof(az_f)); cudaMalloc(&d_az_c, sizeof(az_c)); cudaMalloc(&d_az_l, sizeof(az_l));
    cudaMalloc(&d_rng_f, sizeof(rng_f)); cudaMalloc(&d_rng_c, sizeof(rng_c)); cudaMalloc(&d_rng_l, sizeof(rng_l));
    cudaMalloc(&d_sn_f,  sizeof(sn_f)); cudaMalloc(&d_sn_c, sizeof(sn_c)); cudaMalloc(&d_sn_l, sizeof(sn_l));
    cudaMalloc(&d_even_R, ev_bytes);
    cudaMalloc(&d_X, n * sizeof(int64_t));
    cudaMalloc(&d_Y, n * sizeof(int64_t));
    cudaMalloc(&d_Z, n * sizeof(int64_t));

    cudaMemcpy(d_rings, h_rings.data(), R * sizeof(SlGpuRingMeta), cudaMemcpyHostToDevice);
    cudaMemcpy(d_segs,  h_segs.data(),  h_segs.size() * sizeof(SlGpuSegMeta), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cos,   h_cos.data(),   NT * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin,   h_sin.data(),   NT * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (tot_str > 0) cudaMemcpy(d_streams, dm.stream_base, tot_str, cudaMemcpyHostToDevice);
    cudaMemcpy(d_az_f, az_f, sizeof(az_f), cudaMemcpyHostToDevice);
    cudaMemcpy(d_az_c, az_c, sizeof(az_c), cudaMemcpyHostToDevice);
    cudaMemcpy(d_az_l, az_l, sizeof(az_l), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rng_f, rng_f, sizeof(rng_f), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rng_c, rng_c, sizeof(rng_c), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rng_l, rng_l, sizeof(rng_l), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sn_f, sn_f, sizeof(sn_f), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sn_c, sn_c, sizeof(sn_c), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sn_l, sn_l, sizeof(sn_l), cudaMemcpyHostToDevice);
    cudaMemset(d_even_R, 0xFF, ev_bytes);

    int blk = 32;
    if (n_w0 > 0) pcc4_sl_wave_kernel<<<(n_w0 + blk - 1) / blk, blk>>>(
        0, n_w0, NT, dm.hdr.q_r_q16, dm.hdr.dir, d_rings, d_segs, d_cos, d_sin, d_streams,
        d_az_f, d_az_c, d_az_l, d_rng_f, d_rng_c, d_rng_l, d_sn_f, d_sn_c, d_sn_l, d_even_R, d_X, d_Y, d_Z);
    if (n_w1 > 0) pcc4_sl_wave_kernel<<<(n_w1 + blk - 1) / blk, blk>>>(
        1, n_w1, NT, dm.hdr.q_r_q16, dm.hdr.dir, d_rings, d_segs + n_w0, d_cos, d_sin, d_streams,
        d_az_f, d_az_c, d_az_l, d_rng_f, d_rng_c, d_rng_l, d_sn_f, d_sn_c, d_sn_l, d_even_R, d_X, d_Y, d_Z);

    cudaMemcpy(Xout.data(), d_X, n * sizeof(int64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(Yout.data(), d_Y, n * sizeof(int64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(Zout.data(), d_Z, n * sizeof(int64_t), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    cudaFree(d_rings); cudaFree(d_segs); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_streams);
    cudaFree(d_az_f); cudaFree(d_az_c); cudaFree(d_az_l);
    cudaFree(d_rng_f); cudaFree(d_rng_c); cudaFree(d_rng_l);
    cudaFree(d_sn_f); cudaFree(d_sn_c); cudaFree(d_sn_l);
    cudaFree(d_even_R); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Z);
    return true;
}

} // namespace pcc3_gpu
