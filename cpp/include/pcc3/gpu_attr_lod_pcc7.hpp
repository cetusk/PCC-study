// PCC7 Track C — 100% Pure-Integer Deterministic GPU-Parallel Lossless 3D LoD RGB Codec
//   - Shared __host__ __device__ header (compiles identically under g++, clang++, em++, and nvcc!)
//   - ZERO external weights, ZERO floats, ZERO libm, ZERO __int128 (pure int64_t everywhere!)
//   - GPU-Parallel 3D-LZ Cap-6 Exact Neighbor Copy with CUB ExclusiveSum miss compaction
//   - 24-Knight Biharmonic Outer-Ring + DEC Zero-Curl Coons & Joint-(Y,Cg) Coons Plaquettes
//   - Exact 2x2 Regularized Normal Equations for (Y,Cg)->Co CfL-3D
//   - GPU-Parallel 3D Spatial ARMA (d^2=1 Face & d^2=2 Edge signed innovation rings)
//   - Per-Wave Pure-Integer 7x7 Ridge Solver (quantized Q8 int16_t weights)
//   - 64-Context 56-Symbol Persistent 256-Stream (8-Warp) 11-bit rANS + 32-Context 7-Symbol Copy rANS
#pragma once
#include "gpu_attr_lod_pcc4.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pcc4_gpu {

static constexpr uint32_t P7_CTXS   = 64; // 64 contexts (tier x spread x err)
static constexpr uint32_t P7_SYMS   = 56;
static constexpr uint32_t P7_CP_CTX = 32;
static constexpr uint32_t P7_CP_SYM = 7;  // 0=miss, 1..6=copy slot 0..5
static constexpr int      P7_NW     = 7;  // 7 signed ridge blend slots around base

struct P7WaveWeights {
    int16_t wY[P7_NW];
    int16_t wCg[P7_NW];
    int16_t wCo[P7_NW];
};

struct P7SymTable64 {
    uint16_t freq[P7_CTXS][P7_SYMS];
    uint16_t cdf[P7_CTXS][P7_SYMS + 1];
    uint8_t  sym_lut[P7_CTXS][RGB_SR_M];

    inline void build_from_counts(const uint32_t cnt[P7_CTXS][P7_SYMS]) {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t c = 0; c < P7_CTXS; ++c) {
            uint64_t tot = 0;
            for (uint32_t s = 0; s < P7_SYMS; ++s) tot += cnt[c][s];
            if (tot == 0) {
                for (uint32_t s = 0; s < 32; ++s) freq[c][s] = 64;
                finalize_ctx(c);
                continue;
            }
            uint32_t sum = 0;
            int max_s = 0;
            for (uint32_t s = 0; s < P7_SYMS; ++s) {
                if (cnt[c][s] == 0) { freq[c][s] = 0; continue; }
                uint32_t f = (uint32_t)((cnt[c][s] * (uint64_t)RGB_SR_M + (tot >> 1)) / tot);
                if (f < 1u) f = 1u;
                freq[c][s] = (uint16_t)f;
                sum += f;
                if (freq[c][s] > freq[c][max_s]) max_s = (int)s;
            }
            while (sum > RGB_SR_M) {
                int best = max_s;
                for (uint32_t s = 0; s < P7_SYMS; ++s) if (freq[c][s] > freq[c][best]) best = (int)s;
                --freq[c][best];
                --sum;
            }
            while (sum < RGB_SR_M) { ++freq[c][max_s]; ++sum; }
            finalize_ctx(c);
        }
    }
    inline void finalize_ctx(uint32_t c) {
        uint32_t acc = 0;
        for (uint32_t s = 0; s < P7_SYMS; ++s) {
            cdf[c][s] = (uint16_t)acc;
            for (uint32_t k = acc; k < acc + freq[c][s]; ++k) sym_lut[c][k] = (uint8_t)s;
            acc += freq[c][s];
        }
        cdf[c][P7_SYMS] = RGB_SR_M;
    }
    inline void serialize(BitBufW& bw) const {
        for (uint32_t c = 0; c < P7_CTXS; ++c) {
            bool is_def = true;
            for (uint32_t s = 0; s < P7_SYMS; ++s)
                if (freq[c][s] != (s < 32 ? 64u : 0u)) { is_def = false; break; }
            bw.put_bit(is_def ? 0u : 1u);
            if (is_def) continue;
            for (uint32_t s = 0; s < P7_SYMS; ++s) bw.put_bit(freq[c][s] != 0 ? 1u : 0u);
            for (uint32_t s = 0; s < P7_SYMS; ++s) if (freq[c][s] != 0) bw.put_bits(freq[c][s] - 1u, 11);
        }
    }
    inline void deserialize(BitBufR& br) {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t c = 0; c < P7_CTXS; ++c) {
            if (!br.get_bit()) {
                for (uint32_t s = 0; s < 32; ++s) freq[c][s] = 64;
                finalize_ctx(c);
                continue;
            }
            uint8_t pres[P7_SYMS];
            for (uint32_t s = 0; s < P7_SYMS; ++s) pres[s] = (uint8_t)br.get_bit();
            for (uint32_t s = 0; s < P7_SYMS; ++s) if (pres[s]) freq[c][s] = (uint16_t)(br.get_bits(11) + 1u);
            finalize_ctx(c);
        }
    }
};

struct P7CopyTable32 {
    uint16_t freq[P7_CP_CTX][P7_CP_SYM];
    uint16_t cdf[P7_CP_CTX][P7_CP_SYM + 1];
    uint8_t  sym_lut[P7_CP_CTX][RGB_SR_M];

    inline void build_from_counts(const uint32_t cnt[P7_CP_CTX][P7_CP_SYM]) {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t c = 0; c < P7_CP_CTX; ++c) {
            uint64_t tot = 0;
            for (uint32_t s = 0; s < P7_CP_SYM; ++s) tot += cnt[c][s];
            if (tot == 0) {
                freq[c][0] = RGB_SR_M - 6;
                for (uint32_t s = 1; s < P7_CP_SYM; ++s) freq[c][s] = 1;
                finalize_ctx(c);
                continue;
            }
            uint32_t sum = 0;
            int max_s = 0;
            for (uint32_t s = 0; s < P7_CP_SYM; ++s) {
                if (cnt[c][s] == 0) { freq[c][s] = 0; continue; }
                uint32_t f = (uint32_t)((cnt[c][s] * (uint64_t)RGB_SR_M + (tot >> 1)) / tot);
                if (f < 1u) f = 1u;
                freq[c][s] = (uint16_t)f;
                sum += f;
                if (freq[c][s] > freq[c][max_s]) max_s = (int)s;
            }
            while (sum > RGB_SR_M) {
                int b = max_s;
                for (uint32_t s = 0; s < P7_CP_SYM; ++s) if (freq[c][s] > freq[c][b]) b = (int)s;
                --freq[c][b];
                --sum;
            }
            while (sum < RGB_SR_M) { ++freq[c][max_s]; ++sum; }
            finalize_ctx(c);
        }
    }
    inline void finalize_ctx(uint32_t c) {
        uint32_t acc = 0;
        for (uint32_t s = 0; s < P7_CP_SYM; ++s) {
            cdf[c][s] = (uint16_t)acc;
            for (uint32_t k = acc; k < acc + freq[c][s]; ++k) sym_lut[c][k] = (uint8_t)s;
            acc += freq[c][s];
        }
        cdf[c][P7_CP_SYM] = RGB_SR_M;
    }
    inline void serialize(BitBufW& bw) const {
        for (uint32_t c = 0; c < P7_CP_CTX; ++c) {
            for (uint32_t s = 0; s < P7_CP_SYM; ++s) bw.put_bit(freq[c][s] != 0 ? 1u : 0u);
            for (uint32_t s = 0; s < P7_CP_SYM; ++s) if (freq[c][s] != 0) bw.put_bits(freq[c][s] - 1u, 11);
        }
    }
    inline void deserialize(BitBufR& br) {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t c = 0; c < P7_CP_CTX; ++c) {
            uint8_t pres[P7_CP_SYM];
            for (uint32_t s = 0; s < P7_CP_SYM; ++s) pres[s] = (uint8_t)br.get_bit();
            for (uint32_t s = 0; s < P7_CP_SYM; ++s) if (pres[s]) freq[c][s] = (uint16_t)(br.get_bits(11) + 1u);
            finalize_ctx(c);
        }
    }
};

struct P7NbExt {
    RgbNb nbs[16];
    int32_t face_ids[6];
    int32_t edge_ids[12];
    int16_t outY_q4, outCg_q4, outCo_q4;
    uint8_t ncnt;
    uint8_t has_out;
};

struct P7CopyCands {
    int16_t y[6], cg[6], co[6];
    uint8_t cap_c;
    uint8_t ctx;
};

struct RgbGpuP7Parsed {
    bool use_3dlz = false;
    std::vector<P7WaveWeights> ww;
    P7SymTable64 tbls[3];
    P7CopyTable32 cptbl;
    uint32_t stream_off[RGB_SR_S + 1]{};
    const uint8_t* rans_bytes = nullptr;
    size_t rans_len = 0;
};

PCC4_HD PCC4_FI int64_t div_q4_hd(int64_t num, int64_t den) {
    int64_t s = num << 4;
    return (s >= 0) ? ((s + (den >> 1)) / den) : -((-s + (den >> 1)) / den);
}

PCC4_HD PCC4_FI int64_t blend7_q4_hd(int64_t base_q4, const int64_t p_q4[P7_NW], const int16_t w[P7_NW]) {
    int64_t acc = 0;
    #pragma unroll
    for (int j = 0; j < P7_NW; ++j) acc += (int64_t)w[j] * (p_q4[j] - base_q4);
    int64_t dq4 = (acc >= 0) ? ((acc + 128) >> 8) : -((-acc + 128) >> 8);
    int64_t pq4 = base_q4 + dq4;
    return (pq4 >= 0) ? ((pq4 + 8) >> 4) : -((-pq4 + 8) >> 4);
}

PCC4_HD PCC4_FI void p7_find_nbs_hd(
    const int8_t nb26[26][3],
    const uint64_t* __restrict__ ukeys, uint32_t N, const uint8_t* __restrict__ decoded,
    const uint64_t* const c_keys[RGB_N_SC], const uint32_t* const c_rep[RGB_N_SC], const uint32_t c_sz[RGB_N_SC],
    const int16_t* __restrict__ decY, const int16_t* __restrict__ decCg, const int16_t* __restrict__ decCo,
    bool is_dense, int min_s, uint32_t m_idx, int cur_shift, int cur_tier,
    P7NbExt& out)
{
    static constexpr int8_t KN24[24][3] = {
        {2,1,0},{2,-1,0},{2,0,1},{2,0,-1}, {-2,1,0},{-2,-1,0},{-2,0,1},{-2,0,-1},
        {1,2,0},{-1,2,0},{0,2,1},{0,2,-1}, {1,-2,0},{-1,-2,0},{0,-2,1},{0,-2,-1},
        {1,0,2},{-1,0,2},{0,1,2},{0,-1,2}, {1,0,-2},{-1,0,-2},{0,1,-2},{0,-1,-2}
    };
    static constexpr int8_t AX2[6][3] = {{2,0,0},{-2,0,0},{0,2,0},{0,-2,0},{0,0,2},{0,0,-2}};

    for (int k = 0; k < 6; ++k) out.face_ids[k] = -1;
    for (int k = 0; k < 12; ++k) out.edge_ids[k] = -1;
    out.outY_q4 = 0; out.outCg_q4 = 0; out.outCo_q4 = 0; out.has_out = 0;

    uint64_t k0 = ukeys[m_idx];
    int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
    int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
    int32_t z0 = (int32_t)compact3_u21(k0);
    RgbNb tmp[28];
    int cnt = 0;

    if (cur_shift == 0) {
        if (m_idx > 0 && ukeys[m_idx - 1] == k0 && decoded[m_idx - 1]) {
            out.nbs[0] = {m_idx - 1, 0, -1}; out.ncnt = 1; return;
        }
        if (m_idx + 1 < N && ukeys[m_idx + 1] == k0 && decoded[m_idx + 1]) {
            out.nbs[0] = {m_idx + 1, 0, -1}; out.ncnt = 1; return;
        }
        for (int k = 0; k < 6; ++k) {
            int32_t nx = x0 + nb26[k][0], ny = y0 + nb26[k][1], nz = z0 + nb26[k][2];
            if (nx < 0 || ny < 0 || nz < 0) continue;
            int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
            if (j >= 0 && decoded[j] && cnt < 28) { out.face_ids[k] = j; tmp[cnt++] = {(uint32_t)j, 1, (int8_t)k}; }
        }
        for (int k = 6; k < 18; ++k) {
            int32_t nx = x0 + nb26[k][0], ny = y0 + nb26[k][1], nz = z0 + nb26[k][2];
            if (nx < 0 || ny < 0 || nz < 0) continue;
            int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
            if (j >= 0 && decoded[j] && cnt < 28) { out.edge_ids[k - 6] = j; tmp[cnt++] = {(uint32_t)j, 2, -1}; }
        }
        if (cnt < 6) {
            for (int k = 18; k < 26; ++k) {
                int32_t nx = x0 + nb26[k][0], ny = y0 + nb26[k][1], nz = z0 + nb26[k][2];
                if (nx < 0 || ny < 0 || nz < 0) continue;
                int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
                if (j >= 0 && decoded[j] && cnt < 28) tmp[cnt++] = {(uint32_t)j, 3, -1};
            }
        }
        if (is_dense && cnt > 0) {
            int64_t sy = 0, scg = 0, sco = 0, on = 0;
            if (cur_tier == 3) {
                for (int k = 0; k < 24; ++k) {
                    int32_t nx = x0 + KN24[k][0], ny = y0 + KN24[k][1], nz = z0 + KN24[k][2];
                    if (nx < 0 || ny < 0 || nz < 0) continue;
                    int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
                    if (j >= 0 && decoded[j]) { sy += decY[j]; scg += decCg[j]; sco += decCo[j]; ++on; }
                }
            } else if (cur_tier == 2) {
                for (int k = 0; k < 6; ++k) {
                    int32_t nx = x0 + AX2[k][0], ny = y0 + AX2[k][1], nz = z0 + AX2[k][2];
                    if (nx < 0 || ny < 0 || nz < 0) continue;
                    int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
                    if (j >= 0 && decoded[j]) { sy += decY[j]; scg += decCg[j]; sco += decCo[j]; ++on; }
                }
            }
            if (on > 0) {
                out.has_out = 1;
                out.outY_q4  = (int16_t)div_q4_hd(sy, on);
                out.outCg_q4 = (int16_t)div_q4_hd(scg, on);
                out.outCo_q4 = (int16_t)div_q4_hd(sco, on);
            }
        }
        if (cnt >= 4 && is_dense) {
            int oc = cnt < 16 ? cnt : 16;
            for (int t = 0; t < oc; ++t) out.nbs[t] = tmp[t];
            out.ncnt = (uint8_t)oc;
            return;
        }
    }

    int s0 = (cur_shift == 0) ? min_s : (cur_shift + 1 < RGB_N_SC ? cur_shift + 1 : RGB_N_SC - 1);
    int target = (cur_shift == 0) ? 8 : 6;
    for (int s = s0; s < RGB_N_SC && cnt < target; ++s) {
        uint32_t M = c_sz[s]; if (M == 0) continue;
        const uint64_t* ck_arr = c_keys[s]; const uint32_t* cr_arr = c_rep[s];
        int32_t gx = x0 >> s, gy = y0 >> s, gz = z0 >> s;
        auto try_c = [&](int32_t cx, int32_t cy, int32_t cz) {
            if (cx < 0 || cy < 0 || cz < 0) return;
            uint64_t ck = morton3_u21((uint32_t)cx, (uint32_t)cy, (uint32_t)cz);
            uint32_t lo = 0, hi = M;
            while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (ck_arr[mid] < ck) lo = mid + 1u; else hi = mid; }
            if (lo < M && ck_arr[lo] == ck) {
                uint32_t j = cr_arr[lo]; if (!decoded[j] || j == m_idx) return;
                for (int t = 0; t < cnt; ++t) if (tmp[t].id == j) return;
                uint64_t kj = ukeys[j];
                int32_t dx = x0 - (int32_t)compact3_u21(kj >> 2);
                int32_t dy = y0 - (int32_t)compact3_u21(kj >> 1);
                int32_t dz = z0 - (int32_t)compact3_u21(kj);
                int64_t d2_64 = (int64_t)dx * dx + (int64_t)dy * dy + (int64_t)dz * dz;
                int32_t d2 = (d2_64 > 100000) ? 100000 : (d2_64 < 1 ? 1 : (int32_t)d2_64);
                if (cnt < 28) tmp[cnt++] = {j, d2, -1};
            }
        };
        try_c(gx, gy, gz);
        for (int k = 0; k < 26; ++k) try_c(gx + nb26[k][0], gy + nb26[k][1], gz + nb26[k][2]);
    }
    if (cnt > 10) {
        for (int a = 0; a < 10; ++a) {
            int best = a;
            for (int b = a + 1; b < cnt; ++b)
                if (tmp[b].d2 < tmp[best].d2 || (tmp[b].d2 == tmp[best].d2 && tmp[b].id < tmp[best].id)) best = b;
            if (best != a) { RgbNb sw = tmp[a]; tmp[a] = tmp[best]; tmp[best] = sw; }
        }
        cnt = 10;
    }
    int oc = cnt < 16 ? cnt : 16;
    for (int t = 0; t < oc; ++t) out.nbs[t] = tmp[t];
    out.ncnt = (uint8_t)oc;
}

PCC4_HD PCC4_FI void p7_build_copy_cands_hd(
    const P7NbExt& nb, const int16_t* __restrict__ decY, const int16_t* __restrict__ decCg, const int16_t* __restrict__ decCo,
    int tier, P7CopyCands& out)
{
    int ncnt = nb.ncnt;
    if (ncnt < 1) { out.cap_c = 0; out.ctx = 0; return; }
    struct Cand { int16_t y, cg, co; int32_t d2; uint8_t freq; };
    Cand cs[16]; int nc = 0;
    int64_t mnY = 1000, mxY = -1000;
    for (int t = 0; t < ncnt; ++t) {
        uint32_t j = nb.nbs[t].id;
        int16_t cy = decY[j], ccg = decCg[j], cco = decCo[j];
        if (cy < mnY) mnY = cy;
        if (cy > mxY) mxY = cy;
        int f = -1;
        for (int u = 0; u < nc; ++u) if (cs[u].y == cy && cs[u].cg == ccg && cs[u].co == cco) { f = u; break; }
        if (f >= 0) { cs[f].freq++; if (nb.nbs[t].d2 < cs[f].d2) cs[f].d2 = nb.nbs[t].d2; }
        else if (nc < 16) cs[nc++] = {cy, ccg, cco, nb.nbs[t].d2, 1};
    }
    for (int a = 1; a < nc; ++a) {
        Cand key = cs[a]; int b = a - 1;
        while (b >= 0) {
            bool less = (key.d2 != cs[b].d2) ? (key.d2 < cs[b].d2)
                      : (key.freq != cs[b].freq) ? (key.freq > cs[b].freq)
                      : (key.y != cs[b].y) ? (key.y < cs[b].y)
                      : (key.cg != cs[b].cg) ? (key.cg < cs[b].cg) : (key.co < cs[b].co);
            if (!less) break;
            cs[b + 1] = cs[b]; --b;
        }
        cs[b + 1] = key;
    }
    int cap = (nc < 6) ? nc : 6;
    out.cap_c = (uint8_t)cap;
    for (int u = 0; u < cap; ++u) { out.y[u] = cs[u].y; out.cg[u] = cs[u].cg; out.co[u] = cs[u].co; }
    int spb = (mxY - mnY == 0) ? 0 : (mxY - mnY <= 4 ? 1 : (mxY - mnY <= 16 ? 2 : 3));
    int cb = (cap <= 1) ? 0 : (cap == 2 ? 1 : (cap <= 4 ? 2 : 3));
    out.ctx = (uint8_t)(((tier >= 2 ? 1 : 0) << 4) | (spb << 2) | cb);
}

PCC4_HD PCC4_FI void p7_feats_Y_hd(
    const P7NbExt& nb, const int16_t* __restrict__ decY, const int16_t* __restrict__ seY,
    int tier, int64_t& base_q4, int64_t p_q4[P7_NW], int64_t& out_meanY, uint8_t& out_ctx)
{
    static constexpr int8_t PF[12][2] = {{0,2},{0,3},{1,2},{1,3},{0,4},{0,5},{1,4},{1,5},{2,4},{2,5},{3,4},{3,5}};
    int ncnt = nb.ncnt;
    if (ncnt == 0) {
        base_q4 = 128 << 4; out_meanY = 128;
        for (int j = 0; j < P7_NW; ++j) p_q4[j] = base_q4;
        out_ctx = (uint8_t)(((tier & 3) << 4) | 12);
        return;
    }
    int64_t mn = 1000, mx = -1000, idwN = 0, idwD = 0, f1N = 0, f1S = 0, sefS = 0, sefN = 0, seeS = 0, seeN = 0, sumE = 0;
    int min_d2 = 1000000;
    int64_t faceY[6] = {-1,-1,-1,-1,-1,-1}, vals[16];
    for (int t = 0; t < ncnt; ++t) {
        uint32_t j = nb.nbs[t].id;
        int64_t y = decY[j]; vals[t] = y;
        if (y < mn) mn = y; if (y > mx) mx = y;
        if (nb.nbs[t].d2 < min_d2) min_d2 = nb.nbs[t].d2;
        if (nb.nbs[t].dir >= 0) { faceY[nb.nbs[t].dir] = y; f1S += y; ++f1N; sefS += seY[j]; ++sefN; }
        else if (nb.nbs[t].d2 == 2) { seeS += seY[j]; ++seeN; }
        sumE += i64_abs(seY[j]);
        int64_t d2 = (nb.nbs[t].d2 < 1) ? 1 : (int64_t)nb.nbs[t].d2;
        int64_t w = (nb.nbs[t].d2 == 0) ? 65536LL : i64_max(1, 4096LL / (d2 * d2));
        idwN += w * y; idwD += w;
    }
    int64_t meanYq = div_q4_hd(idwN, idwD);
    out_meanY = (meanYq + 8) >> 4;
    int64_t f1Yq = (f1N >= 1) ? div_q4_hd(f1S, f1N) : meanYq;
    base_q4 = (f1N >= 2) ? f1Yq : meanYq;
    if (ncnt == 1 || min_d2 == 0) {
        base_q4 = vals[0] << 4;
        for (int j = 0; j < P7_NW; ++j) p_q4[j] = base_q4;
        out_ctx = (uint8_t)(((tier & 3) << 4) | 0);
        return;
    }
    int64_t tmp[16]; int mc = 0;
    for (int t = 0; t < ncnt; ++t) if (nb.nbs[t].d2 == min_d2) tmp[mc++] = vals[t];
    if (mc < 3) { mc = ncnt; for (int t = 0; t < ncnt; ++t) tmp[t] = vals[t]; }
    for (int a = 1; a < mc; ++a) { int64_t ky = tmp[a]; int b = a - 1; while (b >= 0 && tmp[b] > ky) { tmp[b+1]=tmp[b]; --b; } tmp[b+1]=ky; }
    int64_t med_q4 = (mc & 1) ? (tmp[mc >> 1] << 4) : ((tmp[(mc >> 1) - 1] + tmp[mc >> 1]) << 3);
    int64_t med_i = (med_q4 + 8) >> 4;

    int64_t axis_b[3] = {16,16,16}, best_d = 1000000, best_p = med_q4;
    for (int a = 0; a < 3; ++a) if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) {
        int64_t d = i64_abs(faceY[a*2] - faceY[a*2+1]); axis_b[a] = 256 / (3 + d);
        if (d < best_d) { best_d = d; best_p = (faceY[a*2] + faceY[a*2+1]) << 3; }
    }
    int64_t num = 0, den = 0;
    for (int t = 0; t < ncnt; ++t) {
        int64_t d2 = (nb.nbs[t].d2 < 1) ? 1 : (int64_t)nb.nbs[t].d2;
        int64_t w = i64_max(1, (4096LL / (d2 * d2)) * (64LL / (5 + i64_abs(vals[t] - med_i))));
        if (nb.nbs[t].dir >= 0) { int a = nb.nbs[t].dir >> 1; if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) w = i64_max(1, (w * axis_b[a]) >> 4); }
        num += w * vals[t]; den += w;
    }
    int64_t bil_q4 = div_q4_hd(num, den);
    int64_t bih_q4 = nb.has_out ? (base_q4 + ((base_q4 - (int64_t)nb.outY_q4) >> 2)) : base_q4;

    int64_t coons_q4 = base_q4;
    if (tier >= 2 && ncnt >= 3) {
        int64_t cn = 0, cd = 0;
        for (int e = 0; e < 12; ++e) {
            int32_t jd = nb.edge_ids[e], ja = nb.face_ids[PF[e][0]], jb = nb.face_ids[PF[e][1]];
            if (jd < 0 || ja < 0 || jb < 0) continue;
            int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
            int64_t py = ya + yb - yd, lmn = i64_min(ya, yb), lmx = i64_max(ya, yb);
            int64_t pm = (yd >= lmx) ? lmn : ((yd <= lmn) ? lmx : py);
            int64_t w = i64_max(1, 256LL / (4 + i64_abs(ya - yd) + i64_abs(yb - yd)));
            cn += w * ((py + pm) << 3); cd += w;
        }
        if (cd > 0) coons_q4 = cn / cd;
    }

    int64_t armaF_q4 = (sefN > 0) ? (base_q4 + div_q4_hd(sefS, sefN)) : base_q4;
    int64_t armaE_q4 = (seeN > 0) ? (base_q4 + div_q4_hd(seeS, seeN)) : base_q4;

    p_q4[0] = bil_q4; p_q4[1] = med_q4; p_q4[2] = best_p;
    p_q4[3] = bih_q4; p_q4[4] = coons_q4; p_q4[5] = armaF_q4; p_q4[6] = armaE_q4;

    int64_t sp = mx - mn;
    int sp4 = (sp <= 1) ? 0 : (sp <= 5 ? 1 : (sp <= 15 ? 2 : 3));
    int64_t nbe = sumE / ncnt;
    int eb4 = (nbe <= 1) ? 0 : (nbe <= 3 ? 1 : (nbe <= 8 ? 2 : 3));
    out_ctx = (uint8_t)(((tier & 3) << 4) | (sp4 << 2) | eb4);
}

PCC4_HD PCC4_FI void p7_feats_Cg_hd(
    const P7NbExt& nb, const int16_t* __restrict__ decY, const int16_t* __restrict__ decCg,
    const int16_t* __restrict__ seCg, int64_t recY, int64_t meanY, int64_t eY, int tier,
    int64_t& base_q4, int64_t p_q4[P7_NW], int64_t& out_meanCg, uint8_t& out_ctx)
{
    static constexpr int8_t PF[12][2] = {{0,2},{0,3},{1,2},{1,3},{0,4},{0,5},{1,4},{1,5},{2,4},{2,5},{3,4},{3,5}};
    int ncnt = nb.ncnt;
    int eb = rgb_err_bin4(i64_abs(eY));
    if (ncnt == 0) {
        base_q4 = 0; out_meanCg = 0;
        for (int j = 0; j < P7_NW; ++j) p_q4[j] = 0;
        out_ctx = (uint8_t)(((tier >= 2 ? 1 : 0) << 5) | (3 << 3) | eb);
        return;
    }
    int64_t mn=1000, mx=-1000, nsh=0, dsh=0, nso=0, dso=0, idwN=0, idwD=0, f1S=0, f1N=0, sefS=0, sefN=0, seeS=0, seeN=0;
    for (int t = 0; t < ncnt; ++t) {
        uint32_t j = nb.nbs[t].id;
        int64_t yj = decY[j], cgj = decCg[j];
        if (cgj < mn) mn = cgj; if (cgj > mx) mx = cgj;
        if (nb.nbs[t].dir >= 0) { f1S += cgj; ++f1N; sefS += seCg[j]; ++sefN; }
        else if (nb.nbs[t].d2 == 2) { seeS += seCg[j]; ++seeN; }
        int64_t wd = (nb.nbs[t].d2 == 0) ? 65536LL : i64_max(1, 4096LL / (int64_t)nb.nbs[t].d2);
        int64_t dy = i64_abs(recY - yj);
        int64_t wsh = i64_max(1, (wd * 256LL) / (4 + dy * dy));
        int64_t wso = i64_max(1, (wd * 64LL)  / (4 + dy * 2));
        nsh += wsh * cgj; dsh += wsh; nso += wso * cgj; dso += wso;
        idwN += wd * cgj; idwD += wd;
    }
    int64_t meanCgq = div_q4_hd(idwN, idwD);
    out_meanCg = (meanCgq >= 0) ? ((meanCgq + 8) >> 4) : -((-meanCgq + 8) >> 4);
    base_q4 = div_q4_hd(nsh, dsh);
    int64_t jsoft_q4 = div_q4_hd(nso, dso);
    int64_t f1Cgq = (f1N > 0) ? div_q4_hd(f1S, f1N) : meanCgq;

    int64_t cfl_q4 = base_q4;
    if (ncnt >= 3) {
        int64_t cov = 0, var = 0;
        for (int t = 0; t < ncnt; ++t) {
            uint32_t j = nb.nbs[t].id;
            int64_t wd = (nb.nbs[t].d2 == 0) ? 65536LL : i64_max(1, 4096LL / (int64_t)nb.nbs[t].d2);
            int64_t cy = decY[j] - meanY, cc = decCg[j] - out_meanCg;
            cov += wd * cy * cc; var += wd * cy * cy;
        }
        int64_t beta = i64_clamp((cov << 8) / (var + 4096LL * 64LL), -384, 384);
        cfl_q4 = meanCgq + ((beta * (recY - meanY)) >> 4);
    }
    int64_t bih_q4 = nb.has_out ? (f1Cgq + ((f1Cgq - (int64_t)nb.outCg_q4) >> 2)) : f1Cgq;

    int64_t jc_q4 = f1Cgq;
    if (tier >= 2 && ncnt >= 3) {
        int64_t cn = 0, cd = 0;
        for (int e = 0; e < 12; ++e) {
            int32_t jd = nb.edge_ids[e], ja = nb.face_ids[PF[e][0]], jb = nb.face_ids[PF[e][1]];
            if (jd < 0 || ja < 0 || jb < 0) continue;
            int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
            int64_t dyc = i64_abs((ya + yb - yd) - recY);
            int64_t fl = i64_abs(ya - yd) + i64_abs(yb - yd);
            int64_t w = i64_max(1, 4096LL / ((4 + dyc * dyc) * (4 + (fl >> 2))));
            int64_t ca = decCg[ja], cb = decCg[jb], cc = decCg[jd];
            int64_t pc = ca + cb - cc, lmn = i64_min(ca, cb), lmx = i64_max(ca, cb);
            int64_t pm = (cc >= lmx) ? lmn : ((cc <= lmn) ? lmx : pc);
            cn += w * ((pc + pm) << 3); cd += w;
        }
        if (cd > 0) jc_q4 = cn / cd;
    }

    int64_t armaF_q4 = (sefN > 0) ? (base_q4 + div_q4_hd(sefS, sefN)) : base_q4;
    int64_t armaE_q4 = (seeN > 0) ? (base_q4 + div_q4_hd(seeS, seeN)) : base_q4;

    p_q4[0] = jsoft_q4; p_q4[1] = cfl_q4; p_q4[2] = f1Cgq;
    p_q4[3] = bih_q4; p_q4[4] = jc_q4; p_q4[5] = armaF_q4; p_q4[6] = armaE_q4;

    int tb = (tier >= 3) ? 3 : (tier == 2 ? 2 : (tier == 1 ? 1 : 0));
    out_ctx = (uint8_t)((tb << 4) | (rgb_sp_bin4(mx - mn) << 2) | eb);
}

PCC4_HD PCC4_FI void p7_feats_Co_hd(
    const P7NbExt& nb, const int16_t* __restrict__ decY, const int16_t* __restrict__ decCg, const int16_t* __restrict__ decCo,
    const int16_t* __restrict__ seCo, int64_t recY, int64_t recCg, int64_t meanY, int64_t meanCg, int64_t eY, int64_t eCg, int tier,
    int64_t& base_q4, int64_t p_q4[P7_NW], uint8_t& out_ctx)
{
    static constexpr int8_t PF[12][2] = {{0,2},{0,3},{1,2},{1,3},{0,4},{0,5},{1,4},{1,5},{2,4},{2,5},{3,4},{3,5}};
    int ncnt = nb.ncnt;
    int eb = rgb_err_bin4((i64_abs(eY) + i64_abs(eCg) + 1) >> 1);
    if (ncnt == 0) {
        base_q4 = 0; for (int j = 0; j < P7_NW; ++j) p_q4[j] = 0;
        out_ctx = (uint8_t)(((tier >= 2 ? 1 : 0) << 5) | (3 << 3) | eb);
        return;
    }
    int64_t mn=1000, mx=-1000, nsh=0, dsh=0, nso=0, dso=0, idwN=0, idwD=0, f1S=0, f1N=0, sefS=0, sefN=0, seeS=0, seeN=0;
    for (int t = 0; t < ncnt; ++t) {
        uint32_t j = nb.nbs[t].id;
        int64_t yj = decY[j], cgj = decCg[j], coj = decCo[j];
        if (coj < mn) mn = coj; if (coj > mx) mx = coj;
        if (nb.nbs[t].dir >= 0) { f1S += coj; ++f1N; sefS += seCo[j]; ++sefN; }
        else if (nb.nbs[t].d2 == 2) { seeS += seCo[j]; ++seeN; }
        int64_t wd = (nb.nbs[t].d2 == 0) ? 65536LL : i64_max(1, 4096LL / (int64_t)nb.nbs[t].d2);
        int64_t dy = i64_abs(recY - yj), dcg = i64_abs(recCg - cgj);
        int64_t wsh = i64_max(1, (wd * 256LL) / (4 + dy * dy + dcg * dcg));
        int64_t wso = i64_max(1, (wd * 64LL)  / (4 + dy * 2 + dcg * 2));
        nsh += wsh * coj; dsh += wsh; nso += wso * coj; dso += wso;
        idwN += wd * coj; idwD += wd;
    }
    int64_t meanCoq = div_q4_hd(idwN, idwD);
    int64_t meanCo_i = (meanCoq >= 0) ? ((meanCoq + 8) >> 4) : -((-meanCoq + 8) >> 4);
    base_q4 = div_q4_hd(nsh, dsh);
    int64_t jsoft_q4 = div_q4_hd(nso, dso);
    int64_t f1Coq = (f1N > 0) ? div_q4_hd(f1S, f1N) : meanCoq;

    int64_t cfl_q4 = base_q4;
    if (ncnt >= 3) {
        int64_t cov_yco=0, var_y=0, cov_cgco=0, var_cg=0, cov_ycg=0;
        for (int t = 0; t < ncnt; ++t) {
            uint32_t j = nb.nbs[t].id;
            int64_t wd = (nb.nbs[t].d2 == 0) ? 65536LL : i64_max(1, 4096LL / (int64_t)nb.nbs[t].d2);
            int64_t cy = decY[j] - meanY, cg = decCg[j] - meanCg, co = decCo[j] - meanCo_i;
            cov_yco += wd*cy*co; var_y += wd*cy*cy; cov_cgco += wd*cg*co; var_cg += wd*cg*cg; cov_ycg += wd*cy*cg;
        }
        int64_t reg = 4096LL * 48LL;
        int64_t A = (var_y + reg) >> 8, B = cov_ycg >> 8, C = (var_cg + reg) >> 8;
        int64_t D = A * C - B * B;
        if (D > 16) {
            int64_t r1 = cov_yco >> 8, r2 = cov_cgco >> 8;
            int64_t by = i64_clamp((( C * r1 - B * r2) << 8) / D, -384, 384);
            int64_t bc = i64_clamp(((-B * r1 + A * r2) << 8) / D, -384, 384);
            cfl_q4 = meanCoq + ((by * (recY - meanY) + bc * (recCg - meanCg)) >> 4);
        }
    }
    int64_t bih_q4 = nb.has_out ? (f1Coq + ((f1Coq - (int64_t)nb.outCo_q4) >> 2)) : f1Coq;

    int64_t jc_q4 = f1Coq;
    if (tier >= 2 && ncnt >= 3) {
        int64_t cn = 0, cd = 0;
        for (int e = 0; e < 12; ++e) {
            int32_t jd = nb.edge_ids[e], ja = nb.face_ids[PF[e][0]], jb = nb.face_ids[PF[e][1]];
            if (jd < 0 || ja < 0 || jb < 0) continue;
            int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
            int64_t ca = decCg[ja], cb = decCg[jb], cc = decCg[jd];
            int64_t dyc = i64_abs((ya + yb - yd) - recY), dgc = i64_abs((ca + cb - cc) - recCg);
            int64_t w = i64_max(1, 4096LL / (4 + dyc * dyc + dgc * dgc));
            int64_t oa = decCo[ja], ob = decCo[jb], od = decCo[jd];
            int64_t po = oa + ob - od, lmn = i64_min(oa, ob), lmx = i64_max(oa, ob);
            int64_t pm = (od >= lmx) ? lmn : ((od <= lmn) ? lmx : po);
            cn += w * ((po + pm) << 3); cd += w;
        }
        if (cd > 0) jc_q4 = cn / cd;
    }

    int64_t armaF_q4 = (sefN > 0) ? (base_q4 + div_q4_hd(sefS, sefN)) : base_q4;
    int64_t armaE_q4 = (seeN > 0) ? (base_q4 + div_q4_hd(seeS, seeN)) : base_q4;

    p_q4[0] = jsoft_q4; p_q4[1] = cfl_q4; p_q4[2] = f1Coq;
    p_q4[3] = bih_q4; p_q4[4] = jc_q4; p_q4[5] = armaF_q4; p_q4[6] = armaE_q4;

    int tb = (tier >= 3) ? 3 : (tier == 2 ? 2 : (tier == 1 ? 1 : 0));
    out_ctx = (uint8_t)((tb << 4) | (rgb_sp_bin4(mx - mn) << 2) | eb);
}

// 100% Pure-Integer 7x7 Ridge Solver (ZERO floats, ZERO libm, ZERO __int128!)
// Cross-ISA bit-exact across GCC, Clang, MSVC, NVCC, and WASM32.
inline void solve_ridge7_int64(const int64_t A[P7_NW][P7_NW], const int64_t b[P7_NW], int16_t out_w[P7_NW]) {
    int64_t max_d = 0, diag_sum = 0;
    for (int i = 0; i < P7_NW; ++i) {
        if (A[i][i] > max_d) max_d = A[i][i];
        diag_sum += A[i][i];
    }
    if (max_d <= 0) {
        for (int i = 0; i < P7_NW; ++i) out_w[i] = 0;
        return;
    }
    // Scale down A and b so max diagonal is in [16384, 32767] -> safe Q18 elimination in int64_t
    int shift = 0;
    while ((max_d >> shift) > 32767LL) ++shift;
    static constexpr int Q = 18;
    int64_t M[P7_NW][P7_NW + 1];
    int64_t lam_raw = std::max<int64_t>(1000LL, diag_sum / 500LL);
    int64_t lam_s = std::max<int64_t>(16LL, lam_raw >> shift);
    for (int i = 0; i < P7_NW; ++i) {
        for (int j = 0; j < P7_NW; ++j) {
            int64_t v = (A[i][j] >= 0) ? (A[i][j] >> shift) : -((-A[i][j]) >> shift);
            if (i == j) v += lam_s;
            M[i][j] = v << Q;
        }
        int64_t bv = (b[i] >= 0) ? (b[i] >> shift) : -((-b[i]) >> shift);
        M[i][P7_NW] = bv << Q;
    }
    auto mul_q = [](int64_t a, int64_t c) -> int64_t {
        // Split high/low to prevent any int64_t overflow without __int128
        int64_t ah = a >> Q, al = a - (ah << Q);
        int64_t ch = c >> Q, cl = c - (ch << Q);
        return ((ah * ch) << Q) + ah * cl + al * ch + ((al * cl) >> Q);
    };
    auto div_q = [](int64_t num, int64_t den) -> int64_t {
        if (den == 0) return 0;
        bool neg = (num < 0) ^ (den < 0);
        uint64_t a = (uint64_t)(num < 0 ? -num : num);
        uint64_t d = (uint64_t)(den < 0 ? -den : den);
        uint64_t q_hi = a / d;
        uint64_t rem  = a % d;
        // Compute (rem << Q) / d iteratively in two 9-bit steps so rem << 9 never overflows uint64_t
        uint64_t q_mid = (rem << 9) / d;
        uint64_t r_mid = (rem << 9) % d;
        uint64_t q_lo  = (r_mid << 9) / d;
        int64_t res = (int64_t)((q_hi << Q) + (q_mid << 9) + q_lo);
        return neg ? -res : res;
    };

    for (int col = 0; col < P7_NW; ++col) {
        int piv = col;
        int64_t best_abs = i64_abs(M[col][col]);
        for (int r = col + 1; r < P7_NW; ++r) {
            int64_t a = i64_abs(M[r][col]);
            if (a > best_abs) { best_abs = a; piv = r; }
        }
        if (piv != col) {
            for (int j = col; j <= P7_NW; ++j) std::swap(M[col][j], M[piv][j]);
        }
        int64_t diag = M[col][col];
        if (i64_abs(diag) < (1LL << 6)) continue;
        for (int r = col + 1; r < P7_NW; ++r) {
            int64_t f = div_q(M[r][col], diag);
            for (int j = col; j <= P7_NW; ++j) M[r][j] -= mul_q(f, M[col][j]);
        }
    }
    int64_t x[P7_NW]{};
    for (int i = P7_NW - 1; i >= 0; --i) {
        int64_t s = M[i][P7_NW];
        for (int j = i + 1; j < P7_NW; ++j) s -= mul_q(M[i][j], x[j]);
        x[i] = (i64_abs(M[i][i]) >= (1LL << 6)) ? div_q(s, M[i][i]) : 0;
        // Convert Q18 -> Q8 with symmetric rounding
        int64_t v = (x[i] >= 0) ? ((x[i] + (1LL << 9)) >> 10) : -((-x[i] + (1LL << 9)) >> 10);
        if (v < -512) v = -512;
        if (v >  768) v =  768;
        out_w[i] = (int16_t)v;
    }
}

class RgbLodGpuPcc7 {
public:
    static std::vector<uint8_t> encode_mode(
        const int64_t* X, const int64_t* Y, const int64_t* Z,
        const int64_t* R, const int64_t* G, const int64_t* B,
        std::vector<int64_t>& outY, size_t n, bool use_3dlz)
    {
        outY.assign(n, 0);
        if (n == 0) return {};
        RgbWavePlan P = RgbLodGpuPcc4::build_plan(X, Y, Z, n);
        std::vector<int16_t> tY(n), tCg(n), tCo(n), seY(n, 0), seCg(n, 0), seCo(n, 0);
        for (size_t i = 0; i < n; ++i) {
            uint32_t oi = P.order[i];
            int64_t y, cg, co;
            rgb_to_ycgco_hd(R[oi], G[oi], B[oi], y, cg, co);
            tY[i] = (int16_t)y; tCg[i] = (int16_t)cg; tCo[i] = (int16_t)co;
            outY[oi] = y;
        }
        const uint64_t* ck_ptrs[RGB_N_SC];
        const uint32_t* cr_ptrs[RGB_N_SC];
        uint32_t c_sz[RGB_N_SC];
        for (int s = 0; s < RGB_N_SC; ++s) {
            ck_ptrs[s] = P.c_keys[s].data();
            cr_ptrs[s] = P.c_rep[s].data();
            c_sz[s]    = (uint32_t)P.c_keys[s].size();
        }
        const auto& T = oct_s3_tables();
        std::vector<uint8_t> decoded(n, 0);

        struct Slice { int kind; std::vector<uint8_t> ctx, sym; std::vector<uint16_t> ex; };
        std::vector<Slice> slices;
        std::vector<P7WaveWeights> wweights(P.waves.size());
        std::memset(wweights.data(), 0, wweights.size() * sizeof(P7WaveWeights));
        uint32_t cnt[3][P7_CTXS][P7_SYMS]{};
        uint32_t cp_cnt[P7_CP_CTX][P7_CP_SYM]{};

        for (size_t wi = 0; wi < P.waves.size(); ++wi) {
            const auto& W = P.waves[wi];
            uint32_t M = (uint32_t)W.pts.size();
            if (wi == 0) {
                Slice slY{0, std::vector<uint8_t>(M), std::vector<uint8_t>(M), std::vector<uint16_t>(M)};
                Slice slCg{1, std::vector<uint8_t>(M), std::vector<uint8_t>(M), std::vector<uint16_t>(M)};
                Slice slCo{2, std::vector<uint8_t>(M), std::vector<uint8_t>(M), std::vector<uint16_t>(M)};
                for (uint32_t k = 0; k < M; ++k) {
                    uint32_t idx = W.pts[k];
                    int64_t pY  = (k == 0) ? 128 : tY[W.pts[k - 1]];
                    int64_t pCg = (k == 0) ? 0   : tCg[W.pts[k - 1]];
                    int64_t pCo = (k == 0) ? 0   : tCo[W.pts[k - 1]];
                    RgbUTok tkY = enc_utok_hd(fold_bounded_hd(tY[idx], pY, 0, 255));
                    slY.ctx[k] = 12; slY.sym[k] = tkY.sym; slY.ex[k] = tkY.extra; ++cnt[0][12][tkY.sym];
                    int64_t lo, hi; cg_bounds_hd(tY[idx], lo, hi);
                    RgbUTok tkCg = enc_utok_hd(fold_bounded_hd(tCg[idx], pCg, lo, hi));
                    slCg.ctx[k] = 12; slCg.sym[k] = tkCg.sym; slCg.ex[k] = tkCg.extra; ++cnt[1][12][tkCg.sym];
                    co_bounds_hd(tY[idx] - (tCg[idx] >> 1), lo, hi);
                    RgbUTok tkCo = enc_utok_hd(fold_bounded_hd(tCo[idx], pCo, lo, hi));
                    slCo.ctx[k] = 12; slCo.sym[k] = tkCo.sym; slCo.ex[k] = tkCo.extra; ++cnt[2][12][tkCo.sym];
                    seY[idx]  = (int16_t)i64_clamp(tY[idx] - pY, -128, 128);
                    seCg[idx] = (int16_t)i64_clamp(tCg[idx] - pCg, -128, 128);
                    seCo[idx] = (int16_t)i64_clamp(tCo[idx] - pCo, -128, 128);
                    decoded[idx] = 1;
                }
                slices.push_back(std::move(slY));
                slices.push_back(std::move(slCg));
                slices.push_back(std::move(slCo));
                continue;
            }

            std::vector<P7NbExt> nbs(M);
            std::vector<uint32_t> miss_k;
            miss_k.reserve(M);
            if (use_3dlz) {
                Slice slCp{3, std::vector<uint8_t>(M), std::vector<uint8_t>(M), {}};
                for (uint32_t k = 0; k < M; ++k) {
                    uint32_t idx = W.pts[k];
                    p7_find_nbs_hd(T.nb26, P.ukeys.data(), (uint32_t)n, decoded.data(), ck_ptrs, cr_ptrs, c_sz,
                                   tY.data(), tCg.data(), tCo.data(), P.is_dense, P.min_s, idx, W.shift, W.tier, nbs[k]);
                    P7CopyCands cc;
                    p7_build_copy_cands_hd(nbs[k], tY.data(), tCg.data(), tCo.data(), W.tier, cc);
                    uint8_t sy = 0;
                    for (int u = 0; u < cc.cap_c; ++u)
                        if (cc.y[u] == tY[idx] && cc.cg[u] == tCg[idx] && cc.co[u] == tCo[idx]) { sy = (uint8_t)(u + 1); break; }
                    slCp.ctx[k] = cc.ctx; slCp.sym[k] = sy; ++cp_cnt[cc.ctx][sy];
                    if (sy == 0) miss_k.push_back(k);
                    else { seY[idx] = seCg[idx] = seCo[idx] = 0; }
                }
                slices.push_back(std::move(slCp));
            } else {
                for (uint32_t k = 0; k < M; ++k) {
                    p7_find_nbs_hd(T.nb26, P.ukeys.data(), (uint32_t)n, decoded.data(), ck_ptrs, cr_ptrs, c_sz,
                                   tY.data(), tCg.data(), tCo.data(), P.is_dense, P.min_s, W.pts[k], W.shift, W.tier, nbs[k]);
                    miss_k.push_back(k);
                }
            }

            uint32_t n_act = (uint32_t)miss_k.size();
            // Y
            std::vector<int64_t> bqY(n_act), mY(n_act), eYv(n_act);
            std::vector<std::array<int64_t, P7_NW>> pqY(n_act);
            std::vector<uint8_t> cYv(n_act);
            int64_t AY[P7_NW][P7_NW]{}, bY[P7_NW]{};
            for (uint32_t a = 0; a < n_act; ++a) {
                uint32_t k = miss_k[a], idx = W.pts[k];
                p7_feats_Y_hd(nbs[k], tY.data(), seY.data(), W.tier, bqY[a], pqY[a].data(), mY[a], cYv[a]);
                int64_t y_err = i64_clamp((int64_t)tY[idx] * 16 - bqY[a], -1024, 1024);
                int64_t d[P7_NW];
                for (int j = 0; j < P7_NW; ++j) d[j] = i64_clamp(pqY[a][j] - bqY[a], -1024, 1024);
                for (int i = 0; i < P7_NW; ++i) {
                    bY[i] += d[i] * y_err;
                    for (int j = i; j < P7_NW; ++j) AY[i][j] += d[i] * d[j];
                }
            }
            for (int i = 0; i < P7_NW; ++i) for (int j = 0; j < i; ++j) AY[i][j] = AY[j][i];
            solve_ridge7_int64(AY, bY, wweights[wi].wY);

            Slice slY{0, std::vector<uint8_t>(n_act), std::vector<uint8_t>(n_act), std::vector<uint16_t>(n_act)};
            for (uint32_t a = 0; a < n_act; ++a) {
                uint32_t idx = W.pts[miss_k[a]];
                int64_t pred = i64_clamp(blend7_q4_hd(bqY[a], pqY[a].data(), wweights[wi].wY), 0, 255);
                eYv[a] = tY[idx] - pred;
                seY[idx] = (int16_t)i64_clamp(eYv[a], -128, 128);
                RgbUTok tk = enc_utok_hd(fold_bounded_hd(tY[idx], pred, 0, 255));
                slY.ctx[a] = cYv[a]; slY.sym[a] = tk.sym; slY.ex[a] = tk.extra; ++cnt[0][cYv[a]][tk.sym];
            }
            slices.push_back(std::move(slY));

            // Cg
            std::vector<int64_t> bqCg(n_act), mCg(n_act), eCgv(n_act);
            std::vector<std::array<int64_t, P7_NW>> pqCg(n_act);
            std::vector<uint8_t> cCgv(n_act);
            int64_t ACg[P7_NW][P7_NW]{}, bCg[P7_NW]{};
            for (uint32_t a = 0; a < n_act; ++a) {
                uint32_t k = miss_k[a], idx = W.pts[k];
                p7_feats_Cg_hd(nbs[k], tY.data(), tCg.data(), seCg.data(), tY[idx], mY[a], eYv[a], W.tier, bqCg[a], pqCg[a].data(), mCg[a], cCgv[a]);
                int64_t cg_err = i64_clamp((int64_t)tCg[idx] * 16 - bqCg[a], -1024, 1024);
                int64_t d[P7_NW];
                for (int j = 0; j < P7_NW; ++j) d[j] = i64_clamp(pqCg[a][j] - bqCg[a], -1024, 1024);
                for (int i = 0; i < P7_NW; ++i) {
                    bCg[i] += d[i] * cg_err;
                    for (int j = i; j < P7_NW; ++j) ACg[i][j] += d[i] * d[j];
                }
            }
            for (int i = 0; i < P7_NW; ++i) for (int j = 0; j < i; ++j) ACg[i][j] = ACg[j][i];
            solve_ridge7_int64(ACg, bCg, wweights[wi].wCg);

            Slice slCg{1, std::vector<uint8_t>(n_act), std::vector<uint8_t>(n_act), std::vector<uint16_t>(n_act)};
            for (uint32_t a = 0; a < n_act; ++a) {
                uint32_t idx = W.pts[miss_k[a]];
                int64_t lo, hi; cg_bounds_hd(tY[idx], lo, hi);
                int64_t pred = i64_clamp(blend7_q4_hd(bqCg[a], pqCg[a].data(), wweights[wi].wCg), lo, hi);
                eCgv[a] = tCg[idx] - pred;
                seCg[idx] = (int16_t)i64_clamp(eCgv[a], -128, 128);
                RgbUTok tk = enc_utok_hd(fold_bounded_hd(tCg[idx], pred, lo, hi));
                slCg.ctx[a] = cCgv[a]; slCg.sym[a] = tk.sym; slCg.ex[a] = tk.extra; ++cnt[1][cCgv[a]][tk.sym];
            }
            slices.push_back(std::move(slCg));

            // Co
            std::vector<int64_t> bqCo(n_act);
            std::vector<std::array<int64_t, P7_NW>> pqCo(n_act);
            std::vector<uint8_t> cCov(n_act);
            int64_t ACo[P7_NW][P7_NW]{}, bCo[P7_NW]{};
            for (uint32_t a = 0; a < n_act; ++a) {
                uint32_t k = miss_k[a], idx = W.pts[k];
                p7_feats_Co_hd(nbs[k], tY.data(), tCg.data(), tCo.data(), seCo.data(), tY[idx], tCg[idx], mY[a], mCg[a], eYv[a], eCgv[a], W.tier, bqCo[a], pqCo[a].data(), cCov[a]);
                int64_t co_err = i64_clamp((int64_t)tCo[idx] * 16 - bqCo[a], -1024, 1024);
                int64_t d[P7_NW];
                for (int j = 0; j < P7_NW; ++j) d[j] = i64_clamp(pqCo[a][j] - bqCo[a], -1024, 1024);
                for (int i = 0; i < P7_NW; ++i) {
                    bCo[i] += d[i] * co_err;
                    for (int j = i; j < P7_NW; ++j) ACo[i][j] += d[i] * d[j];
                }
            }
            for (int i = 0; i < P7_NW; ++i) for (int j = 0; j < i; ++j) ACo[i][j] = ACo[j][i];
            solve_ridge7_int64(ACo, bCo, wweights[wi].wCo);

            Slice slCo{2, std::vector<uint8_t>(n_act), std::vector<uint8_t>(n_act), std::vector<uint16_t>(n_act)};
            for (uint32_t a = 0; a < n_act; ++a) {
                uint32_t idx = W.pts[miss_k[a]];
                int64_t lo, hi; co_bounds_hd(tY[idx] - (tCg[idx] >> 1), lo, hi);
                int64_t pred = i64_clamp(blend7_q4_hd(bqCo[a], pqCo[a].data(), wweights[wi].wCo), lo, hi);
                seCo[idx] = (int16_t)i64_clamp(tCo[idx] - pred, -128, 128);
                RgbUTok tk = enc_utok_hd(fold_bounded_hd(tCo[idx], pred, lo, hi));
                slCo.ctx[a] = cCov[a]; slCo.sym[a] = tk.sym; slCo.ex[a] = tk.extra; ++cnt[2][cCov[a]][tk.sym];
            }
            slices.push_back(std::move(slCo));
            for (uint32_t idx : W.pts) decoded[idx] = 1;
        }

        BitBufW out;
        out.put_bit(use_3dlz ? 1u : 0u);
        out.put_bits((uint32_t)P.waves.size(), 8);
        for (size_t wi = 1; wi < P.waves.size(); ++wi) {
            for (int j = 0; j < P7_NW; ++j) out.put_bits((uint16_t)wweights[wi].wY[j], 16);
            for (int j = 0; j < P7_NW; ++j) out.put_bits((uint16_t)wweights[wi].wCg[j], 16);
            for (int j = 0; j < P7_NW; ++j) out.put_bits((uint16_t)wweights[wi].wCo[j], 16);
        }
        P7SymTable64 tbls[3];
        for (int ch = 0; ch < 3; ++ch) { tbls[ch].build_from_counts(cnt[ch]); tbls[ch].serialize(out); }
        P7CopyTable32 cptbl;
        if (use_3dlz) { cptbl.build_from_counts(cp_cnt); cptbl.serialize(out); }

        std::vector<uint8_t> sbuf[RGB_SR_S];
        for (uint32_t s = 0; s < RGB_SR_S; ++s) {
            uint32_t x = RGB_SR_L;
            for (int si = (int)slices.size() - 1; si >= 0; --si) {
                const auto& sl = slices[(size_t)si];
                uint32_t mcnt = (uint32_t)sl.sym.size();
                if (s >= mcnt) continue;
                uint32_t k_max = (mcnt - 1u - s) / RGB_SR_S;
                if (sl.kind == 3) {
                    for (int32_t k = (int32_t)k_max; k >= 0; --k) {
                        uint32_t idx = (uint32_t)k * RGB_SR_S + s;
                        uint8_t c = sl.ctx[idx], sy = sl.sym[idx];
                        uint32_t freq = cptbl.freq[c][sy], start = cptbl.cdf[c][sy];
                        uint32_t x_max = ((RGB_SR_L >> RGB_SR_BITS) << 8) * freq;
                        while (x >= x_max) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
                        x = ((x / freq) << RGB_SR_BITS) + (x % freq) + start;
                    }
                } else {
                    const auto& tbl = tbls[sl.kind];
                    for (int32_t k = (int32_t)k_max; k >= 0; --k) {
                        uint32_t idx = (uint32_t)k * RGB_SR_S + s;
                        uint8_t sy = sl.sym[idx], nb = utok_nbits_hd(sy);
                        if (nb > 0) {
                            uint32_t ex = sl.ex[idx], freq = 1u << (RGB_SR_BITS - nb), start = ex << (RGB_SR_BITS - nb);
                            uint32_t x_max = ((RGB_SR_L >> RGB_SR_BITS) << 8) * freq;
                            while (x >= x_max) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
                            x = ((x / freq) << RGB_SR_BITS) + (x % freq) + start;
                        }
                        uint8_t c = sl.ctx[idx];
                        uint32_t freq = tbl.freq[c][sy], start = tbl.cdf[c][sy];
                        uint32_t x_max = ((RGB_SR_L >> RGB_SR_BITS) << 8) * freq;
                        while (x >= x_max) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
                        x = ((x / freq) << RGB_SR_BITS) + (x % freq) + start;
                    }
                }
            }
            for (int b = 0; b < 4; ++b) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
            std::reverse(sbuf[s].begin(), sbuf[s].end());
        }
        size_t rtot = 0;
        for (uint32_t s = 0; s < RGB_SR_S; ++s) { out.put_u32_le((uint32_t)sbuf[s].size()); rtot += sbuf[s].size(); }
        out.put_u32_le((uint32_t)rtot);
        for (uint32_t s = 0; s < RGB_SR_S; ++s) out.put_bytes(sbuf[s].data(), sbuf[s].size());
        return out.buf;
    }

    static std::vector<uint8_t> encode(
        const int64_t* X, const int64_t* Y, const int64_t* Z,
        const int64_t* R, const int64_t* G, const int64_t* B,
        std::vector<int64_t>& outY, size_t n, int copy_probe = -1)
    {
        if (copy_probe == 1) return encode_mode(X, Y, Z, R, G, B, outY, n, true);
        if (copy_probe == 0) return encode_mode(X, Y, Z, R, G, B, outY, n, false);
        std::vector<int64_t> y0, y1;
        auto b0 = encode_mode(X, Y, Z, R, G, B, y0, n, false);
        auto b1 = encode_mode(X, Y, Z, R, G, B, y1, n, true);
        if (b1.size() < b0.size()) { outY = std::move(y1); return b1; }
        outY = std::move(y0); return b0;
    }

    static bool parse(const uint8_t* data, size_t len, RgbGpuP7Parsed& GP) {
        GP = RgbGpuP7Parsed{};
        BitBufR br{data, len, 0, true};
        GP.use_3dlz = br.get_bit() != 0;
        uint32_t nw = (uint32_t)br.get_bits(8);
        if (!br.ok || nw == 0) return false;
        GP.ww.resize(nw);
        std::memset(GP.ww.data(), 0, nw * sizeof(P7WaveWeights));
        for (uint32_t wi = 1; wi < nw; ++wi) {
            for (int j = 0; j < P7_NW; ++j) GP.ww[wi].wY[j]  = (int16_t)br.get_bits(16);
            for (int j = 0; j < P7_NW; ++j) GP.ww[wi].wCg[j] = (int16_t)br.get_bits(16);
            for (int j = 0; j < P7_NW; ++j) GP.ww[wi].wCo[j] = (int16_t)br.get_bits(16);
        }
        for (int ch = 0; ch < 3; ++ch) GP.tbls[ch].deserialize(br);
        if (GP.use_3dlz) GP.cptbl.deserialize(br);
        uint32_t acc = 0;
        for (uint32_t s = 0; s < RGB_SR_S; ++s) { GP.stream_off[s] = acc; acc += br.get_u32_le(); }
        GP.stream_off[RGB_SR_S] = acc;
        uint32_t rtot = br.get_u32_le();
        if (!br.ok || rtot != acc) return false;
        GP.rans_bytes = br.get_bytes_ptr(rtot);
        GP.rans_len = rtot;
        return br.ok;
    }

    static bool decode_cpu(
        const uint8_t* data, size_t len,
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
        std::vector<int64_t>& outY)
    {
        dR.assign(n, 0); dG.assign(n, 0); dB.assign(n, 0); outY.assign(n, 0);
        if (n == 0) return true;
        RgbGpuP7Parsed GP;
        if (!parse(data, len, GP)) return false;

        RgbWavePlan P = RgbLodGpuPcc4::build_plan(X, Y, Z, n);
        if (P.waves.size() != GP.ww.size()) return false;

        uint32_t r_state[RGB_SR_S], r_ptr[RGB_SR_S];
        for (uint32_t s = 0; s < RGB_SR_S; ++s) {
            uint32_t p = GP.stream_off[s];
            r_state[s] = ((uint32_t)GP.rans_bytes[p] << 24) | ((uint32_t)GP.rans_bytes[p + 1] << 16)
                       | ((uint32_t)GP.rans_bytes[p + 2] << 8) | (uint32_t)GP.rans_bytes[p + 3];
            r_ptr[s] = p + 4u;
        }

        auto dec_srans64 = [&](const P7SymTable64& tbl, const uint8_t* ctx, uint32_t cnt, uint32_t* out_u) {
            uint32_t act = std::min(RGB_SR_S, cnt);
            for (uint32_t s = 0; s < act; ++s) {
                uint32_t x = r_state[s], p = r_ptr[s];
                uint32_t k_max = (cnt - 1u - s) / RGB_SR_S;
                for (uint32_t k = 0; k <= k_max; ++k) {
                    uint32_t idx = k * RGB_SR_S + s;
                    uint8_t c = ctx[idx];
                    uint32_t slot = x & RGB_SR_MASK;
                    uint8_t sy = tbl.sym_lut[c][slot];
                    uint32_t freq = tbl.freq[c][sy], start = tbl.cdf[c][sy];
                    x = freq * (x >> RGB_SR_BITS) + (slot - start);
                    while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)GP.rans_bytes[p++]; }
                    uint8_t nb = utok_nbits_hd(sy); uint16_t ex = 0;
                    if (nb > 0) {
                        uint32_t sl2 = x & RGB_SR_MASK;
                        ex = (uint16_t)(sl2 >> (RGB_SR_BITS - nb));
                        uint32_t f2 = 1u << (RGB_SR_BITS - nb), st2 = (uint32_t)ex << (RGB_SR_BITS - nb);
                        x = f2 * (x >> RGB_SR_BITS) + (sl2 - st2);
                        while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)GP.rans_bytes[p++]; }
                    }
                    out_u[idx] = dec_utok_hd(sy, ex);
                }
                r_state[s] = x; r_ptr[s] = p;
            }
        };

        auto dec_copy = [&](const P7CopyTable32& tbl, const uint8_t* ctx, uint32_t cnt, uint8_t* out_sy) {
            uint32_t act = std::min(RGB_SR_S, cnt);
            for (uint32_t s = 0; s < act; ++s) {
                uint32_t x = r_state[s], p = r_ptr[s];
                uint32_t k_max = (cnt - 1u - s) / RGB_SR_S;
                for (uint32_t k = 0; k <= k_max; ++k) {
                    uint32_t idx = k * RGB_SR_S + s;
                    uint8_t c = ctx[idx];
                    uint32_t slot = x & RGB_SR_MASK;
                    uint8_t sy = tbl.sym_lut[c][slot];
                    uint32_t freq = tbl.freq[c][sy], start = tbl.cdf[c][sy];
                    x = freq * (x >> RGB_SR_BITS) + (slot - start);
                    while (x < RGB_SR_L) { x = (x << 8) | (uint32_t)GP.rans_bytes[p++]; }
                    out_sy[idx] = sy;
                }
                r_state[s] = x; r_ptr[s] = p;
            }
        };

        const uint64_t* ck_ptrs[RGB_N_SC];
        const uint32_t* cr_ptrs[RGB_N_SC];
        uint32_t c_sz[RGB_N_SC];
        for (int s = 0; s < RGB_N_SC; ++s) {
            ck_ptrs[s] = P.c_keys[s].data();
            cr_ptrs[s] = P.c_rep[s].data();
            c_sz[s]    = (uint32_t)P.c_keys[s].size();
        }
        const auto& T = oct_s3_tables();
        std::vector<int16_t> decY(n, 0), decCg(n, 0), decCo(n, 0);
        std::vector<int16_t> seY(n, 0), seCg(n, 0), seCo(n, 0);
        std::vector<uint8_t> decoded(n, 0);

        for (size_t wi = 0; wi < P.waves.size(); ++wi) {
            const auto& W = P.waves[wi];
            uint32_t M = (uint32_t)W.pts.size();
            if (wi == 0) {
                std::vector<uint8_t> ctx(M, 12);
                std::vector<uint32_t> uY(M), uCg(M), uCo(M);
                dec_srans64(GP.tbls[0], ctx.data(), M, uY.data());
                dec_srans64(GP.tbls[1], ctx.data(), M, uCg.data());
                dec_srans64(GP.tbls[2], ctx.data(), M, uCo.data());
                int64_t pY = 128, pCg = 0, pCo = 0;
                for (uint32_t k = 0; k < M; ++k) {
                    uint32_t idx = W.pts[k];
                    int64_t y = unfold_bounded_hd(uY[k], pY, 0, 255);
                    int64_t lo, hi; cg_bounds_hd(y, lo, hi);
                    int64_t cg = unfold_bounded_hd(uCg[k], pCg, lo, hi);
                    co_bounds_hd(y - (cg >> 1), lo, hi);
                    int64_t co = unfold_bounded_hd(uCo[k], pCo, lo, hi);
                    decY[idx] = (int16_t)y; decCg[idx] = (int16_t)cg; decCo[idx] = (int16_t)co;
                    seY[idx]  = (int16_t)i64_clamp(y - pY, -128, 128);
                    seCg[idx] = (int16_t)i64_clamp(cg - pCg, -128, 128);
                    seCo[idx] = (int16_t)i64_clamp(co - pCo, -128, 128);
                    decoded[idx] = 1;
                    pY = y; pCg = cg; pCo = co;
                }
                continue;
            }

            std::vector<P7NbExt> nbs(M);
            std::vector<uint32_t> miss_k;
            miss_k.reserve(M);
            if (GP.use_3dlz) {
                std::vector<P7CopyCands> cc(M);
                std::vector<uint8_t> cp_ctx(M), cp_sy(M);
                for (uint32_t k = 0; k < M; ++k) {
                    p7_find_nbs_hd(T.nb26, P.ukeys.data(), (uint32_t)n, decoded.data(), ck_ptrs, cr_ptrs, c_sz,
                                   decY.data(), decCg.data(), decCo.data(), P.is_dense, P.min_s, W.pts[k], W.shift, W.tier, nbs[k]);
                    p7_build_copy_cands_hd(nbs[k], decY.data(), decCg.data(), decCo.data(), W.tier, cc[k]);
                    cp_ctx[k] = cc[k].ctx;
                }
                dec_copy(GP.cptbl, cp_ctx.data(), M, cp_sy.data());
                for (uint32_t k = 0; k < M; ++k) {
                    if (cp_sy[k] > 0) {
                        uint32_t idx = W.pts[k];
                        int slot = (int)cp_sy[k] - 1;
                        decY[idx] = cc[k].y[slot]; decCg[idx] = cc[k].cg[slot]; decCo[idx] = cc[k].co[slot];
                        seY[idx] = seCg[idx] = seCo[idx] = 0;
                        decoded[idx] = 1;
                    } else {
                        miss_k.push_back(k);
                    }
                }
            } else {
                for (uint32_t k = 0; k < M; ++k) {
                    p7_find_nbs_hd(T.nb26, P.ukeys.data(), (uint32_t)n, decoded.data(), ck_ptrs, cr_ptrs, c_sz,
                                   decY.data(), decCg.data(), decCo.data(), P.is_dense, P.min_s, W.pts[k], W.shift, W.tier, nbs[k]);
                    miss_k.push_back(k);
                }
            }

            uint32_t n_act = (uint32_t)miss_k.size();
            if (n_act > 0) {
                const auto& ww = GP.ww[wi];
                std::vector<int16_t> pred(n_act), mY(n_act), mCg(n_act), eY(n_act), eCg(n_act);
                std::vector<uint8_t> ctx(n_act);
                std::vector<uint32_t> u(n_act);

                for (uint32_t a = 0; a < n_act; ++a) {
                    int64_t bq, pq[P7_NW], my; uint8_t c;
                    p7_feats_Y_hd(nbs[miss_k[a]], decY.data(), seY.data(), W.tier, bq, pq, my, c);
                    pred[a] = (int16_t)i64_clamp(blend7_q4_hd(bq, pq, ww.wY), 0, 255);
                    mY[a] = (int16_t)my; ctx[a] = c;
                }
                dec_srans64(GP.tbls[0], ctx.data(), n_act, u.data());
                for (uint32_t a = 0; a < n_act; ++a) {
                    uint32_t idx = W.pts[miss_k[a]];
                    int64_t y = unfold_bounded_hd(u[a], pred[a], 0, 255);
                    decY[idx] = (int16_t)y;
                    eY[a] = (int16_t)(y - pred[a]);
                    seY[idx] = (int16_t)i64_clamp(eY[a], -128, 128);
                }

                for (uint32_t a = 0; a < n_act; ++a) {
                    uint32_t k = miss_k[a], idx = W.pts[k];
                    int64_t bq, pq[P7_NW], mcg; uint8_t c;
                    p7_feats_Cg_hd(nbs[k], decY.data(), decCg.data(), seCg.data(), decY[idx], mY[a], eY[a], W.tier, bq, pq, mcg, c);
                    int64_t lo, hi; cg_bounds_hd(decY[idx], lo, hi);
                    pred[a] = (int16_t)i64_clamp(blend7_q4_hd(bq, pq, ww.wCg), lo, hi);
                    mCg[a] = (int16_t)mcg; ctx[a] = c;
                }
                dec_srans64(GP.tbls[1], ctx.data(), n_act, u.data());
                for (uint32_t a = 0; a < n_act; ++a) {
                    uint32_t idx = W.pts[miss_k[a]];
                    int64_t lo, hi; cg_bounds_hd(decY[idx], lo, hi);
                    int64_t cg = unfold_bounded_hd(u[a], pred[a], lo, hi);
                    decCg[idx] = (int16_t)cg;
                    eCg[a] = (int16_t)(cg - pred[a]);
                    seCg[idx] = (int16_t)i64_clamp(eCg[a], -128, 128);
                }

                for (uint32_t a = 0; a < n_act; ++a) {
                    uint32_t k = miss_k[a], idx = W.pts[k];
                    int64_t bq, pq[P7_NW]; uint8_t c;
                    p7_feats_Co_hd(nbs[k], decY.data(), decCg.data(), decCo.data(), seCo.data(), decY[idx], decCg[idx], mY[a], mCg[a], eY[a], eCg[a], W.tier, bq, pq, c);
                    int64_t lo, hi; co_bounds_hd(decY[idx] - (decCg[idx] >> 1), lo, hi);
                    pred[a] = (int16_t)i64_clamp(blend7_q4_hd(bq, pq, ww.wCo), lo, hi);
                    ctx[a] = c;
                }
                dec_srans64(GP.tbls[2], ctx.data(), n_act, u.data());
                for (uint32_t a = 0; a < n_act; ++a) {
                    uint32_t idx = W.pts[miss_k[a]];
                    int64_t lo, hi; co_bounds_hd(decY[idx] - (decCg[idx] >> 1), lo, hi);
                    int64_t co = unfold_bounded_hd(u[a], pred[a], lo, hi);
                    decCo[idx] = (int16_t)co;
                    seCo[idx] = (int16_t)i64_clamp(co - pred[a], -128, 128);
                    decoded[idx] = 1;
                }
            }
        }

        for (size_t i = 0; i < n; ++i) {
            uint32_t oi = P.order[i];
            int64_t r, g, b;
            ycgco_to_rgb_hd(decY[i], decCg[i], decCo[i], r, g, b);
            dR[oi] = r; dG[oi] = g; dB[oi] = b; outY[oi] = decY[i];
        }
        return true;
    }
};

} // namespace pcc4_gpu
