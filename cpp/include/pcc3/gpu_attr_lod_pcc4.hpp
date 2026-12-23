// PCC4 Track C — 100% Pure-Integer Deterministic GPU-Parallel Lossless 3D LoD RGB Codec
//   - Shared __host__ __device__ header (compiles identically under g++, clang++, and nvcc!)
//   - Zero external learned weights, zero floats, zero libm, zero hash tables (Morton binary search only!)
//   - Multi-Scale Coarse LoD (s=5..min_s) + 5-Wave 3D Parity Checkerboard (E0, E1, E2, E3, Odd 47.5%)
//   - Exhaustively verified exact reversible Y -> Cg -> Co with tight algebraic bounds + folded bounded tokens
//   - Edge-aware bilateral Y + Sharp-Squared Joint-Bilateral + CfL-3D Cg/Co + cross-channel |eY|/|eCg| contexts
//   - Shared 3-Channel 32-Context 56-Symbol Persistent 256-Stream (8-Warp) 11-bit rANS
#pragma once
#include "gpu_octree_pcc4.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pcc4_gpu {

static constexpr uint32_t RGB_SR_BITS = 11;
static constexpr uint32_t RGB_SR_M    = 1u << RGB_SR_BITS; // 2048
static constexpr uint32_t RGB_SR_MASK = RGB_SR_M - 1u;
static constexpr uint32_t RGB_SR_L    = 1u << 16;
static constexpr uint32_t RGB_SR_S    = 256; // 8 full GPU warps
static constexpr uint32_t RGB_SR_SYMS = 56;
static constexpr uint32_t RGB_SR_CTXS = 32;
static constexpr int      RGB_N_SC    = 7;

PCC4_HD PCC4_FI int64_t i64_abs(int64_t v) { return v < 0 ? -v : v; }
PCC4_HD PCC4_FI int64_t i64_min(int64_t a, int64_t b) { return a < b ? a : b; }
PCC4_HD PCC4_FI int64_t i64_max(int64_t a, int64_t b) { return a > b ? a : b; }
PCC4_HD PCC4_FI int64_t i64_clamp(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

PCC4_HD PCC4_FI void rgb_to_ycgco_hd(int64_t r, int64_t g, int64_t b, int64_t& y, int64_t& cg, int64_t& co) {
    co = r - b;
    int64_t t = b + (co >> 1);
    cg = g - t;
    y  = t + (cg >> 1);
}
PCC4_HD PCC4_FI void ycgco_to_rgb_hd(int64_t y, int64_t cg, int64_t co, int64_t& r, int64_t& g, int64_t& b) {
    int64_t t = y - (cg >> 1);
    g = cg + t;
    b = t - (co >> 1);
    r = b + co;
}
PCC4_HD PCC4_FI void cg_bounds_hd(int64_t y, int64_t& lo, int64_t& hi) {
    lo = i64_max(-2 * y - 1, 2 * (y - 255));
    hi = i64_min(2 * (255 - y), 2 * y + 1);
}
PCC4_HD PCC4_FI void co_bounds_hd(int64_t t, int64_t& lo, int64_t& hi) {
    lo = i64_max(-2 * t - 1, 2 * (t - 255));
    hi = i64_min(2 * (255 - t), 2 * t + 1);
}

PCC4_HD PCC4_FI uint32_t fold_bounded_hd(int64_t val, int64_t pred, int64_t lo, int64_t hi) {
    pred = i64_clamp(pred, lo, hi);
    int64_t d = val - pred;
    int64_t mp = hi - pred, mn = pred - lo;
    int64_t mn_side = i64_min(mp, mn);
    int64_t ad = i64_abs(d);
    if (ad <= mn_side) return (d == 0) ? 0u : (uint32_t)(d > 0 ? (2 * ad - 1) : (2 * ad));
    return (uint32_t)(mn_side + ad);
}
PCC4_HD PCC4_FI int64_t unfold_bounded_hd(uint32_t u, int64_t pred, int64_t lo, int64_t hi) {
    pred = i64_clamp(pred, lo, hi);
    if (u == 0) return pred;
    int64_t mp = hi - pred, mn = pred - lo;
    int64_t mn_side = i64_min(mp, mn);
    if ((int64_t)u <= 2 * mn_side) {
        int64_t mag = (int64_t)((u + 1u) >> 1);
        return (u & 1u) ? (pred + mag) : (pred - mag);
    }
    int64_t mag = (int64_t)u - mn_side;
    return (mp >= mn) ? (pred + mag) : (pred - mag);
}

struct RgbUTok { uint8_t sym, nbits; uint16_t extra; };
PCC4_HD PCC4_FI RgbUTok enc_utok_hd(uint32_t u) {
    if (u < 32u) return {(uint8_t)u, 0, 0};
#ifdef __CUDA_ARCH__
    int bl = 32 - __clz((int)u);
#else
    int bl = 32 - __builtin_clz(u);
#endif
    int nb = bl - 3;
    uint32_t sub = (u >> nb) & 3u;
    return {(uint8_t)(32 + (bl - 6) * 4 + sub), (uint8_t)nb, (uint16_t)(u & ((1u << nb) - 1u))};
}
PCC4_HD PCC4_FI uint32_t dec_utok_hd(uint8_t sym, uint16_t ex) {
    if (sym < 32u) return sym;
    int s = sym - 32, bl = 6 + (s >> 2), sub = s & 3, nb = bl - 3;
    return ((4u | (uint32_t)sub) << nb) | (uint32_t)ex;
}
PCC4_HD PCC4_FI uint8_t utok_nbits_hd(uint8_t sym) {
    return (sym < 32u) ? 0u : (uint8_t)(3 + ((sym - 32) >> 2));
}

struct RgbSymTable32 {
    uint16_t freq[RGB_SR_CTXS][RGB_SR_SYMS];
    uint16_t cdf[RGB_SR_CTXS][RGB_SR_SYMS + 1];
    uint8_t  sym_lut[RGB_SR_CTXS][RGB_SR_M];

    inline void build_from_counts(const uint32_t cnt[RGB_SR_CTXS][RGB_SR_SYMS]) {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t c = 0; c < RGB_SR_CTXS; ++c) {
            uint64_t tot = 0;
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) tot += cnt[c][s];
            if (tot == 0) {
                for (uint32_t s = 0; s < 32; ++s) freq[c][s] = 64;
                finalize_ctx(c);
                continue;
            }
            uint32_t sum = 0;
            int max_s = 0;
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) {
                if (cnt[c][s] == 0) { freq[c][s] = 0; continue; }
                uint32_t f = (uint32_t)((cnt[c][s] * (uint64_t)RGB_SR_M + (tot >> 1)) / tot);
                if (f < 1u) f = 1u;
                freq[c][s] = (uint16_t)f;
                sum += f;
                if (freq[c][s] > freq[c][max_s]) max_s = (int)s;
            }
            while (sum > RGB_SR_M) {
                int best = max_s;
                for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) if (freq[c][s] > freq[c][best]) best = (int)s;
                --freq[c][best]; --sum;
            }
            while (sum < RGB_SR_M) { ++freq[c][max_s]; ++sum; }
            finalize_ctx(c);
        }
    }
    inline void finalize_ctx(uint32_t c) {
        uint32_t acc = 0;
        for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) {
            cdf[c][s] = (uint16_t)acc;
            for (uint32_t k = acc; k < acc + freq[c][s]; ++k) sym_lut[c][k] = (uint8_t)s;
            acc += freq[c][s];
        }
        cdf[c][RGB_SR_SYMS] = RGB_SR_M;
    }
    inline void serialize(BitBufW& bw) const {
        for (uint32_t c = 0; c < RGB_SR_CTXS; ++c) {
            bool is_def = true;
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s)
                if (freq[c][s] != (s < 32 ? 64u : 0u)) { is_def = false; break; }
            bw.put_bit(is_def ? 0u : 1u);
            if (is_def) continue;
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) bw.put_bit(freq[c][s] != 0 ? 1u : 0u);
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) if (freq[c][s] != 0) bw.put_bits(freq[c][s] - 1u, 11);
        }
    }
    inline void deserialize(BitBufR& br) {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t c = 0; c < RGB_SR_CTXS; ++c) {
            if (!br.get_bit()) {
                for (uint32_t s = 0; s < 32; ++s) freq[c][s] = 64;
                finalize_ctx(c);
                continue;
            }
            uint8_t present[RGB_SR_SYMS];
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s) present[s] = (uint8_t)br.get_bit();
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s)
                if (present[s]) freq[c][s] = (uint16_t)(br.get_bits(11) + 1u);
            finalize_ctx(c);
        }
    }
};

struct RgbNb { uint32_t id; int32_t d2; int8_t dir; };

PCC4_HD PCC4_FI int rgb_sp_bin8(int64_t sp) {
    if (sp == 0) return 0;
    if (sp <= 2) return 1;
    if (sp <= 5) return 2;
    if (sp <= 10) return 3;
    if (sp <= 18) return 4;
    if (sp <= 30) return 5;
    if (sp <= 52) return 6;
    return 7;
}
PCC4_HD PCC4_FI int rgb_sp_bin4(int64_t sp) {
    if (sp <= 2) return 0;
    if (sp <= 8) return 1;
    if (sp <= 22) return 2;
    return 3;
}
PCC4_HD PCC4_FI int rgb_err_bin4(int64_t ae) {
    if (ae <= 1) return 0;
    if (ae <= 4) return 1;
    if (ae <= 12) return 2;
    return 3;
}

// Shared __host__ __device__ 3D neighbor lookup (ZERO hash tables, pure Morton binary search!)
PCC4_HD PCC4_FI int rgb_find_3d_nbs_hd(
    const int8_t nb26[26][3],
    const uint64_t* ukeys, uint32_t N, const uint8_t* decoded,
    const uint64_t* const c_keys[RGB_N_SC], const uint32_t* const c_rep[RGB_N_SC], const uint32_t c_sz[RGB_N_SC],
    bool is_dense, int min_s, uint32_t m_idx, int cur_shift, RgbNb out[16])
{
    uint64_t k0 = ukeys[m_idx];
    int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
    int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
    int32_t z0 = (int32_t)compact3_u21(k0);
    RgbNb tmp[32];
    int cnt = 0;

    if (cur_shift == 0) {
        // Check co-located duplicate point (same Morton key!) first if decoded
        if (m_idx > 0 && ukeys[m_idx - 1] == k0 && decoded[m_idx - 1]) {
            out[0] = {m_idx - 1, 1, -1};
            return 1;
        }
        if (m_idx + 1 < N && ukeys[m_idx + 1] == k0 && decoded[m_idx + 1]) {
            out[0] = {m_idx + 1, 1, -1};
            return 1;
        }
        for (int k = 0; k < 6; ++k) {
            int32_t nx = x0 + nb26[k][0], ny = y0 + nb26[k][1], nz = z0 + nb26[k][2];
            if (nx < 0 || ny < 0 || nz < 0) continue;
            int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
            if (j >= 0 && decoded[j] && cnt < 28) tmp[cnt++] = {(uint32_t)j, 1, (int8_t)k};
        }
        for (int k = 6; k < 18; ++k) {
            int32_t nx = x0 + nb26[k][0], ny = y0 + nb26[k][1], nz = z0 + nb26[k][2];
            if (nx < 0 || ny < 0 || nz < 0) continue;
            int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
            if (j >= 0 && decoded[j] && cnt < 28) tmp[cnt++] = {(uint32_t)j, 2, -1};
        }
        if (cnt < 6) {
            for (int k = 18; k < 26; ++k) {
                int32_t nx = x0 + nb26[k][0], ny = y0 + nb26[k][1], nz = z0 + nb26[k][2];
                if (nx < 0 || ny < 0 || nz < 0) continue;
                int32_t j = find_morton_sorted(ukeys, N, morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), m_idx);
                if (j >= 0 && decoded[j] && cnt < 28) tmp[cnt++] = {(uint32_t)j, 3, -1};
            }
        }
        if (cnt >= 4 && is_dense) {
            int out_c = cnt < 16 ? cnt : 16;
            for (int t = 0; t < out_c; ++t) out[t] = tmp[t];
            return out_c;
        }
    }

    int s0 = (cur_shift == 0) ? min_s : (cur_shift + 1 < RGB_N_SC ? cur_shift + 1 : RGB_N_SC - 1);
    int target = (cur_shift == 0) ? 8 : 6;
    for (int s = s0; s < RGB_N_SC && cnt < target; ++s) {
        uint32_t M = c_sz[s];
        if (M == 0) continue;
        const uint64_t* ck_arr = c_keys[s];
        const uint32_t* cr_arr = c_rep[s];
        int32_t gx = x0 >> s, gy = y0 >> s, gz = z0 >> s;
        auto try_c = [&](int32_t cx, int32_t cy, int32_t cz) {
            if (cx < 0 || cy < 0 || cz < 0) return;
            uint64_t ck = morton3_u21((uint32_t)cx, (uint32_t)cy, (uint32_t)cz);
            uint32_t lo = 0, hi = M;
            while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (ck_arr[mid] < ck) lo = mid + 1u; else hi = mid; }
            if (lo < M && ck_arr[lo] == ck) {
                uint32_t j = cr_arr[lo];
                if (!decoded[j] || j == m_idx) return;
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
        // Deterministic selection of smallest-10 (exact same order on CPU & CUDA!)
        for (int a = 0; a < 10; ++a) {
            int best = a;
            for (int b = a + 1; b < cnt; ++b) {
                if (tmp[b].d2 < tmp[best].d2 || (tmp[b].d2 == tmp[best].d2 && tmp[b].id < tmp[best].id))
                    best = b;
            }
            if (best != a) { RgbNb sw = tmp[a]; tmp[a] = tmp[best]; tmp[best] = sw; }
        }
        cnt = 10;
    }
    int out_c = cnt < 16 ? cnt : 16;
    for (int t = 0; t < out_c; ++t) out[t] = tmp[t];
    return out_c;
}

PCC4_HD PCC4_FI void rgb_predict_Y_hd(
    const RgbNb* nbs, int ncnt, const int16_t* decY, int64_t fallbackY, int tier,
    int64_t& out_pred, int64_t& out_meanY, uint8_t& out_ctx)
{
    if (ncnt == 0) { out_pred = out_meanY = fallbackY; out_ctx = (uint8_t)((tier << 3) | 6); return; }
    int64_t mn = 1000, mx = -1000, idwN = 0, idwD = 0;
    int min_d2 = 1000000;
    int64_t faceY[6] = {-1,-1,-1,-1,-1,-1};
    int64_t vals[16];
    for (int t = 0; t < ncnt; ++t) {
        int64_t y = decY[nbs[t].id];
        vals[t] = y;
        if (y < mn) mn = y;
        if (y > mx) mx = y;
        if (nbs[t].d2 < min_d2) min_d2 = nbs[t].d2;
        if (nbs[t].dir >= 0) faceY[nbs[t].dir] = y;
        int64_t d2 = (nbs[t].d2 < 1) ? 1 : (int64_t)nbs[t].d2;
        int64_t w = i64_max(1, 4096LL / (d2 * d2));
        idwN += w * y;
        idwD += w;
    }
    out_meanY = (idwN + (idwD >> 1)) / idwD;
    out_ctx = (uint8_t)((tier << 3) | rgb_sp_bin8(mx - mn));
    if (ncnt == 1) { out_pred = vals[0]; return; }

    int64_t tmp[16];
    int mc = 0;
    for (int t = 0; t < ncnt; ++t) if (nbs[t].d2 == min_d2) tmp[mc++] = vals[t];
    if (mc < 3) { mc = ncnt; for (int t = 0; t < ncnt; ++t) tmp[t] = vals[t]; }
    // Deterministic insertion sort (max 16 items, zero STL call on device!)
    for (int a = 1; a < mc; ++a) {
        int64_t key = tmp[a];
        int b = a - 1;
        while (b >= 0 && tmp[b] > key) { tmp[b + 1] = tmp[b]; --b; }
        tmp[b + 1] = key;
    }
    int64_t med = (mc & 1) ? tmp[mc >> 1] : ((tmp[(mc >> 1) - 1] + tmp[mc >> 1] + 1) >> 1);

    int64_t axis_boost[3] = {16, 16, 16};
    int64_t best_diff = 1000000, best_pair = med;
    for (int a = 0; a < 3; ++a) {
        if (faceY[a * 2] >= 0 && faceY[a * 2 + 1] >= 0) {
            int64_t diff = i64_abs(faceY[a * 2] - faceY[a * 2 + 1]);
            axis_boost[a] = 256 / (3 + diff);
            if (diff < best_diff) {
                best_diff = diff;
                best_pair = (faceY[a * 2] + faceY[a * 2 + 1] + 1) >> 1;
            }
        }
    }
    int64_t num = 0, den = 0;
    for (int t = 0; t < ncnt; ++t) {
        int64_t d2 = (nbs[t].d2 < 1) ? 1 : (int64_t)nbs[t].d2;
        int64_t w = i64_max(1, (4096LL / (d2 * d2)) * (64LL / (5 + i64_abs(vals[t] - med))));
        if (nbs[t].dir >= 0) {
            int a = nbs[t].dir >> 1;
            if (faceY[a * 2] >= 0 && faceY[a * 2 + 1] >= 0) w = i64_max(1, (w * axis_boost[a]) >> 4);
        }
        num += w * vals[t];
        den += w;
    }
    int64_t bil = (num + (den >> 1)) / den;
    out_pred = (best_diff < 8) ? ((bil * 3 + best_pair + 2) >> 2) : bil;
}

PCC4_HD PCC4_FI void rgb_predict_Cg_hd(
    const RgbNb* nbs, int ncnt, const int16_t* decY, const int16_t* decCg,
    int64_t recY, int64_t meanY, int64_t eY, int64_t fallbackCg, int tier,
    int64_t& out_pred, int64_t& out_meanCg, uint8_t& out_ctx)
{
    int eb = rgb_err_bin4(i64_abs(eY));
    int tb = (tier >= 3) ? 1 : 0;
    if (ncnt == 0) { out_pred = out_meanCg = fallbackCg; out_ctx = (uint8_t)((tb << 4) | 12 | eb); return; }
    int64_t mn = 1000, mx = -1000, n_sh = 0, d_sh = 0, idwN = 0, idwD = 0;
    for (int t = 0; t < ncnt; ++t) {
        uint32_t j = nbs[t].id;
        int64_t yj = decY[j], cgj = decCg[j];
        if (cgj < mn) mn = cgj;
        if (cgj > mx) mx = cgj;
        int64_t wd = i64_max(1, 4096LL / (nbs[t].d2 < 1 ? 1 : (int64_t)nbs[t].d2));
        int64_t dy = i64_abs(recY - yj);
        int64_t w_sh = i64_max(1, (wd * 256LL) / (4 + dy * dy));
        n_sh += w_sh * cgj; d_sh += w_sh;
        idwN += wd * cgj; idwD += wd;
    }
    out_meanCg = (idwN >= 0) ? ((idwN + (idwD >> 1)) / idwD) : -((-idwN + (idwD >> 1)) / idwD);
    out_ctx = (uint8_t)((tb << 4) | (rgb_sp_bin4(mx - mn) << 2) | eb);
    int64_t jbil = (n_sh >= 0) ? ((n_sh + (d_sh >> 1)) / d_sh) : -((-n_sh + (d_sh >> 1)) / d_sh);
    if (ncnt >= 3) {
        int64_t cov = 0, var = 0;
        for (int t = 0; t < ncnt; ++t) {
            uint32_t j = nbs[t].id;
            int64_t wd = i64_max(1, 4096LL / (nbs[t].d2 < 1 ? 1 : (int64_t)nbs[t].d2));
            int64_t cy = decY[j] - meanY, cc = decCg[j] - out_meanCg;
            cov += wd * cy * cc; var += wd * cy * cy;
        }
        int64_t beta = i64_clamp((cov << 8) / (var + 4096LL * 64LL), -384, 384);
        int64_t cfl = out_meanCg + ((beta * (recY - meanY)) >> 8);
        out_pred = (jbil * 3 + cfl + 2) >> 2;
    } else {
        out_pred = jbil;
    }
}

PCC4_HD PCC4_FI void rgb_predict_Co_hd(
    const RgbNb* nbs, int ncnt, const int16_t* decY, const int16_t* decCg, const int16_t* decCo,
    int64_t recY, int64_t recCg, int64_t meanY, int64_t meanCg, int64_t eY, int64_t eCg,
    int64_t fallbackCo, int tier, int64_t& out_pred, uint8_t& out_ctx)
{
    int eb = rgb_err_bin4((i64_abs(eY) + i64_abs(eCg) + 1) >> 1);
    int tb = (tier >= 3) ? 1 : 0;
    if (ncnt == 0) { out_pred = fallbackCo; out_ctx = (uint8_t)((tb << 4) | 12 | eb); return; }
    int64_t mn = 1000, mx = -1000, n_sh = 0, d_sh = 0, idwN = 0, idwD = 0;
    for (int t = 0; t < ncnt; ++t) {
        uint32_t j = nbs[t].id;
        int64_t yj = decY[j], cgj = decCg[j], coj = decCo[j];
        if (coj < mn) mn = coj;
        if (coj > mx) mx = coj;
        int64_t wd = i64_max(1, 4096LL / (nbs[t].d2 < 1 ? 1 : (int64_t)nbs[t].d2));
        int64_t dy = i64_abs(recY - yj), dcg = i64_abs(recCg - cgj);
        int64_t w_sh = i64_max(1, (wd * 256LL) / (4 + dy * dy + dcg * dcg));
        n_sh += w_sh * coj; d_sh += w_sh;
        idwN += wd * coj; idwD += wd;
    }
    int64_t meanCo = (idwN >= 0) ? ((idwN + (idwD >> 1)) / idwD) : -((-idwN + (idwD >> 1)) / idwD);
    out_ctx = (uint8_t)((tb << 4) | (rgb_sp_bin4(mx - mn) << 2) | eb);
    int64_t jbil = (n_sh >= 0) ? ((n_sh + (d_sh >> 1)) / d_sh) : -((-n_sh + (d_sh >> 1)) / d_sh);
    if (ncnt >= 3) {
        int64_t cov_y = 0, var_y = 0, cov_c = 0, var_c = 0;
        for (int t = 0; t < ncnt; ++t) {
            uint32_t j = nbs[t].id;
            int64_t wd = i64_max(1, 4096LL / (nbs[t].d2 < 1 ? 1 : (int64_t)nbs[t].d2));
            int64_t cy = decY[j] - meanY, cg = decCg[j] - meanCg, co = decCo[j] - meanCo;
            cov_y += wd * cy * co; var_y += wd * cy * cy;
            cov_c += wd * cg * co; var_c += wd * cg * cg;
        }
        int64_t by = i64_clamp((cov_y << 8) / (var_y + 4096LL * 64LL), -384, 384);
        int64_t bc = i64_clamp((cov_c << 8) / (var_c + 4096LL * 64LL), -384, 384);
        int64_t cfl = meanCo + ((by * (recY - meanY) + bc * (recCg - meanCg)) >> 9);
        out_pred = (jbil * 3 + cfl + 2) >> 2;
    } else {
        out_pred = jbil;
    }
}

struct RgbWavePlan {
    bool is_dense = true;
    int  min_s = 2;
    std::vector<uint64_t> ukeys;
    std::vector<uint32_t> order;
    struct Wave { int shift; int tier; std::vector<uint32_t> pts; };
    std::vector<Wave> waves;
    std::vector<uint64_t> c_keys[RGB_N_SC];
    std::vector<uint32_t> c_rep[RGB_N_SC];
};

struct RgbGpuParsed {
    RgbSymTable32 tbls[3];
    uint32_t stream_off[RGB_SR_S + 1]{};
    const uint8_t* rans_bytes = nullptr;
    size_t rans_len = 0;
};

class RgbLodGpuPcc4 {
public:
    static inline bool is_u8_rgb(const int64_t* R, const int64_t* G, const int64_t* B, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if ((uint64_t)R[i] > 255ull || (uint64_t)G[i] > 255ull || (uint64_t)B[i] > 255ull) return false;
        }
        return true;
    }

    static inline bool fits_u21(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
        if (n == 0) return true;
        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        return ((uint64_t)(xmax - xmin) <= 0x1FFFFFull &&
                (uint64_t)(ymax - ymin) <= 0x1FFFFFull &&
                (uint64_t)(zmax - zmin) <= 0x1FFFFFull);
    }

    static RgbWavePlan build_plan(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
        RgbWavePlan P;
        if (n == 0) return P;
        int64_t xmin = X[0], ymin = Y[0], zmin = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
        }
        std::vector<std::pair<uint64_t, uint32_t>> mk(n);
        for (size_t i = 0; i < n; ++i)
            mk[i] = {morton3_u21((uint32_t)(X[i] - xmin), (uint32_t)(Y[i] - ymin), (uint32_t)(Z[i] - zmin)), (uint32_t)i};
        std::sort(mk.begin(), mk.end());
        P.ukeys.resize(n);
        P.order.resize(n);
        for (size_t i = 0; i < n; ++i) { P.ukeys[i] = mk[i].first; P.order[i] = mk[i].second; }

        const auto& T = oct_s3_tables();
        size_t hits = 0, samps = 0, step = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += step) {
            ++samps;
            uint64_t k0 = P.ukeys[i];
            int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
            int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
            int32_t z0 = (int32_t)compact3_u21(k0);
            for (int nb = 0; nb < 6; ++nb) {
                int32_t nx = x0 + T.nb26[nb][0], ny = y0 + T.nb26[nb][1], nz = z0 + T.nb26[nb][2];
                if (nx >= 0 && ny >= 0 && nz >= 0 &&
                    find_morton_sorted(P.ukeys.data(), (uint32_t)n,
                                       morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), (uint32_t)i) >= 0) {
                    ++hits; break;
                }
            }
        }
        P.is_dense = (hits * 10 >= samps * 6);
        P.min_s = P.is_dense ? 2 : 1;

        std::vector<uint8_t> assigned(n, 0);
        for (int s = 5; s >= P.min_s; --s) {
            uint32_t sh = (uint32_t)(3 * s);
            std::vector<uint32_t> pts;
            for (uint32_t i = 0; i < (uint32_t)n; ++i) {
                if (i == 0 || (P.ukeys[i] >> sh) != (P.ukeys[i - 1] >> sh)) {
                    P.c_keys[s].push_back(P.ukeys[i] >> sh);
                    P.c_rep[s].push_back(i);
                    if (!assigned[i]) { assigned[i] = 1; pts.push_back(i); }
                }
            }
            if (!pts.empty()) P.waves.push_back({s, (s >= 4 ? 0 : 1), std::move(pts)});
        }
        {
            uint32_t sh = 18;
            for (uint32_t i = 0; i < (uint32_t)n; ++i) {
                if (i == 0 || (P.ukeys[i] >> sh) != (P.ukeys[i - 1] >> sh)) {
                    P.c_keys[6].push_back(P.ukeys[i] >> sh);
                    P.c_rep[6].push_back(i);
                }
            }
        }
        std::vector<uint32_t> we[4], wodd;
        for (uint32_t i = 0; i < (uint32_t)n; ++i) {
            if (assigned[i]) continue;
            uint32_t oct = (uint32_t)(P.ukeys[i] & 7ull);
            if (__builtin_popcount(oct) & 1) wodd.push_back(i);
            else {
                int ei = (oct == 0) ? 0 : (oct == 3 ? 1 : (oct == 5 ? 2 : 3));
                we[ei].push_back(i);
            }
        }
        for (int e = 0; e < 4; ++e) if (!we[e].empty()) P.waves.push_back({0, 2, std::move(we[e])});
        if (!wodd.empty()) P.waves.push_back({0, 3, std::move(wodd)});
        return P;
    }

    static std::vector<uint8_t> encode(
        const int64_t* X, const int64_t* Y, const int64_t* Z,
        const int64_t* R, const int64_t* G, const int64_t* B,
        std::vector<int64_t>& outY, size_t n)
    {
        outY.assign(n, 0);
        BitBufW out;
        if (n == 0) return out.buf;

        RgbWavePlan P = build_plan(X, Y, Z, n);
        std::vector<int16_t> tY(n), tCg(n), tCo(n);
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
            c_sz[s] = (uint32_t)P.c_keys[s].size();
        }
        const auto& T = oct_s3_tables();
        std::vector<uint8_t> decoded(n, 0);
        struct Slice { int ch; std::vector<uint8_t> ctx, sym; std::vector<uint16_t> ex; };
        std::vector<Slice> slices;
        uint32_t cnt[3][RGB_SR_CTXS][RGB_SR_SYMS]{};

        for (size_t wi = 0; wi < P.waves.size(); ++wi) {
            const auto& W = P.waves[wi];
            uint32_t M = (uint32_t)W.pts.size();
            Slice slY{0, {}, {}, {}}, slCg{1, {}, {}, {}}, slCo{2, {}, {}, {}};
            slY.ctx.resize(M); slY.sym.resize(M); slY.ex.resize(M);
            slCg.ctx.resize(M); slCg.sym.resize(M); slCg.ex.resize(M);
            slCo.ctx.resize(M); slCo.sym.resize(M); slCo.ex.resize(M);

            for (uint32_t k = 0; k < M; ++k) {
                uint32_t idx = W.pts[k];
                int64_t pY, meanY, pCg, meanCg, pCo;
                uint8_t cY, cCg, cCo;
                if (wi == 0) {
                    pY = meanY = (k == 0) ? 128 : tY[W.pts[k - 1]];
                    pCg = meanCg = (k == 0) ? 0 : tCg[W.pts[k - 1]];
                    pCo = (k == 0) ? 0 : tCo[W.pts[k - 1]];
                    cY = 6; cCg = 12; cCo = 12;
                } else {
                    RgbNb nbs[16];
                    int ncnt = rgb_find_3d_nbs_hd(T.nb26, P.ukeys.data(), (uint32_t)n, decoded.data(),
                                                  ck_ptrs, cr_ptrs, c_sz, P.is_dense, P.min_s, idx, W.shift, nbs);
                    rgb_predict_Y_hd(nbs, ncnt, tY.data(), 128, W.tier, pY, meanY, cY);
                    int64_t eY = tY[idx] - pY;
                    rgb_predict_Cg_hd(nbs, ncnt, tY.data(), tCg.data(), tY[idx], meanY, eY, 0, W.tier, pCg, meanCg, cCg);
                    int64_t eCg = tCg[idx] - pCg;
                    rgb_predict_Co_hd(nbs, ncnt, tY.data(), tCg.data(), tCo.data(), tY[idx], tCg[idx],
                                      meanY, meanCg, eY, eCg, 0, W.tier, pCo, cCo);
                }
                RgbUTok tkY = enc_utok_hd(fold_bounded_hd(tY[idx], pY, 0, 255));
                slY.ctx[k] = cY; slY.sym[k] = tkY.sym; slY.ex[k] = tkY.extra; ++cnt[0][cY][tkY.sym];

                int64_t loCg, hiCg; cg_bounds_hd(tY[idx], loCg, hiCg);
                RgbUTok tkCg = enc_utok_hd(fold_bounded_hd(tCg[idx], pCg, loCg, hiCg));
                slCg.ctx[k] = cCg; slCg.sym[k] = tkCg.sym; slCg.ex[k] = tkCg.extra; ++cnt[1][cCg][tkCg.sym];

                int64_t loCo, hiCo; co_bounds_hd(tY[idx] - (tCg[idx] >> 1), loCo, hiCo);
                RgbUTok tkCo = enc_utok_hd(fold_bounded_hd(tCo[idx], pCo, loCo, hiCo));
                slCo.ctx[k] = cCo; slCo.sym[k] = tkCo.sym; slCo.ex[k] = tkCo.extra; ++cnt[2][cCo][tkCo.sym];
            }
            slices.push_back(std::move(slY));
            slices.push_back(std::move(slCg));
            slices.push_back(std::move(slCo));
            for (uint32_t idx : W.pts) decoded[idx] = 1;
        }

        RgbSymTable32 tbls[3];
        for (int ch = 0; ch < 3; ++ch) {
            tbls[ch].build_from_counts(cnt[ch]);
            tbls[ch].serialize(out);
        }

        std::vector<uint8_t> sbuf[RGB_SR_S];
        for (uint32_t s = 0; s < RGB_SR_S; ++s) {
            uint32_t x = RGB_SR_L;
            for (int si = (int)slices.size() - 1; si >= 0; --si) {
                const auto& sl = slices[(size_t)si];
                const auto& tbl = tbls[sl.ch];
                uint32_t mcnt = (uint32_t)sl.sym.size();
                if (s >= mcnt) continue;
                uint32_t k_max = (mcnt - 1u - s) / RGB_SR_S;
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
            for (int b = 0; b < 4; ++b) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
            std::reverse(sbuf[s].begin(), sbuf[s].end());
        }
        size_t rtot = 0;
        for (uint32_t s = 0; s < RGB_SR_S; ++s) { out.put_u32_le((uint32_t)sbuf[s].size()); rtot += sbuf[s].size(); }
        out.put_u32_le((uint32_t)rtot);
        for (uint32_t s = 0; s < RGB_SR_S; ++s) out.put_bytes(sbuf[s].data(), sbuf[s].size());
        return out.buf;
    }

    static bool parse(const uint8_t* data, size_t len, RgbGpuParsed& P) {
        BitBufR br{data, len, 0, true};
        for (int ch = 0; ch < 3; ++ch) P.tbls[ch].deserialize(br);
        uint32_t acc = 0;
        for (uint32_t s = 0; s < RGB_SR_S; ++s) {
            P.stream_off[s] = acc;
            acc += br.get_u32_le();
        }
        P.stream_off[RGB_SR_S] = acc;
        uint32_t rtot = br.get_u32_le();
        if (!br.ok || rtot != acc) return false;
        P.rans_bytes = br.get_bytes_ptr(rtot);
        P.rans_len = rtot;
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
        RgbGpuParsed GP;
        if (!parse(data, len, GP)) return false;

        RgbWavePlan P = build_plan(X, Y, Z, n);
        uint32_t r_state[RGB_SR_S], r_ptr[RGB_SR_S];
        for (uint32_t s = 0; s < RGB_SR_S; ++s) {
            uint32_t p = GP.stream_off[s];
            r_state[s] = ((uint32_t)GP.rans_bytes[p] << 24) | ((uint32_t)GP.rans_bytes[p + 1] << 16)
                       | ((uint32_t)GP.rans_bytes[p + 2] << 8) | (uint32_t)GP.rans_bytes[p + 3];
            r_ptr[s] = p + 4u;
        }
        auto decode_slice = [&](const RgbSymTable32& tbl, const uint8_t* ctx, uint32_t cnt, uint32_t* out_u) {
            uint32_t active_s = std::min(RGB_SR_S, cnt);
            for (uint32_t s = 0; s < active_s; ++s) {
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
                    uint8_t nb = utok_nbits_hd(sy);
                    uint16_t ex = 0;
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

        const uint64_t* ck_ptrs[RGB_N_SC];
        const uint32_t* cr_ptrs[RGB_N_SC];
        uint32_t c_sz[RGB_N_SC];
        for (int s = 0; s < RGB_N_SC; ++s) {
            ck_ptrs[s] = P.c_keys[s].data();
            cr_ptrs[s] = P.c_rep[s].data();
            c_sz[s] = (uint32_t)P.c_keys[s].size();
        }
        const auto& T = oct_s3_tables();
        std::vector<int16_t> decY(n, 0), decCg(n, 0), decCo(n, 0);
        std::vector<uint8_t> decoded(n, 0);

        for (size_t wi = 0; wi < P.waves.size(); ++wi) {
            const auto& W = P.waves[wi];
            uint32_t M = (uint32_t)W.pts.size();
            if (wi == 0) {
                std::vector<uint8_t> cY(M, 6), cC(M, 12);
                std::vector<uint32_t> uY(M), uCg(M), uCo(M);
                decode_slice(GP.tbls[0], cY.data(), M, uY.data());
                decode_slice(GP.tbls[1], cC.data(), M, uCg.data());
                decode_slice(GP.tbls[2], cC.data(), M, uCo.data());
                for (uint32_t k = 0; k < M; ++k) {
                    uint32_t idx = W.pts[k];
                    int64_t pY = (k == 0) ? 128 : decY[W.pts[k - 1]];
                    int64_t pCg = (k == 0) ? 0 : decCg[W.pts[k - 1]];
                    int64_t pCo = (k == 0) ? 0 : decCo[W.pts[k - 1]];
                    int64_t y = unfold_bounded_hd(uY[k], pY, 0, 255);
                    int64_t loCg, hiCg; cg_bounds_hd(y, loCg, hiCg);
                    int64_t cg = unfold_bounded_hd(uCg[k], pCg, loCg, hiCg);
                    int64_t loCo, hiCo; co_bounds_hd(y - (cg >> 1), loCo, hiCo);
                    int64_t co = unfold_bounded_hd(uCo[k], pCo, loCo, hiCo);
                    decY[idx] = (int16_t)y; decCg[idx] = (int16_t)cg; decCo[idx] = (int16_t)co;
                    decoded[idx] = 1;
                }
            } else {
                std::vector<RgbNb> all_nbs((size_t)M * 16);
                std::vector<uint8_t> nb_cnt(M, 0), ctx(M, 0);
                std::vector<int64_t> pred(M, 0), meanY(M, 0), meanCg(M, 0), eY_v(M, 0), eCg_v(M, 0);
                std::vector<uint32_t> u(M, 0);
                for (uint32_t k = 0; k < M; ++k) {
                    int nc = rgb_find_3d_nbs_hd(T.nb26, P.ukeys.data(), (uint32_t)n, decoded.data(),
                                                ck_ptrs, cr_ptrs, c_sz, P.is_dense, P.min_s, W.pts[k], W.shift,
                                                &all_nbs[(size_t)k * 16]);
                    nb_cnt[k] = (uint8_t)nc;
                    rgb_predict_Y_hd(&all_nbs[(size_t)k * 16], nc, decY.data(), 128, W.tier, pred[k], meanY[k], ctx[k]);
                }
                decode_slice(GP.tbls[0], ctx.data(), M, u.data());
                for (uint32_t k = 0; k < M; ++k) {
                    int64_t y = unfold_bounded_hd(u[k], pred[k], 0, 255);
                    decY[W.pts[k]] = (int16_t)y; eY_v[k] = y - pred[k];
                }
                for (uint32_t k = 0; k < M; ++k)
                    rgb_predict_Cg_hd(&all_nbs[(size_t)k * 16], nb_cnt[k], decY.data(), decCg.data(),
                                      decY[W.pts[k]], meanY[k], eY_v[k], 0, W.tier, pred[k], meanCg[k], ctx[k]);
                decode_slice(GP.tbls[1], ctx.data(), M, u.data());
                for (uint32_t k = 0; k < M; ++k) {
                    int64_t lo, hi; cg_bounds_hd(decY[W.pts[k]], lo, hi);
                    int64_t cg = unfold_bounded_hd(u[k], pred[k], lo, hi);
                    decCg[W.pts[k]] = (int16_t)cg; eCg_v[k] = cg - pred[k];
                }
                for (uint32_t k = 0; k < M; ++k)
                    rgb_predict_Co_hd(&all_nbs[(size_t)k * 16], nb_cnt[k], decY.data(), decCg.data(), decCo.data(),
                                      decY[W.pts[k]], decCg[W.pts[k]], meanY[k], meanCg[k], eY_v[k], eCg_v[k],
                                      0, W.tier, pred[k], ctx[k]);
                decode_slice(GP.tbls[2], ctx.data(), M, u.data());
                for (uint32_t k = 0; k < M; ++k) {
                    int64_t lo, hi; co_bounds_hd(decY[W.pts[k]] - (decCg[W.pts[k]] >> 1), lo, hi);
                    decCo[W.pts[k]] = (int16_t)unfold_bounded_hd(u[k], pred[k], lo, hi);
                }
                for (uint32_t idx : W.pts) decoded[idx] = 1;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t oi = P.order[i];
            outY[oi] = decY[i];
            ycgco_to_rgb_hd(decY[i], decCg[i], decCo[i], dR[oi], dG[oi], dB[oi]);
        }
        return true;
    }
};

} // namespace pcc4_gpu
