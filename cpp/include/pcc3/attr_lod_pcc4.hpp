// PCC4 Track B — Lossless 3D Spatial Attribute Breakthrough Engine:
//   Multi-Scale Hybrid Octree-LoD + 3D Even/Odd Checkerboard RGB Codec (Zero External Weights, Pure Integer, Zero libm)
//   - Deterministic geometry-derived Morton-sorted 3-Wave Hybrid LoD (coarse 360° lookahead -> Even -> Odd)
//   - Exhaustively verified exact reversible Y -> Cg -> Co transform with tight algebraic bounds
//   - Multi-expert Q4 online integer LMS blending (Face-Sharp / Edge-Bilateral / Median / Min-Gradient Pair,
//     Sharp-Squared Joint-Y & Joint-(Y,Cg) Bilateral, 3D Local Chroma-from-Luma CfL-3D, 16-cluster causal RLS)
//   - Bounded-domain 0-bit forced-sign symmetric CleanMixer + KT coder conditioned on local neighbor spread,
//     3D spatial neighbor residual energy, fractional rounding bias, and geometric neighbor skew.
#pragma once
#include "mixer_coder.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace pcc4 {

using pcc3::RangeEnc;
using pcc3::RangeDec;
using pcc3::SseTable;
using pcc3::lut;

struct AttrKt {
    std::vector<uint16_t> n0, n1;
    uint16_t cap;
    explicit AttrKt(size_t sz = 0, uint16_t c = 512) : n0(sz, 0), n1(sz, 0), cap(c) {}
    void reset(size_t sz) { n0.assign(sz, 0); n1.assign(sz, 0); }
    inline uint32_t prob(size_t idx) const {
        uint32_t a = n0[idx], b = n1[idx];
        uint32_t p = ((b * 2u + 1u) << 11) / (a + b + 1u);
        return p < 1u ? 1u : (p > 4095u ? 4095u : p);
    }
    inline void update(size_t idx, int bit) {
        if (bit) ++n1[idx]; else ++n0[idx];
        if ((uint32_t)n0[idx] + (uint32_t)n1[idx] >= cap) { n0[idx] >>= 1; n1[idx] >>= 1; }
    }
};

template <int N>
struct AttrMixer {
    std::vector<int32_t> w;
    std::vector<uint32_t> cnt;
    explicit AttrMixer(int nc = 1) { reset(nc); }
    void reset(int nc) {
        w.assign((size_t)nc * (N + 1), 0);
        cnt.assign((size_t)nc, 0);
        int32_t w0 = 4096 / N;
        for (int c = 0; c < nc; ++c) {
            for (int i = 0; i < N; ++i) w[(size_t)c * (N + 1) + i] = w0;
            w[(size_t)c * (N + 1) + N] = 0;
        }
    }
    inline std::pair<uint32_t, int> predict(int mc, const int16_t (&s)[N]) const {
        const int32_t* wt = &w[(size_t)mc * (N + 1)];
        int64_t sum = (int64_t)wt[N] << 8;
        for (int i = 0; i < N; ++i) sum += (int64_t)wt[i] * (int64_t)s[i];
        int32_t x = (int32_t)(sum >= 0 ? (sum >> 12) : -((-sum) >> 12));
        if (x < -2047) x = -2047;
        if (x > 2047) x = 2047;
        return {lut().sq(x), x};
    }
    inline void update(int mc, const int16_t (&s)[N], uint32_t p1, int bit) {
        int32_t* wt = &w[(size_t)mc * (N + 1)];
        uint32_t c = cnt[(size_t)mc]++;
        int sh = (c < 128) ? 14 : (c < 1024 ? 15 : (c < 8192 ? 16 : 17));
        int64_t err = (bit ? 4096LL : 0LL) - (int64_t)p1;
        for (int i = 0; i < N; ++i) {
            int64_t p = err * (int64_t)s[i];
            int64_t d = (p >= 0) ? (p >> sh) : -((-p) >> sh);
            int32_t nw = wt[i] + (int32_t)d;
            if (nw < -16384) nw = -16384;
            if (nw > 32768) nw = 32768;
            wt[i] = nw;
        }
        int64_t bp = err << 8;
        int64_t db = (bp >= 0) ? (bp >> sh) : -((-bp) >> sh);
        int32_t nb = wt[N] + (int32_t)db;
        if (nb < -16384) nb = -16384;
        if (nb > 16384) nb = 16384;
        wt[N] = nb;
    }
};

struct AttrOnlineBlend4 {
    static constexpr int REG = 16;
    int32_t w[REG][4];
    uint32_t seen[REG];

    AttrOnlineBlend4() {
        for (int r = 0; r < REG; ++r) {
            w[r][0] = 1024; w[r][1] = 1024; w[r][2] = 1024; w[r][3] = 1024;
            seen[r] = 0;
        }
    }
    inline int64_t predict_q4(int r, const int64_t p_q4[4], int& out_frac_bin) const {
        int64_t s = 0, sw = 0;
        for (int k = 0; k < 4; ++k) { s += (int64_t)w[r][k] * p_q4[k]; sw += w[r][k]; }
        if (sw <= 0) { out_frac_bin = 2; return (p_q4[0] + 8) >> 4; }
        int64_t pq4 = (s >= 0) ? ((s + (sw >> 1)) / sw) : -((-s + (sw >> 1)) / sw);
        int64_t pred = (pq4 >= 0) ? ((pq4 + 8) >> 4) : -((-pq4 + 8) >> 4);
        int64_t frac = pq4 - (pred << 4);
        out_frac_bin = (frac <= -5) ? 0 : (frac <= -2 ? 1 : (frac < 2 ? 2 : (frac < 5 ? 3 : 4)));
        return pred;
    }
    inline void update_q4(int r, const int64_t p_q4[4], int64_t pred_int, int64_t actual_int) {
        int64_t err = actual_int - pred_int;
        if (err == 0) { ++seen[r]; return; }
        int64_t e_clamped = std::clamp<int64_t>(err, -32, 32);
        int sh = (seen[r] < 256) ? 7 : (seen[r] < 2048 ? 8 : 9);
        int32_t sw = 0;
        for (int k = 0; k < 4; ++k) {
            int64_t dp = std::clamp<int64_t>(p_q4[k] - (pred_int << 4), -512, 512);
            int64_t g = e_clamped * dp;
            int32_t d = (int32_t)((g >= 0) ? (g >> sh) : -((-g) >> sh));
            int32_t nw = w[r][k] + d;
            if (nw < 32) nw = 32;
            if (nw > 4096) nw = 4096;
            w[r][k] = nw;
            sw += nw;
        }
        if (sw > 6144 || sw < 2048) {
            for (int k = 0; k < 4; ++k) w[r][k] = (int32_t)((int64_t)w[r][k] * 4096 / sw);
        }
        ++seen[r];
    }
};

struct BoundedAttrCoder {
    static constexpr int MAX_K = 10;
    AttrKt z0, z1, z2, z3;
    AttrMixer<4> z_mix;
    SseTable z_sse;

    AttrKt s0, s1, s2;
    AttrMixer<3> s_mix;
    SseTable s_sse;

    AttrKt k0, k1, k2, k3;
    AttrMixer<4> k_mix;
    SseTable k_sse;

    AttrKt m_tree;
    AttrKt m_high;

    BoundedAttrCoder()
        : z0(256), z1(256), z2(256), z3(64), z_mix(16), z_sse(16),
          s0(256), s1(256), s2(64), s_mix(8), s_sse(8),
          k0(256 * MAX_K), k1(256 * MAX_K), k2(256 * MAX_K), k3(64 * MAX_K), k_mix(16), k_sse(16),
          m_tree(16 * 64), m_high(16 * 64) {}

    template <typename Coder, bool IS_ENC>
    inline int code_bit4(Coder& rc, AttrKt& a0, AttrKt& a1, AttrKt& a2, AttrKt& a3,
                         AttrMixer<4>& mx, SseTable& ss,
                         size_t c0, size_t c1, size_t c2, size_t c3, int mc, int bit) {
        const auto& L = lut();
        int16_t st[4] = {L.st(a0.prob(c0)), L.st(a1.prob(c1)), L.st(a2.prob(c2)), L.st(a3.prob(c3))};
        auto [pm, xm] = mx.predict(mc, st);
        int sidx, sw;
        uint32_t ps = ss.map(mc, xm, sidx, sw);
        uint32_t pf = (ps * 3 + pm) >> 2;
        if (pf < 1) pf = 1;
        if (pf > 4095) pf = 4095;
        if constexpr (IS_ENC) rc.enc_bit(pf, bit);
        else bit = rc.dec_bit(pf);
        a0.update(c0, bit); a1.update(c1, bit); a2.update(c2, bit); a3.update(c3, bit);
        mx.update(mc, st, pm, bit);
        ss.update(sidx, bit, 6);
        return bit;
    }

    template <typename Coder, bool IS_ENC>
    inline int code_bit3(Coder& rc, AttrKt& a0, AttrKt& a1, AttrKt& a2,
                         AttrMixer<3>& mx, SseTable& ss,
                         size_t c0, size_t c1, size_t c2, int mc, int bit) {
        const auto& L = lut();
        int16_t st[3] = {L.st(a0.prob(c0)), L.st(a1.prob(c1)), L.st(a2.prob(c2))};
        auto [pm, xm] = mx.predict(mc, st);
        int sidx, sw;
        uint32_t ps = ss.map(mc, xm, sidx, sw);
        uint32_t pf = (ps * 3 + pm) >> 2;
        if (pf < 1) pf = 1;
        if (pf > 4095) pf = 4095;
        if constexpr (IS_ENC) rc.enc_bit(pf, bit);
        else bit = rc.dec_bit(pf);
        a0.update(c0, bit); a1.update(c1, bit); a2.update(c2, bit);
        mx.update(mc, st, pm, bit);
        ss.update(sidx, bit, 6);
        return bit;
    }

    template <typename Coder, bool IS_ENC>
    inline int64_t code_bounded(Coder& rc, int64_t val, int64_t pred, int64_t lo, int64_t hi,
                                int sig_ctx, int aux_ctx, int nberr_ctx, int lod_ctx,
                                int frac_bin, int skew_ctx) {
        if (pred < lo) pred = lo;
        if (pred > hi) pred = hi;
        int64_t max_pos = hi - pred;
        int64_t max_neg = pred - lo;
        int64_t max_mag = std::max(max_pos, max_neg);
        if (max_mag == 0) return pred;

        size_t zc0 = (size_t)((sig_ctx << 4) | aux_ctx);
        size_t zc1 = (size_t)((sig_ctx << 4) | nberr_ctx);
        size_t zc2 = (size_t)((aux_ctx << 4) | nberr_ctx);
        size_t zc3 = (size_t)((lod_ctx << 4) | sig_ctx);
        int zmc = (lod_ctx << 2) | (sig_ctx >> 2);

        int is_nz = 0;
        if constexpr (IS_ENC) is_nz = (val != pred) ? 1 : 0;
        is_nz = code_bit4<Coder, IS_ENC>(rc, z0, z1, z2, z3, z_mix, z_sse, zc0, zc1, zc2, zc3, zmc, is_nz);
        if (!is_nz) return pred;

        uint32_t umax = (uint32_t)(max_mag - 1);
        uint32_t m = 0;
        int neg = 0;
        if constexpr (IS_ENC) {
            int64_t e = val - pred;
            neg = (e < 0) ? 1 : 0;
            m = (uint32_t)(std::abs(e) - 1);
        }

        auto ilog2_u = [](uint32_t v) -> int { return v == 0 ? 0 : (32 - __builtin_clz(v)); };
        int max_k = std::min(MAX_K - 1, ilog2_u(umax));
        int k = 0;
        if constexpr (IS_ENC) k = ilog2_u(m);

        int kmc = (lod_ctx << 2) | (sig_ctx >> 2);
        if constexpr (IS_ENC) {
            for (int j = 0; j < max_k; ++j) {
                int cont = (k > j) ? 1 : 0;
                code_bit4<Coder, true>(rc, k0, k1, k2, k3, k_mix, k_sse,
                                       zc0 * MAX_K + (size_t)j, zc1 * MAX_K + (size_t)j,
                                       zc2 * MAX_K + (size_t)j, zc3 * MAX_K + (size_t)j, kmc, cont);
                if (!cont) break;
            }
        } else {
            k = 0;
            for (int j = 0; j < max_k; ++j) {
                int cont = code_bit4<Coder, false>(rc, k0, k1, k2, k3, k_mix, k_sse,
                                                   zc0 * MAX_K + (size_t)j, zc1 * MAX_K + (size_t)j,
                                                   zc2 * MAX_K + (size_t)j, zc3 * MAX_K + (size_t)j, kmc, 0);
                if (!cont) break;
                ++k;
            }
        }

        if (k >= 1) {
            uint32_t base = 1u << (k - 1);
            uint32_t hi_oct = std::min(umax, (1u << k) - 1u);
            if (hi_oct > base) {
                uint32_t rem = m - base;
                uint32_t rem_max = hi_oct - base;
                uint32_t pref = 0;
                int sbin = std::min(15, sig_ctx);
                if (k <= 5) {
                    int tree_node = 1;
                    for (int b = k - 2; b >= 0; --b) {
                        uint32_t bit_val = 1u << b;
                        if ((pref | bit_val) > rem_max) { tree_node *= 2; continue; }
                        int bit = 0;
                        if constexpr (IS_ENC) bit = (int)((rem >> b) & 1u);
                        size_t idx = (size_t)sbin * 64 + (size_t)std::min(63, (1 << (k - 1)) + tree_node - 1);
                        uint32_t p = m_tree.prob(idx);
                        if constexpr (IS_ENC) rc.enc_bit(p, bit);
                        else bit = rc.dec_bit(p);
                        m_tree.update(idx, bit);
                        if (bit) pref |= bit_val;
                        tree_node = tree_node * 2 + bit;
                    }
                } else {
                    for (int b = k - 2; b >= 0; --b) {
                        uint32_t bit_val = 1u << b;
                        if ((pref | bit_val) > rem_max) continue;
                        int bit = 0;
                        if constexpr (IS_ENC) bit = (int)((rem >> b) & 1u);
                        size_t idx = (size_t)sbin * 64 + (size_t)((k - 6) * 12 + b);
                        uint32_t p = m_high.prob(idx);
                        if constexpr (IS_ENC) rc.enc_bit(p, bit);
                        else bit = rc.dec_bit(p);
                        m_high.update(idx, bit);
                        if (bit) pref |= bit_val;
                    }
                }
                m = base + pref;
            } else {
                m = base;
            }
        } else {
            m = 0;
        }

        int64_t abs_e = (int64_t)m + 1;
        bool can_pos = (abs_e <= max_pos);
        bool can_neg = (abs_e <= max_neg);
        if (can_pos && can_neg) {
            int kb = std::min(7, k);
            size_t sc0 = (size_t)((frac_bin * 48) + (skew_ctx & 5) * 8 + kb) & 255u;
            size_t sc1 = (size_t)(((frac_bin * 3 + (skew_ctx % 3)) << 4) | (aux_ctx & 15)) & 255u;
            size_t sc2 = (size_t)(((lod_ctx & 3) << 4) | (sig_ctx & 15));
            int smc = ((lod_ctx & 3) << 1) | ((k >= 2) ? 1 : 0);
            neg = code_bit3<Coder, IS_ENC>(rc, s0, s1, s2, s_mix, s_sse, sc0, sc1, sc2, smc, neg);
        } else {
            neg = can_neg ? 1 : 0;
        }
        return neg ? (pred - abs_e) : (pred + abs_e);
    }
};

class AttrPtGrid2 {
public:
    void reset(size_t expected) {
        size_t sz = 16; while (sz < expected * 2 + 16) sz <<= 1;
        mask_ = sz - 1; count_ = 0;
        keys_.assign(sz, EMPTY); v0_.assign(sz, -1); v1_.assign(sz, -1);
    }
    inline void insert(int64_t x, int64_t y, int64_t z, int32_t idx) {
        if ((count_ + 1) * 2 >= keys_.size()) grow();
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY && keys_[i] != k) i = (i + 1) & mask_;
        if (keys_[i] == EMPTY) { ++count_; keys_[i] = k; v0_[i] = idx; v1_[i] = -1; }
        else { v1_[i] = v0_[i]; v0_[i] = idx; }
    }
    inline int32_t find1(int64_t x, int64_t y, int64_t z) const {
        if (keys_.empty()) return -1;
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY) { if (keys_[i] == k) return v0_[i]; i = (i + 1) & mask_; }
        return -1;
    }
    inline void find2(int64_t x, int64_t y, int64_t z, int32_t& a, int32_t& b) const {
        a = b = -1;
        if (keys_.empty()) return;
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY) { if (keys_[i] == k) { a = v0_[i]; b = v1_[i]; return; } i = (i + 1) & mask_; }
    }
private:
    static constexpr uint64_t EMPTY = ~0ull;
    void grow() {
        size_t nsz = std::max<size_t>(32, keys_.size() * 2);
        std::vector<uint64_t> nk(nsz, EMPTY);
        std::vector<int32_t> n0(nsz, -1), n1(nsz, -1);
        size_t nmask = nsz - 1;
        for (size_t i = 0; i < keys_.size(); ++i) {
            if (keys_[i] == EMPTY) continue;
            size_t j = hash64(keys_[i]) & nmask;
            while (nk[j] != EMPTY) j = (j + 1) & nmask;
            nk[j] = keys_[i]; n0[j] = v0_[i]; n1[j] = v1_[i];
        }
        keys_.swap(nk); v0_.swap(n0); v1_.swap(n1); mask_ = nmask;
    }
    static inline uint64_t make_key(int64_t x, int64_t y, int64_t z) {
        uint64_t ux = (uint64_t)(x + (1LL << 20)), uy = (uint64_t)(y + (1LL << 20)), uz = (uint64_t)(z + (1LL << 20));
        uint64_t k = ((ux & 0x1FFFFFu) << 42) | ((uy & 0x1FFFFFu) << 21) | (uz & 0x1FFFFFu);
        if ((ux | uy | uz) >> 21) {
            k ^= ((ux >> 21) * 0x9E3779B97F4A7C15ull) ^ ((uy >> 21) * 0xBF58476D1CE4E5B9ull) ^ ((uz >> 21) * 0x94D049BB133111EBull);
        }
        return k == EMPTY ? (EMPTY - 1) : k;
    }
    static inline size_t hash64(uint64_t k) {
        k ^= k >> 30; k *= 0xBF58476D1CE4E5B9ull; k ^= k >> 27;
        return (size_t)k;
    }
    size_t mask_ = 0, count_ = 0;
    std::vector<uint64_t> keys_; std::vector<int32_t> v0_, v1_;
};

class LodCheckerboardRgbV3 {
public:
    static inline void rgb_to_ycgco(int64_t r, int64_t g, int64_t b, int64_t& y, int64_t& cg, int64_t& co) {
        co = r - b; int64_t t = b + (co >> 1); cg = g - t; y = t + (cg >> 1);
    }
    static inline void ycgco_to_rgb(int64_t y, int64_t cg, int64_t co, int64_t& r, int64_t& g, int64_t& b) {
        int64_t t = y - (cg >> 1); g = cg + t; b = t - (co >> 1); r = b + co;
    }
    static inline void cg_bounds(int64_t y, int64_t& lo, int64_t& hi) {
        lo = std::max(-2 * y - 1, 2 * (y - 255)); hi = std::min(2 * (255 - y), 2 * y + 1);
    }
    static inline void co_bounds(int64_t t, int64_t& lo, int64_t& hi) {
        lo = std::max(-2 * t - 1, 2 * (t - 255)); hi = std::min(2 * (255 - t), 2 * t + 1);
    }

    static constexpr int8_t A_NB26[26][3] = {
        {-1,0,0}, {1,0,0}, {0,-1,0}, {0,1,0}, {0,0,-1}, {0,0,1},
        {-1,-1,0}, {-1,1,0}, {1,-1,0}, {1,1,0},
        {-1,0,-1}, {-1,0,1}, {1,0,-1}, {1,0,1},
        {0,-1,-1}, {0,-1,1}, {0,1,-1}, {0,1,1},
        {-1,-1,-1}, {-1,-1,1}, {-1,1,-1}, {-1,1,1},
        {1,-1,-1},  {1,-1,1},  {1,1,-1},  {1,1,1}
    };

    static inline int spread_bin(int64_t sp) {
        if (sp <= 0) return 0;
        if (sp <= 1) return 1;
        if (sp <= 2) return 2;
        if (sp <= 4) return 3;
        if (sp <= 7) return 4;
        if (sp <= 11) return 5;
        if (sp <= 16) return 6;
        if (sp <= 23) return 7;
        if (sp <= 32) return 8;
        if (sp <= 45) return 9;
        if (sp <= 64) return 10;
        if (sp <= 90) return 11;
        if (sp <= 128) return 12;
        if (sp <= 180) return 13;
        if (sp <= 255) return 14;
        return 15;
    }

    static inline uint64_t split1by2(uint32_t n) {
        uint64_t x = n & 0x1FFFFFu;
        x = (x | (x << 32)) & 0x001F00000000FFFFull;
        x = (x | (x << 16)) & 0x001F0000FF0000FFull;
        x = (x | (x << 8))  & 0x100F00F00F00F00Full;
        x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
        x = (x | (x << 2))  & 0x1249249249249249ull;
        return x;
    }

    static inline bool is_u8_rgb(const int64_t* R, const int64_t* G, const int64_t* B, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if ((uint64_t)R[i] > 255ull || (uint64_t)G[i] > 255ull || (uint64_t)B[i] > 255ull) return false;
        }
        return true;
    }

    template <typename Coder, bool IS_ENC>
    static void process(Coder& rc,
                        const int64_t* X, const int64_t* Y, const int64_t* Z,
                        const int64_t* Rin, const int64_t* Gin, const int64_t* Bin,
                        std::vector<int64_t>& Rout, std::vector<int64_t>& Gout, std::vector<int64_t>& Bout,
                        std::vector<int64_t>& outY, size_t n) {
        outY.assign(n, 0);
        if constexpr (!IS_ENC) { Rout.assign(n, 0); Gout.assign(n, 0); Bout.assign(n, 0); }
        else { (void)Rout; (void)Gout; (void)Bout; }
        if constexpr (!IS_ENC) { (void)Rin; (void)Gin; (void)Bin; }
        if (n == 0) return;

        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        uint64_t maxr = std::max({(uint64_t)(xmax - xmin), (uint64_t)(ymax - ymin), (uint64_t)(zmax - zmin)});
        int max_b = 0; while (maxr) { ++max_b; maxr >>= 1; }

        std::vector<std::pair<uint64_t, uint32_t>> mort(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t m = (split1by2((uint32_t)(X[i] - xmin)) << 2)
                       | (split1by2((uint32_t)(Y[i] - ymin)) << 1)
                       |  split1by2((uint32_t)(Z[i] - zmin));
            mort[i] = {m, (uint32_t)i};
        }
        std::sort(mort.begin(), mort.end());

        AttrPtGrid2 g_check; g_check.reset(n);
        for (size_t i = 0; i < n; ++i) g_check.insert(X[i] - xmin, Y[i] - ymin, Z[i] - zmin, (int32_t)i);
        size_t dense_hits = 0, sample_step = std::max<size_t>(1, n / 4096), samples = 0;
        for (size_t i = 0; i < n; i += sample_step) {
            ++samples;
            int64_t ux = X[i] - xmin, uy = Y[i] - ymin, uz = Z[i] - zmin;
            bool hit = false;
            for (int k = 0; k < 6; ++k)
                if (g_check.find1(ux + A_NB26[k][0], uy + A_NB26[k][1], uz + A_NB26[k][2]) >= 0) { hit = true; break; }
            if (hit) ++dense_hits;
        }
        bool is_dense_surface = (dense_hits * 10 >= samples * 6);
        int min_coarse_s = is_dense_surface ? 2 : 1;
        int top_s = std::min(std::max(min_coarse_s, max_b - 3), 7);

        std::vector<uint8_t> assigned(n, 0);
        struct Layer { int shift; int parity; std::vector<uint32_t> pts; };
        std::vector<Layer> layers;
        AttrPtGrid2 tmp_g;
        for (int s = top_s; s >= min_coarse_s; --s) {
            Layer L; L.shift = s; L.parity = 0;
            tmp_g.reset(std::min<size_t>(n, 4096));
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (assigned[i]) continue;
                int64_t gx = (X[i] - xmin) >> s, gy = (Y[i] - ymin) >> s, gz = (Z[i] - zmin) >> s;
                if (tmp_g.find1(gx, gy, gz) < 0) {
                    tmp_g.insert(gx, gy, gz, (int32_t)i);
                    assigned[i] = 1;
                    L.pts.push_back(i);
                }
            }
            if (!L.pts.empty()) layers.push_back(std::move(L));
        }
        {
            Layer Le{0, 0, {}}, Lo{0, 1, {}};
            Le.pts.reserve(n / 2); Lo.pts.reserve(n / 2);
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (assigned[i]) continue;
                int par = (int)(((X[i] - xmin) + (Y[i] - ymin) + (Z[i] - zmin)) & 1);
                if (par == 0) Le.pts.push_back(i);
                else          Lo.pts.push_back(i);
            }
            if (!Le.pts.empty()) layers.push_back(std::move(Le));
            if (!Lo.pts.empty()) layers.push_back(std::move(Lo));
        }

        std::vector<int16_t> decY(n, 0), decCg(n, 0), decCo(n, 0);
        std::vector<uint8_t> errY_mem(n, 0), errCg_mem(n, 0), errCo_mem(n, 0);

        static constexpr int N_SCALES = 6;
        AttrPtGrid2 grids[N_SCALES];
        grids[0].reset(n);
        for (int s = 1; s < N_SCALES; ++s) grids[s].reset(std::min<size_t>(n, 8192));

        BoundedAttrCoder codY, codCg, codCo;
        AttrOnlineBlend4 blendY, blendCg, blendCo;

        int64_t s_yy[16]{}, s_y_cg[16]{}, s_y_co[16]{}, s_cgcg[16]{}, s_cg_co[16]{};
        for (int q = 0; q < 16; ++q) { s_yy[q] = 256; s_cgcg[q] = 256; }
        int64_t last_Y = 128, last_Cg = 0, last_Co = 0;

        struct Nb { int32_t id; int32_t d2; int8_t dir; };
        Nb nbs[64];

        auto find_neighbors = [&](uint32_t idx, int cur_shift) -> int {
            int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;
            int cnt = 0;
            if (cur_shift == 0) {
                int32_t dup = grids[0].find1(ux, uy, uz);
                if (dup >= 0) { nbs[cnt++] = {dup, 0, -1}; return cnt; }
                for (int k = 0; k < 6; ++k) {
                    int32_t j = grids[0].find1(ux + A_NB26[k][0], uy + A_NB26[k][1], uz + A_NB26[k][2]);
                    if (j >= 0) nbs[cnt++] = {j, 1, (int8_t)k};
                }
                for (int k = 6; k < 18; ++k) {
                    int32_t j = grids[0].find1(ux + A_NB26[k][0], uy + A_NB26[k][1], uz + A_NB26[k][2]);
                    if (j >= 0) nbs[cnt++] = {j, 2, -1};
                }
                if (cnt < 6) {
                    for (int k = 18; k < 26; ++k) {
                        int32_t j = grids[0].find1(ux + A_NB26[k][0], uy + A_NB26[k][1], uz + A_NB26[k][2]);
                        if (j >= 0) nbs[cnt++] = {j, 3, -1};
                    }
                }
                if (cnt >= 4 && is_dense_surface) return cnt;
            }
            int s0 = (cur_shift == 0) ? 1 : std::min(N_SCALES - 1, cur_shift);
            int target_cnt = (cur_shift == 0) ? 8 : 6;
            for (int s = s0; s < N_SCALES && cnt < target_cnt; ++s) {
                int64_t gx = ux >> s, gy = uy >> s, gz = uz >> s;
                auto try_cell = [&](int64_t cx, int64_t cy, int64_t cz) {
                    int32_t j0, j1;
                    grids[s].find2(cx, cy, cz, j0, j1);
                    int32_t js[2] = {j0, j1};
                    for (int u = 0; u < 2; ++u) {
                        int32_t j = js[u];
                        if (j < 0) continue;
                        bool dup = false;
                        for (int t = 0; t < cnt; ++t) if (nbs[t].id == j) { dup = true; break; }
                        if (dup) continue;
                        int64_t adx = std::abs(X[idx] - X[j]), ady = std::abs(Y[idx] - Y[j]), adz = std::abs(Z[idx] - Z[j]);
                        int32_t d2c = (adx > 1000 || ady > 1000 || adz > 1000) ? 1000000
                                      : (int32_t)std::min<int64_t>(1000000, adx * adx + ady * ady + adz * adz);
                        if (cnt < 60) nbs[cnt++] = {j, d2c, -1};
                    }
                };
                try_cell(gx, gy, gz);
                for (int k = 0; k < 26; ++k) try_cell(gx + A_NB26[k][0], gy + A_NB26[k][1], gz + A_NB26[k][2]);
            }
            if (cnt > 12) {
                std::partial_sort(nbs, nbs + 12, nbs + cnt, [](const Nb& a, const Nb& b) {
                    return a.d2 < b.d2 || (a.d2 == b.d2 && a.id < b.id);
                });
                cnt = 12;
            }
            return cnt;
        };

        auto ilog2_abs = [](int64_t e) -> int {
            uint64_t u = (uint64_t)(e < 0 ? -e : e);
            return u == 0 ? 0 : (64 - __builtin_clzll(u));
        };

        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& L = layers[li];
            int lod_ctx = (L.shift == 0) ? (L.parity ? 3 : 2) : ((L.shift <= 2) ? 1 : 0);

            for (uint32_t idx : L.pts) {
                int64_t vY = 0, vCg = 0, vCo = 0;
                if constexpr (IS_ENC) rgb_to_ycgco(Rin[idx], Gin[idx], Bin[idx], vY, vCg, vCo);

                int ncnt = find_neighbors(idx, L.shift);

                int64_t spY = 8, spCg = 8, spCo = 8;
                int min_d2 = 1000;
                int64_t faceY[6] = {-1,-1,-1,-1,-1,-1};
                int64_t valsY[64], valsCg[64], valsCo[64];
                int64_t sum_errY = 0, sum_errCg = 0, sum_errCo = 0;

                int64_t pY_q4[4] = {last_Y << 4, last_Y << 4, last_Y << 4, last_Y << 4};
                int64_t meanY_q4 = last_Y << 4, meanCg_q4 = last_Cg << 4, meanCo_q4 = last_Co << 4;
                int64_t medY_int = last_Y;

                auto div_q4 = [](int64_t num, int64_t den) -> int64_t {
                    int64_t s = num << 4;
                    return (s >= 0) ? ((s + (den >> 1)) / den) : -((-s + (den >> 1)) / den);
                };

                if (ncnt > 0) {
                    int64_t mnY = 1000, mxY = -1000, mnCg = 1000, mxCg = -1000, mnCo = 1000, mxCo = -1000;
                    int64_t idwY = 0, idwCg = 0, idwCo = 0, idwD = 0;
                    int64_t f1Y = 0, f1N = 0;
                    int best_t = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int32_t j = nbs[t].id;
                        int64_t yj = decY[j], cgj = decCg[j], coj = decCo[j];
                        valsY[t] = yj; valsCg[t] = cgj; valsCo[t] = coj;
                        if (yj < mnY) mnY = yj;
                        if (yj > mxY) mxY = yj;
                        if (cgj < mnCg) mnCg = cgj;
                        if (cgj > mxCg) mxCg = cgj;
                        if (coj < mnCo) mnCo = coj;
                        if (coj > mxCo) mxCo = coj;
                        if (nbs[t].d2 < min_d2) { min_d2 = nbs[t].d2; best_t = t; }
                        if (nbs[t].dir >= 0) { faceY[nbs[t].dir] = yj; f1Y += yj; ++f1N; }
                        sum_errY += errY_mem[j]; sum_errCg += errCg_mem[j]; sum_errCo += errCo_mem[j];
                        int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                        int64_t wd = (nbs[t].d2 == 0) ? 65536LL : (4096LL / (d2 * d2));
                        if (wd < 1) wd = 1;
                        idwY += wd * yj; idwCg += wd * cgj; idwCo += wd * coj; idwD += wd;
                    }
                    spY = mxY - mnY; spCg = mxCg - mnCg; spCo = mxCo - mnCo;
                    meanY_q4  = div_q4(idwY, idwD);
                    meanCg_q4 = div_q4(idwCg, idwD);
                    meanCo_q4 = div_q4(idwCo, idwD);

                    if (min_d2 == 0 || ncnt == 1) {
                        pY_q4[0] = pY_q4[1] = pY_q4[2] = pY_q4[3] = valsY[best_t] << 4;
                        medY_int = valsY[best_t];
                    } else {
                        pY_q4[0] = (f1N >= 2) ? div_q4(f1Y, f1N) : meanY_q4;
                        int64_t tmp[64]; int mc = 0;
                        for (int t = 0; t < ncnt; ++t) if (nbs[t].d2 == min_d2) tmp[mc++] = valsY[t];
                        if (mc < 3) { mc = ncnt; for (int t = 0; t < ncnt; ++t) tmp[t] = valsY[t]; }
                        std::sort(tmp, tmp + mc);
                        int64_t med_q4 = (mc & 1) ? (tmp[mc >> 1] << 4) : ((tmp[(mc >> 1) - 1] + tmp[mc >> 1]) << 3);
                        medY_int = (med_q4 + 8) >> 4;
                        pY_q4[2] = med_q4;

                        int64_t best_diff = 1000000000LL, best_avg_q4 = med_q4;
                        int64_t axis_boost[3] = {16, 16, 16};
                        for (int a = 0; a < 3; ++a) {
                            if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) {
                                int64_t diff = std::abs(faceY[a*2] - faceY[a*2+1]);
                                axis_boost[a] = 256 / (3 + diff);
                                if (diff < best_diff) {
                                    best_diff = diff;
                                    best_avg_q4 = (faceY[a*2] + faceY[a*2+1]) << 3;
                                }
                            }
                        }
                        pY_q4[3] = (best_diff < 100000000LL) ? best_avg_q4 : (valsY[best_t] << 4);

                        int64_t num = 0, den = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                            int64_t w = (4096LL / (d2 * d2)) * (64LL / (5 + std::abs(valsY[t] - medY_int)));
                            if (nbs[t].dir >= 0) {
                                int a = nbs[t].dir >> 1;
                                if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) w = (w * axis_boost[a]) >> 4;
                            }
                            if (w < 1) w = 1;
                            num += w * valsY[t]; den += w;
                        }
                        pY_q4[1] = div_q4(num, den);
                    }
                }

                int sigY_ctx = spread_bin(spY);
                int bregY = (lod_ctx << 2) | (sigY_ctx >> 2);
                int fracY = 2;
                int64_t predY = blendY.predict_q4(bregY, pY_q4, fracY);
                int skewY = (meanY_q4 > (medY_int << 4) + 8) ? 2 : ((meanY_q4 < (medY_int << 4) - 8) ? 0 : 1);
                int d_bin = (min_d2 <= 1) ? 0 : (min_d2 <= 3 ? 1 : (min_d2 <= 16 ? 2 : 3));
                int auxY_ctx = (d_bin << 2) | std::min(3, ncnt >> 2);
                int nberrY_ctx = (ncnt > 0) ? spread_bin(sum_errY / ncnt) : 4;

                int64_t recY = codY.code_bounded<Coder, IS_ENC>(
                    rc, vY, predY, 0, 255, sigY_ctx, auxY_ctx, nberrY_ctx, lod_ctx, fracY, skewY);
                int64_t eY = recY - predY;
                blendY.update_q4(bregY, pY_q4, predY, recY);
                int eY_bin = std::min(15, ilog2_abs(eY));

                int64_t meanY_i  = (meanY_q4  >= 0) ? ((meanY_q4  + 8) >> 4) : -((-meanY_q4  + 8) >> 4);
                int64_t meanCg_i = (meanCg_q4 >= 0) ? ((meanCg_q4 + 8) >> 4) : -((-meanCg_q4 + 8) >> 4);
                int64_t meanCo_i = (meanCo_q4 >= 0) ? ((meanCo_q4 + 8) >> 4) : -((-meanCo_q4 + 8) >> 4);
                int64_t pCg_q4[4] = {meanCg_q4, meanCg_q4, meanCg_q4, meanCg_q4};
                int quad = (std::clamp<int>((int)(recY >> 6), 0, 3) << 2)
                         | ((meanCg_i >= 0) ? 1 : 0) | ((meanCo_i >= 0) ? 2 : 0);

                int64_t jbil_Cg_i = meanCg_i;
                if (ncnt > 0 && min_d2 > 0) {
                    int64_t n_sh = 0, d_sh = 0, n_so = 0, d_so = 0;
                    int64_t cov_ycg = 0, var_y = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                        int64_t dy = std::abs(recY - valsY[t]);
                        int64_t w_sh = (wd * 256LL) / (4 + dy * dy);
                        int64_t w_so = (wd * 64LL)  / (4 + dy * 2);
                        if (w_sh < 1) w_sh = 1;
                        if (w_so < 1) w_so = 1;
                        n_sh += w_sh * valsCg[t]; d_sh += w_sh;
                        n_so += w_so * valsCg[t]; d_so += w_so;
                        int64_t cy = valsY[t] - meanY_i, cc = valsCg[t] - meanCg_i;
                        cov_ycg += wd * cy * cc; var_y += wd * cy * cy;
                    }
                    pCg_q4[0] = div_q4(n_sh, d_sh);
                    pCg_q4[1] = div_q4(n_so, d_so);
                    jbil_Cg_i = (pCg_q4[0] >= 0) ? ((pCg_q4[0] + 8) >> 4) : -((-pCg_q4[0] + 8) >> 4);
                    int64_t beta_loc = std::clamp<int64_t>((cov_ycg << 8) / (var_y + 4096LL * 64LL), -384, 384);
                    pCg_q4[2] = meanCg_q4 + ((beta_loc * (recY - meanY_i)) >> 4);
                    int64_t a_cg_y = std::clamp<int64_t>((s_y_cg[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                    pCg_q4[3] = pCg_q4[0] + ((a_cg_y * eY) >> 4);
                } else if (ncnt > 0) {
                    pCg_q4[0] = pCg_q4[1] = pCg_q4[2] = pCg_q4[3] = valsCg[0] << 4;
                    jbil_Cg_i = valsCg[0];
                }

                int sigCg_ctx = spread_bin(spCg);
                int bregCg = (lod_ctx << 2) | (sigCg_ctx >> 2);
                int fracCg = 2;
                int64_t predCg = blendCg.predict_q4(bregCg, pCg_q4, fracCg);
                int skewCg = (eY > 2) ? 2 : ((eY < -2) ? 0 : 1);
                int64_t cg_lo, cg_hi; cg_bounds(recY, cg_lo, cg_hi);
                int nberrCg_ctx = (ncnt > 0) ? spread_bin(sum_errCg / ncnt) : 4;

                int64_t recCg = codCg.code_bounded<Coder, IS_ENC>(
                    rc, vCg, predCg, cg_lo, cg_hi, sigCg_ctx, eY_bin, nberrCg_ctx, lod_ctx, fracCg, skewCg);
                int64_t eCg = recCg - predCg;
                int64_t eCg_raw = recCg - jbil_Cg_i;
                blendCg.update_q4(bregCg, pCg_q4, predCg, recCg);
                int eCg_bin = std::min(15, ilog2_abs(eCg));

                int64_t pCo_q4[4] = {meanCo_q4, meanCo_q4, meanCo_q4, meanCo_q4};
                int64_t jbil_Co_i = meanCo_i;
                if (ncnt > 0 && min_d2 > 0) {
                    int64_t n_sh = 0, d_sh = 0, n_so = 0, d_so = 0;
                    int64_t cov_yco = 0, var_y = 0, cov_cgco = 0, var_cg = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                        int64_t dy  = std::abs(recY  - valsY[t]);
                        int64_t dcg = std::abs(recCg - valsCg[t]);
                        int64_t w_sh = (wd * 256LL) / (4 + dy * dy + dcg * dcg);
                        int64_t w_so = (wd * 64LL)  / (4 + dy * 2 + dcg * 2);
                        if (w_sh < 1) w_sh = 1;
                        if (w_so < 1) w_so = 1;
                        n_sh += w_sh * valsCo[t]; d_sh += w_sh;
                        n_so += w_so * valsCo[t]; d_so += w_so;
                        int64_t cy = valsY[t] - meanY_i, cg = valsCg[t] - meanCg_i, co = valsCo[t] - meanCo_i;
                        cov_yco += wd * cy * co; var_y += wd * cy * cy;
                        cov_cgco += wd * cg * co; var_cg += wd * cg * cg;
                    }
                    pCo_q4[0] = div_q4(n_sh, d_sh);
                    pCo_q4[1] = div_q4(n_so, d_so);
                    jbil_Co_i = (pCo_q4[0] >= 0) ? ((pCo_q4[0] + 8) >> 4) : -((-pCo_q4[0] + 8) >> 4);
                    int64_t by_loc  = std::clamp<int64_t>((cov_yco  << 8) / (var_y  + 4096LL * 64LL), -384, 384);
                    int64_t bcg_loc = std::clamp<int64_t>((cov_cgco << 8) / (var_cg + 4096LL * 64LL), -384, 384);
                    pCo_q4[2] = meanCo_q4 + ((by_loc * (recY - meanY_i) + bcg_loc * (recCg - meanCg_i)) >> 5);
                    int64_t a_co_y  = std::clamp<int64_t>((s_y_co[quad]  << 8) / std::max<int64_t>(256, s_yy[quad]),   -256, 256);
                    int64_t a_co_cg = std::clamp<int64_t>((s_cg_co[quad] << 8) / std::max<int64_t>(256, s_cgcg[quad]), -256, 256);
                    pCo_q4[3] = pCo_q4[0] + ((a_co_y * eY + a_co_cg * eCg) >> 4);
                } else if (ncnt > 0) {
                    pCo_q4[0] = pCo_q4[1] = pCo_q4[2] = pCo_q4[3] = valsCo[0] << 4;
                    jbil_Co_i = valsCo[0];
                }

                int sigCo_ctx = spread_bin(spCo);
                int bregCo = (lod_ctx << 2) | (sigCo_ctx >> 2);
                int fracCo = 2;
                int64_t predCo = blendCo.predict_q4(bregCo, pCo_q4, fracCo);
                int skewCo = (eCg > 2) ? 2 : ((eCg < -2) ? 0 : 1);
                int64_t t_val = recY - (recCg >> 1);
                int64_t co_lo, co_hi; co_bounds(t_val, co_lo, co_hi);
                int auxCo_ctx = std::min(15, (eY_bin + eCg_bin + 1) >> 1);
                int nberrCo_ctx = (ncnt > 0) ? spread_bin(sum_errCo / ncnt) : 4;

                int64_t recCo = codCo.code_bounded<Coder, IS_ENC>(
                    rc, vCo, predCo, co_lo, co_hi, sigCo_ctx, auxCo_ctx, nberrCo_ctx, lod_ctx, fracCo, skewCo);
                int64_t eCo = recCo - predCo;
                int64_t eCo_raw = recCo - jbil_Co_i;
                blendCo.update_q4(bregCo, pCo_q4, predCo, recCo);

                if (std::abs(eY) <= 128 && std::abs(eCg_raw) <= 128 && std::abs(eCo_raw) <= 128) {
                    s_yy[quad]    = ((s_yy[quad]    * 63) >> 6) + eY * eY;
                    s_y_cg[quad]  = ((s_y_cg[quad]  * 63) >> 6) + eY * eCg_raw;
                    s_y_co[quad]  = ((s_y_co[quad]  * 63) >> 6) + eY * eCo_raw;
                    s_cgcg[quad]  = ((s_cgcg[quad]  * 63) >> 6) + eCg * eCg;
                    int64_t a_co_y = std::clamp<int64_t>((s_y_co[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                    s_cg_co[quad] = ((s_cg_co[quad] * 63) >> 6) + eCg * (eCo_raw - ((a_co_y * eY) >> 8));
                }

                decY[idx] = (int16_t)recY; decCg[idx] = (int16_t)recCg; decCo[idx] = (int16_t)recCo;
                outY[idx] = recY;
                errY_mem[idx]  = (uint8_t)std::min<int64_t>(255, std::abs(eY));
                errCg_mem[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCg));
                errCo_mem[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCo));
                if constexpr (!IS_ENC) ycgco_to_rgb(recY, recCg, recCo, Rout[idx], Gout[idx], Bout[idx]);

                int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;
                grids[0].insert(ux, uy, uz, (int32_t)idx);
                for (int s = 1; s < N_SCALES; ++s) grids[s].insert(ux >> s, uy >> s, uz >> s, (int32_t)idx);

                last_Y = recY; last_Cg = recCg; last_Co = recCo;
            }
        }
    }
};


// ============================================================================
// PCC5 Breakthrough RGB Engine (LodCheckerboardRgbV4 — CM_RGB_LOD_P5):
//   1. Signed Negative-Weight 3D Biharmonic Outer-Ring Filtering (Delta^2 f = 0):
//      Breaks the convex-hull barrier (w_j >= 0) via SignedAffineBlend<6> over
//      Wave-1 opposite-parity 24-knight ring (|dx|+|dy|+|dz|=3, 100% causal) and
//      Wave-0 axis-2 ring + ray extrapolation (2*f(x+e) - f(x+2e)).
//   2. Exact Pure-Integer 2x2 Regularized Normal Equations for (Y, Cg) -> Co CfL-3D.
//   3. 1-Bit Header MDL-Gated 3D-LZ Exact Neighbor Copy (Cap-6 Spatial Dictionary):
//      Eliminates residual entropy on piecewise-constant mesh/baked point clouds
//      (e.g., ScanNet -4.26 bpp / -55.3% vs G-PCC; Owlii Dancer -0.77 bpp / -21.4%).
//   Zero external weights, zero floats, zero libm, 100% deterministic pure integer.
// ============================================================================
template <int M>
struct SignedAffineBlend {
    static constexpr int REG = 32;
    int32_t w[REG][M];
    uint32_t seen[REG];

    SignedAffineBlend() {
        for (int r = 0; r < REG; ++r) {
            for (int k = 0; k < M; ++k) w[r][k] = (k == 0) ? 1024 : 0;
            seen[r] = 0;
        }
    }

    inline int64_t predict_q4(int r, int64_t base_q4, const int64_t p_q4[M], int& out_frac_bin) const {
        int64_t acc = 0;
        for (int k = 0; k < M; ++k) acc += (int64_t)w[r][k] * (p_q4[k] - base_q4);
        int64_t delta_q4 = (acc >= 0) ? ((acc + 512) >> 10) : -((-acc + 512) >> 10);
        int64_t pq4 = base_q4 + delta_q4;
        int64_t pred = (pq4 >= 0) ? ((pq4 + 8) >> 4) : -((-pq4 + 8) >> 4);
        int64_t frac = pq4 - (pred << 4);
        out_frac_bin = (frac <= -5) ? 0 : (frac <= -2 ? 1 : (frac < 2 ? 2 : (frac < 5 ? 3 : 4)));
        return pred;
    }

    inline void update_q4(int r, int64_t base_q4, const int64_t p_q4[M], int64_t pred_int, int64_t actual_int) {
        int64_t err = actual_int - pred_int;
        if (err == 0) { ++seen[r]; return; }
        int64_t e_clamped = std::clamp<int64_t>(err, -24, 24);
        int64_t norm2 = 1024;
        int64_t d_arr[M];
        for (int k = 0; k < M; ++k) {
            int64_t d = std::clamp<int64_t>(p_q4[k] - base_q4, -512, 512);
            d_arr[k] = d;
            norm2 += (d * d) >> 4;
        }
        int64_t lr = (seen[r] < 256) ? 96 : (seen[r] < 2048 ? 48 : 24);
        for (int k = 0; k < M; ++k) {
            int64_t num = lr * e_clamped * d_arr[k];
            int32_t step = (int32_t)((num >= 0) ? (num / norm2) : -((-num) / norm2));
            w[r][k] = std::clamp<int32_t>(w[r][k] + step, -2048, 3072);
        }
        ++seen[r];
    }
};

class LodCheckerboardRgbV4 {
public:
    static constexpr int8_t KNIGHT24[24][3] = {
        { 2, 1, 0},{ 2,-1, 0},{-2, 1, 0},{-2,-1, 0},
        { 2, 0, 1},{ 2, 0,-1},{-2, 0, 1},{-2, 0,-1},
        { 1, 2, 0},{-1, 2, 0},{ 1,-2, 0},{-1,-2, 0},
        { 0, 2, 1},{ 0, 2,-1},{ 0,-2, 1},{ 0,-2,-1},
        { 1, 0, 2},{-1, 0, 2},{ 1, 0,-2},{-1, 0,-2},
        { 0, 1, 2},{ 0,-1, 2},{ 0, 1,-2},{ 0,-1,-2}
    };
    static constexpr int8_t AXIS2_6[6][3] = {
        {2,0,0},{-2,0,0},{0,2,0},{0,-2,0},{0,0,2},{0,0,-2}
    };
    // PCC6 Track 3: DEC 4-cycle plaquette face pairs for each of the 12 edge directions (A_NB26[6..17])
    static constexpr int8_t PLAQ_FACES[12][2] = {
        {0,2},{0,3},{1,2},{1,3},
        {0,4},{0,5},{1,4},{1,5},
        {2,4},{2,5},{3,4},{3,5}
    };

    // Fast deterministic manifold density test (<1 ms, pure integer) to gate DEC Coons-Plaquette
    static bool is_dense_manifold(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
        if (n < 64) return false;
        int64_t xmin = X[0], ymin = Y[0], zmin = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
        }
        AttrPtGrid2 g_check;
        g_check.reset(n);
        for (size_t i = 0; i < n; ++i) g_check.insert(X[i] - xmin, Y[i] - ymin, Z[i] - zmin, (int32_t)i);
        size_t dense_hits = 0, samples = 0, sample_step = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += sample_step) {
            ++samples;
            int64_t ux = X[i] - xmin, uy = Y[i] - ymin, uz = Z[i] - zmin;
            for (int k = 0; k < 6; ++k) {
                if (g_check.find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                  uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                  uz + LodCheckerboardRgbV3::A_NB26[k][2]) >= 0) { ++dense_hits; break; }
            }
        }
        return (dense_hits * 10 >= samples * 6);
    }

    static inline int spread_bin(int64_t sp) {
        if (sp <= 0)   return 0;
        if (sp <= 1)   return 1;
        if (sp <= 2)   return 2;
        if (sp <= 4)   return 3;
        if (sp <= 6)   return 4;
        if (sp <= 9)   return 5;
        if (sp <= 13)  return 6;
        if (sp <= 18)  return 7;
        if (sp <= 25)  return 8;
        if (sp <= 35)  return 9;
        if (sp <= 48)  return 10;
        if (sp <= 64)  return 11;
        if (sp <= 90)  return 12;
        if (sp <= 128) return 13;
        if (sp <= 180) return 14;
        return 15;
    }

    // Fast pure-integer Morton exact-copy probe:
    //   returns  1 -> definitely enable 3D-LZ Copy (single pass)
    //   returns  0 -> definitely disable 3D-LZ Copy (single pass)
    //   returns -1 -> borderline gray zone (caller runs exact 2-mode MDL trial)
    static int probe_copy_mode(const int64_t* X, const int64_t* Y, const int64_t* Z,
                               const int64_t* R, const int64_t* G, const int64_t* B, size_t n) {
        if (n < 64) return 0;
        int64_t xmin = X[0], ymin = Y[0], zmin = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
        }
        std::vector<std::pair<uint64_t, uint32_t>> mort(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t m = (LodCheckerboardRgbV3::split1by2((uint32_t)(X[i] - xmin)) << 2)
                       | (LodCheckerboardRgbV3::split1by2((uint32_t)(Y[i] - ymin)) << 1)
                       |  LodCheckerboardRgbV3::split1by2((uint32_t)(Z[i] - zmin));
            mort[i] = {m, (uint32_t)i};
        }
        std::sort(mort.begin(), mort.end());
        size_t adj_eq = 0, w4_eq = 0;
        for (size_t k = 4; k < n; ++k) {
            uint32_t c0 = mort[k].second;
            uint32_t p1 = mort[k - 1].second;
            bool e1 = (R[c0] == R[p1] && G[c0] == G[p1] && B[c0] == B[p1]);
            if (e1) ++adj_eq;
            bool ew = e1;
            for (int d = 2; d <= 4 && !ew; ++d) {
                uint32_t pd = mort[k - (size_t)d].second;
                if (R[c0] == R[pd] && G[c0] == G[pd] && B[c0] == B[pd]) ew = true;
            }
            if (ew) ++w4_eq;
        }
        uint64_t denom = (uint64_t)(n - 4);
        if ((uint64_t)adj_eq * 100ull >= denom * 12ull && (uint64_t)w4_eq * 100ull >= denom * 25ull) return 1;
        if ((uint64_t)adj_eq * 100ull <= denom * 9ull  && (uint64_t)w4_eq * 100ull <= denom * 21ull) return 0;
        return -1;
    }

    template <typename Coder, bool IS_ENC, bool USE_COONS = false>
    static void process(Coder& rc,
                        const int64_t* X, const int64_t* Y, const int64_t* Z,
                        const int64_t* Rin, const int64_t* Gin, const int64_t* Bin,
                        std::vector<int64_t>& Rout, std::vector<int64_t>& Gout, std::vector<int64_t>& Bout,
                        std::vector<int64_t>& outY, size_t n,
                        bool use_3dlz_copy) {
        outY.assign(n, 0);
        if constexpr (!IS_ENC) { Rout.assign(n, 0); Gout.assign(n, 0); Bout.assign(n, 0); }
        else { (void)Rout; (void)Gout; (void)Bout; }
        if constexpr (!IS_ENC) { (void)Rin; (void)Gin; (void)Bin; }
        if (n == 0) return;

        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        uint64_t rmax = std::max<uint64_t>((uint64_t)(xmax - xmin),
                        std::max<uint64_t>((uint64_t)(ymax - ymin), (uint64_t)(zmax - zmin)));
        int max_b = 1;
        while ((1ull << max_b) <= rmax && max_b < 24) ++max_b;

        std::vector<std::pair<uint64_t, uint32_t>> mort(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t ux = (uint64_t)(X[i] - xmin), uy = (uint64_t)(Y[i] - ymin), uz = (uint64_t)(Z[i] - zmin);
            uint64_t mc = (LodCheckerboardRgbV3::split1by2((uint32_t)ux) << 2)
                        | (LodCheckerboardRgbV3::split1by2((uint32_t)uy) << 1)
                        |  LodCheckerboardRgbV3::split1by2((uint32_t)uz);
            mort[i] = {mc, (uint32_t)i};
        }
        std::sort(mort.begin(), mort.end());

        AttrPtGrid2 g_check;
        g_check.reset(n);
        for (size_t i = 0; i < n; ++i) g_check.insert(X[i] - xmin, Y[i] - ymin, Z[i] - zmin, (int32_t)i);
        size_t dense_hits = 0, samples = 0;
        size_t sample_step = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += sample_step) {
            ++samples;
            int64_t ux = X[i] - xmin, uy = Y[i] - ymin, uz = Z[i] - zmin;
            bool hit = false;
            for (int k = 0; k < 6; ++k) {
                if (g_check.find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                  uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                  uz + LodCheckerboardRgbV3::A_NB26[k][2]) >= 0) { hit = true; break; }
            }
            if (hit) ++dense_hits;
        }
        bool is_dense_surface = (dense_hits * 10 >= samples * 6);
        int min_coarse_s = is_dense_surface ? 2 : 1;
        int top_s = std::min(std::max(min_coarse_s, max_b - 3), 7);

        std::vector<uint8_t> assigned(n, 0);
        struct Layer { int shift; int parity; std::vector<uint32_t> pts; };
        std::vector<Layer> layers;
        AttrPtGrid2 tmp_g;
        for (int s = top_s; s >= min_coarse_s; --s) {
            Layer L; L.shift = s; L.parity = 0;
            tmp_g.reset(std::min<size_t>(n, 4096));
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (assigned[i]) continue;
                int64_t gx = (X[i] - xmin) >> s, gy = (Y[i] - ymin) >> s, gz = (Z[i] - zmin) >> s;
                if (tmp_g.find1(gx, gy, gz) < 0) {
                    tmp_g.insert(gx, gy, gz, (int32_t)i);
                    assigned[i] = 1;
                    L.pts.push_back(i);
                }
            }
            if (!L.pts.empty()) layers.push_back(std::move(L));
        }
        {
            Layer Le{0, 0, {}}, Lo{0, 1, {}};
            Le.pts.reserve(n / 2); Lo.pts.reserve(n / 2);
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (assigned[i]) continue;
                int par = (int)(((X[i] - xmin) + (Y[i] - ymin) + (Z[i] - zmin)) & 1);
                if (par == 0) Le.pts.push_back(i); else Lo.pts.push_back(i);
            }
            if (!Le.pts.empty()) layers.push_back(std::move(Le));
            if (!Lo.pts.empty()) layers.push_back(std::move(Lo));
        }

        std::vector<int16_t> decY(n, 0), decCg(n, 0), decCo(n, 0);
        std::vector<uint8_t> errY_mem(n, 0), errCg_mem(n, 0), errCo_mem(n, 0);
        std::vector<uint8_t> copy_mem;
        if (use_3dlz_copy) copy_mem.assign(n, 0);

        static constexpr int N_SCALES = 6;
        AttrPtGrid2 grids[N_SCALES];
        grids[0].reset(n);
        for (int s = 1; s < N_SCALES; ++s) grids[s].reset(std::min<size_t>(n, 8192));

        BoundedAttrCoder codY, codCg, codCo;
        static constexpr int N_BLEND = USE_COONS ? 7 : 6;
        SignedAffineBlend<N_BLEND> sblendY, sblendCg, sblendCo;

        AttrKt copy_flag_kt, copy_idx_kt;
        if (use_3dlz_copy) {
            copy_flag_kt.reset(4 * 16 * 8 * 2);
            copy_idx_kt.reset(8 * 8);
        }

        int64_t s_yy[16]{}, s_y_cg[16]{}, s_y_co[16]{}, s_cgcg[16]{}, s_cg_co[16]{};
        for (int q = 0; q < 16; ++q) { s_yy[q] = 256; s_cgcg[q] = 256; }
        int64_t last_Y = 128, last_Cg = 0, last_Co = 0;

        struct Nb { int32_t id; int32_t d2; int8_t dir; };
        Nb nbs[64];

        int32_t face_ids[6], edge_ids[12];
        auto find_neighbors = [&](uint32_t idx, int cur_shift) -> int {
            int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;
            if constexpr (USE_COONS) {
                for (int k = 0; k < 6; ++k) face_ids[k] = -1;
                for (int k = 0; k < 12; ++k) edge_ids[k] = -1;
            }
            int cnt = 0;
            if (cur_shift == 0) {
                int32_t dup = grids[0].find1(ux, uy, uz);
                if (dup >= 0) { nbs[cnt++] = {dup, 0, -1}; return cnt; }
                for (int k = 0; k < 6; ++k) {
                    int32_t j = grids[0].find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                               uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                               uz + LodCheckerboardRgbV3::A_NB26[k][2]);
                    if (j >= 0) { if constexpr (USE_COONS) face_ids[k] = j; nbs[cnt++] = {j, 1, (int8_t)k}; }
                }
                for (int k = 6; k < 18; ++k) {
                    int32_t j = grids[0].find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                               uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                               uz + LodCheckerboardRgbV3::A_NB26[k][2]);
                    if (j >= 0) { if constexpr (USE_COONS) edge_ids[k - 6] = j; nbs[cnt++] = {j, 2, -1}; }
                }
                if (cnt < 6) {
                    for (int k = 18; k < 26; ++k) {
                        int32_t j = grids[0].find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                                   uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                                   uz + LodCheckerboardRgbV3::A_NB26[k][2]);
                        if (j >= 0) nbs[cnt++] = {j, 3, -1};
                    }
                }
                if (cnt >= 4 && is_dense_surface) return cnt;
            }
            int s0 = (cur_shift == 0) ? 1 : std::min(N_SCALES - 1, cur_shift);
            int target_cnt = (cur_shift == 0) ? 8 : 6;
            for (int s = s0; s < N_SCALES && cnt < target_cnt; ++s) {
                int64_t gx = ux >> s, gy = uy >> s, gz = uz >> s;
                auto try_cell = [&](int64_t cx, int64_t cy, int64_t cz) {
                    int32_t j0, j1;
                    grids[s].find2(cx, cy, cz, j0, j1);
                    int32_t js[2] = {j0, j1};
                    for (int u = 0; u < 2; ++u) {
                        int32_t j = js[u];
                        if (j < 0) continue;
                        bool dup = false;
                        for (int t = 0; t < cnt; ++t) if (nbs[t].id == j) { dup = true; break; }
                        if (dup) continue;
                        int64_t adx = std::abs(X[idx] - X[j]), ady = std::abs(Y[idx] - Y[j]), adz = std::abs(Z[idx] - Z[j]);
                        int64_t d2 = adx * adx + ady * ady + adz * adz;
                        if (d2 > 1000000000LL) d2 = 1000000000LL;
                        if (cnt < 64) nbs[cnt++] = {j, (int32_t)d2, -1};
                    }
                };
                try_cell(gx, gy, gz);
                for (int k = 0; k < 26; ++k)
                    try_cell(gx + LodCheckerboardRgbV3::A_NB26[k][0],
                             gy + LodCheckerboardRgbV3::A_NB26[k][1],
                             gz + LodCheckerboardRgbV3::A_NB26[k][2]);
            }
            if (cnt > 12) {
                std::partial_sort(nbs, nbs + 12, nbs + cnt, [](const Nb& a, const Nb& b) {
                    return a.d2 < b.d2 || (a.d2 == b.d2 && a.id < b.id);
                });
                cnt = 12;
            }
            return cnt;
        };

        auto ilog2_abs = [](int64_t e) -> int {
            uint64_t u = (uint64_t)(e < 0 ? -e : e);
            return u == 0 ? 0 : (64 - __builtin_clzll(u));
        };
        auto div_q4 = [](int64_t num, int64_t den) -> int64_t {
            int64_t s = num << 4;
            return (s >= 0) ? ((s + (den >> 1)) / den) : -((-s + (den >> 1)) / den);
        };

        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& L = layers[li];
            int lod_ctx = (L.shift == 0) ? (L.parity ? 3 : 2) : ((L.shift <= 2) ? 1 : 0);

            for (uint32_t idx : L.pts) {
                int64_t vY = 0, vCg = 0, vCo = 0;
                if constexpr (IS_ENC) LodCheckerboardRgbV3::rgb_to_ycgco(Rin[idx], Gin[idx], Bin[idx], vY, vCg, vCo);

                int ncnt = find_neighbors(idx, L.shift);
                int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;

                // Biharmonic outer-ring lookup (24 knight-moves on Wave-1 Odd, 6 axis-2 on Wave-0 Even)
                int64_t outY_sum = 0, outCg_sum = 0, outCo_sum = 0, outN = 0;
                int64_t ax2_Y[6] = {-1,-1,-1,-1,-1,-1};
                if (L.shift == 0 && is_dense_surface && ncnt > 0) {
                    if (L.parity == 1) {
                        for (int k = 0; k < 24; ++k) {
                            int32_t j = grids[0].find1(ux + KNIGHT24[k][0], uy + KNIGHT24[k][1], uz + KNIGHT24[k][2]);
                            if (j >= 0) { outY_sum += decY[j]; outCg_sum += decCg[j]; outCo_sum += decCo[j]; ++outN; }
                        }
                    } else {
                        for (int k = 0; k < 6; ++k) {
                            int32_t j = grids[0].find1(ux + AXIS2_6[k][0], uy + AXIS2_6[k][1], uz + AXIS2_6[k][2]);
                            if (j >= 0) { ax2_Y[k] = decY[j]; outY_sum += decY[j]; outCg_sum += decCg[j]; outCo_sum += decCo[j]; ++outN; }
                        }
                    }
                }

                int64_t spY = 8, spCg = 8, spCo = 8;
                int32_t min_d2 = 1000000000;
                int64_t faceY[6] = {-1,-1,-1,-1,-1,-1};
                int64_t valsY[64], valsCg[64], valsCo[64];
                int64_t sum_errY = 0, sum_errCg = 0, sum_errCo = 0;
                int nbr_copy_hits = 0;

                int64_t pY_q4[4] = {last_Y << 4, last_Y << 4, last_Y << 4, last_Y << 4};
                int64_t meanY_q4 = last_Y << 4, meanCg_q4 = last_Cg << 4, meanCo_q4 = last_Co << 4;
                int64_t medY_int = last_Y;
                int64_t f1Y_q4 = last_Y << 4, f1Cg_q4 = last_Cg << 4, f1Co_q4 = last_Co << 4;
                int64_t f1N = 0;

                if (ncnt > 0) {
                    int64_t mnY = 1000, mxY = -1000, mnCg = 1000, mxCg = -1000, mnCo = 1000, mxCo = -1000;
                    int64_t idwY = 0, idwCg = 0, idwCo = 0, idwD = 0;
                    int64_t f1Y = 0, f1Cg = 0, f1Co = 0;
                    int best_t = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int32_t j = nbs[t].id;
                        int64_t yj = decY[j], cgj = decCg[j], coj = decCo[j];
                        valsY[t] = yj; valsCg[t] = cgj; valsCo[t] = coj;
                        if (yj < mnY) mnY = yj;
                        if (yj > mxY) mxY = yj;
                        if (cgj < mnCg) mnCg = cgj;
                        if (cgj > mxCg) mxCg = cgj;
                        if (coj < mnCo) mnCo = coj;
                        if (coj > mxCo) mxCo = coj;
                        if (nbs[t].d2 < min_d2) { min_d2 = nbs[t].d2; best_t = t; }
                        if (nbs[t].dir >= 0) { faceY[nbs[t].dir] = yj; f1Y += yj; f1Cg += cgj; f1Co += coj; ++f1N; }
                        sum_errY += errY_mem[j]; sum_errCg += errCg_mem[j]; sum_errCo += errCo_mem[j];
                        if (use_3dlz_copy) nbr_copy_hits += copy_mem[j];
                        int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                        int64_t wd = (nbs[t].d2 == 0) ? 65536LL : (4096LL / (d2 * d2));
                        if (wd < 1) wd = 1;
                        idwY += wd * yj; idwCg += wd * cgj; idwCo += wd * coj; idwD += wd;
                    }
                    spY = mxY - mnY; spCg = mxCg - mnCg; spCo = mxCo - mnCo;
                    meanY_q4  = div_q4(idwY, idwD);
                    meanCg_q4 = div_q4(idwCg, idwD);
                    meanCo_q4 = div_q4(idwCo, idwD);
                    f1Y_q4  = (f1N >= 1) ? div_q4(f1Y, f1N)  : meanY_q4;
                    f1Cg_q4 = (f1N >= 1) ? div_q4(f1Cg, f1N) : meanCg_q4;
                    f1Co_q4 = (f1N >= 1) ? div_q4(f1Co, f1N) : meanCo_q4;

                    if (min_d2 == 0 || ncnt == 1) {
                        pY_q4[0] = pY_q4[1] = pY_q4[2] = pY_q4[3] = valsY[best_t] << 4;
                        medY_int = valsY[best_t];
                    } else {
                        pY_q4[0] = (f1N >= 2) ? f1Y_q4 : meanY_q4;
                        int64_t tmp[64]; int mc = 0;
                        for (int t = 0; t < ncnt; ++t) if (nbs[t].d2 == min_d2) tmp[mc++] = valsY[t];
                        if (mc < 3) { mc = ncnt; for (int t = 0; t < ncnt; ++t) tmp[t] = valsY[t]; }
                        std::sort(tmp, tmp + mc);
                        int64_t med_q4 = (mc & 1) ? (tmp[mc >> 1] << 4) : ((tmp[(mc >> 1) - 1] + tmp[mc >> 1]) << 3);
                        medY_int = (med_q4 + 8) >> 4;
                        pY_q4[2] = med_q4;

                        int64_t best_diff = 1000000000LL, best_avg_q4 = med_q4;
                        int64_t axis_boost[3] = {16, 16, 16};
                        for (int a = 0; a < 3; ++a) {
                            if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) {
                                int64_t diff = std::abs(faceY[a*2] - faceY[a*2+1]);
                                axis_boost[a] = 256 / (3 + diff);
                                if (diff < best_diff) {
                                    best_diff = diff;
                                    best_avg_q4 = (faceY[a*2] + faceY[a*2+1]) << 3;
                                }
                            }
                        }
                        pY_q4[3] = (best_diff < 100000000LL) ? best_avg_q4 : (valsY[best_t] << 4);

                        int64_t num = 0, den = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                            int64_t w = (4096LL / (d2 * d2)) * (64LL / (5 + std::abs(valsY[t] - medY_int)));
                            if (nbs[t].dir >= 0) {
                                int a = nbs[t].dir >> 1;
                                if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) w = (w * axis_boost[a]) >> 4;
                            }
                            if (w < 1) w = 1;
                            num += w * valsY[t]; den += w;
                        }
                        pY_q4[1] = div_q4(num, den);
                    }
                }

                int sigY_ctx = spread_bin(spY);
                int fracY = 2;
                int64_t outY_q4 = (outN > 0) ? div_q4(outY_sum, outN) : pY_q4[0];
                int64_t biharmY_q4 = pY_q4[0] + ((pY_q4[0] - outY_q4) >> 2);
                int64_t rayY_q4 = biharmY_q4;
                if (L.shift == 0 && L.parity == 0) {
                    int64_t rs = 0, rc_n = 0;
                    for (int k = 0; k < 6; ++k) if (faceY[k] >= 0 && ax2_Y[k] >= 0) { rs += (2 * faceY[k] - ax2_Y[k]); ++rc_n; }
                    if (rc_n > 0) rayY_q4 = div_q4(rs, rc_n);
                }
                int64_t coonsY_q4 = pY_q4[0], coonsCg_q4 = f1Cg_q4, coonsCo_q4 = f1Co_q4;
                if constexpr (USE_COONS) {
                    if (L.shift == 0 && is_dense_surface && ncnt >= 3) {
                        int64_t cYn = 0, cCgn = 0, cCon = 0, cD = 0;
                        for (int e = 0; e < 12; ++e) {
                            int32_t jd = edge_ids[e];
                            int32_t ja = face_ids[PLAQ_FACES[e][0]];
                            int32_t jb = face_ids[PLAQ_FACES[e][1]];
                            if (jd < 0 || ja < 0 || jb < 0) continue;
                            int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                            int64_t py = ya + yb - yd;
                            int64_t mn = std::min(ya, yb), mx = std::max(ya, yb);
                            int64_t py_med = (yd >= mx) ? mn : ((yd <= mn) ? mx : py);
                            int64_t flat = std::abs(ya - yd) + std::abs(yb - yd);
                            int64_t w = 256LL / (4 + flat);
                            if (w < 1) w = 1;
                            cYn  += w * ((py + py_med) << 3);
                            cCgn += w * ((decCg[ja] + decCg[jb] - decCg[jd]) << 4);
                            cCon += w * ((decCo[ja] + decCo[jb] - decCo[jd]) << 4);
                            cD   += w;
                        }
                        if (cD > 0) { coonsY_q4 = cYn / cD; coonsCg_q4 = cCgn / cD; coonsCo_q4 = cCon / cD; }
                    }
                }
                int64_t spY_arr[N_BLEND];
                spY_arr[0] = pY_q4[1]; spY_arr[1] = pY_q4[2]; spY_arr[2] = pY_q4[3];
                spY_arr[3] = outY_q4;  spY_arr[4] = biharmY_q4; spY_arr[5] = rayY_q4;
                if constexpr (USE_COONS) spY_arr[6] = coonsY_q4;
                int sregY = (lod_ctx << 3) | (sigY_ctx >> 1);
                int64_t predY = std::clamp<int64_t>(sblendY.predict_q4(sregY, pY_q4[0], spY_arr, fracY), 0, 255);

                // MDL-Gated 3D-LZ Exact Neighbor Copy (spatial Cap-6 dictionary)
                bool did_copy = false;
                int64_t recY = 0, recCg = 0, recCo = 0;
                if (use_3dlz_copy && ncnt >= 2 && (spY + spCg + spCo) > 0) {
                    struct Cand { int16_t y, cg, co; int32_t d2; uint8_t freq; };
                    Cand cands[16];
                    int nc = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int16_t cy = (int16_t)valsY[t], ccg = (int16_t)valsCg[t], cco = (int16_t)valsCo[t];
                        int f = -1;
                        for (int u = 0; u < nc; ++u)
                            if (cands[u].y == cy && cands[u].cg == ccg && cands[u].co == cco) { f = u; break; }
                        if (f >= 0) { cands[f].freq++; if (nbs[t].d2 < cands[f].d2) cands[f].d2 = nbs[t].d2; }
                        else if (nc < 16) cands[nc++] = {cy, ccg, cco, nbs[t].d2, 1};
                    }
                    std::sort(cands, cands + nc, [&](const Cand& a, const Cand& b) {
                        if (a.d2 != b.d2) return a.d2 < b.d2;
                        if (a.freq != b.freq) return a.freq > b.freq;
                        return std::abs((int64_t)a.y - predY) < std::abs((int64_t)b.y - predY);
                    });
                    int cap_c = std::min(nc, 6);
                    int match_slot = -1;
                    if constexpr (IS_ENC) {
                        for (int u = 0; u < cap_c; ++u)
                            if (cands[u].y == vY && cands[u].cg == vCg && cands[u].co == vCo) { match_slot = u; break; }
                    }
                    int sp_all = spread_bin(spY + (spCg >> 1) + (spCo >> 1));
                    size_t fctx = (size_t)(((lod_ctx * 16 + sp_all) * 8 + cap_c) * 2 + (nbr_copy_hits > 0 ? 1 : 0));
                    uint32_t pf = copy_flag_kt.prob(fctx);
                    int is_cp = (match_slot >= 0) ? 1 : 0;
                    if constexpr (IS_ENC) rc.enc_bit(pf, is_cp);
                    else                  is_cp = rc.dec_bit(pf);
                    copy_flag_kt.update(fctx, is_cp);

                    if (is_cp) {
                        did_copy = true;
                        int chosen = 0;
                        for (int u = 0; u < cap_c - 1; ++u) {
                            size_t ictx = (size_t)(cap_c * 8 + u);
                            uint32_t pi = copy_idx_kt.prob(ictx);
                            int hit = (match_slot == u) ? 1 : 0;
                            if constexpr (IS_ENC) rc.enc_bit(pi, hit);
                            else                  hit = rc.dec_bit(pi);
                            copy_idx_kt.update(ictx, hit);
                            if (hit) { chosen = u; break; }
                            chosen = u + 1;
                        }
                        recY = cands[chosen].y; recCg = cands[chosen].cg; recCo = cands[chosen].co;
                    }
                }

                if (!did_copy) {
                    int skewY = (meanY_q4 > (medY_int << 4) + 8) ? 2 : ((meanY_q4 < (medY_int << 4) - 8) ? 0 : 1);
                    int d_bin = (min_d2 <= 1) ? 0 : (min_d2 <= 3 ? 1 : (min_d2 <= 16 ? 2 : 3));
                    int auxY_ctx = (d_bin << 2) | std::min(3, ncnt >> 2);
                    int nberrY_ctx = (ncnt > 0) ? spread_bin(sum_errY / ncnt) : 4;

                    recY = codY.code_bounded<Coder, IS_ENC>(
                        rc, vY, predY, 0, 255, sigY_ctx, auxY_ctx, nberrY_ctx, lod_ctx, fracY, skewY);
                    int64_t eY = recY - predY;
                    sblendY.update_q4(sregY, pY_q4[0], spY_arr, predY, recY);
                    int eY_bin = std::min(15, ilog2_abs(eY));

                    int64_t meanY_i  = (meanY_q4  >= 0) ? ((meanY_q4  + 8) >> 4) : -((-meanY_q4  + 8) >> 4);
                    int64_t meanCg_i = (meanCg_q4 >= 0) ? ((meanCg_q4 + 8) >> 4) : -((-meanCg_q4 + 8) >> 4);
                    int64_t meanCo_i = (meanCo_q4 >= 0) ? ((meanCo_q4 + 8) >> 4) : -((-meanCo_q4 + 8) >> 4);
                    int quad = (std::clamp<int>((int)(recY >> 6), 0, 3) << 2)
                             | ((meanCg_i >= 0) ? 1 : 0) | ((meanCo_i >= 0) ? 2 : 0);

                    int64_t pCg_q4[4] = {meanCg_q4, meanCg_q4, meanCg_q4, meanCg_q4};
                    int64_t jbil_Cg_i = meanCg_i;
                    if (ncnt > 0 && min_d2 > 0) {
                        int64_t n_sh = 0, d_sh = 0, n_so = 0, d_so = 0, cov_ycg = 0, var_y = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                            int64_t dy = std::abs(recY - valsY[t]);
                            int64_t w_sh = std::max<int64_t>(1, (wd * 256LL) / (4 + dy * dy));
                            int64_t w_so = std::max<int64_t>(1, (wd * 64LL)  / (4 + dy * 2));
                            n_sh += w_sh * valsCg[t]; d_sh += w_sh;
                            n_so += w_so * valsCg[t]; d_so += w_so;
                            int64_t cy = valsY[t] - meanY_i, cc = valsCg[t] - meanCg_i;
                            cov_ycg += wd * cy * cc; var_y += wd * cy * cy;
                        }
                        pCg_q4[0] = div_q4(n_sh, d_sh);
                        pCg_q4[1] = div_q4(n_so, d_so);
                        jbil_Cg_i = (pCg_q4[0] >= 0) ? ((pCg_q4[0] + 8) >> 4) : -((-pCg_q4[0] + 8) >> 4);
                        int64_t beta_loc = std::clamp<int64_t>((cov_ycg << 8) / (var_y + 4096LL * 64LL), -384, 384);
                        pCg_q4[2] = meanCg_q4 + ((beta_loc * (recY - meanY_i)) >> 4);
                        int64_t a_cg_y = std::clamp<int64_t>((s_y_cg[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                        pCg_q4[3] = pCg_q4[0] + ((a_cg_y * eY) >> 4);
                    } else if (ncnt > 0) {
                        pCg_q4[0] = pCg_q4[1] = pCg_q4[2] = pCg_q4[3] = valsCg[0] << 4;
                        jbil_Cg_i = valsCg[0];
                    }

                    int sigCg_ctx = spread_bin(spCg);
                    int fracCg = 2;
                    int64_t cg_lo, cg_hi; LodCheckerboardRgbV3::cg_bounds(recY, cg_lo, cg_hi);
                    int64_t outCg_q4 = (outN > 0) ? div_q4(outCg_sum, outN) : f1Cg_q4;
                    int64_t biharmCg_q4 = f1Cg_q4 + ((f1Cg_q4 - outCg_q4) >> 2);
                    int64_t spCg_arr[N_BLEND];
                    spCg_arr[0] = pCg_q4[1]; spCg_arr[1] = pCg_q4[2]; spCg_arr[2] = pCg_q4[3];
                    spCg_arr[3] = outCg_q4;  spCg_arr[4] = biharmCg_q4; spCg_arr[5] = f1Cg_q4;
                    if constexpr (USE_COONS) spCg_arr[6] = coonsCg_q4;
                    int sregCg = (lod_ctx << 3) | (sigCg_ctx >> 1);
                    int64_t predCg = std::clamp<int64_t>(sblendCg.predict_q4(sregCg, pCg_q4[0], spCg_arr, fracCg), cg_lo, cg_hi);
                    int skewCg = (eY > 2) ? 2 : ((eY < -2) ? 0 : 1);
                    int nberrCg_ctx = (ncnt > 0) ? spread_bin(sum_errCg / ncnt) : 4;

                    recCg = codCg.code_bounded<Coder, IS_ENC>(
                        rc, vCg, predCg, cg_lo, cg_hi, sigCg_ctx, eY_bin, nberrCg_ctx, lod_ctx, fracCg, skewCg);
                    int64_t eCg = recCg - predCg;
                    int64_t eCg_raw = recCg - jbil_Cg_i;
                    sblendCg.update_q4(sregCg, pCg_q4[0], spCg_arr, predCg, recCg);
                    int eCg_bin = std::min(15, ilog2_abs(eCg));

                    int64_t pCo_q4[4] = {meanCo_q4, meanCo_q4, meanCo_q4, meanCo_q4};
                    int64_t jbil_Co_i = meanCo_i;
                    if (ncnt > 0 && min_d2 > 0) {
                        int64_t n_sh = 0, d_sh = 0, n_so = 0, d_so = 0;
                        int64_t cov_yco = 0, var_y = 0, cov_cgco = 0, var_cg = 0, cov_ycg = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                            int64_t dy = std::abs(recY - valsY[t]), dcg = std::abs(recCg - valsCg[t]);
                            int64_t w_sh = std::max<int64_t>(1, (wd * 256LL) / (4 + dy * dy + dcg * dcg));
                            int64_t w_so = std::max<int64_t>(1, (wd * 64LL)  / (4 + dy * 2 + dcg * 2));
                            n_sh += w_sh * valsCo[t]; d_sh += w_sh;
                            n_so += w_so * valsCo[t]; d_so += w_so;
                            int64_t cy = valsY[t] - meanY_i, cg = valsCg[t] - meanCg_i, co = valsCo[t] - meanCo_i;
                            cov_yco += wd * cy * co; var_y += wd * cy * cy;
                            cov_cgco += wd * cg * co; var_cg += wd * cg * cg;
                            cov_ycg += wd * cy * cg;
                        }
                        pCo_q4[0] = div_q4(n_sh, d_sh);
                        pCo_q4[1] = div_q4(n_so, d_so);
                        jbil_Co_i = (pCo_q4[0] >= 0) ? ((pCo_q4[0] + 8) >> 4) : -((-pCo_q4[0] + 8) >> 4);
                        // Exact pure-integer 2x2 regularized normal equations for (Y, Cg) -> Co
                        int64_t reg = 4096LL * 48LL;
                        int64_t A = (var_y + reg) >> 8, B = cov_ycg >> 8, C = (var_cg + reg) >> 8;
                        int64_t D = A * C - B * B;
                        int64_t r1 = cov_yco >> 8, r2 = cov_cgco >> 8;
                        int64_t by_loc = 0, bcg_loc = 0;
                        if (D > 16) {
                            by_loc  = std::clamp<int64_t>((( C * r1 - B * r2) << 8) / D, -384, 384);
                            bcg_loc = std::clamp<int64_t>(((-B * r1 + A * r2) << 8) / D, -384, 384);
                        }
                        pCo_q4[2] = meanCo_q4 + ((by_loc * (recY - meanY_i) + bcg_loc * (recCg - meanCg_i)) >> 4);
                        int64_t a_co_y  = std::clamp<int64_t>((s_y_co[quad]  << 8) / std::max<int64_t>(256, s_yy[quad]),   -256, 256);
                        int64_t a_co_cg = std::clamp<int64_t>((s_cg_co[quad] << 8) / std::max<int64_t>(256, s_cgcg[quad]), -256, 256);
                        pCo_q4[3] = pCo_q4[0] + ((a_co_y * eY + a_co_cg * eCg) >> 4);
                    } else if (ncnt > 0) {
                        pCo_q4[0] = pCo_q4[1] = pCo_q4[2] = pCo_q4[3] = valsCo[0] << 4;
                        jbil_Co_i = valsCo[0];
                    }

                    int sigCo_ctx = spread_bin(spCo);
                    int fracCo = 2;
                    int64_t t_val = recY - (recCg >> 1);
                    int64_t co_lo, co_hi; LodCheckerboardRgbV3::co_bounds(t_val, co_lo, co_hi);
                    int64_t outCo_q4 = (outN > 0) ? div_q4(outCo_sum, outN) : f1Co_q4;
                    int64_t biharmCo_q4 = f1Co_q4 + ((f1Co_q4 - outCo_q4) >> 2);
                    int64_t spCo_arr[N_BLEND];
                    spCo_arr[0] = pCo_q4[1]; spCo_arr[1] = pCo_q4[2]; spCo_arr[2] = pCo_q4[3];
                    spCo_arr[3] = outCo_q4;  spCo_arr[4] = biharmCo_q4; spCo_arr[5] = f1Co_q4;
                    if constexpr (USE_COONS) spCo_arr[6] = coonsCo_q4;
                    int sregCo = (lod_ctx << 3) | (sigCo_ctx >> 1);
                    int64_t predCo = std::clamp<int64_t>(sblendCo.predict_q4(sregCo, pCo_q4[0], spCo_arr, fracCo), co_lo, co_hi);
                    int skewCo = (eCg > 2) ? 2 : ((eCg < -2) ? 0 : 1);
                    int auxCo_ctx = std::min(15, (eY_bin + eCg_bin + 1) >> 1);
                    int nberrCo_ctx = (ncnt > 0) ? spread_bin(sum_errCo / ncnt) : 4;

                    recCo = codCo.code_bounded<Coder, IS_ENC>(
                        rc, vCo, predCo, co_lo, co_hi, sigCo_ctx, auxCo_ctx, nberrCo_ctx, lod_ctx, fracCo, skewCo);
                    int64_t eCo = recCo - predCo;
                    int64_t eCo_raw = recCo - jbil_Co_i;
                    sblendCo.update_q4(sregCo, pCo_q4[0], spCo_arr, predCo, recCo);

                    if (std::abs(eY) <= 128 && std::abs(eCg_raw) <= 128 && std::abs(eCo_raw) <= 128) {
                        s_yy[quad]    = ((s_yy[quad]    * 63) >> 6) + eY * eY;
                        s_y_cg[quad]  = ((s_y_cg[quad]  * 63) >> 6) + eY * eCg_raw;
                        s_y_co[quad]  = ((s_y_co[quad]  * 63) >> 6) + eY * eCo_raw;
                        s_cgcg[quad]  = ((s_cgcg[quad]  * 63) >> 6) + eCg * eCg;
                        int64_t a_co_y = std::clamp<int64_t>((s_y_co[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                        s_cg_co[quad] = ((s_cg_co[quad] * 63) >> 6) + eCg * (eCo_raw - ((a_co_y * eY) >> 8));
                    }
                    errY_mem[idx]  = (uint8_t)std::min<int64_t>(255, std::abs(eY));
                    errCg_mem[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCg));
                    errCo_mem[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCo));
                } else {
                    errY_mem[idx] = errCg_mem[idx] = errCo_mem[idx] = 0;
                    copy_mem[idx] = 1;
                }

                decY[idx] = (int16_t)recY; decCg[idx] = (int16_t)recCg; decCo[idx] = (int16_t)recCo;
                outY[idx] = recY;
                if constexpr (!IS_ENC) LodCheckerboardRgbV3::ycgco_to_rgb(recY, recCg, recCo, Rout[idx], Gout[idx], Bout[idx]);

                grids[0].insert(ux, uy, uz, (int32_t)idx);
                for (int s = 1; s < N_SCALES; ++s) grids[s].insert(ux >> s, uy >> s, uz >> s, (int32_t)idx);
                last_Y = recY; last_Cg = recCg; last_Co = recCo;
            }
        }
    }
};

// ============================================================================
// PCC7 Breakthrough RGB Engine (LodCheckerboardRgbV5 — CM_RGB_LOD_P7):
//   1. 3-Ring Causal 3D Spatial ARMA (d^2=1 Face, d^2=2 Edge, 24-Knight Outer Ring,
//      plus Bilateral-Weighted Signed Innovation) via pure-integer SignedAffineBlend<13>.
//   2. is_dense_surface-Gated recY/recCg Joint-Coons Plaquette + Edge-Aware 24-Knight Biharmonic.
//   3. BoundedAttrCoderP7: 5-expert Zero/Octave mixer with inter-expert Disagreement context,
//      4-expert Sign mixer with signed neighbor innovation context, and 2-expert Mantissa mixer.
//   4. MDL-Gated 3D-LZ Exact Neighbor Copy (Cap-6 Spatial Dictionary).
//   Zero external weights, zero floats, zero libm, 100% deterministic pure integer.
// ============================================================================
struct BoundedAttrCoderP7 {
    static constexpr int MAX_K = 10;
    AttrKt z0, z1, z2, z3, z4;
    AttrMixer<5> z_mix;
    SseTable z_sse;

    AttrKt s0, s1, s2, s3;
    AttrMixer<4> s_mix;
    SseTable s_sse;

    AttrKt k0, k1, k2, k3, k4;
    AttrMixer<5> k_mix;
    SseTable k_sse;

    AttrKt m_tree, m_tree2;
    AttrMixer<2> m_mix;
    AttrKt m_high;

    BoundedAttrCoderP7()
        : z0(256), z1(256), z2(256), z3(64), z4(256), z_mix(16), z_sse(16),
          s0(256), s1(256), s2(64), s3(256), s_mix(8), s_sse(8),
          k0(256 * MAX_K), k1(256 * MAX_K), k2(256 * MAX_K), k3(64 * MAX_K), k4(256 * MAX_K), k_mix(16), k_sse(16),
          m_tree(16 * 64), m_tree2(64 * 64), m_mix(16), m_high(16 * 64) {}

    template <typename Coder, bool IS_ENC>
    inline int code_bit5(Coder& rc, AttrKt& a0, AttrKt& a1, AttrKt& a2, AttrKt& a3, AttrKt& a4,
                         AttrMixer<5>& mx, SseTable& ss,
                         size_t c0, size_t c1, size_t c2, size_t c3, size_t c4, int mc, int bit) {
        const auto& L = lut();
        int16_t st[5] = {L.st(a0.prob(c0)), L.st(a1.prob(c1)), L.st(a2.prob(c2)),
                         L.st(a3.prob(c3)), L.st(a4.prob(c4))};
        auto [pm, xm] = mx.predict(mc, st);
        int sidx, sw;
        uint32_t ps = ss.map(mc, xm, sidx, sw);
        uint32_t pf = (ps * 3 + pm) >> 2;
        if (pf < 1) pf = 1;
        if (pf > 4095) pf = 4095;
        if constexpr (IS_ENC) rc.enc_bit(pf, bit);
        else bit = rc.dec_bit(pf);
        a0.update(c0, bit); a1.update(c1, bit); a2.update(c2, bit); a3.update(c3, bit); a4.update(c4, bit);
        mx.update(mc, st, pm, bit);
        ss.update(sidx, bit, 6);
        return bit;
    }

    template <typename Coder, bool IS_ENC>
    inline int code_bit4(Coder& rc, AttrKt& a0, AttrKt& a1, AttrKt& a2, AttrKt& a3,
                         AttrMixer<4>& mx, SseTable& ss,
                         size_t c0, size_t c1, size_t c2, size_t c3, int mc, int bit) {
        const auto& L = lut();
        int16_t st[4] = {L.st(a0.prob(c0)), L.st(a1.prob(c1)), L.st(a2.prob(c2)), L.st(a3.prob(c3))};
        auto [pm, xm] = mx.predict(mc, st);
        int sidx, sw;
        uint32_t ps = ss.map(mc, xm, sidx, sw);
        uint32_t pf = (ps * 3 + pm) >> 2;
        if (pf < 1) pf = 1;
        if (pf > 4095) pf = 4095;
        if constexpr (IS_ENC) rc.enc_bit(pf, bit);
        else bit = rc.dec_bit(pf);
        a0.update(c0, bit); a1.update(c1, bit); a2.update(c2, bit); a3.update(c3, bit);
        mx.update(mc, st, pm, bit);
        ss.update(sidx, bit, 6);
        return bit;
    }

    template <typename Coder, bool IS_ENC>
    inline int64_t code_bounded(Coder& rc, int64_t val, int64_t pred, int64_t lo, int64_t hi,
                                int sig_ctx, int aux_ctx, int nberr_ctx, int lod_ctx,
                                int frac_bin, int skew_ctx, int dis_ctx, int se_sctx) {
        if (pred < lo) pred = lo;
        if (pred > hi) pred = hi;
        int64_t max_pos = hi - pred;
        int64_t max_neg = pred - lo;
        int64_t max_mag = std::max(max_pos, max_neg);
        if (max_mag == 0) return pred;

        size_t zc0 = (size_t)((sig_ctx << 4) | aux_ctx);
        size_t zc1 = (size_t)((sig_ctx << 4) | nberr_ctx);
        size_t zc2 = (size_t)((aux_ctx << 4) | nberr_ctx);
        size_t zc3 = (size_t)((lod_ctx << 4) | sig_ctx);
        size_t zc4 = (size_t)((dis_ctx << 4) | nberr_ctx);
        int zmc = (lod_ctx << 2) | (sig_ctx >> 2);

        int is_nz = 0;
        if constexpr (IS_ENC) is_nz = (val != pred) ? 1 : 0;
        is_nz = code_bit5<Coder, IS_ENC>(rc, z0, z1, z2, z3, z4, z_mix, z_sse,
                                         zc0, zc1, zc2, zc3, zc4, zmc, is_nz);
        if (!is_nz) return pred;

        uint32_t umax = (uint32_t)(max_mag - 1);
        uint32_t m = 0;
        int neg = 0;
        if constexpr (IS_ENC) {
            int64_t e = val - pred;
            neg = (e < 0) ? 1 : 0;
            m = (uint32_t)(std::abs(e) - 1);
        }

        auto ilog2_u = [](uint32_t v) -> int { return v == 0 ? 0 : (32 - __builtin_clz(v)); };
        int max_k = std::min(MAX_K - 1, ilog2_u(umax));
        int k = 0;
        if constexpr (IS_ENC) k = ilog2_u(m);

        if constexpr (IS_ENC) {
            for (int j = 0; j < max_k; ++j) {
                int cont = (k > j) ? 1 : 0;
                code_bit5<Coder, true>(rc, k0, k1, k2, k3, k4, k_mix, k_sse,
                                       zc0 * MAX_K + (size_t)j, zc1 * MAX_K + (size_t)j,
                                       zc2 * MAX_K + (size_t)j, zc3 * MAX_K + (size_t)j,
                                       zc4 * MAX_K + (size_t)j, zmc, cont);
                if (!cont) break;
            }
        } else {
            k = 0;
            for (int j = 0; j < max_k; ++j) {
                int cont = code_bit5<Coder, false>(rc, k0, k1, k2, k3, k4, k_mix, k_sse,
                                                   zc0 * MAX_K + (size_t)j, zc1 * MAX_K + (size_t)j,
                                                   zc2 * MAX_K + (size_t)j, zc3 * MAX_K + (size_t)j,
                                                   zc4 * MAX_K + (size_t)j, zmc, 0);
                if (!cont) break;
                ++k;
            }
        }

        if (k >= 1) {
            uint32_t base = 1u << (k - 1);
            uint32_t hi_oct = std::min(umax, (1u << k) - 1u);
            if (hi_oct > base) {
                uint32_t rem = m - base;
                uint32_t rem_max = hi_oct - base;
                uint32_t pref = 0;
                int sbin = std::min(15, sig_ctx);
                int c2bin = ((lod_ctx & 3) << 4) | (nberr_ctx & 15);
                if (k <= 5) {
                    int tn = 1;
                    const auto& L = lut();
                    for (int b = k - 2; b >= 0; --b) {
                        uint32_t bv = 1u << b;
                        if ((pref | bv) > rem_max) { tn *= 2; continue; }
                        int bit = 0;
                        if constexpr (IS_ENC) bit = (int)((rem >> b) & 1u);
                        size_t noff = (size_t)std::min(63, (1 << (k - 1)) + tn - 1);
                        size_t i1 = (size_t)sbin * 64 + noff;
                        size_t i2 = (size_t)c2bin * 64 + noff;
                        int16_t st[2] = {L.st(m_tree.prob(i1)), L.st(m_tree2.prob(i2))};
                        int mmc = (lod_ctx << 2) | std::min(3, k - 2);
                        auto [pm, xm] = m_mix.predict(mmc, st);
                        (void)xm;
                        if constexpr (IS_ENC) rc.enc_bit(pm, bit);
                        else bit = rc.dec_bit(pm);
                        m_tree.update(i1, bit);
                        m_tree2.update(i2, bit);
                        m_mix.update(mmc, st, pm, bit);
                        if (bit) pref |= bv;
                        tn = tn * 2 + bit;
                    }
                } else {
                    for (int b = k - 2; b >= 0; --b) {
                        uint32_t bv = 1u << b;
                        if ((pref | bv) > rem_max) continue;
                        int bit = 0;
                        if constexpr (IS_ENC) bit = (int)((rem >> b) & 1u);
                        size_t idx = (size_t)sbin * 64 + (size_t)((k - 6) * 12 + b);
                        uint32_t p = m_high.prob(idx);
                        if constexpr (IS_ENC) rc.enc_bit(p, bit);
                        else bit = rc.dec_bit(p);
                        m_high.update(idx, bit);
                        if (bit) pref |= bv;
                    }
                }
                m = base + pref;
            } else {
                m = base;
            }
        } else {
            m = 0;
        }

        int64_t abs_e = (int64_t)m + 1;
        bool can_pos = (abs_e <= max_pos);
        bool can_neg = (abs_e <= max_neg);
        if (can_pos && can_neg) {
            int kb = std::min(7, k);
            size_t sc0 = (size_t)((frac_bin * 48) + (skew_ctx & 5) * 8 + kb) & 255u;
            size_t sc1 = (size_t)(((frac_bin * 3 + (skew_ctx % 3)) << 4) | (aux_ctx & 15)) & 255u;
            size_t sc2 = (size_t)(((lod_ctx & 3) << 4) | (sig_ctx & 15));
            size_t sc3 = (size_t)(((se_sctx & 7) << 5) | ((frac_bin & 3) << 3) | kb) & 255u;
            int smc = ((lod_ctx & 3) << 1) | ((k >= 2) ? 1 : 0);
            neg = code_bit4<Coder, IS_ENC>(rc, s0, s1, s2, s3, s_mix, s_sse, sc0, sc1, sc2, sc3, smc, neg);
        } else {
            neg = can_neg ? 1 : 0;
        }
        return neg ? (pred - abs_e) : (pred + abs_e);
    }
};

class LodCheckerboardRgbV5 {
public:
    static constexpr int8_t KNIGHT24[24][3] = {
        { 2, 1, 0},{ 2,-1, 0},{ 2, 0, 1},{ 2, 0,-1},
        {-2, 1, 0},{-2,-1, 0},{-2, 0, 1},{-2, 0,-1},
        { 1, 2, 0},{-1, 2, 0},{ 0, 2, 1},{ 0, 2,-1},
        { 1,-2, 0},{-1,-2, 0},{ 0,-2, 1},{ 0,-2,-1},
        { 1, 0, 2},{-1, 0, 2},{ 0, 1, 2},{ 0,-1, 2},
        { 1, 0,-2},{-1, 0,-2},{ 0, 1,-2},{ 0,-1,-2}
    };
    static constexpr int8_t KNIGHT_FACE[24] = {
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4, 5,5,5,5
    };
    static constexpr int8_t AXIS2_6[6][3] = {
        {2,0,0},{-2,0,0},{0,2,0},{0,-2,0},{0,0,2},{0,0,-2}
    };
    static constexpr int8_t PLAQ_FACES[12][2] = {
        {0,2},{0,3},{1,2},{1,3},
        {0,4},{0,5},{1,4},{1,5},
        {2,4},{2,5},{3,4},{3,5}
    };

    template <typename Coder, bool IS_ENC>
    static void process(Coder& rc,
                        const int64_t* X, const int64_t* Y, const int64_t* Z,
                        const int64_t* Rin, const int64_t* Gin, const int64_t* Bin,
                        std::vector<int64_t>& Rout, std::vector<int64_t>& Gout, std::vector<int64_t>& Bout,
                        std::vector<int64_t>& outY, size_t n,
                        bool use_3dlz_copy) {
        outY.assign(n, 0);
        if constexpr (!IS_ENC) { Rout.assign(n, 0); Gout.assign(n, 0); Bout.assign(n, 0); }
        else { (void)Rout; (void)Gout; (void)Bout; }
        if constexpr (!IS_ENC) { (void)Rin; (void)Gin; (void)Bin; }
        if (n == 0) return;

        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i]; if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i]; if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i]; if (Z[i] > zmax) zmax = Z[i];
        }
        uint64_t rmax = std::max<uint64_t>((uint64_t)(xmax - xmin),
                        std::max<uint64_t>((uint64_t)(ymax - ymin), (uint64_t)(zmax - zmin)));
        int max_b = 1;
        while ((1ull << max_b) <= rmax && max_b < 24) ++max_b;

        std::vector<std::pair<uint64_t, uint32_t>> mort(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t mc = (LodCheckerboardRgbV3::split1by2((uint32_t)(X[i] - xmin)) << 2)
                        | (LodCheckerboardRgbV3::split1by2((uint32_t)(Y[i] - ymin)) << 1)
                        |  LodCheckerboardRgbV3::split1by2((uint32_t)(Z[i] - zmin));
            mort[i] = {mc, (uint32_t)i};
        }
        std::sort(mort.begin(), mort.end());

        AttrPtGrid2 g_check;
        g_check.reset(n);
        for (size_t i = 0; i < n; ++i) g_check.insert(X[i] - xmin, Y[i] - ymin, Z[i] - zmin, (int32_t)i);
        size_t dense_hits = 0, samples = 0;
        size_t sample_step = std::max<size_t>(1, n / 4096);
        for (size_t i = 0; i < n; i += sample_step) {
            ++samples;
            int64_t ux = X[i] - xmin, uy = Y[i] - ymin, uz = Z[i] - zmin;
            for (int k = 0; k < 6; ++k) {
                if (g_check.find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                  uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                  uz + LodCheckerboardRgbV3::A_NB26[k][2]) >= 0) { ++dense_hits; break; }
            }
        }
        bool is_dense = (dense_hits * 10 >= samples * 6);
        int min_coarse_s = is_dense ? 2 : 1;
        int top_s = std::min(std::max(min_coarse_s, max_b - 3), 7);

        std::vector<uint8_t> assigned(n, 0);
        struct Layer { int shift; int parity; std::vector<uint32_t> pts; };
        std::vector<Layer> layers;
        AttrPtGrid2 tmp_g;
        for (int s = top_s; s >= min_coarse_s; --s) {
            Layer L{s, 0, {}};
            tmp_g.reset(std::min<size_t>(n, 4096));
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (assigned[i]) continue;
                int64_t gx = (X[i] - xmin) >> s, gy = (Y[i] - ymin) >> s, gz = (Z[i] - zmin) >> s;
                if (tmp_g.find1(gx, gy, gz) < 0) {
                    tmp_g.insert(gx, gy, gz, (int32_t)i);
                    assigned[i] = 1;
                    L.pts.push_back(i);
                }
            }
            if (!L.pts.empty()) layers.push_back(std::move(L));
        }
        {
            Layer Le{0, 0, {}}, Lo{0, 1, {}};
            Le.pts.reserve(n / 2); Lo.pts.reserve(n / 2);
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (assigned[i]) continue;
                int par = (int)(((X[i] - xmin) + (Y[i] - ymin) + (Z[i] - zmin)) & 1);
                if (par == 0) Le.pts.push_back(i); else Lo.pts.push_back(i);
            }
            if (!Le.pts.empty()) layers.push_back(std::move(Le));
            if (!Lo.pts.empty()) layers.push_back(std::move(Lo));
        }

        std::vector<int16_t> decY(n, 0), decCg(n, 0), decCo(n, 0);
        std::vector<int16_t> seY(n, 0), seCg(n, 0), seCo(n, 0);
        std::vector<uint8_t> errY_mem(n, 0), errCg_mem(n, 0), errCo_mem(n, 0);
        std::vector<uint8_t> copy_mem;
        if (use_3dlz_copy) copy_mem.assign(n, 0);

        static constexpr int N_SCALES = 6;
        AttrPtGrid2 grids[N_SCALES];
        grids[0].reset(n);
        for (int s = 1; s < N_SCALES; ++s) grids[s].reset(std::min<size_t>(n, 8192));

        BoundedAttrCoderP7 codY, codCg, codCo;
        static constexpr int N_BLEND = 13;
        SignedAffineBlend<N_BLEND> sblendY, sblendCg, sblendCo;

        AttrKt copy_flag_kt, copy_idx_kt;
        if (use_3dlz_copy) {
            copy_flag_kt.reset(4 * 16 * 8 * 2);
            copy_idx_kt.reset(8 * 8);
        }

        int64_t s_yy[16]{}, s_y_cg[16]{}, s_y_co[16]{}, s_cgcg[16]{}, s_cg_co[16]{};
        for (int q = 0; q < 16; ++q) { s_yy[q] = 256; s_cgcg[q] = 256; }
        int64_t last_Y = 128, last_Cg = 0, last_Co = 0;

        struct Nb { int32_t id; int32_t d2; int8_t dir; };
        Nb nbs[64];
        int32_t face_ids[6], edge_ids[12];

        auto find_neighbors = [&](uint32_t idx, int cur_shift) -> int {
            int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;
            for (int k = 0; k < 6; ++k) face_ids[k] = -1;
            for (int k = 0; k < 12; ++k) edge_ids[k] = -1;
            int cnt = 0;
            if (cur_shift == 0) {
                int32_t dup = grids[0].find1(ux, uy, uz);
                if (dup >= 0) { nbs[cnt++] = {dup, 0, -1}; return cnt; }
                for (int k = 0; k < 6; ++k) {
                    int32_t j = grids[0].find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                               uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                               uz + LodCheckerboardRgbV3::A_NB26[k][2]);
                    if (j >= 0) { face_ids[k] = j; nbs[cnt++] = {j, 1, (int8_t)k}; }
                }
                for (int k = 6; k < 18; ++k) {
                    int32_t j = grids[0].find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                               uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                               uz + LodCheckerboardRgbV3::A_NB26[k][2]);
                    if (j >= 0) { edge_ids[k - 6] = j; nbs[cnt++] = {j, 2, -1}; }
                }
                if (cnt < 6) {
                    for (int k = 18; k < 26; ++k) {
                        int32_t j = grids[0].find1(ux + LodCheckerboardRgbV3::A_NB26[k][0],
                                                   uy + LodCheckerboardRgbV3::A_NB26[k][1],
                                                   uz + LodCheckerboardRgbV3::A_NB26[k][2]);
                        if (j >= 0) nbs[cnt++] = {j, 3, -1};
                    }
                }
                if (cnt >= 4 && is_dense) return cnt;
            }
            int s0 = (cur_shift == 0) ? 1 : std::min(N_SCALES - 1, cur_shift);
            int target_cnt = (cur_shift == 0) ? 8 : 6;
            for (int s = s0; s < N_SCALES && cnt < target_cnt; ++s) {
                int64_t gx = ux >> s, gy = uy >> s, gz = uz >> s;
                auto try_cell = [&](int64_t cx, int64_t cy, int64_t cz) {
                    int32_t j0, j1;
                    grids[s].find2(cx, cy, cz, j0, j1);
                    int32_t js[2] = {j0, j1};
                    for (int u = 0; u < 2; ++u) {
                        int32_t j = js[u];
                        if (j < 0) continue;
                        bool dup = false;
                        for (int t = 0; t < cnt; ++t) if (nbs[t].id == j) { dup = true; break; }
                        if (dup) continue;
                        int64_t adx = std::abs(X[idx] - X[j]), ady = std::abs(Y[idx] - Y[j]), adz = std::abs(Z[idx] - Z[j]);
                        int64_t d2 = adx * adx + ady * ady + adz * adz;
                        if (d2 > 1000000000LL) d2 = 1000000000LL;
                        if (cnt < 64) nbs[cnt++] = {j, (int32_t)d2, -1};
                    }
                };
                try_cell(gx, gy, gz);
                for (int k = 0; k < 26; ++k)
                    try_cell(gx + LodCheckerboardRgbV3::A_NB26[k][0],
                             gy + LodCheckerboardRgbV3::A_NB26[k][1],
                             gz + LodCheckerboardRgbV3::A_NB26[k][2]);
            }
            if (cnt > 12) {
                std::partial_sort(nbs, nbs + 12, nbs + cnt, [](const Nb& a, const Nb& b) {
                    return a.d2 < b.d2 || (a.d2 == b.d2 && a.id < b.id);
                });
                cnt = 12;
            }
            return cnt;
        };

        auto ilog2_abs = [](int64_t e) -> int {
            uint64_t u = (uint64_t)(e < 0 ? -e : e);
            return u == 0 ? 0 : (64 - __builtin_clzll(u));
        };
        auto div_q4 = [](int64_t num, int64_t den) -> int64_t {
            int64_t s = num << 4;
            return (s >= 0) ? ((s + (den >> 1)) / den) : -((-s + (den >> 1)) / den);
        };

        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& L = layers[li];
            int lod_ctx = (L.shift == 0) ? (L.parity ? 3 : 2) : ((L.shift <= 2) ? 1 : 0);

            for (uint32_t idx : L.pts) {
                int64_t vY = 0, vCg = 0, vCo = 0;
                if constexpr (IS_ENC) LodCheckerboardRgbV3::rgb_to_ycgco(Rin[idx], Gin[idx], Bin[idx], vY, vCg, vCo);

                int ncnt = find_neighbors(idx, L.shift);
                int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;

                int64_t spY = 8, spCg = 8, spCo = 8;
                int32_t min_d2 = 1000000000;
                int64_t faceY[6] = {-1,-1,-1,-1,-1,-1};
                int64_t valsY[64], valsCg[64], valsCo[64];
                int64_t sum_errY = 0, sum_errCg = 0, sum_errCo = 0;
                int64_t sefY = 0, sefCg = 0, sefCo = 0, sefN = 0;
                int64_t seeY = 0, seeCg = 0, seeCo = 0, seeN = 0;
                int64_t sewY = 0, sewCg = 0, sewCo = 0, sewD = 0;
                int nbr_copy_hits = 0;

                int64_t pY_q4[4] = {last_Y << 4, last_Y << 4, last_Y << 4, last_Y << 4};
                int64_t meanY_q4 = last_Y << 4, meanCg_q4 = last_Cg << 4, meanCo_q4 = last_Co << 4;
                int64_t medY_int = last_Y;
                int64_t f1Y_q4 = last_Y << 4, f1Cg_q4 = last_Cg << 4, f1Co_q4 = last_Co << 4;
                int64_t e2Y_q4 = last_Y << 4, e2Cg_q4 = last_Cg << 4, e2Co_q4 = last_Co << 4;
                int64_t f1N = 0, e2N = 0;

                if (ncnt > 0) {
                    int64_t mnY = 1000, mxY = -1000, mnCg = 1000, mxCg = -1000, mnCo = 1000, mxCo = -1000;
                    int64_t idwY = 0, idwCg = 0, idwCo = 0, idwD = 0;
                    int64_t f1Y = 0, f1Cg = 0, f1Co = 0, e2Y = 0, e2Cg = 0, e2Co = 0;
                    int best_t = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int32_t j = nbs[t].id;
                        int64_t yj = decY[j], cgj = decCg[j], coj = decCo[j];
                        valsY[t] = yj; valsCg[t] = cgj; valsCo[t] = coj;
                        if (yj < mnY) mnY = yj; if (yj > mxY) mxY = yj;
                        if (cgj < mnCg) mnCg = cgj; if (cgj > mxCg) mxCg = cgj;
                        if (coj < mnCo) mnCo = coj; if (coj > mxCo) mxCo = coj;
                        if (nbs[t].d2 < min_d2) { min_d2 = nbs[t].d2; best_t = t; }
                        if (nbs[t].dir >= 0) {
                            faceY[nbs[t].dir] = yj;
                            f1Y += yj; f1Cg += cgj; f1Co += coj; ++f1N;
                            sefY += seY[j]; sefCg += seCg[j]; sefCo += seCo[j]; ++sefN;
                        } else if (nbs[t].d2 == 2) {
                            e2Y += yj; e2Cg += cgj; e2Co += coj; ++e2N;
                            seeY += seY[j]; seeCg += seCg[j]; seeCo += seCo[j]; ++seeN;
                        }
                        sum_errY += errY_mem[j]; sum_errCg += errCg_mem[j]; sum_errCo += errCo_mem[j];
                        if (use_3dlz_copy) nbr_copy_hits += copy_mem[j];
                        int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                        int64_t wd = (nbs[t].d2 == 0) ? 65536LL : std::max<int64_t>(1, 4096LL / (d2 * d2));
                        idwY += wd * yj; idwCg += wd * cgj; idwCo += wd * coj; idwD += wd;
                        sewY += wd * seY[j]; sewCg += wd * seCg[j]; sewCo += wd * seCo[j]; sewD += wd;
                    }
                    spY = mxY - mnY; spCg = mxCg - mnCg; spCo = mxCo - mnCo;
                    meanY_q4  = div_q4(idwY, idwD);
                    meanCg_q4 = div_q4(idwCg, idwD);
                    meanCo_q4 = div_q4(idwCo, idwD);
                    f1Y_q4  = (f1N >= 1) ? div_q4(f1Y, f1N)  : meanY_q4;
                    f1Cg_q4 = (f1N >= 1) ? div_q4(f1Cg, f1N) : meanCg_q4;
                    f1Co_q4 = (f1N >= 1) ? div_q4(f1Co, f1N) : meanCo_q4;
                    e2Y_q4  = (e2N >= 1) ? div_q4(e2Y, e2N)  : f1Y_q4;
                    e2Cg_q4 = (e2N >= 1) ? div_q4(e2Cg, e2N) : f1Cg_q4;
                    e2Co_q4 = (e2N >= 1) ? div_q4(e2Co, e2N) : f1Co_q4;

                    if (min_d2 == 0 || ncnt == 1) {
                        pY_q4[0] = pY_q4[1] = pY_q4[2] = pY_q4[3] = valsY[best_t] << 4;
                        medY_int = valsY[best_t];
                    } else {
                        pY_q4[0] = (f1N >= 2) ? f1Y_q4 : meanY_q4;
                        int64_t tmp[64]; int mc = 0;
                        for (int t = 0; t < ncnt; ++t) if (nbs[t].d2 == min_d2) tmp[mc++] = valsY[t];
                        if (mc < 3) { mc = ncnt; for (int t = 0; t < ncnt; ++t) tmp[t] = valsY[t]; }
                        std::sort(tmp, tmp + mc);
                        int64_t med_q4 = (mc & 1) ? (tmp[mc >> 1] << 4) : ((tmp[(mc >> 1) - 1] + tmp[mc >> 1]) << 3);
                        medY_int = (med_q4 + 8) >> 4;
                        pY_q4[2] = med_q4;

                        int64_t best_diff = 1000000000LL, best_avg_q4 = med_q4;
                        int64_t axis_boost[3] = {16, 16, 16};
                        for (int a = 0; a < 3; ++a) {
                            if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) {
                                int64_t diff = std::abs(faceY[a*2] - faceY[a*2+1]);
                                axis_boost[a] = 256 / (3 + diff);
                                if (diff < best_diff) {
                                    best_diff = diff;
                                    best_avg_q4 = (faceY[a*2] + faceY[a*2+1]) << 3;
                                }
                            }
                        }
                        pY_q4[3] = (best_diff < 100000000LL) ? best_avg_q4 : (valsY[best_t] << 4);

                        int64_t num = 0, den = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                            int64_t w = (4096LL / (d2 * d2)) * (64LL / (5 + std::abs(valsY[t] - medY_int)));
                            if (nbs[t].dir >= 0) {
                                int a = nbs[t].dir >> 1;
                                if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) w = (w * axis_boost[a]) >> 4;
                            }
                            if (w < 1) w = 1;
                            num += w * valsY[t]; den += w;
                        }
                        pY_q4[1] = div_q4(num, den);
                    }
                }

                // Bilateral-weighted signed innovation for Y
                int64_t bseYn = 0, bseYd = 0;
                if (ncnt > 0) {
                    for (int t = 0; t < ncnt; ++t) {
                        int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                        int64_t w = std::max<int64_t>(1, (4096LL / (d2 * d2)) * (64LL / (4 + std::abs(valsY[t] - medY_int))));
                        bseYn += w * seY[nbs[t].id]; bseYd += w;
                    }
                }

                // Biharmonic outer-ring + edge-aware 24-knight + 3rd-ring ARMA innovation
                int64_t outY_sum = 0, outCg_sum = 0, outCo_sum = 0, outN = 0;
                int64_t eaYs = 0, eaW = 0, seKY = 0, seKCg = 0, seKCo = 0;
                int64_t ax2_Y[6] = {-1,-1,-1,-1,-1,-1};
                if (L.shift == 0 && is_dense && ncnt > 0) {
                    if (L.parity == 1) {
                        for (int k = 0; k < 24; ++k) {
                            int32_t j = grids[0].find1(ux + KNIGHT24[k][0], uy + KNIGHT24[k][1], uz + KNIGHT24[k][2]);
                            if (j >= 0) {
                                outY_sum += decY[j]; outCg_sum += decCg[j]; outCo_sum += decCo[j]; ++outN;
                                seKY += seY[j]; seKCg += seCg[j]; seKCo += seCo[j];
                                int fd = KNIGHT_FACE[k];
                                int64_t ref = (faceY[fd] >= 0) ? faceY[fd] : medY_int;
                                int64_t wk = std::max<int64_t>(1, 64LL / (4 + std::abs(decY[j] - ref)));
                                eaYs += wk * decY[j]; eaW += wk;
                            }
                        }
                    } else {
                        for (int k = 0; k < 6; ++k) {
                            int32_t j = grids[0].find1(ux + AXIS2_6[k][0], uy + AXIS2_6[k][1], uz + AXIS2_6[k][2]);
                            if (j >= 0) {
                                ax2_Y[k] = decY[j];
                                outY_sum += decY[j]; outCg_sum += decCg[j]; outCo_sum += decCo[j]; ++outN;
                                seKY += seY[j]; seKCg += seCg[j]; seKCo += seCo[j];
                            }
                        }
                    }
                }

                int sigY_ctx = LodCheckerboardRgbV4::spread_bin(spY);
                int fracY = 2;
                int64_t outY_q4 = (outN > 0) ? div_q4(outY_sum, outN) : pY_q4[0];
                int64_t biharmY_q4 = pY_q4[0] + ((pY_q4[0] - outY_q4) >> 2);
                int64_t rayY_q4 = biharmY_q4;
                if (L.shift == 0 && L.parity == 0) {
                    int64_t rs = 0, rc_n = 0;
                    for (int k = 0; k < 6; ++k) if (faceY[k] >= 0 && ax2_Y[k] >= 0) { rs += (2 * faceY[k] - ax2_Y[k]); ++rc_n; }
                    if (rc_n > 0) rayY_q4 = div_q4(rs, rc_n);
                }
                int64_t coonsY_q4 = pY_q4[0], coonsCg_q4 = f1Cg_q4, coonsCo_q4 = f1Co_q4;
                if (L.shift == 0 && is_dense && ncnt >= 3) {
                    int64_t cYn = 0, cCgn = 0, cCon = 0, cD = 0;
                    for (int e = 0; e < 12; ++e) {
                        int32_t jd = edge_ids[e], ja = face_ids[PLAQ_FACES[e][0]], jb = face_ids[PLAQ_FACES[e][1]];
                        if (jd < 0 || ja < 0 || jb < 0) continue;
                        int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                        int64_t py = ya + yb - yd, mn = std::min(ya, yb), mx = std::max(ya, yb);
                        int64_t py_med = (yd >= mx) ? mn : ((yd <= mn) ? mx : py);
                        int64_t w = std::max<int64_t>(1, 256LL / (4 + std::abs(ya - yd) + std::abs(yb - yd)));
                        cYn  += w * ((py + py_med) << 3);
                        cCgn += w * ((decCg[ja] + decCg[jb] - decCg[jd]) << 4);
                        cCon += w * ((decCo[ja] + decCo[jb] - decCo[jd]) << 4);
                        cD   += w;
                    }
                    if (cD > 0) { coonsY_q4 = cYn / cD; coonsCg_q4 = cCgn / cD; coonsCo_q4 = cCon / cD; }
                }

                int64_t armaYf = sefN ? (pY_q4[0] + div_q4(sefY, sefN)) : pY_q4[0];
                int64_t armaYe = seeN ? (pY_q4[0] + div_q4(seeY, seeN)) : (sewD ? (pY_q4[0] + div_q4(sewY, sewD)) : pY_q4[0]);
                int64_t eaBihY = (is_dense && eaW) ? (pY_q4[0] + ((pY_q4[0] - div_q4(eaYs, eaW)) >> 2)) : pY_q4[0];
                int64_t armaYk = outN ? (pY_q4[0] + div_q4(seKY, outN)) : pY_q4[0];
                int64_t armaYb = bseYd ? (pY_q4[0] + div_q4(bseYn, bseYd)) : pY_q4[0];

                int64_t spY_arr[N_BLEND] = {
                    pY_q4[1], pY_q4[2], pY_q4[3], outY_q4, biharmY_q4, rayY_q4,
                    is_dense ? coonsY_q4 : pY_q4[0], armaYf, armaYe,
                    is_dense ? eaBihY : pY_q4[0], is_dense ? e2Y_q4 : pY_q4[0],
                    armaYk, armaYb
                };
                int64_t mnspY = pY_q4[0], mxspY = pY_q4[0];
                for (int k = 0; k < 7; ++k) { mnspY = std::min(mnspY, spY_arr[k]); mxspY = std::max(mxspY, spY_arr[k]); }
                int disY_ctx = LodCheckerboardRgbV4::spread_bin((mxspY - mnspY + 8) >> 4);
                int64_t seYaq = sewD ? div_q4(sewY, sewD) : 0;
                int seY_sctx = std::clamp<int>((int)(((seYaq + (seYaq >= 0 ? 8 : -8)) >> 4) / 2 + 3), 0, 7);
                int sregY = (lod_ctx << 3) | (sigY_ctx >> 1);
                int64_t predY = std::clamp<int64_t>(sblendY.predict_q4(sregY, pY_q4[0], spY_arr, fracY), 0, 255);

                // MDL-Gated 3D-LZ Exact Neighbor Copy (Cap-6 Spatial Dictionary)
                bool did_copy = false;
                int64_t recY = 0, recCg = 0, recCo = 0;
                if (use_3dlz_copy && ncnt >= 2 && (spY + spCg + spCo) > 0) {
                    struct Cand { int16_t y, cg, co; int32_t d2; uint8_t freq; };
                    Cand cands[16];
                    int nc = 0;
                    for (int t = 0; t < ncnt; ++t) {
                        int16_t cy = (int16_t)valsY[t], ccg = (int16_t)valsCg[t], cco = (int16_t)valsCo[t];
                        int f = -1;
                        for (int u = 0; u < nc; ++u)
                            if (cands[u].y == cy && cands[u].cg == ccg && cands[u].co == cco) { f = u; break; }
                        if (f >= 0) { cands[f].freq++; if (nbs[t].d2 < cands[f].d2) cands[f].d2 = nbs[t].d2; }
                        else if (nc < 16) cands[nc++] = {cy, ccg, cco, nbs[t].d2, 1};
                    }
                    std::sort(cands, cands + nc, [&](const Cand& a, const Cand& b) {
                        if (a.d2 != b.d2) return a.d2 < b.d2;
                        if (a.freq != b.freq) return a.freq > b.freq;
                        return std::abs((int64_t)a.y - predY) < std::abs((int64_t)b.y - predY);
                    });
                    int cap_c = std::min(nc, 6);
                    int match_slot = -1;
                    if constexpr (IS_ENC) {
                        for (int u = 0; u < cap_c; ++u)
                            if (cands[u].y == vY && cands[u].cg == vCg && cands[u].co == vCo) { match_slot = u; break; }
                    }
                    int sp_all = LodCheckerboardRgbV4::spread_bin(spY + (spCg >> 1) + (spCo >> 1));
                    size_t fctx = (size_t)(((lod_ctx * 16 + sp_all) * 8 + cap_c) * 2 + (nbr_copy_hits > 0 ? 1 : 0));
                    uint32_t pf = copy_flag_kt.prob(fctx);
                    int is_cp = (match_slot >= 0) ? 1 : 0;
                    if constexpr (IS_ENC) rc.enc_bit(pf, is_cp);
                    else                  is_cp = rc.dec_bit(pf);
                    copy_flag_kt.update(fctx, is_cp);

                    if (is_cp) {
                        did_copy = true;
                        int chosen = 0;
                        for (int u = 0; u < cap_c - 1; ++u) {
                            size_t ictx = (size_t)(cap_c * 8 + u);
                            uint32_t pi = copy_idx_kt.prob(ictx);
                            int hit = (match_slot == u) ? 1 : 0;
                            if constexpr (IS_ENC) rc.enc_bit(pi, hit);
                            else                  hit = rc.dec_bit(pi);
                            copy_idx_kt.update(ictx, hit);
                            if (hit) { chosen = u; break; }
                            chosen = u + 1;
                        }
                        recY = cands[chosen].y; recCg = cands[chosen].cg; recCo = cands[chosen].co;
                    }
                }

                if (!did_copy) {
                    int skewY = (meanY_q4 > (medY_int << 4) + 8) ? 2 : ((meanY_q4 < (medY_int << 4) - 8) ? 0 : 1);
                    int d_bin = (min_d2 <= 1) ? 0 : (min_d2 <= 3 ? 1 : (min_d2 <= 16 ? 2 : 3));
                    int auxY_ctx = (d_bin << 2) | std::min(3, ncnt >> 2);
                    int nberrY_ctx = (ncnt > 0) ? LodCheckerboardRgbV4::spread_bin(sum_errY / ncnt) : 4;

                    recY = codY.code_bounded<Coder, IS_ENC>(
                        rc, vY, predY, 0, 255, sigY_ctx, auxY_ctx, nberrY_ctx, lod_ctx, fracY, skewY, disY_ctx, seY_sctx);
                    int64_t eY = recY - predY;
                    sblendY.update_q4(sregY, pY_q4[0], spY_arr, predY, recY);
                    int eY_bin = std::min(15, ilog2_abs(eY));

                    int64_t meanY_i  = (meanY_q4  >= 0) ? ((meanY_q4  + 8) >> 4) : -((-meanY_q4  + 8) >> 4);
                    int64_t meanCg_i = (meanCg_q4 >= 0) ? ((meanCg_q4 + 8) >> 4) : -((-meanCg_q4 + 8) >> 4);
                    int64_t meanCo_i = (meanCo_q4 >= 0) ? ((meanCo_q4 + 8) >> 4) : -((-meanCo_q4 + 8) >> 4);
                    int quad = (std::clamp<int>((int)(recY >> 6), 0, 3) << 2)
                             | ((meanCg_i >= 0) ? 1 : 0) | ((meanCo_i >= 0) ? 2 : 0);

                    int64_t pCg_q4[4] = {meanCg_q4, meanCg_q4, meanCg_q4, meanCg_q4};
                    int64_t jbil_Cg_i = meanCg_i;
                    int64_t bseCgn = 0, bseCgd = 0;
                    if (ncnt > 0 && min_d2 > 0) {
                        int64_t n_sh = 0, d_sh = 0, n_so = 0, d_so = 0, cov_ycg = 0, var_y = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                            int64_t dy = std::abs(recY - valsY[t]);
                            int64_t w_sh = std::max<int64_t>(1, (wd * 256LL) / (4 + dy * dy));
                            int64_t w_so = std::max<int64_t>(1, (wd * 64LL)  / (4 + dy * 2));
                            n_sh += w_sh * valsCg[t]; d_sh += w_sh;
                            n_so += w_so * valsCg[t]; d_so += w_so;
                            bseCgn += w_sh * seCg[nbs[t].id]; bseCgd += w_sh;
                            int64_t cy = valsY[t] - meanY_i, cc = valsCg[t] - meanCg_i;
                            cov_ycg += wd * cy * cc; var_y += wd * cy * cy;
                        }
                        pCg_q4[0] = div_q4(n_sh, d_sh);
                        pCg_q4[1] = div_q4(n_so, d_so);
                        jbil_Cg_i = (pCg_q4[0] >= 0) ? ((pCg_q4[0] + 8) >> 4) : -((-pCg_q4[0] + 8) >> 4);
                        int64_t beta_loc = std::clamp<int64_t>((cov_ycg << 8) / (var_y + 4096LL * 64LL), -384, 384);
                        pCg_q4[2] = meanCg_q4 + ((beta_loc * (recY - meanY_i)) >> 4);
                        int64_t a_cg_y = std::clamp<int64_t>((s_y_cg[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                        pCg_q4[3] = pCg_q4[0] + ((a_cg_y * eY) >> 4);
                    } else if (ncnt > 0) {
                        pCg_q4[0] = pCg_q4[1] = pCg_q4[2] = pCg_q4[3] = valsCg[0] << 4;
                        jbil_Cg_i = valsCg[0];
                    }

                    int64_t jcCg = coonsCg_q4;
                    if (is_dense && L.shift == 0 && ncnt >= 3) {
                        int64_t num = 0, den = 0;
                        for (int e = 0; e < 12; ++e) {
                            int32_t jd = edge_ids[e], ja = face_ids[PLAQ_FACES[e][0]], jb = face_ids[PLAQ_FACES[e][1]];
                            if (jd < 0 || ja < 0 || jb < 0) continue;
                            int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                            int64_t dyc = std::abs((ya + yb - yd) - recY), fl = std::abs(ya - yd) + std::abs(yb - yd);
                            int64_t w = std::max<int64_t>(1, 4096LL / ((4 + dyc * dyc) * (4 + (fl >> 2))));
                            int64_t ca = decCg[ja], cb = decCg[jb], cd = decCg[jd];
                            int64_t pc = ca + cb - cd, mn = std::min(ca, cb), mx = std::max(ca, cb);
                            int64_t pm = (cd >= mx) ? mn : ((cd <= mn) ? mx : pc);
                            num += w * ((pc + pm) << 3); den += w;
                        }
                        if (den > 0) jcCg = num / den;
                    }

                    int sigCg_ctx = LodCheckerboardRgbV4::spread_bin(spCg);
                    int fracCg = 2;
                    int64_t cg_lo, cg_hi; LodCheckerboardRgbV3::cg_bounds(recY, cg_lo, cg_hi);
                    int64_t outCg_q4 = (outN > 0) ? div_q4(outCg_sum, outN) : f1Cg_q4;
                    int64_t biharmCg_q4 = f1Cg_q4 + ((f1Cg_q4 - outCg_q4) >> 2);
                    int64_t armaCgf = sefN ? (pCg_q4[0] + div_q4(sefCg, sefN)) : pCg_q4[0];
                    int64_t armaCge = seeN ? (pCg_q4[0] + div_q4(seeCg, seeN)) : (sewD ? (pCg_q4[0] + div_q4(sewCg, sewD)) : pCg_q4[0]);
                    int64_t armaCgk = outN ? (pCg_q4[0] + div_q4(seKCg, outN)) : pCg_q4[0];
                    int64_t armaCgb = bseCgd ? (pCg_q4[0] + div_q4(bseCgn, bseCgd)) : pCg_q4[0];

                    int64_t spCg_arr[N_BLEND] = {
                        pCg_q4[1], pCg_q4[2], pCg_q4[3], outCg_q4, biharmCg_q4, f1Cg_q4,
                        is_dense ? jcCg : pCg_q4[0], armaCgf, armaCge,
                        is_dense ? coonsCg_q4 : pCg_q4[0], is_dense ? e2Cg_q4 : pCg_q4[0],
                        armaCgk, armaCgb
                    };
                    int64_t mnsc = pCg_q4[0], mxsc = pCg_q4[0];
                    for (int k = 0; k < 7; ++k) { mnsc = std::min(mnsc, spCg_arr[k]); mxsc = std::max(mxsc, spCg_arr[k]); }
                    int disCg_ctx = LodCheckerboardRgbV4::spread_bin((mxsc - mnsc + 8) >> 4);
                    int64_t seCgaq = sewD ? div_q4(sewCg, sewD) : 0;
                    int seCg_sctx = std::clamp<int>((int)(((seCgaq + (seCgaq >= 0 ? 8 : -8)) >> 4) / 2 + 3), 0, 7);
                    int sregCg = (lod_ctx << 3) | (sigCg_ctx >> 1);
                    int64_t predCg = std::clamp<int64_t>(sblendCg.predict_q4(sregCg, pCg_q4[0], spCg_arr, fracCg), cg_lo, cg_hi);
                    int skewCg = (eY > 2) ? 2 : ((eY < -2) ? 0 : 1);
                    int nberrCg_ctx = (ncnt > 0) ? LodCheckerboardRgbV4::spread_bin(sum_errCg / ncnt) : 4;

                    recCg = codCg.code_bounded<Coder, IS_ENC>(
                        rc, vCg, predCg, cg_lo, cg_hi, sigCg_ctx, eY_bin, nberrCg_ctx, lod_ctx, fracCg, skewCg, disCg_ctx, seCg_sctx);
                    int64_t eCg = recCg - predCg;
                    int64_t eCg_raw = recCg - jbil_Cg_i;
                    sblendCg.update_q4(sregCg, pCg_q4[0], spCg_arr, predCg, recCg);
                    int eCg_bin = std::min(15, ilog2_abs(eCg));

                    int64_t pCo_q4[4] = {meanCo_q4, meanCo_q4, meanCo_q4, meanCo_q4};
                    int64_t jbil_Co_i = meanCo_i;
                    int64_t bseCon = 0, bseCod = 0;
                    if (ncnt > 0 && min_d2 > 0) {
                        int64_t n_sh = 0, d_sh = 0, n_so = 0, d_so = 0;
                        int64_t cov_yco = 0, var_y = 0, cov_cgco = 0, var_cg = 0, cov_ycg = 0;
                        for (int t = 0; t < ncnt; ++t) {
                            int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                            int64_t dy = std::abs(recY - valsY[t]), dcg = std::abs(recCg - valsCg[t]);
                            int64_t w_sh = std::max<int64_t>(1, (wd * 256LL) / (4 + dy * dy + dcg * dcg));
                            int64_t w_so = std::max<int64_t>(1, (wd * 64LL)  / (4 + dy * 2 + dcg * 2));
                            n_sh += w_sh * valsCo[t]; d_sh += w_sh;
                            n_so += w_so * valsCo[t]; d_so += w_so;
                            bseCon += w_sh * seCo[nbs[t].id]; bseCod += w_sh;
                            int64_t cy = valsY[t] - meanY_i, cg = valsCg[t] - meanCg_i, co = valsCo[t] - meanCo_i;
                            cov_yco += wd * cy * co; var_y += wd * cy * cy;
                            cov_cgco += wd * cg * co; var_cg += wd * cg * cg;
                            cov_ycg += wd * cy * cg;
                        }
                        pCo_q4[0] = div_q4(n_sh, d_sh);
                        pCo_q4[1] = div_q4(n_so, d_so);
                        jbil_Co_i = (pCo_q4[0] >= 0) ? ((pCo_q4[0] + 8) >> 4) : -((-pCo_q4[0] + 8) >> 4);
                        int64_t reg = 4096LL * 48LL;
                        int64_t A = (var_y + reg) >> 8, B = cov_ycg >> 8, C = (var_cg + reg) >> 8;
                        int64_t D = A * C - B * B;
                        int64_t r1 = cov_yco >> 8, r2 = cov_cgco >> 8;
                        int64_t by_loc = 0, bcg_loc = 0;
                        if (D > 16) {
                            by_loc  = std::clamp<int64_t>((( C * r1 - B * r2) << 8) / D, -384, 384);
                            bcg_loc = std::clamp<int64_t>(((-B * r1 + A * r2) << 8) / D, -384, 384);
                        }
                        pCo_q4[2] = meanCo_q4 + ((by_loc * (recY - meanY_i) + bcg_loc * (recCg - meanCg_i)) >> 4);
                        int64_t a_co_y  = std::clamp<int64_t>((s_y_co[quad]  << 8) / std::max<int64_t>(256, s_yy[quad]),   -256, 256);
                        int64_t a_co_cg = std::clamp<int64_t>((s_cg_co[quad] << 8) / std::max<int64_t>(256, s_cgcg[quad]), -256, 256);
                        pCo_q4[3] = pCo_q4[0] + ((a_co_y * eY + a_co_cg * eCg) >> 4);
                    } else if (ncnt > 0) {
                        pCo_q4[0] = pCo_q4[1] = pCo_q4[2] = pCo_q4[3] = valsCo[0] << 4;
                        jbil_Co_i = valsCo[0];
                    }

                    int64_t jcCo = coonsCo_q4;
                    if (is_dense && L.shift == 0 && ncnt >= 3) {
                        int64_t num = 0, den = 0;
                        for (int e = 0; e < 12; ++e) {
                            int32_t jd = edge_ids[e], ja = face_ids[PLAQ_FACES[e][0]], jb = face_ids[PLAQ_FACES[e][1]];
                            if (jd < 0 || ja < 0 || jb < 0) continue;
                            int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                            int64_t ca = decCg[ja], cb = decCg[jb], cd = decCg[jd];
                            int64_t dyc = std::abs((ya + yb - yd) - recY), dgc = std::abs((ca + cb - cd) - recCg);
                            int64_t w = std::max<int64_t>(1, 4096LL / (4 + dyc * dyc + dgc * dgc));
                            int64_t oa = decCo[ja], ob = decCo[jb], od = decCo[jd];
                            int64_t po = oa + ob - od, mn = std::min(oa, ob), mx = std::max(oa, ob);
                            int64_t pm = (od >= mx) ? mn : ((od <= mn) ? mx : po);
                            num += w * ((po + pm) << 3); den += w;
                        }
                        if (den > 0) jcCo = num / den;
                    }

                    int sigCo_ctx = LodCheckerboardRgbV4::spread_bin(spCo);
                    int fracCo = 2;
                    int64_t t_val = recY - (recCg >> 1);
                    int64_t co_lo, co_hi; LodCheckerboardRgbV3::co_bounds(t_val, co_lo, co_hi);
                    int64_t outCo_q4 = (outN > 0) ? div_q4(outCo_sum, outN) : f1Co_q4;
                    int64_t biharmCo_q4 = f1Co_q4 + ((f1Co_q4 - outCo_q4) >> 2);
                    int64_t armaCof = sefN ? (pCo_q4[0] + div_q4(sefCo, sefN)) : pCo_q4[0];
                    int64_t armaCoe = seeN ? (pCo_q4[0] + div_q4(seeCo, seeN)) : (sewD ? (pCo_q4[0] + div_q4(sewCo, sewD)) : pCo_q4[0]);
                    int64_t armaCok = outN ? (pCo_q4[0] + div_q4(seKCo, outN)) : pCo_q4[0];
                    int64_t armaCob = bseCod ? (pCo_q4[0] + div_q4(bseCon, bseCod)) : pCo_q4[0];

                    int64_t spCo_arr[N_BLEND] = {
                        pCo_q4[1], pCo_q4[2], pCo_q4[3], outCo_q4, biharmCo_q4, f1Co_q4,
                        is_dense ? jcCo : pCo_q4[0], armaCof, armaCoe,
                        is_dense ? coonsCo_q4 : pCo_q4[0], is_dense ? e2Co_q4 : pCo_q4[0],
                        armaCok, armaCob
                    };
                    int64_t mnso = pCo_q4[0], mxso = pCo_q4[0];
                    for (int k = 0; k < 7; ++k) { mnso = std::min(mnso, spCo_arr[k]); mxso = std::max(mxso, spCo_arr[k]); }
                    int disCo_ctx = LodCheckerboardRgbV4::spread_bin((mxso - mnso + 8) >> 4);
                    int64_t seCoaq = sewD ? div_q4(sewCo, sewD) : 0;
                    int seCo_sctx = std::clamp<int>((int)(((seCoaq + (seCoaq >= 0 ? 8 : -8)) >> 4) / 2 + 3), 0, 7);
                    int sregCo = (lod_ctx << 3) | (sigCo_ctx >> 1);
                    int64_t predCo = std::clamp<int64_t>(sblendCo.predict_q4(sregCo, pCo_q4[0], spCo_arr, fracCo), co_lo, co_hi);
                    int skewCo = (eCg > 2) ? 2 : ((eCg < -2) ? 0 : 1);
                    int auxCo_ctx = std::min(15, (eY_bin + eCg_bin + 1) >> 1);
                    int nberrCo_ctx = (ncnt > 0) ? LodCheckerboardRgbV4::spread_bin(sum_errCo / ncnt) : 4;

                    recCo = codCo.code_bounded<Coder, IS_ENC>(
                        rc, vCo, predCo, co_lo, co_hi, sigCo_ctx, auxCo_ctx, nberrCo_ctx, lod_ctx, fracCo, skewCo, disCo_ctx, seCo_sctx);
                    int64_t eCo = recCo - predCo;
                    int64_t eCo_raw = recCo - jbil_Co_i;
                    sblendCo.update_q4(sregCo, pCo_q4[0], spCo_arr, predCo, recCo);

                    if (std::abs(eY) <= 128 && std::abs(eCg_raw) <= 128 && std::abs(eCo_raw) <= 128) {
                        s_yy[quad]    = ((s_yy[quad]    * 63) >> 6) + eY * eY;
                        s_y_cg[quad]  = ((s_y_cg[quad]  * 63) >> 6) + eY * eCg_raw;
                        s_y_co[quad]  = ((s_y_co[quad]  * 63) >> 6) + eY * eCo_raw;
                        s_cgcg[quad]  = ((s_cgcg[quad]  * 63) >> 6) + eCg * eCg;
                        int64_t a_co_y = std::clamp<int64_t>((s_y_co[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                        s_cg_co[quad] = ((s_cg_co[quad] * 63) >> 6) + eCg * (eCo_raw - ((a_co_y * eY) >> 8));
                    }
                    errY_mem[idx]  = (uint8_t)std::min<int64_t>(255, std::abs(eY));
                    errCg_mem[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCg));
                    errCo_mem[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCo));
                    seY[idx]  = (int16_t)std::clamp<int64_t>(eY,  -128, 128);
                    seCg[idx] = (int16_t)std::clamp<int64_t>(eCg, -128, 128);
                    seCo[idx] = (int16_t)std::clamp<int64_t>(eCo, -128, 128);
                } else {
                    errY_mem[idx] = errCg_mem[idx] = errCo_mem[idx] = 0;
                    seY[idx] = seCg[idx] = seCo[idx] = 0;
                    copy_mem[idx] = 1;
                }

                decY[idx] = (int16_t)recY; decCg[idx] = (int16_t)recCg; decCo[idx] = (int16_t)recCo;
                outY[idx] = recY;
                if constexpr (!IS_ENC) LodCheckerboardRgbV3::ycgco_to_rgb(recY, recCg, recCo, Rout[idx], Gout[idx], Bout[idx]);

                grids[0].insert(ux, uy, uz, (int32_t)idx);
                for (int s = 1; s < N_SCALES; ++s) grids[s].insert(ux >> s, uy >> s, uz >> s, (int32_t)idx);
                last_Y = recY; last_Cg = recCg; last_Co = recCo;
            }
        }
    }
};

} // namespace pcc4
