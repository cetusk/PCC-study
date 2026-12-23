// PCC4 Blind Hardware-Lattice Inversion & 2D Projective Range Codec v3 (geom_sensor_lattice.hpp)
// ---------------------------------------------------------------------------------------------
// Iteration 3 upgrades over v2 (6.9980 bpp @ 31.6 Hz single CPU core on KITTI 108f):
//   1. 3-tap denoised cross-ring lookup + sub-slot linear interpolation across gaps on ring b-1
//   2. Inverse-cost continuous harmonic multi-expert blending (cancels LiDAR shot noise across
//      Left + Up + UpRight simultaneously — beats winner-take-all!)
//   3. CALIC-style causal 2D bias-cancellation feedback table (eliminates residual mean bias)
//   4. Richer 2D entropy context: combines lk, up_rough, 2D disagreement, and ring elevation band
//   5. Built-in 2D Sensor-Grid Attribute Codec (SensorGridAttrCodec) for KITTI intensity/reflectance
//      conditioned on (left, up, up-left, up-right) + exact 2D depth-jump edge gate!
//   6. Zero warnings (-Wall -Wextra clean!), ZERO libm on decode!
#pragma once
#include "pcc3/mixer_coder.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pcc3 {

struct CordicQ30 {
    static constexpr uint32_t ATAN_Q32[30] = {
        536870912u, 316933406u, 167458907u, 85004756u, 42667331u, 21354465u,
        10679838u,  5340245u,   2670163u,   1335087u,  667544u,   333772u,
        166886u,    83443u,     41722u,     20861u,    10430u,    5215u,
        2608u,      1304u,      652u,       326u,      163u,      81u,
        41u,        20u,        10u,        5u,        3u,        1u
    };
    static constexpr int64_t K_Q30 = 652032874LL;

    static inline void sincos_q32(uint32_t ang_q32, int32_t& out_cos, int32_t& out_sin) {
        int quad = (int)(ang_q32 >> 30);
        int32_t z = 0;
        bool flip_x = false, flip_y = false;
        if (quad == 0) {
            z = (int32_t)ang_q32;
        } else if (quad == 1) {
            z = (int32_t)(0x80000000u - ang_q32);
            flip_x = true;
        } else if (quad == 2) {
            z = (int32_t)(ang_q32 - 0x80000000u);
            flip_x = true; flip_y = true;
        } else {
            z = (int32_t)ang_q32;
        }
        int64_t x = K_Q30, y = 0;
        for (int i = 0; i < 30; ++i) {
            int64_t dx = y >> i;
            int64_t dy = x >> i;
            if (z >= 0) { x -= dx; y += dy; z -= (int32_t)ATAN_Q32[i]; }
            else        { x += dx; y -= dy; z += (int32_t)ATAN_Q32[i]; }
        }
        if (flip_x) x = -x;
        if (flip_y) y = -y;
        out_cos = (int32_t)x;
        out_sin = (int32_t)y;
    }
};

struct SensorRingHeader {
    uint32_t len = 0;
    int32_t  cos_t_q30 = 0;
    int32_t  sin_t_q30 = 0;
    int32_t  c_b_q16   = 0;
    int32_t  h_b_q16   = 0;
    int32_t  d0_b_q16  = 0;
    uint32_t off_q32   = 0;
    int32_t  m0        = 0;
    int32_t  k0        = 0;
};

struct SensorLatticeHeader {
    uint32_t n_ticks  = 4000;
    int32_t  q_r_q16  = 131072;
    int8_t   dir      = 1;
    std::vector<SensorRingHeader> rings;
};

struct SensorLatticeStats {
    double hdr_bpp = 0;
    double az_bpp = 0;
    double range_bpp = 0;
    double snap_bpp = 0;
    double snap_l1 = 0;
};

struct SensorGridMap {
    uint32_t n_ticks = 0;
    uint32_t n_rings = 0;
    std::vector<uint16_t> ring_id;
    std::vector<uint16_t> wslot;    // parallax-aligned 3D azimuth slot [0, n_ticks)
    std::vector<int32_t>  range_k;
    std::vector<int32_t>  dk_abs;
    std::vector<uint8_t>  coplan_q; // causal 3D coplanarity bin [0..15]
};

struct SlVec3 { int64_t x = 0, y = 0, z = 0; };
static inline SlVec3 sl_sub(SlVec3 a, SlVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline SlVec3 sl_cross(SlVec3 a, SlVec3 b) {
    return { a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x };
}
static inline __int128 sl_dot(SlVec3 a, SlVec3 b) {
    return (__int128)a.x*b.x + (__int128)a.y*b.y + (__int128)a.z*b.z;
}
static inline int64_t sl_l1(SlVec3 a) {
    return std::abs(a.x) + std::abs(a.y) + std::abs(a.z);
}

static inline int64_t sl_med3(int64_t a, int64_t b, int64_t c) {
    return (a < b) ? ((b < c) ? b : ((a < c) ? c : a)) : ((a < c) ? a : ((b < c) ? c : b));
}
static inline int sl_ilog2_abs(int64_t v) {
    uint64_t a = (v < 0) ? (uint64_t)(-(v + 1)) + 1ull : (uint64_t)v;
    return a ? (63 - __builtin_clzll(a) + 1) : 0;
}
static inline int64_t sl_bit_cost_q8(int64_t v) {
    uint64_t a = (v < 0) ? (uint64_t)(-(v + 1)) + 1ull : (uint64_t)v;
    if (a == 0) return 0;
    int k = 63 - __builtin_clzll(a);
    int top4 = (k >= 4) ? (int)((a >> (k - 4)) & 15u) : (int)((a << (4 - k)) & 15u);
    return ((int64_t)(k + 1) << 8) + ((int64_t)top4 << 4);
}
static inline void sl_write_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
}
static inline uint32_t sl_read_u32(const uint8_t* p, size_t& pos) {
    uint32_t v = (uint32_t)p[pos] | ((uint32_t)p[pos+1] << 8)
               | ((uint32_t)p[pos+2] << 16) | ((uint32_t)p[pos+3] << 24);
    pos += 4;
    return v;
}
static inline void sl_write_var_s64(std::vector<uint8_t>& out, int64_t v) {
    uint64_t zz = ((uint64_t)v << 1) ^ (uint64_t)(v >> 63);
    while (zz >= 0x80u) { out.push_back((uint8_t)((zz & 0x7Fu) | 0x80u)); zz >>= 7; }
    out.push_back((uint8_t)zz);
}
static inline int64_t sl_read_var_s64(const uint8_t* p, size_t& pos) {
    uint64_t zz = 0; int sh = 0;
    for (;;) {
        uint8_t b = p[pos++];
        zz |= ((uint64_t)(b & 0x7Fu)) << sh;
        if (!(b & 0x80u)) break;
        sh += 7;
    }
    return (int64_t)((zz >> 1) ^ (uint64_t)(-(int64_t)(zz & 1u)));
}

template <bool FAST>
struct FracSnapCoder {
    static constexpr int FBINS = 16;
    BitEst m_nz[FBINS][3];
    BitEst m_sgn[FBINS][3];
    BitEst m_gt1[4];
    using EscCoder = std::conditional_t<FAST, FastResidualCoder, FactoredResidualCoder>;
    EscCoder m_esc{4, 4, 4, 4};

    template <typename Coder, bool IS_ENC>
    inline int64_t code(Coder& rc, int64_t e, int fbin, int hint = 0) {
        fbin = (fbin < 0) ? 0 : (fbin >= FBINS ? FBINS - 1 : fbin);
        int h = (hint < 0) ? 0 : (hint > 2 ? 2 : hint);
        if constexpr (IS_ENC) {
            int nz = (e != 0) ? 1 : 0;
            rc.enc_bit(m_nz[fbin][h].prob12(), nz);
            m_nz[fbin][h].update(nz, 6);
            if (!nz) return 0;
            int sgn = (e < 0) ? 1 : 0;
            rc.enc_bit(m_sgn[fbin][h].prob12(), sgn);
            m_sgn[fbin][h].update(sgn, 6);
            int64_t ae = sgn ? -e : e;
            int gt1 = (ae > 1) ? 1 : 0;
            int gc = (fbin <= 2 || fbin >= 13) ? 1 : 0;
            rc.enc_bit(m_gt1[gc].prob12(), gt1);
            m_gt1[gc].update(gt1, 6);
            if (gt1) m_esc.template code_residual<Coder, true>(rc, ae - 2, 0, 0, gc, 0);
            return e;
        } else {
            int nz = rc.dec_bit(m_nz[fbin][h].prob12());
            m_nz[fbin][h].update(nz, 6);
            if (!nz) return 0;
            int sgn = rc.dec_bit(m_sgn[fbin][h].prob12());
            m_sgn[fbin][h].update(sgn, 6);
            int gc = (fbin <= 2 || fbin >= 13) ? 1 : 0;
            int gt1 = rc.dec_bit(m_gt1[gc].prob12());
            m_gt1[gc].update(gt1, 6);
            int64_t ae = 1;
            if (gt1) ae = 2 + m_esc.template code_residual<Coder, false>(rc, 0, 0, 0, gc, 0);
            return sgn ? -ae : ae;
        }
    }
};

template <bool FAST>
struct AzTickCoder {
    static constexpr int RUN_BINS = 12;
    BitEst m_is2[RUN_BINS][4][4];
    BitEst m_is1[RUN_BINS][4];
    BitEst m_is4[RUN_BINS];
    BitEst m_is3[RUN_BINS];
    using EscCoder = std::conditional_t<FAST, FastResidualCoder, FactoredResidualCoder>;
    EscCoder m_esc{12, 4, 4, 4};

    template <typename Coder, bool IS_ENC>
    inline int64_t code(Coder& rc, int64_t dm, int run, int prev_cls, int gap_cls) {
        int r = (run < 0) ? 0 : (run >= RUN_BINS ? RUN_BINS - 1 : run);
        int pc = prev_cls & 3;
        int gc = gap_cls & 3;
        if constexpr (IS_ENC) {
            int is2 = (dm == 2) ? 1 : 0;
            rc.enc_bit(m_is2[r][pc][gc].prob12(), is2);
            m_is2[r][pc][gc].update(is2, 6);
            if (is2) return 2;
            int is1 = (dm == 1) ? 1 : 0;
            rc.enc_bit(m_is1[r][pc].prob12(), is1);
            m_is1[r][pc].update(is1, 6);
            if (is1) return 1;
            int is4 = (dm == 4) ? 1 : 0;
            rc.enc_bit(m_is4[r].prob12(), is4);
            m_is4[r].update(is4, 6);
            if (is4) return 4;
            int is3 = (dm == 3) ? 1 : 0;
            rc.enc_bit(m_is3[r].prob12(), is3);
            m_is3[r].update(is3, 6);
            if (is3) return 3;
            m_esc.template code_residual<Coder, true>(rc, dm, r, pc, gc, 0);
            return dm;
        } else {
            int is2 = rc.dec_bit(m_is2[r][pc][gc].prob12());
            m_is2[r][pc][gc].update(is2, 6);
            if (is2) return 2;
            int is1 = rc.dec_bit(m_is1[r][pc].prob12());
            m_is1[r][pc].update(is1, 6);
            if (is1) return 1;
            int is4 = rc.dec_bit(m_is4[r].prob12());
            m_is4[r].update(is4, 6);
            if (is4) return 4;
            int is3 = rc.dec_bit(m_is3[r].prob12());
            m_is3[r].update(is3, 6);
            if (is3) return 3;
            return m_esc.template code_residual<Coder, false>(rc, 0, r, pc, gc, 0);
        }
    }
};

// Normalized Adaptive 4-weight Logistic Mixer (sum(w) ~ 4096, zero logit overconfidence!)
struct Mix4W {
    int32_t w[4] = {1024, 1024, 1024, 1024};
    inline uint32_t predict(const int16_t x[4]) const {
        int64_t s = (int64_t)w[0]*x[0] + (int64_t)w[1]*x[1] + (int64_t)w[2]*x[2] + (int64_t)w[3]*x[3];
        return lut().sq((int)(s >> 12));
    }
    inline void update(const int16_t x[4], uint32_t p, int bit) {
        int err = (bit ? (int)PONE : 0) - (int)p;
        int32_t sum = 0;
        for (int i = 0; i < 4; ++i) {
            int32_t nw = w[i] + (int32_t)(((int64_t)err * x[i]) >> 17);
            if (nw < 128) nw = 128; else if (nw > 3072) nw = 3072;
            w[i] = nw;
            sum += nw;
        }
        if (sum > 4352 || sum < 3840) {
            for (int i = 0; i < 4; ++i) w[i] = (w[i] * 4096) / sum;
        }
    }
};

struct Range2DCoder {
    static constexpr int C = 16;
    BitEst nz0[C], nz1[C], nz2[C], nz3[C];
    BitEst sg0[C], sg1[C], sg2[C], sg3[C];
    BitEst ku0[C][20], ku1[C][20], ku2[C][20], ku3[C][20];
    BitEst hi_m[20][4][16]; // 4-bin variance-conditioned upper 3 mantissa bits!
    Mix4W  m_nz, m_sg, m_ku[20];

    Range2DCoder() = default;
    Range2DCoder(int, int, int, int) {}

    template <typename Coder, bool IS_ENC>
    inline int64_t code_residual_sep(Coder& rc, int64_t val,
                                     int m0, int m1, int m2, int m3,
                                     int s0, int s1, int s2, int s3) {
        m0 &= 15; m1 &= 15; m2 &= 15; m3 &= 15;
        s0 &= 15; s1 &= 15; s2 &= 15; s3 &= 15;
        const auto& L = lut();

        auto step_mix = [&](Mix4W& mw, BitEst& a, BitEst& b, BitEst& c, BitEst& d, int bit_in) -> int {
            int16_t x[4] = { L.st(a.prob12()), L.st(b.prob12()), L.st(c.prob12()), L.st(d.prob12()) };
            uint32_t p = mw.predict(x);
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(p, bit);
            else bit = rc.dec_bit(p);
            mw.update(x, p, bit);
            a.update(bit, 6); b.update(bit, 6); c.update(bit, 6); d.update(bit, 6);
            return bit;
        };

        int nz = step_mix(m_nz, nz0[m0], nz1[m1], nz2[m2], nz3[m3], IS_ENC ? (val != 0 ? 1 : 0) : 0);
        if (!nz) return 0;

        int neg = step_mix(m_sg, sg0[s0], sg1[s1], sg2[s2], sg3[s3], IS_ENC ? (val < 0 ? 1 : 0) : 0);

        uint64_t mag = IS_ENC ? (neg ? (uint64_t)(-(val + 1)) + 1ull : (uint64_t)val) : 0ull;
        int k = IS_ENC ? (63 - __builtin_clzll(mag)) : 0;

        if constexpr (IS_ENC) {
            for (int j = 0; j < 62; ++j) {
                int jx = (j < 19) ? j : 19;
                int bit = (j == k) ? 1 : 0;
                step_mix(m_ku[jx], ku0[m0][jx], ku1[m1][jx], ku2[m2][jx], ku3[m3][jx], bit);
                if (bit) break;
            }
        } else {
            k = 0;
            for (int j = 0; j < 62; ++j) {
                int jx = (j < 19) ? j : 19;
                int bit = step_mix(m_ku[jx], ku0[m0][jx], ku1[m1][jx], ku2[m2][jx], ku3[m3][jx], 0);
                if (bit) { k = j; break; }
            }
        }

        if (k == 0) return neg ? -1 : 1;
        int kx = (k < 20) ? k : 19;
        int vb = (m0 >> 2) & 3;
        uint64_t rem = 0;
        int n_hi = (k < 3) ? k : 3;
        int pfx = 1;
        for (int b = 0; b < n_hi; ++b) {
            int bp = k - 1 - b;
            auto& bm = hi_m[kx][vb][pfx & 15];
            int bit;
            if constexpr (IS_ENC) { bit = (int)((mag >> bp) & 1ull); rc.enc_bit(bm.prob12(), bit); }
            else { bit = rc.dec_bit(bm.prob12()); rem = (rem << 1) | (uint64_t)bit; }
            bm.update(bit, 6);
            pfx = (pfx << 1) | bit;
        }
        int n_lo = k - n_hi;
        if (n_lo > 0) {
            if constexpr (IS_ENC) {
                uint64_t lo_bits = mag & ((1ull << n_lo) - 1ull);
                rc.enc_raw(lo_bits, n_lo);
            } else {
                rem = (rem << n_lo) | rc.dec_raw(n_lo);
            }
        }
        if constexpr (IS_ENC) return val;
        uint64_t out_mag = (1ull << k) | rem;
        return neg ? -(int64_t)out_mag : (int64_t)out_mag;
    }

    // Escape-triggered residual coder: codes residual up to octave ESC_K (6 => |val| >= 64).
    // Returns true if |val| < (1<<ESC_K) (completely coded!);
    // Returns false if |val| >= (1<<ESC_K) (caller may emit escape layer-jump, or call finish_tail()!).
    template <typename Coder, bool IS_ENC>
    inline bool code_prefix(Coder& rc, int64_t val,
                            int m0, int m1, int m2, int m3,
                            int s0, int s1, int s2, int s3,
                            int esc_k,
                            int64_t& out_val, int& out_neg, uint64_t& out_mag, int& out_k) {
        m0 &= 15; m1 &= 15; m2 &= 15; m3 &= 15;
        s0 &= 15; s1 &= 15; s2 &= 15; s3 &= 15;
        const auto& L = lut();

        auto step_mix = [&](Mix4W& mw, BitEst& a, BitEst& b, BitEst& c, BitEst& d, int bit_in) -> int {
            int16_t x[4] = { L.st(a.prob12()), L.st(b.prob12()), L.st(c.prob12()), L.st(d.prob12()) };
            uint32_t p = mw.predict(x);
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(p, bit);
            else bit = rc.dec_bit(p);
            mw.update(x, p, bit);
            a.update(bit, 6); b.update(bit, 6); c.update(bit, 6); d.update(bit, 6);
            return bit;
        };

        int nz = step_mix(m_nz, nz0[m0], nz1[m1], nz2[m2], nz3[m3], IS_ENC ? (val != 0 ? 1 : 0) : 0);
        if (!nz) { out_val = 0; out_neg = 0; out_mag = 0; out_k = -1; return true; }

        int neg = step_mix(m_sg, sg0[s0], sg1[s1], sg2[s2], sg3[s3], IS_ENC ? (val < 0 ? 1 : 0) : 0);
        uint64_t mag = IS_ENC ? (neg ? (uint64_t)(-(val + 1)) + 1ull : (uint64_t)val) : 0ull;
        int k = IS_ENC ? (63 - __builtin_clzll(mag)) : 0;
        out_neg = neg; out_mag = mag;

        bool hit = false;
        if constexpr (IS_ENC) {
            for (int j = 0; j < esc_k; ++j) {
                int bit = (j == k) ? 1 : 0;
                step_mix(m_ku[j], ku0[m0][j], ku1[m1][j], ku2[m2][j], ku3[m3][j], bit);
                if (bit) { hit = true; break; }
            }
        } else {
            k = esc_k;
            for (int j = 0; j < esc_k; ++j) {
                int bit = step_mix(m_ku[j], ku0[m0][j], ku1[m1][j], ku2[m2][j], ku3[m3][j], 0);
                if (bit) { k = j; hit = true; break; }
            }
        }
        out_k = k;
        if (!hit) return false; // ESCAPE: |val| >= (1 << esc_k), neg is ALREADY known!

        if (k == 0) { out_val = neg ? -1 : 1; return true; }
        int vb = (m0 >> 2) & 3;
        uint64_t rem = 0;
        int n_hi = (k < 3) ? k : 3;
        int pfx = 1;
        for (int b = 0; b < n_hi; ++b) {
            int bp = k - 1 - b;
            auto& bm = hi_m[k][vb][pfx & 15];
            int bit;
            if constexpr (IS_ENC) { bit = (int)((mag >> bp) & 1ull); rc.enc_bit(bm.prob12(), bit); }
            else { bit = rc.dec_bit(bm.prob12()); rem = (rem << 1) | (uint64_t)bit; }
            bm.update(bit, 6);
            pfx = (pfx << 1) | bit;
        }
        int n_lo = k - n_hi;
        if (n_lo > 0) {
            if constexpr (IS_ENC) {
                rc.enc_raw(mag & ((1ull << n_lo) - 1ull), n_lo);
            } else {
                rem = (rem << n_lo) | rc.dec_raw(n_lo);
            }
        }
        if constexpr (IS_ENC) out_val = val;
        else {
            uint64_t out_m = (1ull << k) | rem;
            out_val = neg ? -(int64_t)out_m : (int64_t)out_m;
        }
        return true;
    }

    template <typename Coder, bool IS_ENC>
    inline int64_t code_tail(Coder& rc, int64_t val, int neg, uint64_t mag, int k_in,
                             int m0, int m1, int m2, int m3, int esc_k) {
        m0 &= 15; m1 &= 15; m2 &= 15; m3 &= 15;
        const auto& L = lut();
        auto step_mix = [&](Mix4W& mw, BitEst& a, BitEst& b, BitEst& c, BitEst& d, int bit_in) -> int {
            int16_t x[4] = { L.st(a.prob12()), L.st(b.prob12()), L.st(c.prob12()), L.st(d.prob12()) };
            uint32_t p = mw.predict(x);
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(p, bit);
            else bit = rc.dec_bit(p);
            mw.update(x, p, bit);
            a.update(bit, 6); b.update(bit, 6); c.update(bit, 6); d.update(bit, 6);
            return bit;
        };
        int k = k_in;
        if constexpr (IS_ENC) {
            for (int j = esc_k; j < 62; ++j) {
                int jx = (j < 19) ? j : 19;
                int bit = (j == k) ? 1 : 0;
                step_mix(m_ku[jx], ku0[m0][jx], ku1[m1][jx], ku2[m2][jx], ku3[m3][jx], bit);
                if (bit) break;
            }
        } else {
            k = esc_k;
            for (int j = esc_k; j < 62; ++j) {
                int jx = (j < 19) ? j : 19;
                int bit = step_mix(m_ku[jx], ku0[m0][jx], ku1[m1][jx], ku2[m2][jx], ku3[m3][jx], 0);
                if (bit) { k = j; break; }
            }
        }
        int kx = (k < 20) ? k : 19;
        int vb = (m0 >> 2) & 3;
        uint64_t rem = 0;
        int n_hi = 3;
        int pfx = 1;
        for (int b = 0; b < n_hi; ++b) {
            int bp = k - 1 - b;
            auto& bm = hi_m[kx][vb][pfx & 15];
            int bit;
            if constexpr (IS_ENC) { bit = (int)((mag >> bp) & 1ull); rc.enc_bit(bm.prob12(), bit); }
            else { bit = rc.dec_bit(bm.prob12()); rem = (rem << 1) | (uint64_t)bit; }
            bm.update(bit, 6);
            pfx = (pfx << 1) | bit;
        }
        int n_lo = k - n_hi;
        if (n_lo > 0) {
            if constexpr (IS_ENC) rc.enc_raw(mag & ((1ull << n_lo) - 1ull), n_lo);
            else rem = (rem << n_lo) | rc.dec_raw(n_lo);
        }
        if constexpr (IS_ENC) return val;
        uint64_t out_m = (1ull << k) | rem;
        return neg ? -(int64_t)out_m : (int64_t)out_m;
    }

    // Bounded-domain residual coder: encodes val in [v_lo - pred, v_hi - pred]!
    // Codes MAGNITUDE first so out-of-range octaves, mantissa bits, AND signs are FORCED (0 bits!!).
    template <typename Coder, bool IS_ENC>
    inline int64_t code_bounded_sep(Coder& rc, int64_t val, int64_t lo_room, int64_t hi_room,
                                    int m0, int m1, int m2, int m3,
                                    int s0, int s1, int s2, int s3) {
        if (lo_room < 0) lo_room = 0;
        if (hi_room < 0) hi_room = 0;
        uint64_t max_mag = (uint64_t)(lo_room > hi_room ? lo_room : hi_room);
        if (max_mag == 0) return 0;

        m0 &= 15; m1 &= 15; m2 &= 15; m3 &= 15;
        s0 &= 15; s1 &= 15; s2 &= 15; s3 &= 15;
        const auto& L = lut();

        auto step_mix = [&](Mix4W& mw, BitEst& a, BitEst& b, BitEst& c, BitEst& d, int bit_in) -> int {
            int16_t x[4] = { L.st(a.prob12()), L.st(b.prob12()), L.st(c.prob12()), L.st(d.prob12()) };
            uint32_t p = mw.predict(x);
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(p, bit);
            else bit = rc.dec_bit(p);
            mw.update(x, p, bit);
            a.update(bit, 6); b.update(bit, 6); c.update(bit, 6); d.update(bit, 6);
            return bit;
        };

        int nz = step_mix(m_nz, nz0[m0], nz1[m1], nz2[m2], nz3[m3], IS_ENC ? (val != 0 ? 1 : 0) : 0);
        if (!nz) return 0;

        uint64_t mag = IS_ENC ? (val < 0 ? (uint64_t)(-(val + 1)) + 1ull : (uint64_t)val) : 0ull;
        int k_max = 63 - __builtin_clzll(max_mag);
        int k = IS_ENC ? (63 - __builtin_clzll(mag)) : 0;

        if constexpr (IS_ENC) {
            for (int j = 0; j < k_max; ++j) {
                int jx = (j < 19) ? j : 19;
                int bit = (j == k) ? 1 : 0;
                step_mix(m_ku[jx], ku0[m0][jx], ku1[m1][jx], ku2[m2][jx], ku3[m3][jx], bit);
                if (bit) break;
            }
        } else {
            k = k_max;
            for (int j = 0; j < k_max; ++j) {
                int jx = (j < 19) ? j : 19;
                int bit = step_mix(m_ku[jx], ku0[m0][jx], ku1[m1][jx], ku2[m2][jx], ku3[m3][jx], 0);
                if (bit) { k = j; break; }
            }
        }

        uint64_t out_mag = 1ull << k;
        if (k > 0) {
            int kx = (k < 20) ? k : 19;
            int vb = (m0 >> 2) & 3;
            int n_hi = (k < 3) ? k : 3;
            int pfx = 1;
            for (int b = 0; b < n_hi; ++b) {
                int bp = k - 1 - b;
                uint64_t cand_one = out_mag | (1ull << bp);
                int bit = 0;
                if (cand_one <= max_mag) {
                    auto& bm = hi_m[kx][vb][pfx & 15];
                    if constexpr (IS_ENC) { bit = (int)((mag >> bp) & 1ull); rc.enc_bit(bm.prob12(), bit); }
                    else { bit = rc.dec_bit(bm.prob12()); }
                    bm.update(bit, 6);
                }
                if (bit) out_mag = cand_one;
                pfx = (pfx << 1) | bit;
            }
            for (int bp = k - n_hi - 1; bp >= 0; --bp) {
                uint64_t cand_one = out_mag | (1ull << bp);
                if (cand_one <= max_mag) {
                    int bit = 0;
                    if constexpr (IS_ENC) { bit = (int)((mag >> bp) & 1ull); rc.enc_raw((uint64_t)bit, 1); }
                    else { bit = (int)rc.dec_raw(1); }
                    if (bit) out_mag = cand_one;
                }
            }
        }

        // Forced-bound sign bit (0 bits if only one sign stays inside [v_lo, v_hi]!)
        int neg = 0;
        bool can_neg = ((int64_t)out_mag <= lo_room);
        bool can_pos = ((int64_t)out_mag <= hi_room);
        if (can_neg && can_pos) {
            neg = step_mix(m_sg, sg0[s0], sg1[s1], sg2[s2], sg3[s3], IS_ENC ? (val < 0 ? 1 : 0) : 0);
        } else {
            neg = can_neg ? 1 : 0;
        }
        return neg ? -(int64_t)out_mag : (int64_t)out_mag;
    }

    template <typename Coder, bool IS_ENC>
    inline int64_t code_residual(Coder& rc, int64_t val, int c0, int c1, int c2, int c3) {
        return code_residual_sep<Coder, IS_ENC>(rc, val, c0, c1, c2, c3, c1, c2, c3, c0);
    }
};

class SensorLatticeCodec {
public:
    static bool calibrate(
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        SensorLatticeHeader& hdr,
        std::vector<int32_t>& out_m,
        std::vector<int32_t>& out_k,
        double& out_mean_snap_l1)
    {
        out_mean_snap_l1 = 1e9;
        if (n < 1000) return false;
        constexpr double PI = 3.14159265358979323846;

        std::vector<double> phi(n), rho(n);
        int pos_cnt = 0, neg_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            double x = (double)X[i], y = (double)Y[i];
            rho[i] = std::hypot(x, y);
            phi[i] = std::atan2(y, x);
            if (i > 0) {
                double dp = phi[i] - phi[i - 1];
                if (dp > 0.0 && dp < 0.2) ++pos_cnt;
                else if (dp < 0.0 && dp > -0.2) ++neg_cnt;
            }
        }
        int8_t dir = (pos_cnt >= neg_cnt) ? 1 : -1;
        if (std::max(pos_cnt, neg_cnt) < (int)(n * 0.70)) return false;

        std::vector<size_t> rs;
        rs.push_back(0);
        for (size_t i = 1; i < n; ++i) {
            if (i - rs.back() < 32) continue;
            if (dir > 0) {
                if (phi[i - 1] < 0.0 && phi[i] >= 0.0 && (phi[i] - phi[i - 1]) < PI) rs.push_back(i);
            } else {
                if (phi[i - 1] > 0.0 && phi[i] <= 0.0 && (phi[i - 1] - phi[i]) < PI) rs.push_back(i);
            }
        }
        if (n - rs.back() < 32 && rs.size() > 1) rs.back() = n;
        else rs.push_back(n);
        size_t R = rs.size() - 1;
        if (R < 4 || R > 256) return false;

        auto fit_ac = [&](size_t s, size_t e, double& a, double& c) {
            double sr = 0, sz = 0, srr = 0, srz = 0;
            size_t cnt = 0;
            for (size_t i = s; i < e; ++i) {
                double r = rho[i], z = (double)Z[i];
                sr += r; sz += z; srr += r * r; srz += r * z; ++cnt;
            }
            double den = (double)cnt * srr - sr * sr;
            if (std::abs(den) < 1e-6) { a = 0; c = cnt ? sz / cnt : 0; return; }
            a = ((double)cnt * srz - sr * sz) / den;
            c = (sz - a * sr) / (double)cnt;
        };
        std::vector<double> tmp_a(R), tmp_c(R);
        for (size_t b = 0; b < R; ++b) {
            size_t pad = std::min<size_t>(4, (rs[b+1] - rs[b]) / 4);
            fit_ac(rs[b] + pad, rs[b+1] - pad, tmp_a[b], tmp_c[b]);
        }
        for (size_t b = 1; b < R; ++b) {
            while (rs[b] < rs[b+1] - 4) {
                size_t i = rs[b];
                double e_prev = std::abs((double)Z[i] - (tmp_a[b-1] * rho[i] + tmp_c[b-1]));
                double e_cur  = std::abs((double)Z[i] - (tmp_a[b]   * rho[i] + tmp_c[b]));
                if (e_prev + 2.0 < e_cur) rs[b]++;
                else break;
            }
            while (rs[b] > rs[b-1] + 4) {
                size_t i = rs[b] - 1;
                double e_prev = std::abs((double)Z[i] - (tmp_a[b-1] * rho[i] + tmp_c[b-1]));
                double e_cur  = std::abs((double)Z[i] - (tmp_a[b]   * rho[i] + tmp_c[b]));
                if (e_cur + 2.0 < e_prev) rs[b]--;
                else break;
            }
        }

        const uint32_t cand_ticks[] = {512u, 1024u, 1800u, 2000u, 2048u, 2160u, 3600u, 4000u, 4096u, 7200u};
        size_t probe_b = R / 2;
        while (probe_b + 1 < R && (rs[probe_b+1] - rs[probe_b]) < 100) ++probe_b;
        uint32_t best_nticks = 4000u;
        double best_probe_coh = -1.0;
        double cohs[10]{};
        for (int ti = 0; ti < 10; ++ti) {
            uint32_t nt = cand_ticks[ti];
            double mul = (double)nt;
            double best_h_coh = -1.0;
            for (int hi = -28; hi <= 28; hi += 4) {
                double h = (double)hi;
                double cm = 0, sm = 0; size_t cnt = 0;
                for (size_t i = rs[probe_b]; i < rs[probe_b+1]; ++i) {
                    if (rho[i] < 300.0) continue;
                    double pt = phi[i] - (h / rho[i]);
                    double ang = mul * pt;
                    cm += std::cos(ang); sm += std::sin(ang); ++cnt;
                }
                if (cnt > 0) {
                    double coh = (cm*cm + sm*sm) / ((double)cnt * (double)cnt);
                    if (coh > best_h_coh) best_h_coh = coh;
                }
            }
            cohs[ti] = std::sqrt(std::max(0.0, best_h_coh));
            if (cohs[ti] > best_probe_coh) { best_probe_coh = cohs[ti]; best_nticks = nt; }
        }
        if (best_probe_coh < 0.80) return false;
        // Prefer the fundamental (smallest N_ticks) within 0.03 of max coherence (avoids 2x harmonic aliasing!)
        for (int ti = 0; ti < 10; ++ti) {
            if (cohs[ti] >= best_probe_coh - 0.03) { best_nticks = cand_ticks[ti]; break; }
        }

        const double qrad = 2.0 * PI / (double)best_nticks;
        double best_qr = 2.0;
        {
            size_t s = rs[probe_b], e = rs[probe_b+1];
            double a, c; fit_ac(s, e, a, c);
            double cos_t = 1.0 / std::sqrt(1.0 + a*a), sin_t = a * cos_t;
            double cm = 0, sm = 0; size_t cnt = 0;
            for (size_t i = s; i < e; i += 2) {
                double Rval = rho[i] * cos_t + ((double)Z[i] - c) * sin_t;
                double ang = PI * Rval;
                cm += std::cos(ang); sm += std::sin(ang); ++cnt;
            }
            double coh2 = cnt ? std::hypot(cm, sm) / (double)cnt : 0.0;
            best_qr = (coh2 > 0.40) ? 2.0 : 1.0;
        }

        hdr.n_ticks = best_nticks;
        hdr.q_r_q16 = (int32_t)std::llround(best_qr * 65536.0);
        hdr.dir = dir;
        hdr.rings.resize(R);
        out_m.resize(n);
        out_k.resize(n);

        std::vector<int32_t> cos_tab(best_nticks), sin_tab(best_nticks);
        for (uint32_t t = 0; t < best_nticks; ++t) {
            uint32_t ang_q32 = (uint32_t)(((uint64_t)t << 32) / best_nticks);
            CordicQ30::sincos_q32(ang_q32, cos_tab[t], sin_tab[t]);
        }

        uint64_t total_snap_l1 = 0;
        const double nt_d = (double)best_nticks;
        for (size_t b = 0; b < R; ++b) {
            size_t s = rs[b], e = rs[b + 1];
            size_t blen = e - s;
            SensorRingHeader& rh = hdr.rings[b];
            rh.len = (uint32_t)blen;

            double sp_phi[256], sp_inv[256];
            int nsp = 0;
            size_t stride = std::max<size_t>(1, blen / 240);
            for (size_t i = s; i < e && nsp < 256; i += stride) {
                if (rho[i] < 300.0) continue;
                sp_phi[nsp] = phi[i];
                sp_inv[nsp] = 1.0 / rho[i];
                ++nsp;
            }
            auto eval_h_fast = [&](double h) -> double {
                if (nsp == 0) return 0.0;
                double cm = 0, sm = 0;
                for (int j = 0; j < nsp; ++j) {
                    double ang = nt_d * (sp_phi[j] - h * sp_inv[j]);
                    cm += std::cos(ang); sm += std::sin(ang);
                }
                return cm*cm + sm*sm;
            };
            double best_coh = -1.0, best_h = 0.0;
            for (int hi = -30; hi <= 30; hi += 3) {
                double coh = eval_h_fast((double)hi);
                if (coh > best_coh) { best_coh = coh; best_h = (double)hi; }
            }
            double lo = best_h - 3.5, hi_b = best_h + 3.5;
            constexpr double GR = 0.6180339887498949;
            double c1 = hi_b - GR * (hi_b - lo), c2 = lo + GR * (hi_b - lo);
            double f1 = eval_h_fast(c1), f2 = eval_h_fast(c2);
            for (int it = 0; it < 14; ++it) {
                if (f1 > f2) { hi_b = c2; c2 = c1; f2 = f1; c1 = hi_b - GR * (hi_b - lo); f1 = eval_h_fast(c1); }
                else         { lo = c1; c1 = c2; f1 = f2; c2 = lo + GR * (hi_b - lo); f2 = eval_h_fast(c2); }
            }
            best_h = 0.5 * (lo + hi_b);

            double cm_off = 0, sm_off = 0;
            double sr = 0, sz = 0, srr = 0, srz = 0;
            for (size_t i = s; i < e; ++i) {
                if (rho[i] >= 200.0) {
                    double arg = best_h / rho[i];
                    if (arg > 0.5) arg = 0.5; else if (arg < -0.5) arg = -0.5;
                    double ang = nt_d * (phi[i] - std::asin(arg));
                    cm_off += std::cos(ang); sm_off += std::sin(ang);
                }
                double rxy = std::sqrt(std::max(1.0, rho[i]*rho[i] - best_h*best_h));
                double z = (double)Z[i];
                sr += rxy; sz += z; srr += rxy*rxy; srz += rxy*z;
            }
            double best_off = std::atan2(sm_off, cm_off) * (qrad / (2.0 * PI));
            double den = (double)blen * srr - sr * sr;
            double a_b = (std::abs(den) > 1e-6) ? (((double)blen * srz - sr * sz) / den) : 0.0;
            double c_b = (sz - a_b * sr) / (double)blen;
            double cos_t = 1.0 / std::sqrt(1.0 + a_b*a_b);
            double sin_t = a_b * cos_t;

            double cm2 = 0, sm2 = 0;
            for (size_t i = s; i < e; ++i) {
                double rxy = std::sqrt(std::max(1.0, rho[i]*rho[i] - best_h*best_h));
                double Rval = rxy * cos_t + ((double)Z[i] - c_b) * sin_t;
                double ang = (2.0 * PI / best_qr) * Rval;
                cm2 += std::cos(ang); sm2 += std::sin(ang);
            }
            double d0_b = std::atan2(sm2, cm2) * (best_qr / (2.0 * PI));

            rh.cos_t_q30 = (int32_t)std::llround(cos_t * 1073741824.0);
            rh.sin_t_q30 = (int32_t)std::llround(sin_t * 1073741824.0);
            rh.c_b_q16   = (int32_t)std::llround(c_b * 65536.0);
            rh.h_b_q16   = (int32_t)std::llround(best_h * 65536.0);
            rh.d0_b_q16  = (int32_t)std::llround(d0_b * 65536.0);
            double off_norm = best_off / (2.0 * PI);
            off_norm -= std::floor(off_norm);
            rh.off_q32 = (uint32_t)std::llround(off_norm * 4294967296.0);

            int32_t cos_off, sin_off;
            CordicQ30::sincos_q32(rh.off_q32, cos_off, sin_off);

            double prev_pt = 0.0;
            for (size_t idx = 0; idx < blen; ++idx) {
                size_t i = s + idx;
                double arg = (rho[i] > 200.0) ? (best_h / rho[i]) : 0.0;
                if (arg > 0.5) arg = 0.5; else if (arg < -0.5) arg = -0.5;
                double pt = phi[i] - std::asin(arg);
                if (idx > 0) {
                    while (pt - prev_pt > PI)  pt -= 2.0 * PI;
                    while (pt - prev_pt < -PI) pt += 2.0 * PI;
                }
                prev_pt = pt;
                int32_t mi = (int32_t)std::llround((pt - best_off) / qrad);
                double rxy = std::sqrt(std::max(1.0, rho[i]*rho[i] - best_h*best_h));
                double Rval = rxy * cos_t + ((double)Z[i] - c_b) * sin_t;
                int32_t ki = (int32_t)std::llround((Rval - d0_b) / best_qr);
                out_m[i] = mi;
                out_k[i] = ki;
                if (idx == 0) { rh.m0 = mi; rh.k0 = ki; }

                int64_t Xh, Yh, Zh; int fx, fy, fz;
                forward_project_int(rh, hdr.n_ticks, hdr.q_r_q16, cos_tab, sin_tab, cos_off, sin_off,
                                    mi, ki, Xh, Yh, Zh, fx, fy, fz);
                total_snap_l1 += (uint64_t)(std::abs(X[i] - Xh) + std::abs(Y[i] - Yh) + std::abs(Z[i] - Zh));
            }
        }
        out_mean_snap_l1 = (double)total_snap_l1 / (double)n;
        return out_mean_snap_l1 < 0.80;
    }

    static inline void forward_project_int(
        const SensorRingHeader& rh, uint32_t n_ticks, int32_t q_r_q16,
        const std::vector<int32_t>& cos_tab, const std::vector<int32_t>& sin_tab,
        int32_t cos_off, int32_t sin_off,
        int32_t m, int32_t k,
        int64_t& Xh, int64_t& Yh, int64_t& Zh,
        int& fbin_x, int& fbin_y, int& fbin_z)
    {
        int32_t slot = m % (int32_t)n_ticks;
        if (slot < 0) slot += (int32_t)n_ticks;
        int64_t cm = cos_tab[(size_t)slot];
        int64_t sm = sin_tab[(size_t)slot];
        int64_t cphi = (int64_t)(((__int128)cm * cos_off - (__int128)sm * sin_off) >> 30);
        int64_t sphi = (int64_t)(((__int128)sm * cos_off + (__int128)cm * sin_off) >> 30);

        int64_t R_q16   = (int64_t)k * (int64_t)q_r_q16 + (int64_t)rh.d0_b_q16;
        int64_t rxy_q16 = (int64_t)(((__int128)R_q16 * rh.cos_t_q30) >> 30);
        int64_t Xf_q16  = (int64_t)(((__int128)rxy_q16 * cphi - (__int128)rh.h_b_q16 * sphi) >> 30);
        int64_t Yf_q16  = (int64_t)(((__int128)rxy_q16 * sphi + (__int128)rh.h_b_q16 * cphi) >> 30);
        int64_t Zf_q16  = (int64_t)(((__int128)R_q16 * rh.sin_t_q30) >> 30) + (int64_t)rh.c_b_q16;

        auto round_and_bin = [](int64_t v_q16, int& fbin) -> int64_t {
            int64_t r = (v_q16 + 32768LL) >> 16;
            int64_t frac = v_q16 - (r << 16);
            fbin = (int)((frac + 32768LL) >> 12);
            if (fbin < 0) fbin = 0; else if (fbin > 15) fbin = 15;
            return r;
        };
        Xh = round_and_bin(Xf_q16, fbin_x);
        Yh = round_and_bin(Yf_q16, fbin_y);
        Zh = round_and_bin(Zf_q16, fbin_z);
    }

    template <typename Coder, bool IS_ENC, bool FAST = false>
    static void run_coded_body(
        Coder& rc,
        const SensorLatticeHeader& hdr,
        const int64_t* Xin, const int64_t* Yin, const int64_t* Zin,
        const int32_t* m_in, const int32_t* k_in,
        int64_t* Xout, int64_t* Yout, int64_t* Zout,
        SensorGridMap* out_grid = nullptr,
        SensorLatticeStats* stats = nullptr)
    {
        const uint32_t NT = hdr.n_ticks;
        const int32_t QR = hdr.q_r_q16;
        const size_t R = hdr.rings.size();
        size_t total_n = 0;
        for (const auto& rh : hdr.rings) total_n += rh.len;

        if (out_grid) {
            out_grid->n_ticks = NT;
            out_grid->n_rings = (uint32_t)R;
            out_grid->ring_id.resize(total_n);
            out_grid->wslot.resize(total_n);
            out_grid->range_k.resize(total_n);
            out_grid->dk_abs.resize(total_n);
            out_grid->coplan_q.resize(total_n);
        }

        std::vector<int32_t> cos_tab(NT), sin_tab(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            uint32_t ang_q32 = (uint32_t)(((uint64_t)t << 32) / NT);
            CordicQ30::sincos_q32(ang_q32, cos_tab[t], sin_tab[t]);
        }

        // Clean monotonic 3D ring buffers (ZERO parallax scatter!)
        std::vector<int64_t> prev1_R(NT, -1), prev1_Z(NT, 0);
        std::vector<int64_t> prev2_R(NT, -1);
        std::vector<int64_t> cur_R(NT, -1), cur_Z(NT, 0);
        std::vector<SlVec3>  prev1_P(NT), prev2_P(NT), cur_P(NT);
        std::vector<uint8_t> prev1_V(NT, 0), prev2_V(NT, 0), cur_V(NT, 0);

        AzTickCoder<FAST> az_cod;
        using RCoder = std::conditional_t<FAST, FastResidualCoder, Range2DCoder>;
        RCoder k_cod(16, 16, 16, 16);
        FracSnapCoder<FAST> snap_x, snap_y, snap_z;

        // Edge-Gated Pre-Octave Multi-Layer Depth Palette (ZERO overhead on 75% smooth interior!)
        BitEst m_use_alt[32];
        BitEst m_alt_sel0[8], m_alt_sel1[8];
        auto p_bits_q8 = [](uint32_t p) -> int64_t {
            if (p < 2) p = 2; else if (p > 4094) p = 4094;
            int k = 31 - __builtin_clz(p);
            int frac = (k >= 4) ? (int)((p >> (k - 4)) & 15u) : (int)((p << (4 - k)) & 15u);
            return ((int64_t)(12 - k) << 8) - ((int64_t)frac << 4);
        };
        (void)p_bits_q8;

        // Pure-integer 3D parallax shift for intensity out_grid alignment (ZERO libm!)
        auto calc_dpar = [NT](int32_t h_b_q16, int32_t cos_t_q30, int64_t R_q16) -> int32_t {
            int64_t rho_q16 = (int64_t)(((__int128)R_q16 * cos_t_q30) >> 30);
            if (rho_q16 < (500LL << 16)) rho_q16 = (500LL << 16);
            __int128 num = (__int128)h_b_q16 * (int64_t)NT * 166886LL;
            __int128 den = (__int128)rho_q16 * 1048576LL;
            int64_t dp = (int64_t)((num >= 0 ? (num + (den >> 1)) : (num - (den >> 1))) / den);
            if (dp > 48) dp = 48; else if (dp < -48) dp = -48;
            return (int32_t)dp;
        };

        // 16 experts:
        // 0:Left, 1:Damp, 2:Med3, 3:InvR,
        // 4:Wall, 5:Gnd, 6:2Ring, 7:2D,
        // 8:WallD, 9:GndD, 10:2RingD,
        // 11:SmoothL2, 12:Plane3D_UR, 13:Plane3D_4pt, 14:Plane3D_U2,
        // 15:HarmonicBlend
        static constexpr int NREG = 4, NEXP = 16;
        int64_t ema[NREG][NEXP];
        for (int g = 0; g < NREG; ++g)
            for (int e = 0; e < NEXP; ++e) ema[g][e] = 2000;
        ema[0][11] = 1550; ema[0][13] = 1500;
        ema[1][4] = 1500; ema[1][5] = 1500; ema[1][14] = 1450;
        ema[2][4] = 1400; ema[2][5] = 1400; ema[2][14] = 1400;

        int64_t bias_q8[64]{};

        size_t pos = 0;
        int32_t prev_cos_t = 1073741824, prev_sin_t = 0;
        int32_t prev2_sin_t = 0, prev2_cos_t = 1073741824;

        uint64_t bytes_az = 0, bytes_rng = 0, bytes_snap = 0;
        (void)bytes_az; (void)bytes_rng; (void)bytes_snap;

        auto wrap_ws = [NT](int32_t s) -> int32_t {
            if (s < 0) s += (int32_t)NT;
            else if (s >= (int32_t)NT) s -= (int32_t)NT;
            return s;
        };

        auto lookup_interp = [&](const std::vector<int64_t>& arrR, const std::vector<int64_t>* arrZ,
                                 const std::vector<SlVec3>* arrP, const std::vector<uint8_t>* arrV,
                                 int32_t ws, int64_t& outR, int64_t& outZ, SlVec3* outP) -> bool {
            if (arrR[(size_t)ws] > 0) {
                outR = arrR[(size_t)ws];
                if (arrZ) outZ = (*arrZ)[(size_t)ws];
                if (outP && arrP && arrV && (*arrV)[(size_t)ws]) *outP = (*arrP)[(size_t)ws];
                return true;
            }
            int dl = 0, dr = 0;
            int64_t rl = -1, rr = -1, zl = 0, zr = 0;
            SlVec3 pl{}, pr{};
            for (int d = 1; d <= 3; ++d) {
                int32_t sl = wrap_ws(ws - d);
                if (arrR[(size_t)sl] > 0) {
                    dl = d; rl = arrR[(size_t)sl];
                    if (arrZ) zl = (*arrZ)[(size_t)sl];
                    if (arrP) pl = (*arrP)[(size_t)sl];
                    break;
                }
            }
            for (int d = 1; d <= 3; ++d) {
                int32_t sr = wrap_ws(ws + d);
                if (arrR[(size_t)sr] > 0) {
                    dr = d; rr = arrR[(size_t)sr];
                    if (arrZ) zr = (*arrZ)[(size_t)sr];
                    if (arrP) pr = (*arrP)[(size_t)sr];
                    break;
                }
            }
            if (rl > 0 && rr > 0) {
                if (std::abs(rr - rl) < (800LL << 16)) {
                    int w = dl + dr;
                    outR = (rl * dr + rr * dl) / w;
                    if (arrZ) outZ = (zl * dr + zr * dl) / w;
                    if (outP) *outP = { (pl.x*dr + pr.x*dl)/w, (pl.y*dr + pr.y*dl)/w, (pl.z*dr + pr.z*dl)/w };
                    return true;
                }
                if (dl <= dr) { outR = rl; if (arrZ) outZ = zl; if (outP) *outP = pl; }
                else          { outR = rr; if (arrZ) outZ = zr; if (outP) *outP = pr; }
                return true;
            }
            if (rl > 0) { outR = rl; if (arrZ) outZ = zl; if (outP) *outP = pl; return true; }
            if (rr > 0) { outR = rr; if (arrZ) outZ = zr; if (outP) *outP = pr; return true; }
            return false;
        };

        for (size_t b = 0; b < R; ++b) {
            const SensorRingHeader& rh = hdr.rings[b];
            int32_t cos_off, sin_off;
            CordicQ30::sincos_q32(rh.off_q32, cos_off, sin_off);
            int32_t off_slots = (int32_t)((((uint64_t)rh.off_q32 * (uint64_t)NT) + (1ULL << 31)) >> 32);

            std::fill(cur_R.begin(), cur_R.end(), -1LL);
            std::fill(cur_V.begin(), cur_V.end(), (uint8_t)0);

            int32_t cur_m = rh.m0;
            int32_t cur_k = rh.k0;
            int32_t prev_k = rh.k0;
            int32_t prev_dm = 2;
            int32_t dk_h[3] = {0, 0, 0};
            // 4-slot MTF distinct-depth stack for foreground/background hopping!
            int32_t dstack[4] = { rh.k0, -1, -1, -1 };
            int prev_used_alt = 0;

            int run_twos = 0;
            int last_gap_cls = 1;
            int prev_dm_cls = 0;
            int32_t prev_ws = 0;
            SlVec3 prev_L{0, 0, 0};
            int lk = 4, sk_h = 0;

            int64_t prev_wall_err = 0, prev_gnd_err = 0, prev_2r_err = 0;
            bool prev_has_wall = false, prev_has_gnd = false, prev_has_2r = false;
            int64_t loc_ema[NEXP];
            for (int e = 0; e < NEXP; ++e) loc_ema[e] = 1600;

            for (uint32_t idx = 0; idx < rh.len; ++idx, ++pos) {
                int64_t dm_abs = 2;
                if (idx > 0) {
                    if constexpr (IS_ENC) {
                        size_t b0 = rc.bytes_written();
                        int64_t dm_val = (int64_t)(m_in[pos] - cur_m) * (int64_t)hdr.dir;
                        dm_abs = az_cod.template code<Coder, true>(rc, dm_val, run_twos, prev_dm_cls, last_gap_cls);
                        bytes_az += rc.bytes_written() - b0;
                    } else {
                        dm_abs = az_cod.template code<Coder, false>(rc, 0, run_twos, prev_dm_cls, last_gap_cls);
                    }
                    cur_m += (int32_t)(dm_abs * hdr.dir);
                    if (dm_abs == 2) {
                        if (run_twos < 15) ++run_twos;
                        prev_dm_cls = 0;
                    } else if (dm_abs == 1) {
                        last_gap_cls = (run_twos <= 5) ? 0 : (run_twos == 6 ? 1 : (run_twos == 7 ? 2 : 3));
                        run_twos = 0; prev_dm_cls = 1;
                    } else if (dm_abs == 3 || dm_abs == 4) {
                        run_twos = 0; prev_dm_cls = 2;
                    } else {
                        run_twos = 0; prev_dm_cls = 3;
                    }
                }

                // Exact 3D ray origin O (mm) and unit ray direction D (Q20)
                int32_t m_slot = cur_m % (int32_t)NT;
                if (m_slot < 0) m_slot += (int32_t)NT;
                int64_t cm = cos_tab[(size_t)m_slot], sm = sin_tab[(size_t)m_slot];
                int64_t cphi = (int64_t)(((__int128)cm * cos_off - (__int128)sm * sin_off) >> 30);
                int64_t sphi = (int64_t)(((__int128)sm * cos_off + (__int128)cm * sin_off) >> 30);

                SlVec3 rayO{
                    -(int64_t)((((__int128)rh.h_b_q16 * sphi) >> 30) >> 16),
                     (int64_t)((((__int128)rh.h_b_q16 * cphi) >> 30) >> 16),
                     (int64_t)(rh.c_b_q16 >> 16)
                };
                SlVec3 rayD{
                    (int64_t)(((__int128)rh.cos_t_q30 * cphi) >> 40),
                    (int64_t)(((__int128)rh.cos_t_q30 * sphi) >> 40),
                    (int64_t)(rh.sin_t_q30 >> 10)
                };

                // Clean monotonic ring slot (ZERO parallax collisions!)
                int32_t ws = (cur_m + off_slots) % (int32_t)NT;
                if (ws < 0) ws += (int32_t)NT;

                auto intersect_plane3d = [&](SlVec3 A, SlVec3 B, SlVec3 C, int64_t& out_k) -> bool {
                    SlVec3 u = sl_sub(B, A), v = sl_sub(C, A);
                    if (sl_l1(u) > 3500 || sl_l1(v) > 3500) return false;
                    SlVec3 N = sl_cross(u, v);
                    int64_t nl1 = sl_l1(N);
                    if (nl1 < 64) return false;
                    __int128 den = sl_dot(N, rayD);
                    __int128 aden = (den < 0) ? -den : den;
                    if (aden <= ((__int128)nl1 << 16)) return false; // non-grazing guard (> ~3.5 deg)
                    __int128 num = sl_dot(N, sl_sub(A, rayO)) << 20;
                    if ((num > 0) != (den > 0)) return false;
                    __int128 R_mm = num / den;
                    if (R_mm < 400 || R_mm > 150000) return false;
                    int64_t Rq = (int64_t)(R_mm << 16);
                    out_k = (Rq - rh.d0_b_q16 + (QR >> 1)) / QR;
                    return true;
                };

                int32_t cur_dk_abs = 0;
                uint8_t cur_coplan_q = 8;

                if (idx > 0) {
                    int64_t dk1 = (int64_t)cur_k - (int64_t)prev_k;
                    int64_t p_left = (int64_t)cur_k;
                    int64_t p_damp = (int64_t)cur_k + (dk1 >> 1);
                    int64_t p_med  = (idx >= 3) ? ((int64_t)cur_k + sl_med3(dk_h[0], dk_h[1], dk_h[2])) : p_damp;
                    // Shot-noise denoising horizontal predictor (reduces i.i.d. variance 2.0 -> 1.56!)
                    int64_t p_smL2 = (idx >= 2 && std::abs(dk1) < 30) ? ((2LL * cur_k + prev_k + 1) / 3) : p_left;

                    int64_t p_invr = p_damp;
                    if (idx >= 2 && dm_abs >= 1 && dm_abs <= 16 && prev_dm >= 1 && prev_dm <= 16) {
                        int64_t R1 = (int64_t)cur_k * QR + rh.d0_b_q16;
                        int64_t R2 = (int64_t)prev_k * QR + rh.d0_b_q16;
                        if (R1 > (500LL << 16) && R2 > (500LL << 16)) {
                            __int128 num = (__int128)R1 * R2 * prev_dm;
                            __int128 den = (__int128)R2 * prev_dm + (__int128)dm_abs * (R2 - R1);
                            if (den > (num / (150000LL << 16)) && den > 0) {
                                int64_t Rn = (int64_t)(num / den);
                                p_invr = (Rn - rh.d0_b_q16 + (QR >> 1)) / QR;
                            }
                        }
                    }

                    int64_t p_wall = p_left, p_gnd = p_left, p_2ring = p_left, p_2d = p_left;
                    int64_t p_wall_d = p_left, p_gnd_d = p_left, p_2r_d = p_left;
                    int64_t p_pl_ur = p_left, p_pl_4pt = p_left, p_pl_u2 = p_left;
                    bool has_up = false, has_gnd = false, has_2r = false;
                    bool has_pl_ur = false, has_pl_4pt = false, has_pl_u2 = false;
                    int64_t up_jump = 0, up_rough = 0;
                    int64_t coplan_mm = 200;
                    int grad_sgn2d = (dk1 < 0) ? 1 : 0;

                    if (b > 0) {
                        int64_t r_up = -1, z_up = 0;
                        SlVec3 Pu{}, Pul{}, Pur{}, Pu2{};
                        if (lookup_interp(prev1_R, &prev1_Z, &prev1_P, &prev1_V, ws, r_up, z_up, &Pu)) {
                            has_up = true;
                            int64_t r_ul = -1, z_ul = 0, r_ur = -1, z_ur = 0;
                            bool has_ul = lookup_interp(prev1_R, &prev1_Z, &prev1_P, &prev1_V, prev_ws, r_ul, z_ul, &Pul);
                            int32_t ws_r = wrap_ws(ws + 2 * hdr.dir);
                            bool has_ur = lookup_interp(prev1_R, &prev1_Z, &prev1_P, &prev1_V, ws_r, r_ur, z_ur, &Pur);

                            int64_t r_up_sm = r_up, z_up_sm = z_up;
                            if (has_ul && has_ur) {
                                int64_t d1 = std::abs(r_up - r_ul), d2 = std::abs(r_ur - r_up);
                                up_jump = d1 / QR;
                                up_rough = (d1 + d2) / (2 * QR);
                                if (d1 < (120LL << 16) && d2 < (120LL << 16)) {
                                    r_up_sm = (r_ul + 2 * r_up + r_ur + 2) >> 2;
                                    z_up_sm = (z_ul + 2 * z_up + z_ur + 2) >> 2;
                                }
                                grad_sgn2d |= ((r_ur < r_up ? 1 : 0) << 1);
                            } else if (has_ul) {
                                up_jump = std::abs(r_up - r_ul) / QR;
                                up_rough = up_jump;
                                grad_sgn2d |= ((r_up < r_ul ? 1 : 0) << 1);
                            }

                            if (rh.cos_t_q30 > 100000) {
                                int64_t Rw = (int64_t)(((__int128)r_up_sm * prev_cos_t) / rh.cos_t_q30);
                                p_wall = (Rw - rh.d0_b_q16 + (QR >> 1)) / QR;
                                p_wall_d = prev_has_wall ? (p_wall + prev_wall_err) : p_wall;
                            }
                            int64_t dz_g = z_up_sm - (int64_t)rh.c_b_q16;
                            if (std::abs(rh.sin_t_q30) > 16000000 && ((dz_g > 0) == (rh.sin_t_q30 > 0))) {
                                int64_t Rg = (int64_t)(((__int128)dz_g << 30) / rh.sin_t_q30);
                                if (Rg > (500LL << 16) && Rg < (150000LL << 16)) {
                                    p_gnd = (Rg - rh.d0_b_q16 + (QR >> 1)) / QR;
                                    p_gnd_d = prev_has_gnd ? (p_gnd + prev_gnd_err) : p_gnd;
                                    has_gnd = true;
                                }
                            }
                            if (has_ul) {
                                p_2d = p_left + (r_up - r_ul) / QR;
                            }
                            if (has_ur) {
                                int64_t tmp_k = 0;
                                if (intersect_plane3d(Pu, Pur, prev_L, tmp_k) && std::abs(tmp_k - p_left) < 350) {
                                    p_pl_ur = tmp_k; has_pl_ur = true;
                                }
                            }
                            if (has_ul && has_ur) {
                                SlVec3 u1 = sl_sub(prev_L, Pu), v1 = sl_sub(Pul, Pu), v2 = sl_sub(Pur, Pu);
                                if (sl_l1(u1) < 3500 && sl_l1(v1) < 3500 && sl_l1(v2) < 3500) {
                                    SlVec3 N1 = sl_cross(u1, v1);
                                    SlVec3 N2 = sl_cross(v2, u1);
                                    int64_t n1l = sl_l1(N1);
                                    if (n1l > 64) {
                                        __int128 dist_num = sl_dot(N1, v2);
                                        coplan_mm = (int64_t)((dist_num < 0 ? -dist_num : dist_num) / n1l);
                                        // Strictly gate 4-point plane on certified planar patch (< 35mm)!
                                        if (coplan_mm < 35 && sl_dot(N1, N2) > 0) {
                                            SlVec3 Navg{ (N1.x + N2.x) >> 1, (N1.y + N2.y) >> 1, (N1.z + N2.z) >> 1 };
                                            int64_t nal = sl_l1(Navg);
                                            __int128 den = sl_dot(Navg, rayD);
                                            __int128 aden = (den < 0) ? -den : den;
                                            if (nal > 64 && aden > ((__int128)nal << 16)) {
                                                SlVec3 M{
                                                    (prev_L.x + Pu.x + Pul.x + Pur.x) >> 2,
                                                    (prev_L.y + Pu.y + Pul.y + Pur.y) >> 2,
                                                    (prev_L.z + Pu.z + Pul.z + Pur.z) >> 2
                                                };
                                                __int128 num = sl_dot(Navg, sl_sub(M, rayO)) << 20;
                                                if ((num > 0) == (den > 0)) {
                                                    __int128 R_mm = num / den;
                                                    if (R_mm >= 400 && R_mm <= 150000) {
                                                        int64_t tmp_k = (((int64_t)(R_mm << 16)) - rh.d0_b_q16 + (QR >> 1)) / QR;
                                                        if (std::abs(tmp_k - p_left) < 350) {
                                                            p_pl_4pt = tmp_k; has_pl_4pt = true;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (b > 1) {
                                int64_t r_up2 = -1, z_tmp = 0;
                                if (lookup_interp(prev2_R, nullptr, &prev2_P, &prev2_V, ws, r_up2, z_tmp, &Pu2)) {
                                    if (has_ur) {
                                        int64_t tmp_k = 0;
                                        if (intersect_plane3d(Pu, Pu2, Pur, tmp_k)) { p_pl_u2 = tmp_k; has_pl_u2 = true; }
                                    }
                                    int64_t t0 = (int64_t)(((__int128)prev2_sin_t << 20) / std::max<int32_t>(1, prev2_cos_t));
                                    int64_t t1 = (int64_t)(((__int128)prev_sin_t  << 20) / std::max<int32_t>(1, prev_cos_t));
                                    int64_t t2 = (int64_t)(((__int128)rh.sin_t_q30 << 20) / std::max<int32_t>(1, rh.cos_t_q30));
                                    int64_t dt1 = t1 - t0, dt2 = t2 - t1;
                                    if (std::abs(dt1) > 100 && dt1 * dt2 > 0) {
                                        int64_t w_q10 = (int64_t)(((__int128)dt2 << 10) / dt1);
                                        if (w_q10 > 200 && w_q10 < 4096) {
                                            __int128 num = (__int128)r_up_sm * r_up2 * 1024;
                                            __int128 den = (__int128)r_up2 * 1024 + (__int128)w_q10 * (r_up2 - r_up_sm);
                                            if (den > (num / (150000LL << 16)) && den > 0) {
                                                int64_t R2r = (int64_t)(num / den);
                                                p_2ring = (R2r - rh.d0_b_q16 + (QR >> 1)) / QR;
                                                p_2r_d = prev_has_2r ? (p_2ring + prev_2r_err) : p_2ring;
                                                has_2r = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    int64_t cands[NEXP] = {
                        p_left, p_damp, p_med, p_invr,
                        p_wall, p_gnd, p_2ring, p_2d,
                        p_wall_d, p_gnd_d, p_2r_d,
                        p_smL2, p_pl_ur, p_pl_4pt, p_pl_u2,
                        p_left
                    };
                    bool avail[NEXP] = {
                        true, true, true, true,
                        has_up, has_gnd, has_2r, has_up,
                        has_up && prev_has_wall, has_gnd && prev_has_gnd, has_2r && prev_has_2r,
                        (idx >= 2 && std::abs(dk1) < 30), has_pl_ur, has_pl_4pt, has_pl_u2,
                        true
                    };

                    int reg = 0;
                    if (dm_abs > 2) reg = 1;
                    else if (up_jump > 35) reg = 2;
                    else if (std::abs(dk1) > 35) reg = 3;

                    int64_t sc[NEXP];
                    int64_t min_sc = (1LL << 60);
                    int best = 0;
                    for (int e = 0; e < 15; ++e) {
                        if (!avail[e]) { sc[e] = (1LL << 58); continue; }
                        sc[e] = (reg == 0) ? (ema[0][e] + loc_ema[e]) : ema[reg][e];
                        if (sc[e] < min_sc) { min_sc = sc[e]; best = e; }
                    }
                    int64_t p_best0 = cands[best];
                    __int128 wsum = 0, psum = 0;
                    for (int e = 0; e < 15; ++e) {
                        if (!avail[e]) continue;
                        int64_t dsc = sc[e] - min_sc;
                        if (dsc > 480) continue;
                        if (std::abs(cands[e] - p_best0) > 80) continue;
                        int64_t w = 65536LL / (dsc + 80LL);
                        wsum += w;
                        psum += (__int128)w * cands[e];
                    }
                    cands[15] = (wsum > 0) ? (int64_t)((psum + (wsum >> 1)) / wsum) : p_best0;
                    sc[15] = (reg == 0) ? (ema[0][15] + loc_ema[15]) : ema[reg][15];
                    if (sc[15] < min_sc) { best = 15; }

                    int64_t pk = cands[best];
                    int bctx = ((reg & 3) << 4) | ((dk1 < 0 ? 1 : 0) << 3)
                             | ((best >= 11 ? 3 : (best >= 8 ? 2 : (best >= 4 ? 1 : 0))) << 1)
                             | (b >= (R >> 1) ? 1 : 0);
                    int64_t bias_corr = bias_q8[bctx] >> 8;
                    if (bias_corr > 4) bias_corr = 4; else if (bias_corr < -4) bias_corr = -4;
                    int64_t pk_adj = pk + bias_corr;

                    int64_t ref_3d = has_pl_4pt ? p_pl_4pt : (has_pl_ur ? p_pl_ur : (has_up ? p_wall_d : p_damp));
                    int64_t dis = std::abs(p_left - ref_3d);
                    int64_t energy = has_up ? std::max(std::abs(dk1), up_rough) : std::abs(dk1);
                    cur_coplan_q = (uint8_t)std::min(15, sl_ilog2_abs(coplan_mm));

                    // --- EDGE-GATED PRE-OCTAVE 4-LAYER PALETTE! ---
                    // Only fires near edges/gaps/roughness (reg != 0 || dis > 40 || up_jump > 35 || prev_used_alt)
                    // => ZERO flag overhead on the 75% smooth interior, FULL 8-bit savings on edge jumps!
                    int used_alt = 0;
                    int64_t pred_final = pk_adj;
                    bool edge_zone = (reg != 0 || dis > 40 || up_jump > 35 || prev_used_alt);
                    if (!FAST && edge_zone) {
                        int64_t alt_k[3];
                        int n_alt = 0;
                        auto try_add_alt = [&](int64_t cand) {
                            if (n_alt >= 3 || cand <= 0) return;
                            if (std::abs(cand - pk_adj) <= 44) return;
                            for (int a = 0; a < n_alt; ++a)
                                if (std::abs(cand - alt_k[a]) <= 44) return;
                            alt_k[n_alt++] = cand;
                        };
                        if (b > 0 && rh.cos_t_q30 > 100000) {
                            static constexpr int DWS[13] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6};
                            for (int di = 0; di < 13 && n_alt < 2; ++di) {
                                int32_t s2w = wrap_ws(ws + DWS[di] * hdr.dir);
                                if (prev1_R[(size_t)s2w] > 0) {
                                    int64_t pw = ((int64_t)(((__int128)prev1_R[(size_t)s2w] * prev_cos_t) / rh.cos_t_q30) - rh.d0_b_q16 + (QR >> 1)) / QR;
                                    try_add_alt(pw);
                                    if (n_alt < 2 && std::abs(rh.sin_t_q30) > 16000000) {
                                        int64_t dz = prev1_Z[(size_t)s2w] - (int64_t)rh.c_b_q16;
                                        if ((dz > 0) == (rh.sin_t_q30 > 0)) {
                                            int64_t Rg = (int64_t)(((__int128)dz << 30) / rh.sin_t_q30);
                                            if (Rg > (400LL << 16) && Rg < (150000LL << 16)) {
                                                try_add_alt((Rg - rh.d0_b_q16 + (QR >> 1)) / QR);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for (int s = 1; s < 4 && n_alt < 3; ++s) {
                            if (dstack[s] > 0) try_add_alt((int64_t)dstack[s]);
                        }
                        if (n_alt > 0) {
                            int lctx = ((dm_abs > 2 ? 1 : 0) << 4)
                                     | ((up_jump > 35 ? 1 : 0) << 3)
                                     | ((prev_used_alt ? 1 : 0) << 2)
                                     | ((std::abs(dk1) > 35 ? 1 : 0) << 1)
                                     | (n_alt >= 2 ? 1 : 0);
                            uint32_t p_alt = m_use_alt[lctx].prob12();
                            if constexpr (IS_ENC) {
                                size_t b0 = rc.bytes_written();
                                int64_t kt = (int64_t)k_in[pos];
                                int64_t best_cost = p_bits_q8(PONE - p_alt) + sl_bit_cost_q8(kt - pk_adj);
                                int best_a = -1;
                                int64_t alt_base_cost = p_bits_q8(p_alt);
                                uint32_t ps0 = m_alt_sel0[lctx & 7].prob12();
                                uint32_t ps1 = m_alt_sel1[lctx & 7].prob12();
                                for (int a = 0; a < n_alt; ++a) {
                                    int64_t icost = 0;
                                    if (n_alt == 2) icost = p_bits_q8(a == 0 ? (PONE - ps0) : ps0);
                                    else if (n_alt == 3) {
                                        if (a == 0) icost = p_bits_q8(PONE - ps0);
                                        else icost = p_bits_q8(ps0) + p_bits_q8(a == 1 ? (PONE - ps1) : ps1);
                                    }
                                    int64_t c = alt_base_cost + icost + sl_bit_cost_q8(kt - alt_k[a]) + 90;
                                    if (c < best_cost) { best_cost = c; best_a = a; }
                                }
                                used_alt = (best_a >= 0) ? 1 : 0;
                                rc.enc_bit(p_alt, used_alt);
                                m_use_alt[lctx].update(used_alt, 6);
                                if (used_alt) {
                                    if (n_alt >= 2) {
                                        int b0s = (best_a > 0) ? 1 : 0;
                                        rc.enc_bit(ps0, b0s);
                                        m_alt_sel0[lctx & 7].update(b0s, 6);
                                        if (b0s && n_alt == 3) {
                                            int b1s = (best_a == 2) ? 1 : 0;
                                            rc.enc_bit(ps1, b1s);
                                            m_alt_sel1[lctx & 7].update(b1s, 6);
                                        }
                                    }
                                    pred_final = alt_k[best_a];
                                }
                                bytes_rng += rc.bytes_written() - b0;
                            } else {
                                used_alt = rc.dec_bit(p_alt);
                                m_use_alt[lctx].update(used_alt, 6);
                                if (used_alt) {
                                    int sel = 0;
                                    if (n_alt >= 2) {
                                        int b0s = rc.dec_bit(m_alt_sel0[lctx & 7].prob12());
                                        m_alt_sel0[lctx & 7].update(b0s, 6);
                                        if (b0s) {
                                            sel = 1;
                                            if (n_alt == 3) {
                                                int b1s = rc.dec_bit(m_alt_sel1[lctx & 7].prob12());
                                                m_alt_sel1[lctx & 7].update(b1s, 6);
                                                if (b1s) sel = 2;
                                            }
                                        }
                                    }
                                    pred_final = alt_k[sel];
                                }
                            }
                        }
                    }

                    int m0 = std::min(15, lk);
                    int m1 = used_alt ? 15 : (int)cur_coplan_q;
                    int m2 = (reg << 2) | std::min(3, sl_ilog2_abs(dis) >> 1);
                    int m3 = std::min(15, sl_ilog2_abs(energy));
                    int s0 = (sk_h & 15);
                    int s1 = ((grad_sgn2d & 3) << 2) | ((p_left < ref_3d ? 1 : 0) << 1) | (bias_q8[bctx] < 0 ? 1 : 0);
                    int s2 = (reg << 2) | ((used_alt ? 0 : (best >= 11 ? 3 : (best >= 4 ? 2 : 1))) & 3);
                    int s3 = std::min(15, lk);
                    (void)m1; (void)s1; (void)s2; (void)s3;

                    int64_t ek = 0;
                    if constexpr (IS_ENC) {
                        size_t b0 = rc.bytes_written();
                        if constexpr (FAST) {
                            ek = k_cod.template code_residual<Coder, true>(rc, (int64_t)k_in[pos] - pred_final, m0, s0, m2, m3);
                        } else {
                            ek = k_cod.template code_residual_sep<Coder, true>(rc, (int64_t)k_in[pos] - pred_final, m0, m1, m2, m3, s0, s1, s2, s3);
                        }
                        bytes_rng += rc.bytes_written() - b0;
                    } else {
                        if constexpr (FAST) {
                            ek = k_cod.template code_residual<Coder, false>(rc, 0, m0, s0, m2, m3);
                        } else {
                            ek = k_cod.template code_residual_sep<Coder, false>(rc, 0, m0, m1, m2, m3, s0, s1, s2, s3);
                        }
                    }
                    int32_t new_k = IS_ENC ? k_in[pos] : (int32_t)(pred_final + ek);

                    if (!used_alt) {
                        int64_t raw_err = (int64_t)new_k - pk;
                        if (raw_err > 16) raw_err = 16; else if (raw_err < -16) raw_err = -16;
                        bias_q8[bctx] = (bias_q8[bctx] * 31 + (raw_err << 8)) >> 5;
                    }

                    for (int e = 0; e < NEXP; ++e) {
                        if (!avail[e]) continue;
                        int64_t bc = sl_bit_cost_q8((int64_t)new_k - cands[e]);
                        ema[reg][e] = (ema[reg][e] * 31 + bc) >> 5;
                        loc_ema[e]  = (loc_ema[e] * 7 + bc) >> 3;
                    }

                    if (has_up) {
                        int64_t we = (int64_t)new_k - p_wall;
                        prev_wall_err = (std::abs(we) < 250) ? ((prev_has_wall ? (prev_wall_err + we) >> 1 : we)) : 0;
                        prev_has_wall = (std::abs(we) < 250);
                    } else prev_has_wall = false;
                    if (has_gnd) {
                        int64_t ge = (int64_t)new_k - p_gnd;
                        prev_gnd_err = (std::abs(ge) < 250) ? ((prev_has_gnd ? (prev_gnd_err + ge) >> 1 : ge)) : 0;
                        prev_has_gnd = (std::abs(ge) < 250);
                    } else prev_has_gnd = false;
                    if (has_2r) {
                        int64_t re = (int64_t)new_k - p_2ring;
                        prev_2r_err = (std::abs(re) < 250) ? ((prev_has_2r ? (prev_2r_err + re) >> 1 : re)) : 0;
                        prev_has_2r = (std::abs(re) < 250);
                    } else prev_has_2r = false;

                    // Update 4-slot MTF distinct-depth stack
                    int match = -1;
                    for (int s = 0; s < 4; ++s) {
                        if (dstack[s] > 0 && std::abs(new_k - dstack[s]) < 55) { match = s; break; }
                    }
                    if (match == 0) {
                        dstack[0] = new_k;
                    } else if (match > 0) {
                        for (int s = match; s > 0; --s) dstack[s] = dstack[s - 1];
                        dstack[0] = new_k;
                    } else {
                        for (int s = 3; s > 0; --s) dstack[s] = dstack[s - 1];
                        dstack[0] = new_k;
                    }
                    prev_used_alt = used_alt;

                    int64_t nd = (int64_t)new_k - (int64_t)cur_k;
                    cur_dk_abs = (int32_t)std::min<int64_t>(100000, std::abs(nd));
                    dk_h[idx % 3] = (int32_t)nd;
                    prev_k = cur_k;
                    cur_k = new_k;
                    prev_dm = (int32_t)dm_abs;
                    lk = (lk * 3 + sl_ilog2_abs(ek)) >> 2;
                    sk_h = ((sk_h << 1) | (ek < 0 ? 1 : 0)) & 15;
                }

                int64_t Xh, Yh, Zh;
                int fbx, fby, fbz;
                forward_project_int(rh, NT, QR, cos_tab, sin_tab, cos_off, sin_off,
                                    cur_m, cur_k, Xh, Yh, Zh, fbx, fby, fbz);

                int64_t ex = 0, ey = 0, ez = 0;
                if constexpr (IS_ENC) {
                    size_t bs0 = rc.bytes_written();
                    ex = snap_x.template code<Coder, true>(rc, Xin[pos] - Xh, fbx, 0);
                    int dr_sgn = (ex == 0) ? 0 : (((ex > 0) == (cphi >= 0)) ? 1 : -1);
                    int hy = (dr_sgn == 0) ? 0 : (((dr_sgn > 0) == (sphi >= 0)) ? 1 : 2);
                    ey = snap_y.template code<Coder, true>(rc, Yin[pos] - Yh, fby, hy);
                    int dr_s2 = (ey != 0) ? (((ey > 0) == (sphi >= 0)) ? 1 : -1) : dr_sgn;
                    int hz = (dr_s2 == 0) ? 0 : (((dr_s2 > 0) == (rh.sin_t_q30 >= 0)) ? 1 : 2);
                    ez = snap_z.template code<Coder, true>(rc, Zin[pos] - Zh, fbz, hz);
                    bytes_snap += rc.bytes_written() - bs0;
                } else {
                    ex = snap_x.template code<Coder, false>(rc, 0, fbx, 0);
                    int dr_sgn = (ex == 0) ? 0 : (((ex > 0) == (cphi >= 0)) ? 1 : -1);
                    int hy = (dr_sgn == 0) ? 0 : (((dr_sgn > 0) == (sphi >= 0)) ? 1 : 2);
                    ey = snap_y.template code<Coder, false>(rc, 0, fby, hy);
                    int dr_s2 = (ey != 0) ? (((ey > 0) == (sphi >= 0)) ? 1 : -1) : dr_sgn;
                    int hz = (dr_s2 == 0) ? 0 : (((dr_s2 > 0) == (rh.sin_t_q30 >= 0)) ? 1 : 2);
                    ez = snap_z.template code<Coder, false>(rc, 0, fbz, hz);
                    Xout[pos] = Xh + ex;
                    Yout[pos] = Yh + ey;
                    Zout[pos] = Zh + ez;
                }

                // Store exact reconstructed 3D point at clean monotonic ws!
                SlVec3 curP{ Xh + ex, Yh + ey, Zh + ez };
                int64_t R_q16 = (int64_t)cur_k * QR + rh.d0_b_q16;
                int64_t Z_q16 = (int64_t)(((__int128)R_q16 * rh.sin_t_q30) >> 30) + rh.c_b_q16;
                cur_R[(size_t)ws] = R_q16;
                cur_Z[(size_t)ws] = Z_q16;
                cur_P[(size_t)ws] = curP;
                cur_V[(size_t)ws] = 1;
                prev_ws = ws;
                prev_L  = curP;

                if (out_grid) {
                    int32_t ws_par = wrap_ws(ws + calc_dpar(rh.h_b_q16, rh.cos_t_q30, R_q16));
                    out_grid->ring_id[pos]  = (uint16_t)b;
                    out_grid->wslot[pos]    = (uint16_t)ws_par;
                    out_grid->range_k[pos]  = cur_k;
                    out_grid->dk_abs[pos]   = cur_dk_abs;
                    out_grid->coplan_q[pos] = cur_coplan_q;
                }
            }

            prev2_R.swap(prev1_R);
            prev1_R.swap(cur_R);
            prev1_Z.swap(cur_Z);
            prev2_P.swap(prev1_P);
            prev1_P.swap(cur_P);
            prev2_V.swap(prev1_V);
            prev1_V.swap(cur_V);
            prev2_cos_t = prev_cos_t; prev2_sin_t = prev_sin_t;
            prev_cos_t = rh.cos_t_q30; prev_sin_t = rh.sin_t_q30;
        }

        if constexpr (IS_ENC) {
            if (stats && total_n > 0) {
                stats->az_bpp    = (double)bytes_az   * 8.0 / (double)total_n;
                stats->range_bpp = (double)bytes_rng  * 8.0 / (double)total_n;
                stats->snap_bpp  = (double)bytes_snap * 8.0 / (double)total_n;
            }
        }
    }

    template <bool FAST = false>
    static bool encode(
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        std::vector<uint8_t>& out,
        SensorGridMap* out_grid = nullptr,
        SensorLatticeStats* stats = nullptr)
    {
        SensorLatticeHeader hdr;
        std::vector<int32_t> mv, kv;
        double snap_l1 = 0;
        if (!calibrate(X, Y, Z, n, hdr, mv, kv, snap_l1)) return false;

        out.clear();
        out.push_back((uint8_t)(FAST ? 2u : 1u));
        out.push_back((uint8_t)(hdr.dir > 0 ? 1u : 0u));
        sl_write_u32(out, hdr.n_ticks);
        sl_write_u32(out, (uint32_t)hdr.q_r_q16);
        sl_write_u32(out, (uint32_t)hdr.rings.size());
        int32_t p_cos = 1073741824, p_sin = 0, p_cb = 0, p_m0 = 0, p_k0 = 0;
        for (const auto& rh : hdr.rings) {
            sl_write_var_s64(out, (int64_t)rh.len);
            sl_write_var_s64(out, (int64_t)rh.cos_t_q30 - p_cos); p_cos = rh.cos_t_q30;
            sl_write_var_s64(out, (int64_t)rh.sin_t_q30 - p_sin); p_sin = rh.sin_t_q30;
            sl_write_var_s64(out, (int64_t)rh.c_b_q16   - p_cb);  p_cb  = rh.c_b_q16;
            sl_write_var_s64(out, (int64_t)rh.h_b_q16);
            sl_write_var_s64(out, (int64_t)rh.d0_b_q16);
            sl_write_u32(out, rh.off_q32);
            sl_write_var_s64(out, (int64_t)rh.m0 - p_m0); p_m0 = rh.m0;
            sl_write_var_s64(out, (int64_t)rh.k0 - p_k0); p_k0 = rh.k0;
        }
        size_t hdr_bytes = out.size();

        RangeEnc rc;
        run_coded_body<RangeEnc, true, FAST>(rc, hdr, X, Y, Z, mv.data(), kv.data(), nullptr, nullptr, nullptr, out_grid, stats);
        auto body = rc.finish();
        out.insert(out.end(), body.begin(), body.end());
        if (stats && n > 0) {
            stats->hdr_bpp = (double)hdr_bytes * 8.0 / (double)n;
            stats->snap_l1 = snap_l1;
        }
        return true;
    }

    static void decode(
        const uint8_t* data, size_t len, size_t n,
        std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout,
        SensorGridMap* out_grid = nullptr)
    {
        Xout.resize(n); Yout.resize(n); Zout.resize(n);
        if (n == 0) return;
        size_t pos = 0;
        uint8_t ver = data[pos++];
        bool fast_mode = (ver == 2u);
        SensorLatticeHeader hdr;
        hdr.dir = (data[pos++] != 0) ? 1 : -1;
        hdr.n_ticks = sl_read_u32(data, pos);
        hdr.q_r_q16 = (int32_t)sl_read_u32(data, pos);
        uint32_t R = sl_read_u32(data, pos);
        hdr.rings.resize(R);
        int32_t p_cos = 1073741824, p_sin = 0, p_cb = 0, p_m0 = 0, p_k0 = 0;
        for (uint32_t b = 0; b < R; ++b) {
            auto& rh = hdr.rings[b];
            rh.len       = (uint32_t)sl_read_var_s64(data, pos);
            rh.cos_t_q30 = p_cos + (int32_t)sl_read_var_s64(data, pos); p_cos = rh.cos_t_q30;
            rh.sin_t_q30 = p_sin + (int32_t)sl_read_var_s64(data, pos); p_sin = rh.sin_t_q30;
            rh.c_b_q16   = p_cb  + (int32_t)sl_read_var_s64(data, pos); p_cb  = rh.c_b_q16;
            rh.h_b_q16   = (int32_t)sl_read_var_s64(data, pos);
            rh.d0_b_q16  = (int32_t)sl_read_var_s64(data, pos);
            rh.off_q32   = sl_read_u32(data, pos);
            rh.m0        = p_m0 + (int32_t)sl_read_var_s64(data, pos); p_m0 = rh.m0;
            rh.k0        = p_k0 + (int32_t)sl_read_var_s64(data, pos); p_k0 = rh.k0;
        }

        RangeDec rc(data + pos, len - pos);
        if (fast_mode) {
            run_coded_body<RangeDec, false, true>(rc, hdr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                  Xout.data(), Yout.data(), Zout.data(), out_grid, nullptr);
        } else {
            run_coded_body<RangeDec, false, false>(rc, hdr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                   Xout.data(), Yout.data(), Zout.data(), out_grid, nullptr);
        }
    }
};

// 2D Sensor-Grid Lossless Intensity/Reflectance Codec v7:
//   - Zero-Gated Bimodal Model + Exact Bounded-Domain Residual Coder (0-bit forced signs/octaves!)
//   - Online Causal Per-Ring Laser Diode Photometric Gain Calibration!
//   - 6-Expert Causal 2D Intensity EMA + CALIC bias cancellation!
struct SensorGridAttrCodec {
    template <typename Coder, bool IS_ENC>
    static void process(Coder& rc, const SensorGridMap& gm, int64_t v_lo, int64_t v_hi, bool use_zgate,
                        const int64_t* Vin, int64_t* Vout) {
        const size_t n = gm.ring_id.size();
        const uint32_t NT = gm.n_ticks;
        std::vector<int64_t> prev_v(NT, -1), prev_r(NT, -1);
        std::vector<int64_t> cur_v(NT, -1), cur_r(NT, -1);
        std::vector<uint8_t> prev_z(NT, 0), cur_z(NT, 0);

        BitEst m_z0[16], m_z1[16], m_z2[16], m_z3[16];
        Mix4W  mz_mix;
        Range2DCoder cod;

        int64_t nz_lo = use_zgate ? (v_lo + 1) : v_lo;
        int64_t last_nz = std::clamp<int64_t>((nz_lo + v_hi) >> 2, nz_lo, v_hi);
        int64_t last_nz2 = last_nz, last_nz3 = last_nz;
        int prev_is_z = 0, z_run = 0;
        uint16_t cur_ring = 0xFFFFu;
        int le = 3, se_h = 0;

        int64_t ring_cur_sum = 0, ring_up_sum = 0, ring_pair_cnt = 0;
        int64_t ring_nz_sum = 0, ring_nz_cnt = 0;
        int64_t ring_z_ema = 256;
        int64_t bias_q8[32]{};
        // 6-expert EMA per edge_cls (0..3):
        // 0:Left, 1:SmLeft2(2L+L2)/3, 2:SmLeft3, 3:UpCal, 4:Blend53, 5:Blend11
        int64_t iema[4][6];
        for (int g = 0; g < 4; ++g) for (int e = 0; e < 6; ++e) iema[g][e] = 1200;
        iema[0][4] = 950; iema[1][1] = 950; iema[2][3] = 950;

        auto wrap = [NT](int32_t s) -> int32_t {
            if (s < 0) s += (int32_t)NT;
            else if (s >= (int32_t)NT) s -= (int32_t)NT;
            return s;
        };

        for (size_t i = 0; i < n; ++i) {
            uint16_t b = gm.ring_id[i];
            uint16_t ws = gm.wslot[i];
            int32_t rk = gm.range_k[i];
            int32_t dka = gm.dk_abs[i];
            uint8_t cop = (i < gm.coplan_q.size()) ? gm.coplan_q[i] : 8;

            if (b != cur_ring) {
                if (cur_ring != 0xFFFFu) {
                    prev_v.swap(cur_v); prev_r.swap(cur_r); prev_z.swap(cur_z);
                    std::fill(cur_v.begin(), cur_v.end(), -1LL);
                    std::fill(cur_r.begin(), cur_r.end(), -1LL);
                    std::fill(cur_z.begin(), cur_z.end(), (uint8_t)0);
                }
                cur_ring = b;
                ring_cur_sum = 0; ring_up_sum = 0; ring_pair_cnt = 0;
                ring_nz_sum = 0; ring_nz_cnt = 0;
                ring_z_ema = 256;
                prev_is_z = 0; z_run = 0;
            }

            int64_t up_v = -1, up_dr = 100000;
            int up_is_z = 0;
            for (int dw : {0, -1, 1, -2, 2}) {
                int32_t s2 = wrap((int32_t)ws + dw);
                if (prev_r[(size_t)s2] >= 0) {
                    up_v = prev_v[(size_t)s2];
                    up_is_z = prev_z[(size_t)s2];
                    up_dr = std::abs((int64_t)rk - prev_r[(size_t)s2]);
                    break;
                }
            }
            int64_t ur_v = -1, ur_dr = 100000;
            for (int dw : {2, 1, 3, -2}) {
                int32_t s2 = wrap((int32_t)ws + dw);
                if (prev_v[(size_t)s2] > v_lo) {
                    ur_v = prev_v[(size_t)s2];
                    ur_dr = std::abs((int64_t)rk - prev_r[(size_t)s2]);
                    break;
                }
            }

            if (use_zgate) {
                int zc0 = (prev_is_z << 3) | (up_is_z << 2) | std::min(3, z_run >> 1);
                int zc1 = std::min(15, (int)(ring_z_ema >> 8));
                int zc2 = (prev_is_z << 2) | std::min(3, sl_ilog2_abs(dka) >> 2);
                int zc3 = (last_nz < 16 ? 0 : (last_nz < 32 ? 1 : 2)) | ((cop < 4 ? 0 : 1) << 2) | ((up_v > v_lo && up_v < 16 ? 1 : 0) << 3);
                const auto& L = lut();
                int16_t zx[4] = { L.st(m_z0[zc0].prob12()), L.st(m_z1[zc1].prob12()), L.st(m_z2[zc2].prob12()), L.st(m_z3[zc3].prob12()) };
                uint32_t pz = mz_mix.predict(zx);
                int is_z = IS_ENC ? (Vin[i] == v_lo ? 1 : 0) : 0;
                if constexpr (IS_ENC) rc.enc_bit(pz, is_z);
                else is_z = rc.dec_bit(pz);
                mz_mix.update(zx, pz, is_z);
                m_z0[zc0].update(is_z, 6); m_z1[zc1].update(is_z, 6);
                m_z2[zc2].update(is_z, 6); m_z3[zc3].update(is_z, 6);
                ring_z_ema = (ring_z_ema * 63 + (is_z ? 4096 : 0)) >> 6;

                if (is_z) {
                    if constexpr (!IS_ENC) Vout[i] = v_lo;
                    cur_v[ws] = v_lo; cur_r[ws] = rk; cur_z[ws] = 1;
                    prev_is_z = 1;
                    if (z_run < 15) ++z_run;
                    continue;
                }
                prev_is_z = 0; z_run = 0;
            }

            int64_t up_cal = -1, ur_cal = -1;
            int64_t gain_q8 = (ring_pair_cnt >= 8 && ring_up_sum > 0)
                            ? std::clamp<int64_t>((ring_cur_sum << 8) / ring_up_sum, 48, 768)
                            : 256;
            if (up_v >= nz_lo) up_cal = std::clamp<int64_t>((up_v * gain_q8 + 128) >> 8, nz_lo, v_hi);
            if (ur_v >= nz_lo) ur_cal = std::clamp<int64_t>((ur_v * gain_q8 + 128) >> 8, nz_lo, v_hi);
            int64_t up_blend = up_cal;
            if (up_cal >= nz_lo && ur_cal >= nz_lo && up_dr < 80 && ur_dr < 80) {
                up_blend = (up_cal * 2 + ur_cal + 1) / 3;
            }

            int edge_cls = 1;
            if (i > 0 && up_blend >= nz_lo) {
                if (dka > 50 && up_dr < 90) edge_cls = 2;
                else if (dka < 30 && up_dr < 90) edge_cls = 0;
                else if (dka < 30) edge_cls = 1;
                else edge_cls = 3;
            }

            int64_t icands[6] = {
                last_nz,
                (last_nz * 2 + last_nz2 + 1) / 3,
                (last_nz * 4 + last_nz2 * 3 + last_nz3 + 4) >> 3,
                (up_blend >= nz_lo) ? up_blend : last_nz,
                (up_blend >= nz_lo) ? ((last_nz * 5 + up_blend * 3 + 4) >> 3) : ((last_nz * 2 + last_nz2 + 1) / 3),
                (up_blend >= nz_lo) ? ((last_nz + up_blend + 1) >> 1) : ((last_nz * 3 + last_nz2 + 2) >> 2)
            };
            bool iav[6] = { true, true, true, (up_blend >= nz_lo), (up_blend >= nz_lo), (up_blend >= nz_lo) };
            // Inverse-cost blend of top intensity experts!
            int64_t min_is = (1LL << 60); int ibest = 0;
            for (int e = 0; e < 6; ++e) if (iav[e] && iema[edge_cls][e] < min_is) { min_is = iema[edge_cls][e]; ibest = e; }
            int64_t wsum = 0, psum = 0;
            for (int e = 0; e < 6; ++e) {
                if (!iav[e]) continue;
                int64_t d = iema[edge_cls][e] - min_is;
                if (d > 256) continue;
                int64_t w = 4096 / (d + 64);
                wsum += w; psum += w * icands[e];
            }
            int64_t pred = (wsum > 0) ? ((psum + (wsum >> 1)) / wsum) : icands[ibest];
            int ibctx = (edge_cls << 3) | (pred < 16 ? 0 : (pred < 26 ? 1 : (pred < 36 ? 2 : 3))) | ((cop < 4 ? 0 : 1) << 2);
            int64_t bcorr = std::clamp<int64_t>(bias_q8[ibctx] >> 8, -3, 3);
            pred = std::clamp<int64_t>(pred + bcorr, nz_lo, v_hi);

            int m0 = std::min(15, le);
            int m1 = (int)(cop & 15);
            int m2 = (edge_cls << 2) | std::min(3, sl_ilog2_abs(dka) >> 2);
            int m3 = (up_blend >= nz_lo) ? std::min(15, sl_ilog2_abs(last_nz - up_blend)) : std::min(15, sl_ilog2_abs(last_nz - last_nz2));
            int s0 = (se_h & 15);
            int s1 = ((last_nz < last_nz2 ? 1 : 0) << 2) | ((up_blend >= nz_lo && last_nz < up_blend ? 1 : 0) << 1) | (pred > 35 ? 1 : 0);
            int s2 = (edge_cls << 2) | (pred < 15 ? 0 : (pred < 30 ? 1 : (pred < 45 ? 2 : 3)));
            int s3 = std::min(15, le);

            int64_t e = cod.template code_bounded_sep<Coder, IS_ENC>(
                rc, IS_ENC ? (Vin[i] - pred) : 0, pred - nz_lo, v_hi - pred,
                m0, m1, m2, m3, s0, s1, s2, s3);
            int64_t v = IS_ENC ? Vin[i] : (pred + e);
            if constexpr (!IS_ENC) Vout[i] = v;

            int64_t raw_ie = std::clamp<int64_t>(v - (pred - bcorr), -12, 12);
            bias_q8[ibctx] = (bias_q8[ibctx] * 31 + (raw_ie << 8)) >> 5;
            for (int ex = 0; ex < 6; ++ex) if (iav[ex]) {
                iema[edge_cls][ex] = (iema[edge_cls][ex] * 31 + sl_bit_cost_q8(v - icands[ex])) >> 5;
            }

            if (up_v >= nz_lo && v >= nz_lo && up_dr < 80) {
                ring_cur_sum += v;
                ring_up_sum  += up_v;
                ++ring_pair_cnt;
                if (ring_pair_cnt > 256) { ring_cur_sum >>= 1; ring_up_sum >>= 1; ring_pair_cnt >>= 1; }
            }
            ring_nz_sum += v; ++ring_nz_cnt;

            cur_v[ws] = v; cur_r[ws] = rk; cur_z[ws] = 0;
            last_nz3 = last_nz2; last_nz2 = last_nz; last_nz = v;
            le = (le * 3 + sl_ilog2_abs(e)) >> 2;
            se_h = ((se_h << 1) | (e < 0 ? 1 : 0)) & 15;
        }
    }

    static std::vector<uint8_t> encode(const SensorGridMap& gm, const int64_t* Vin) {
        size_t n = gm.ring_id.size();
        int64_t v_lo = (n > 0) ? Vin[0] : 0, v_hi = v_lo;
        size_t z_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            if (Vin[i] < v_lo) v_lo = Vin[i];
            if (Vin[i] > v_hi) v_hi = Vin[i];
        }
        for (size_t i = 0; i < n; ++i) if (Vin[i] == v_lo) ++z_cnt;
        bool use_zgate = (v_hi > v_lo && z_cnt * 20 >= n); // enable zero-gate if floor value >= 5% of points!
        std::vector<uint8_t> out;
        out.push_back((uint8_t)(use_zgate ? 1u : 0u));
        sl_write_var_s64(out, v_lo);
        sl_write_var_s64(out, v_hi);
        RangeEnc rc;
        process<RangeEnc, true>(rc, gm, v_lo, v_hi, use_zgate, Vin, nullptr);
        auto body = rc.finish();
        out.insert(out.end(), body.begin(), body.end());
        return out;
    }
    static void decode(const uint8_t* data, size_t len, const SensorGridMap& gm, std::vector<int64_t>& Vout) {
        Vout.resize(gm.ring_id.size());
        if (gm.ring_id.empty()) return;
        size_t pos = 0;
        bool use_zgate = (data[pos++] != 0);
        int64_t v_lo = sl_read_var_s64(data, pos);
        int64_t v_hi = sl_read_var_s64(data, pos);
        RangeDec rc(data + pos, len - pos);
        process<RangeDec, false>(rc, gm, v_lo, v_hi, use_zgate, nullptr, Vout.data());
    }
};




class SensorLatticeCheckerboardCodec {
public:
    template <typename Coder, bool IS_ENC, bool FAST = false>
    static void run_coded_body(
        Coder& rc,
        const SensorLatticeHeader& hdr,
        const int64_t* Xin, const int64_t* Yin, const int64_t* Zin,
        const int32_t* m_in, const int32_t* k_in,
        int64_t* Xout, int64_t* Yout, int64_t* Zout,
        SensorGridMap* out_grid = nullptr,
        SensorLatticeStats* stats = nullptr)
    {
        const uint32_t NT = hdr.n_ticks;
        const int32_t QR = hdr.q_r_q16;
        const size_t R = hdr.rings.size();
        std::vector<size_t> rs(R + 1, 0);
        for (size_t b = 0; b < R; ++b) rs[b + 1] = rs[b] + hdr.rings[b].len;
        const size_t total_n = rs[R];

        if (out_grid) {
            out_grid->n_ticks = NT;
            out_grid->n_rings = (uint32_t)R;
            out_grid->ring_id.resize(total_n);
            out_grid->wslot.resize(total_n);
            out_grid->range_k.resize(total_n);
            out_grid->dk_abs.resize(total_n);
            out_grid->coplan_q.resize(total_n);
        }

        std::vector<int32_t> cos_tab(NT), sin_tab(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            uint32_t ang_q32 = (uint32_t)(((uint64_t)t << 32) / NT);
            CordicQ30::sincos_q32(ang_q32, cos_tab[t], sin_tab[t]);
        }

        // Store all EVEN ring decoded grids (32 rings x 4000 slots ~ 2 MB, L2/L3 resident!)
        const size_t n_even = (R + 1) / 2;
        std::vector<std::vector<int64_t>> even_R(n_even, std::vector<int64_t>(NT, -1));
        std::vector<std::vector<int64_t>> even_Z(n_even, std::vector<int64_t>(NT, 0));

        AzTickCoder<FAST> az_cod;
        using RCoder = std::conditional_t<FAST, FastResidualCoder, Range2DCoder>;
        RCoder k_cod_ev(16, 16, 16, 16);
        RCoder k_cod_od(16, 16, 16, 16);
        FracSnapCoder<FAST> snap_x, snap_y, snap_z;

        BitEst m_use_alt[32];
        BitEst m_alt_sel0[8], m_alt_sel1[8];
        auto p_bits_q8 = [](uint32_t p) -> int64_t {
            if (p < 2) p = 2; else if (p > 4094) p = 4094;
            int k = 31 - __builtin_clz(p);
            int frac = (k >= 4) ? (int)((p >> (k - 4)) & 15u) : (int)((p << (4 - k)) & 15u);
            return ((int64_t)(12 - k) << 8) - ((int64_t)frac << 4);
        };
        (void)p_bits_q8;

        auto calc_dpar = [NT](int32_t h_b_q16, int32_t cos_t_q30, int64_t R_q16) -> int32_t {
            int64_t rho_q16 = (int64_t)(((__int128)R_q16 * cos_t_q30) >> 30);
            if (rho_q16 < (500LL << 16)) rho_q16 = (500LL << 16);
            __int128 num = (__int128)h_b_q16 * (int64_t)NT * 166886LL;
            __int128 den = (__int128)rho_q16 * 1048576LL;
            int64_t dp = (int64_t)((num >= 0 ? (num + (den >> 1)) : (num - (den >> 1))) / den);
            if (dp > 48) dp = 48; else if (dp < -48) dp = -48;
            return (int32_t)dp;
        };

        auto wrap_ws = [NT](int32_t s) -> int32_t {
            if (s < 0) s += (int32_t)NT;
            else if (s >= (int32_t)NT) s -= (int32_t)NT;
            return s;
        };

        auto lookup_rz = [&](const std::vector<int64_t>& arrR, const std::vector<int64_t>& arrZ,
                             int32_t ws, int64_t& outR, int64_t& outZ) -> bool {
            if (arrR[(size_t)ws] > 0) { outR = arrR[(size_t)ws]; outZ = arrZ[(size_t)ws]; return true; }
            int dl = 0, dr = 0;
            int64_t rl = -1, rr = -1, zl = 0, zr = 0;
            for (int d = 1; d <= 3; ++d) {
                int32_t sl = wrap_ws(ws - d);
                if (arrR[(size_t)sl] > 0) { dl = d; rl = arrR[(size_t)sl]; zl = arrZ[(size_t)sl]; break; }
            }
            for (int d = 1; d <= 3; ++d) {
                int32_t sr = wrap_ws(ws + d);
                if (arrR[(size_t)sr] > 0) { dr = d; rr = arrR[(size_t)sr]; zr = arrZ[(size_t)sr]; break; }
            }
            if (rl > 0 && rr > 0) {
                if (std::abs(rr - rl) < (800LL << 16)) {
                    int w = dl + dr;
                    outR = (rl * dr + rr * dl) / w;
                    outZ = (zl * dr + zr * dl) / w;
                    return true;
                }
                if (dl <= dr) { outR = rl; outZ = zl; } else { outR = rr; outZ = zr; }
                return true;
            }
            if (rl > 0) { outR = rl; outZ = zl; return true; }
            if (rr > 0) { outR = rr; outZ = zr; return true; }
            return false;
        };

        uint64_t bytes_az = 0, bytes_rng = 0, bytes_snap = 0;
        (void)bytes_az; (void)bytes_rng; (void)bytes_snap;

        // Separate EMA & bias tables for Wave 1 (even) vs Wave 2 (odd bidirectional)!
        static constexpr int NREG = 4, NEXP = 16;
        int64_t ema_w[2][NREG][NEXP];
        for (int wv = 0; wv < 2; ++wv)
            for (int g = 0; g < NREG; ++g)
                for (int e = 0; e < NEXP; ++e) ema_w[wv][g][e] = 2000;
        // Wave 2 (odd) strong prior on bidirectional interpolation experts!
        ema_w[1][0][12] = 1350; ema_w[1][0][13] = 1400; ema_w[1][0][14] = 1400;
        ema_w[1][1][12] = 1300; ema_w[1][2][12] = 1350;
        int64_t bias_w[2][64]{};

        // =========================================================================
        // 2-WAVE CHECKERBOARD LOOP: wave 0 = EVEN rings, wave 1 = ODD rings!
        // =========================================================================
        for (int wave = 0; wave < 2; ++wave) {
            auto& ema = ema_w[wave];
            auto& bias_q8 = bias_w[wave];
            RCoder& k_cod = (wave == 0) ? k_cod_ev : k_cod_od;

            for (size_t b = (size_t)wave; b < R; b += 2) {
                const SensorRingHeader& rh = hdr.rings[b];
                int32_t cos_off, sin_off;
                CordicQ30::sincos_q32(rh.off_q32, cos_off, sin_off);
                int32_t off_slots = (int32_t)((((uint64_t)rh.off_q32 * (uint64_t)NT) + (1ULL << 31)) >> 32);

                // Neighboring reference rings already 100% decoded!
                bool has_rU = false, has_rU2 = false, has_rD = false;
                size_t ei_U = 0, ei_U2 = 0, ei_D = 0;
                int32_t cos_U = 1073741824, sin_U = 0;
                int32_t cos_U2 = 1073741824, sin_U2 = 0;
                int32_t cos_D = 1073741824, sin_D = 0;
                int64_t alpha_q10 = 512;

                if (wave == 0) {
                    if (b >= 2) { has_rU = true; ei_U = (b - 2) / 2; cos_U = hdr.rings[b-2].cos_t_q30; sin_U = hdr.rings[b-2].sin_t_q30; }
                    if (b >= 4) { has_rU2 = true; ei_U2 = (b - 4) / 2; cos_U2 = hdr.rings[b-4].cos_t_q30; sin_U2 = hdr.rings[b-4].sin_t_q30; }
                } else {
                    // ODD ring b: ring b-1 (even) is ALWAYS available, ring b+1 (even) available if b+1 < R!
                    has_rU = true; ei_U = (b - 1) / 2; cos_U = hdr.rings[b-1].cos_t_q30; sin_U = hdr.rings[b-1].sin_t_q30;
                    if (b + 1 < R) {
                        has_rD = true; ei_D = (b + 1) / 2; cos_D = hdr.rings[b+1].cos_t_q30; sin_D = hdr.rings[b+1].sin_t_q30;
                        int64_t tu = (int64_t)(((__int128)sin_U << 20) / std::max<int32_t>(1, cos_U));
                        int64_t tb = (int64_t)(((__int128)rh.sin_t_q30 << 20) / std::max<int32_t>(1, rh.cos_t_q30));
                        int64_t td = (int64_t)(((__int128)sin_D << 20) / std::max<int32_t>(1, cos_D));
                        if (std::abs(td - tu) > 100) {
                            alpha_q10 = std::clamp<int64_t>(((__int128)(tb - tu) << 10) / (td - tu), 102, 922);
                        }
                    }
                    if (b >= 3) { has_rU2 = true; ei_U2 = (b - 3) / 2; cos_U2 = hdr.rings[b-3].cos_t_q30; sin_U2 = hdr.rings[b-3].sin_t_q30; }
                }

                int32_t cur_m = rh.m0;
                int32_t cur_k = rh.k0;
                int32_t prev_k = rh.k0;
                int32_t prev_dm = 2;
                int32_t dk_h[3] = {0, 0, 0};
                int32_t dstack[4] = { rh.k0, -1, -1, -1 };
                int prev_used_alt = 0;

                int run_twos = 0, last_gap_cls = 1, prev_dm_cls = 0;
                int32_t prev_ws = 0;
                int lk = 4, sk_h = 0;

                int64_t prev_wall_err = 0, prev_gnd_err = 0, prev_inv_err = 0;
                bool prev_has_wall = false, prev_has_gnd = false, prev_has_inv = false;
                int64_t loc_ema[NEXP];
                for (int e = 0; e < NEXP; ++e) loc_ema[e] = 1600;
                if (wave == 1) { loc_ema[12] = 1300; loc_ema[13] = 1350; loc_ema[14] = 1350; }

                size_t pos = rs[b];
                for (uint32_t idx = 0; idx < rh.len; ++idx, ++pos) {
                    int64_t dm_abs = 2;
                    if (idx > 0) {
                        if constexpr (IS_ENC) {
                            size_t b0 = rc.bytes_written();
                            int64_t dm_val = (int64_t)(m_in[pos] - cur_m) * (int64_t)hdr.dir;
                            dm_abs = az_cod.template code<Coder, true>(rc, dm_val, run_twos, prev_dm_cls, last_gap_cls);
                            bytes_az += rc.bytes_written() - b0;
                        } else {
                            dm_abs = az_cod.template code<Coder, false>(rc, 0, run_twos, prev_dm_cls, last_gap_cls);
                        }
                        cur_m += (int32_t)(dm_abs * hdr.dir);
                        if (dm_abs == 2) { if (run_twos < 15) ++run_twos; prev_dm_cls = 0; }
                        else if (dm_abs == 1) {
                            last_gap_cls = (run_twos <= 5) ? 0 : (run_twos == 6 ? 1 : (run_twos == 7 ? 2 : 3));
                            run_twos = 0; prev_dm_cls = 1;
                        } else if (dm_abs == 3 || dm_abs == 4) { run_twos = 0; prev_dm_cls = 2; }
                        else { run_twos = 0; prev_dm_cls = 3; }
                    }

                    int32_t m_slot = cur_m % (int32_t)NT;
                    if (m_slot < 0) m_slot += (int32_t)NT;
                    int64_t cm = cos_tab[(size_t)m_slot], sm = sin_tab[(size_t)m_slot];
                    int64_t cphi = (int64_t)(((__int128)cm * cos_off - (__int128)sm * sin_off) >> 30);
                    int64_t sphi = (int64_t)(((__int128)sm * cos_off + (__int128)cm * sin_off) >> 30);

                    int32_t ws = (cur_m + off_slots) % (int32_t)NT;
                    if (ws < 0) ws += (int32_t)NT;

                    int32_t cur_dk_abs = 0;
                    uint8_t cur_coplan_q = 8;

                    if (idx > 0) {
                        int64_t dk1 = (int64_t)cur_k - (int64_t)prev_k;
                        int64_t p_left = (int64_t)cur_k;
                        int64_t p_damp = (int64_t)cur_k + (dk1 >> 1);
                        int64_t p_med  = (idx >= 3) ? ((int64_t)cur_k + sl_med3(dk_h[0], dk_h[1], dk_h[2])) : p_damp;
                        int64_t p_smL2 = (idx >= 2 && std::abs(dk1) < 30) ? ((2LL * cur_k + prev_k + 1) / 3) : p_left;

                        int64_t p_invr = p_damp;
                        if (idx >= 2 && dm_abs >= 1 && dm_abs <= 16 && prev_dm >= 1 && prev_dm <= 16) {
                            int64_t R1 = (int64_t)cur_k * QR + rh.d0_b_q16;
                            int64_t R2 = (int64_t)prev_k * QR + rh.d0_b_q16;
                            if (R1 > (500LL << 16) && R2 > (500LL << 16)) {
                                __int128 num = (__int128)R1 * R2 * prev_dm;
                                __int128 den = (__int128)R2 * prev_dm + (__int128)dm_abs * (R2 - R1);
                                if (den > (num / (150000LL << 16)) && den > 0) {
                                    p_invr = ((int64_t)(num / den) - rh.d0_b_q16 + (QR >> 1)) / QR;
                                }
                            }
                        }

                        int64_t p_wall = p_left, p_gnd = p_left, p_2ring = p_left, p_2d = p_left;
                        int64_t p_wall_d = p_left, p_gnd_d = p_left, p_inv_d = p_left;
                        int64_t p_chk_inv = p_left, p_chk_wmid = p_left, p_dn_w = p_left, p_dn_g = p_left;
                        bool has_up = false, has_gnd = false, has_2r = false;
                        bool has_dn = false, has_dn_g = false, has_chk = false;
                        int64_t up_jump = 0, up_rough = 0, ud_dis = 0;
                        int grad_sgn2d = (dk1 < 0) ? 1 : 0;

                        int64_t r_up_sm = -1, z_up_sm = 0;
                        if (has_rU) {
                            int64_t r_up = -1, z_up = 0;
                            if (lookup_rz(even_R[ei_U], even_Z[ei_U], ws, r_up, z_up)) {
                                has_up = true;
                                int64_t r_ul = -1, z_ul = 0, r_ur = -1, z_ur = 0;
                                bool has_ul = lookup_rz(even_R[ei_U], even_Z[ei_U], prev_ws, r_ul, z_ul);
                                int32_t ws_r = wrap_ws(ws + 2 * hdr.dir);
                                bool has_ur = lookup_rz(even_R[ei_U], even_Z[ei_U], ws_r, r_ur, z_ur);
                                r_up_sm = r_up; z_up_sm = z_up;
                                if (has_ul && has_ur) {
                                    int64_t d1 = std::abs(r_up - r_ul), d2 = std::abs(r_ur - r_up);
                                    up_jump = d1 / QR; up_rough = (d1 + d2) / (2 * QR);
                                    if (d1 < (120LL << 16) && d2 < (120LL << 16)) {
                                        r_up_sm = (r_ul + 2 * r_up + r_ur + 2) >> 2;
                                        z_up_sm = (z_ul + 2 * z_up + z_ur + 2) >> 2;
                                    }
                                    grad_sgn2d |= ((r_ur < r_up ? 1 : 0) << 1);
                                } else if (has_ul) {
                                    up_jump = std::abs(r_up - r_ul) / QR; up_rough = up_jump;
                                }
                                if (rh.cos_t_q30 > 100000) {
                                    int64_t Rw = (int64_t)(((__int128)r_up_sm * cos_U) / rh.cos_t_q30);
                                    p_wall = (Rw - rh.d0_b_q16 + (QR >> 1)) / QR;
                                    p_wall_d = prev_has_wall ? (p_wall + prev_wall_err) : p_wall;
                                }
                                int64_t dz_g = z_up_sm - (int64_t)rh.c_b_q16;
                                if (std::abs(rh.sin_t_q30) > 16000000 && ((dz_g > 0) == (rh.sin_t_q30 > 0))) {
                                    int64_t Rg = (int64_t)(((__int128)dz_g << 30) / rh.sin_t_q30);
                                    if (Rg > (500LL << 16) && Rg < (150000LL << 16)) {
                                        p_gnd = (Rg - rh.d0_b_q16 + (QR >> 1)) / QR;
                                        p_gnd_d = prev_has_gnd ? (p_gnd + prev_gnd_err) : p_gnd;
                                        has_gnd = true;
                                    }
                                }
                                if (has_ul) p_2d = p_left + (r_up - r_ul) / QR;
                                if (has_rU2) {
                                    int64_t r_u2 = -1, z_u2 = 0;
                                    if (lookup_rz(even_R[ei_U2], even_Z[ei_U2], ws, r_u2, z_u2)) {
                                        int64_t t0 = (int64_t)(((__int128)sin_U2 << 20) / std::max<int32_t>(1, cos_U2));
                                        int64_t t1 = (int64_t)(((__int128)sin_U  << 20) / std::max<int32_t>(1, cos_U));
                                        int64_t t2 = (int64_t)(((__int128)rh.sin_t_q30 << 20) / std::max<int32_t>(1, rh.cos_t_q30));
                                        int64_t dt1 = t1 - t0, dt2 = t2 - t1;
                                        if (std::abs(dt1) > 100 && dt1 * dt2 > 0) {
                                            int64_t w_q10 = (int64_t)(((__int128)dt2 << 10) / dt1);
                                            if (w_q10 > 200 && w_q10 < 4096) {
                                                __int128 num = (__int128)r_up_sm * r_u2 * 1024;
                                                __int128 den = (__int128)r_u2 * 1024 + (__int128)w_q10 * (r_u2 - r_up_sm);
                                                if (den > (num / (150000LL << 16)) && den > 0) {
                                                    p_2ring = ((int64_t)(num / den) - rh.d0_b_q16 + (QR >> 1)) / QR;
                                                    has_2r = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // WAVE 2 (ODD RINGS): LOWER RING (b+1) + EXACT BIDIRECTIONAL INTERPOLATION!
                        if (has_rD) {
                            int64_t r_dn = -1, z_dn = 0;
                            if (lookup_rz(even_R[ei_D], even_Z[ei_D], ws, r_dn, z_dn)) {
                                has_dn = true;
                                int64_t r_dl = -1, z_dl = 0, r_dr = -1, z_dr = 0;
                                bool has_dl = lookup_rz(even_R[ei_D], even_Z[ei_D], prev_ws, r_dl, z_dl);
                                int32_t ws_r = wrap_ws(ws + 2 * hdr.dir);
                                bool has_dr = lookup_rz(even_R[ei_D], even_Z[ei_D], ws_r, r_dr, z_dr);
                                int64_t r_dn_sm = r_dn, z_dn_sm = z_dn;
                                if (has_dl && has_dr) {
                                    int64_t d1 = std::abs(r_dn - r_dl), d2 = std::abs(r_dr - r_dn);
                                    if (d1 < (120LL << 16) && d2 < (120LL << 16)) {
                                        r_dn_sm = (r_dl + 2 * r_dn + r_dr + 2) >> 2;
                                        z_dn_sm = (z_dl + 2 * z_dn + z_dr + 2) >> 2;
                                    }
                                    up_rough = std::min(up_rough, (d1 + d2) / (2 * QR));
                                }
                                if (rh.cos_t_q30 > 100000) {
                                    int64_t Rwd = (int64_t)(((__int128)r_dn_sm * cos_D) / rh.cos_t_q30);
                                    p_dn_w = (Rwd - rh.d0_b_q16 + (QR >> 1)) / QR;
                                }
                                int64_t dz_gd = z_dn_sm - (int64_t)rh.c_b_q16;
                                if (std::abs(rh.sin_t_q30) > 16000000 && ((dz_gd > 0) == (rh.sin_t_q30 > 0))) {
                                    int64_t Rgd = (int64_t)(((__int128)dz_gd << 30) / rh.sin_t_q30);
                                    if (Rgd > (500LL << 16) && Rgd < (150000LL << 16)) {
                                        p_dn_g = (Rgd - rh.d0_b_q16 + (QR >> 1)) / QR;
                                        has_dn_g = true;
                                    }
                                }
                                if (has_up && r_up_sm > 0 && r_dn_sm > 0) {
                                    // Exact pure-integer projective bidirectional interpolation:
                                    //   R_interp = (1024 * r_up * r_dn) / ((1024 - alpha)*r_dn + alpha*r_up)
                                    __int128 num = (__int128)1024 * r_up_sm * r_dn_sm;
                                    __int128 den = (__int128)(1024 - alpha_q10) * r_dn_sm + (__int128)alpha_q10 * r_up_sm;
                                    if (den > 0) {
                                        int64_t Rint = (int64_t)(num / den);
                                        p_chk_inv = (Rint - rh.d0_b_q16 + (QR >> 1)) / QR;
                                        p_inv_d = prev_has_inv ? (p_chk_inv + prev_inv_err) : p_chk_inv;
                                        p_chk_wmid = ((1024 - alpha_q10) * p_wall + alpha_q10 * p_dn_w + 512) >> 10;
                                        has_chk = true;
                                        ud_dis = std::abs(p_wall - p_dn_w);
                                    }
                                }
                            }
                        }

                        // 16 experts unified across Wave 1 & Wave 2:
                        // 0:Left, 1:Damp, 2:Med3, 3:InvR,
                        // 4:WallU, 5:GndU, 6:2Ring, 7:2D,
                        // 8:WallUD, 9:GndUD, 10:SmL2, 11:DnWall,
                        // 12:ChkInvR, 13:ChkInvRD, 14:ChkWMid / DnGnd, 15:HarmonicBlend
                        int64_t cands[NEXP] = {
                            p_left, p_damp, p_med, p_invr,
                            p_wall, p_gnd, p_2ring, p_2d,
                            p_wall_d, p_gnd_d, p_smL2, p_dn_w,
                            p_chk_inv, p_inv_d, (has_chk && ud_dis < 200) ? p_chk_wmid : p_dn_g,
                            p_left
                        };
                        bool avail[NEXP] = {
                            true, true, true, true,
                            has_up, has_gnd, has_2r, has_up,
                            has_up && prev_has_wall, has_gnd && prev_has_gnd, (idx >= 2 && std::abs(dk1) < 30), has_dn,
                            has_chk, has_chk && prev_has_inv, (has_chk && ud_dis < 200) || has_dn_g,
                            true
                        };

                        int reg = 0;
                        if (dm_abs > 2) reg = 1;
                        else if (up_jump > 35) reg = 2;
                        else if (std::abs(dk1) > 35) reg = 3;

                        int64_t sc[NEXP];
                        int64_t min_sc = (1LL << 60);
                        int best = 0;
                        for (int e = 0; e < 15; ++e) {
                            if (!avail[e]) { sc[e] = (1LL << 58); continue; }
                            sc[e] = (reg == 0) ? (ema[0][e] + loc_ema[e]) : ema[reg][e];
                            if (sc[e] < min_sc) { min_sc = sc[e]; best = e; }
                        }
                        int64_t p_best0 = cands[best];
                        __int128 wsum = 0, psum = 0;
                        for (int e = 0; e < 15; ++e) {
                            if (!avail[e]) continue;
                            int64_t dsc = sc[e] - min_sc;
                            if (dsc > 480) continue;
                            if (std::abs(cands[e] - p_best0) > 80) continue;
                            int64_t w = 65536LL / (dsc + 80LL);
                            wsum += w;
                            psum += (__int128)w * cands[e];
                        }
                        cands[15] = (wsum > 0) ? (int64_t)((psum + (wsum >> 1)) / wsum) : p_best0;
                        sc[15] = (reg == 0) ? (ema[0][15] + loc_ema[15]) : ema[reg][15];
                        if (sc[15] < min_sc) { best = 15; }

                        int64_t pk = cands[best];
                        int bctx = ((reg & 3) << 4) | ((dk1 < 0 ? 1 : 0) << 3)
                                 | ((best >= 12 ? 3 : (best >= 8 ? 2 : (best >= 4 ? 1 : 0))) << 1)
                                 | (b >= (R >> 1) ? 1 : 0);
                        int64_t bias_corr = bias_q8[bctx] >> 8;
                        if (bias_corr > 4) bias_corr = 4; else if (bias_corr < -4) bias_corr = -4;
                        int64_t pk_adj = pk + bias_corr;

                        int64_t ref_3d = has_chk ? p_chk_inv : (has_up ? p_wall_d : p_damp);
                        int64_t dis = std::abs(p_left - ref_3d);
                        int64_t energy = has_up ? std::max(std::abs(dk1), up_rough) : std::abs(dk1);
                        cur_coplan_q = (uint8_t)std::min(15, sl_ilog2_abs(has_chk ? ud_dis : dis));

                        // Edge-Gated Pre-Octave 4-Layer Palette (includes BOTH Upper & Lower rings on Wave 2!)
                        int used_alt = 0;
                        int64_t pred_final = pk_adj;
                        bool edge_zone = (reg != 0 || dis > 40 || up_jump > 35 || ud_dis > 40 || prev_used_alt);
                        if (!FAST && edge_zone) {
                            int64_t alt_k[3];
                            int n_alt = 0;
                            auto try_add_alt = [&](int64_t cand) {
                                if (n_alt >= 3 || cand <= 0) return;
                                if (std::abs(cand - pk_adj) <= 44) return;
                                for (int a = 0; a < n_alt; ++a)
                                    if (std::abs(cand - alt_k[a]) <= 44) return;
                                alt_k[n_alt++] = cand;
                            };
                            if (has_dn) try_add_alt(p_dn_w);
                            if (has_dn_g) try_add_alt(p_dn_g);
                            if (has_up) try_add_alt(p_wall);
                            if (has_rU && rh.cos_t_q30 > 100000) {
                                static constexpr int DWS[11] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5};
                                for (int di = 0; di < 11 && n_alt < 2; ++di) {
                                    int32_t s2w = wrap_ws(ws + DWS[di] * hdr.dir);
                                    if (even_R[ei_U][(size_t)s2w] > 0) {
                                        int64_t pw = ((int64_t)(((__int128)even_R[ei_U][(size_t)s2w] * cos_U) / rh.cos_t_q30) - rh.d0_b_q16 + (QR >> 1)) / QR;
                                        try_add_alt(pw);
                                    }
                                    if (has_rD && n_alt < 2 && even_R[ei_D][(size_t)s2w] > 0) {
                                        int64_t pd = ((int64_t)(((__int128)even_R[ei_D][(size_t)s2w] * cos_D) / rh.cos_t_q30) - rh.d0_b_q16 + (QR >> 1)) / QR;
                                        try_add_alt(pd);
                                    }
                                }
                            }
                            for (int s = 1; s < 4 && n_alt < 3; ++s) {
                                if (dstack[s] > 0) try_add_alt((int64_t)dstack[s]);
                            }
                            if (n_alt > 0) {
                                int lctx = ((dm_abs > 2 ? 1 : 0) << 4)
                                         | ((up_jump > 35 ? 1 : 0) << 3)
                                         | ((prev_used_alt ? 1 : 0) << 2)
                                         | ((std::abs(dk1) > 35 ? 1 : 0) << 1)
                                         | (wave & 1);
                                uint32_t p_alt = m_use_alt[lctx].prob12();
                                if constexpr (IS_ENC) {
                                    size_t b0 = rc.bytes_written();
                                    int64_t kt = (int64_t)k_in[pos];
                                    int64_t best_cost = p_bits_q8(PONE - p_alt) + sl_bit_cost_q8(kt - pk_adj);
                                    int best_a = -1;
                                    int64_t alt_base_cost = p_bits_q8(p_alt);
                                    uint32_t ps0 = m_alt_sel0[lctx & 7].prob12();
                                    uint32_t ps1 = m_alt_sel1[lctx & 7].prob12();
                                    for (int a = 0; a < n_alt; ++a) {
                                        int64_t icost = 0;
                                        if (n_alt == 2) icost = p_bits_q8(a == 0 ? (PONE - ps0) : ps0);
                                        else if (n_alt == 3) {
                                            if (a == 0) icost = p_bits_q8(PONE - ps0);
                                            else icost = p_bits_q8(ps0) + p_bits_q8(a == 1 ? (PONE - ps1) : ps1);
                                        }
                                        int64_t c = alt_base_cost + icost + sl_bit_cost_q8(kt - alt_k[a]) + 90;
                                        if (c < best_cost) { best_cost = c; best_a = a; }
                                    }
                                    used_alt = (best_a >= 0) ? 1 : 0;
                                    rc.enc_bit(p_alt, used_alt);
                                    m_use_alt[lctx].update(used_alt, 6);
                                    if (used_alt) {
                                        if (n_alt >= 2) {
                                            int b0s = (best_a > 0) ? 1 : 0;
                                            rc.enc_bit(ps0, b0s);
                                            m_alt_sel0[lctx & 7].update(b0s, 6);
                                            if (b0s && n_alt == 3) {
                                                int b1s = (best_a == 2) ? 1 : 0;
                                                rc.enc_bit(ps1, b1s);
                                                m_alt_sel1[lctx & 7].update(b1s, 6);
                                            }
                                        }
                                        pred_final = alt_k[best_a];
                                    }
                                    bytes_rng += rc.bytes_written() - b0;
                                } else {
                                    used_alt = rc.dec_bit(p_alt);
                                    m_use_alt[lctx].update(used_alt, 6);
                                    if (used_alt) {
                                        int sel = 0;
                                        if (n_alt >= 2) {
                                            int b0s = rc.dec_bit(m_alt_sel0[lctx & 7].prob12());
                                            m_alt_sel0[lctx & 7].update(b0s, 6);
                                            if (b0s) {
                                                sel = 1;
                                                if (n_alt == 3) {
                                                    int b1s = rc.dec_bit(m_alt_sel1[lctx & 7].prob12());
                                                    m_alt_sel1[lctx & 7].update(b1s, 6);
                                                    if (b1s) sel = 2;
                                                }
                                            }
                                        }
                                        pred_final = alt_k[sel];
                                    }
                                }
                            }
                        }

                        int m0 = std::min(15, lk);
                        int m1 = used_alt ? 15 : (int)cur_coplan_q;
                        int m2 = (reg << 2) | std::min(3, sl_ilog2_abs(dis) >> 1);
                        int m3 = std::min(15, sl_ilog2_abs(energy));
                        int s0 = (sk_h & 15);
                        int s1 = ((grad_sgn2d & 3) << 2) | ((p_left < ref_3d ? 1 : 0) << 1) | (bias_q8[bctx] < 0 ? 1 : 0);
                        int s2 = (reg << 2) | ((used_alt ? 0 : (best >= 12 ? 3 : (best >= 4 ? 2 : 1))) & 3);
                        int s3 = std::min(15, lk);
                        (void)m1; (void)s1; (void)s2; (void)s3;

                        int64_t ek = 0;
                        if constexpr (IS_ENC) {
                            size_t b0 = rc.bytes_written();
                            if constexpr (FAST) ek = k_cod.template code_residual<Coder, true>(rc, (int64_t)k_in[pos] - pred_final, m0, s0, m2, m3);
                            else ek = k_cod.template code_residual_sep<Coder, true>(rc, (int64_t)k_in[pos] - pred_final, m0, m1, m2, m3, s0, s1, s2, s3);
                            bytes_rng += rc.bytes_written() - b0;
                        } else {
                            if constexpr (FAST) ek = k_cod.template code_residual<Coder, false>(rc, 0, m0, s0, m2, m3);
                            else ek = k_cod.template code_residual_sep<Coder, false>(rc, 0, m0, m1, m2, m3, s0, s1, s2, s3);
                        }
                        int32_t new_k = IS_ENC ? k_in[pos] : (int32_t)(pred_final + ek);

                        if (!used_alt) {
                            int64_t raw_err = std::clamp<int64_t>((int64_t)new_k - pk, -16, 16);
                            bias_q8[bctx] = (bias_q8[bctx] * 31 + (raw_err << 8)) >> 5;
                        }
                        for (int e = 0; e < NEXP; ++e) {
                            if (!avail[e]) continue;
                            int64_t bc = sl_bit_cost_q8((int64_t)new_k - cands[e]);
                            ema[reg][e] = (ema[reg][e] * 31 + bc) >> 5;
                            loc_ema[e]  = (loc_ema[e] * 7 + bc) >> 3;
                        }
                        if (has_up) {
                            int64_t we = (int64_t)new_k - p_wall;
                            prev_wall_err = (std::abs(we) < 250) ? ((prev_has_wall ? (prev_wall_err + we) >> 1 : we)) : 0;
                            prev_has_wall = (std::abs(we) < 250);
                        } else prev_has_wall = false;
                        if (has_gnd) {
                            int64_t ge = (int64_t)new_k - p_gnd;
                            prev_gnd_err = (std::abs(ge) < 250) ? ((prev_has_gnd ? (prev_gnd_err + ge) >> 1 : ge)) : 0;
                            prev_has_gnd = (std::abs(ge) < 250);
                        } else prev_has_gnd = false;
                        if (has_chk) {
                            int64_t ie = (int64_t)new_k - p_chk_inv;
                            prev_inv_err = (std::abs(ie) < 250) ? ((prev_has_inv ? (prev_inv_err + ie) >> 1 : ie)) : 0;
                            prev_has_inv = (std::abs(ie) < 250);
                        } else prev_has_inv = false;

                        int match = -1;
                        for (int s = 0; s < 4; ++s) if (dstack[s] > 0 && std::abs(new_k - dstack[s]) < 55) { match = s; break; }
                        if (match == 0) dstack[0] = new_k;
                        else if (match > 0) { for (int s = match; s > 0; --s) dstack[s] = dstack[s - 1]; dstack[0] = new_k; }
                        else { for (int s = 3; s > 0; --s) dstack[s] = dstack[s - 1]; dstack[0] = new_k; }
                        prev_used_alt = used_alt;

                        int64_t nd = (int64_t)new_k - (int64_t)cur_k;
                        cur_dk_abs = (int32_t)std::min<int64_t>(100000, std::abs(nd));
                        dk_h[idx % 3] = (int32_t)nd;
                        prev_k = cur_k; cur_k = new_k;
                        prev_dm = (int32_t)dm_abs;
                        lk = (lk * 3 + sl_ilog2_abs(ek)) >> 2;
                        sk_h = ((sk_h << 1) | (ek < 0 ? 1 : 0)) & 15;
                    }

                    int64_t Xh, Yh, Zh;
                    int fbx, fby, fbz;
                    SensorLatticeCodec::forward_project_int(rh, NT, QR, cos_tab, sin_tab, cos_off, sin_off,
                                                            cur_m, cur_k, Xh, Yh, Zh, fbx, fby, fbz);
                    int64_t ex = 0, ey = 0, ez = 0;
                    if constexpr (IS_ENC) {
                        size_t bs0 = rc.bytes_written();
                        ex = snap_x.template code<Coder, true>(rc, Xin[pos] - Xh, fbx, 0);
                        int dr_sgn = (ex == 0) ? 0 : (((ex > 0) == (cphi >= 0)) ? 1 : -1);
                        int hy = (dr_sgn == 0) ? 0 : (((dr_sgn > 0) == (sphi >= 0)) ? 1 : 2);
                        ey = snap_y.template code<Coder, true>(rc, Yin[pos] - Yh, fby, hy);
                        int dr_s2 = (ey != 0) ? (((ey > 0) == (sphi >= 0)) ? 1 : -1) : dr_sgn;
                        int hz = (dr_s2 == 0) ? 0 : (((dr_s2 > 0) == (rh.sin_t_q30 >= 0)) ? 1 : 2);
                        ez = snap_z.template code<Coder, true>(rc, Zin[pos] - Zh, fbz, hz);
                        bytes_snap += rc.bytes_written() - bs0;
                    } else {
                        ex = snap_x.template code<Coder, false>(rc, 0, fbx, 0);
                        int dr_sgn = (ex == 0) ? 0 : (((ex > 0) == (cphi >= 0)) ? 1 : -1);
                        int hy = (dr_sgn == 0) ? 0 : (((dr_sgn > 0) == (sphi >= 0)) ? 1 : 2);
                        ey = snap_y.template code<Coder, false>(rc, 0, fby, hy);
                        int dr_s2 = (ey != 0) ? (((ey > 0) == (sphi >= 0)) ? 1 : -1) : dr_sgn;
                        int hz = (dr_s2 == 0) ? 0 : (((dr_s2 > 0) == (rh.sin_t_q30 >= 0)) ? 1 : 2);
                        ez = snap_z.template code<Coder, false>(rc, 0, fbz, hz);
                        Xout[pos] = Xh + ex; Yout[pos] = Yh + ey; Zout[pos] = Zh + ez;
                    }

                    int64_t R_q16 = (int64_t)cur_k * QR + rh.d0_b_q16;
                    int64_t Z_q16 = (int64_t)(((__int128)R_q16 * rh.sin_t_q30) >> 30) + rh.c_b_q16;
                    if (wave == 0) {
                        even_R[b / 2][(size_t)ws] = R_q16;
                        even_Z[b / 2][(size_t)ws] = Z_q16;
                    }
                    prev_ws = ws;

                    if (out_grid) {
                        int32_t ws_par = wrap_ws(ws + calc_dpar(rh.h_b_q16, rh.cos_t_q30, R_q16));
                        out_grid->ring_id[pos]  = (uint16_t)b;
                        out_grid->wslot[pos]    = (uint16_t)ws_par;
                        out_grid->range_k[pos]  = cur_k;
                        out_grid->dk_abs[pos]   = cur_dk_abs;
                        out_grid->coplan_q[pos] = cur_coplan_q;
                    }
                }
            }
        }

        if constexpr (IS_ENC) {
            if (stats && total_n > 0) {
                stats->az_bpp    = (double)bytes_az   * 8.0 / (double)total_n;
                stats->range_bpp = (double)bytes_rng  * 8.0 / (double)total_n;
                stats->snap_bpp  = (double)bytes_snap * 8.0 / (double)total_n;
            }
        }
    }

    template <bool FAST = false>
    static bool encode(
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        std::vector<uint8_t>& out,
        SensorGridMap* out_grid = nullptr,
        SensorLatticeStats* stats = nullptr)
    {
        SensorLatticeHeader hdr;
        std::vector<int32_t> mv, kv;
        double snap_l1 = 0;
        if (!SensorLatticeCodec::calibrate(X, Y, Z, n, hdr, mv, kv, snap_l1)) return false;

        out.clear();
        out.push_back((uint8_t)(FAST ? 4u : 3u)); // v3/v4 = Checkerboard 2-Wave!
        out.push_back((uint8_t)(hdr.dir > 0 ? 1u : 0u));
        sl_write_u32(out, hdr.n_ticks);
        sl_write_u32(out, (uint32_t)hdr.q_r_q16);
        sl_write_u32(out, (uint32_t)hdr.rings.size());
        int32_t p_cos = 1073741824, p_sin = 0, p_cb = 0, p_m0 = 0, p_k0 = 0;
        for (const auto& rh : hdr.rings) {
            sl_write_var_s64(out, (int64_t)rh.len);
            sl_write_var_s64(out, (int64_t)rh.cos_t_q30 - p_cos); p_cos = rh.cos_t_q30;
            sl_write_var_s64(out, (int64_t)rh.sin_t_q30 - p_sin); p_sin = rh.sin_t_q30;
            sl_write_var_s64(out, (int64_t)rh.c_b_q16   - p_cb);  p_cb  = rh.c_b_q16;
            sl_write_var_s64(out, (int64_t)rh.h_b_q16);
            sl_write_var_s64(out, (int64_t)rh.d0_b_q16);
            sl_write_u32(out, rh.off_q32);
            sl_write_var_s64(out, (int64_t)rh.m0 - p_m0); p_m0 = rh.m0;
            sl_write_var_s64(out, (int64_t)rh.k0 - p_k0); p_k0 = rh.k0;
        }
        size_t hdr_bytes = out.size();

        RangeEnc rc;
        run_coded_body<RangeEnc, true, FAST>(rc, hdr, X, Y, Z, mv.data(), kv.data(), nullptr, nullptr, nullptr, out_grid, stats);
        auto body = rc.finish();
        out.insert(out.end(), body.begin(), body.end());
        if (stats && n > 0) {
            stats->hdr_bpp = (double)hdr_bytes * 8.0 / (double)n;
            stats->snap_l1 = snap_l1;
        }
        return true;
    }

    static void decode(
        const uint8_t* data, size_t len, size_t n,
        std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout,
        SensorGridMap* out_grid = nullptr)
    {
        Xout.resize(n); Yout.resize(n); Zout.resize(n);
        if (n == 0) return;
        size_t pos = 0;
        uint8_t ver = data[pos++];
        bool fast_mode = (ver == 4u);
        SensorLatticeHeader hdr;
        hdr.dir = (data[pos++] != 0) ? 1 : -1;
        hdr.n_ticks = sl_read_u32(data, pos);
        hdr.q_r_q16 = (int32_t)sl_read_u32(data, pos);
        uint32_t R = sl_read_u32(data, pos);
        hdr.rings.resize(R);
        int32_t p_cos = 1073741824, p_sin = 0, p_cb = 0, p_m0 = 0, p_k0 = 0;
        for (uint32_t b = 0; b < R; ++b) {
            auto& rh = hdr.rings[b];
            rh.len       = (uint32_t)sl_read_var_s64(data, pos);
            rh.cos_t_q30 = p_cos + (int32_t)sl_read_var_s64(data, pos); p_cos = rh.cos_t_q30;
            rh.sin_t_q30 = p_sin + (int32_t)sl_read_var_s64(data, pos); p_sin = rh.sin_t_q30;
            rh.c_b_q16   = p_cb  + (int32_t)sl_read_var_s64(data, pos); p_cb  = rh.c_b_q16;
            rh.h_b_q16   = (int32_t)sl_read_var_s64(data, pos);
            rh.d0_b_q16  = (int32_t)sl_read_var_s64(data, pos);
            rh.off_q32   = sl_read_u32(data, pos);
            rh.m0        = p_m0 + (int32_t)sl_read_var_s64(data, pos); p_m0 = rh.m0;
            rh.k0        = p_k0 + (int32_t)sl_read_var_s64(data, pos); p_k0 = rh.k0;
        }
        RangeDec rc(data + pos, len - pos);
        if (fast_mode) run_coded_body<RangeDec, false, true>(rc, hdr, nullptr, nullptr, nullptr, nullptr, nullptr, Xout.data(), Yout.data(), Zout.data(), out_grid, nullptr);
        else           run_coded_body<RangeDec, false, false>(rc, hdr, nullptr, nullptr, nullptr, nullptr, nullptr, Xout.data(), Yout.data(), Zout.data(), out_grid, nullptr);
    }
};




// Checkerboard Bidirectional 2D Sensor-Grid Intensity Codec:
// Wave 0: Even rings (0, 2, 4, ...) -> uses prev even ring (b-2)
// Wave 1: Odd rings  (1, 3, 5, ...) -> brackets EVERY pixel with BOTH b-1 (above) AND b+1 (below)
//   with separate causal online per-ring diode gain calibration for upper & lower neighbor rings!
struct SensorGridAttrCheckerboardCodec {
    template <typename Coder, bool IS_ENC>
    static void process(Coder& rc, const SensorGridMap& gm, int64_t v_lo, int64_t v_hi, bool use_zgate,
                        const int64_t* Vin, int64_t* Vout) {
        const size_t n = gm.ring_id.size();
        const uint32_t NT = gm.n_ticks;
        const size_t R = gm.n_rings;
        // Reconstruct ring offsets directly from gm.ring_id (monotonic 0..R-1)
        std::vector<size_t> rs(R + 1, 0);
        for (size_t i = 0; i < n; ++i) rs[gm.ring_id[i] + 1]++;
        for (size_t b = 0; b < R; ++b) rs[b + 1] += rs[b];

        const size_t n_even = (R + 1) / 2;
        std::vector<std::vector<int64_t>> ev_v(n_even, std::vector<int64_t>(NT, -1));
        std::vector<std::vector<int32_t>> ev_r(n_even, std::vector<int32_t>(NT, -1));
        std::vector<std::vector<uint8_t>> ev_z(n_even, std::vector<uint8_t>(NT, 0));

        BitEst m_z0[16], m_z1[16], m_z2[16], m_z3[16];
        Mix4W  mz_mix;
        Range2DCoder cod_ev, cod_od;

        const int64_t nz_lo = use_zgate ? (v_lo + 1) : v_lo;
        int64_t bias_w[2][32]{};
        int64_t iema_w[2][4][8];
        for (int wv = 0; wv < 2; ++wv)
            for (int g = 0; g < 4; ++g)
                for (int e = 0; e < 8; ++e) iema_w[wv][g][e] = 1200;
        iema_w[1][0][6] = 900; iema_w[1][0][7] = 900; iema_w[1][2][6] = 900;

        auto wrap = [NT](int32_t s) -> int32_t {
            if (s < 0) s += (int32_t)NT;
            else if (s >= (int32_t)NT) s -= (int32_t)NT;
            return s;
        };

        auto find_ring_nb = [&](size_t ei, int32_t ws, int32_t rk, int64_t& ov, int& oz, int64_t& odr) {
            ov = -1; oz = 0; odr = 100000;
            for (int dw : {0, -1, 1, -2, 2}) {
                int32_t s2 = wrap(ws + dw);
                if (ev_r[ei][(size_t)s2] >= 0) {
                    ov = ev_v[ei][(size_t)s2];
                    oz = ev_z[ei][(size_t)s2];
                    odr = std::abs((int64_t)rk - ev_r[ei][(size_t)s2]);
                    return;
                }
            }
        };

        for (int wave = 0; wave < 2; ++wave) {
            auto& cod = (wave == 0) ? cod_ev : cod_od;
            auto& bias_q8 = bias_w[wave];
            auto& iema = iema_w[wave];

            for (size_t b = (size_t)wave; b < R; b += 2) {
                bool has_rU = (wave == 0) ? (b >= 2) : true;
                size_t ei_U = (wave == 0) ? ((b >= 2) ? (b - 2) / 2 : 0) : ((b - 1) / 2);
                bool has_rD = (wave == 1) && (b + 1 < R);
                size_t ei_D = has_rD ? ((b + 1) / 2) : 0;

                int64_t last_nz = std::clamp<int64_t>((nz_lo + v_hi) >> 2, nz_lo, v_hi);
                int64_t last_nz2 = last_nz, last_nz3 = last_nz;
                int prev_is_z = 0, z_run = 0;
                int le = 3, se_h = 0;

                int64_t cu_sum = 0, up_sum = 0, up_cnt = 0;
                int64_t cd_sum = 0, dn_sum = 0, dn_cnt = 0;
                int64_t ring_z_ema = 256;

                for (size_t i = rs[b]; i < rs[b + 1]; ++i) {
                    uint16_t ws = gm.wslot[i];
                    int32_t rk = gm.range_k[i];
                    int32_t dka = gm.dk_abs[i];
                    uint8_t cop = (i < gm.coplan_q.size()) ? gm.coplan_q[i] : 8;

                    int64_t up_v = -1, up_dr = 100000, dn_v = -1, dn_dr = 100000;
                    int up_z = 0, dn_z = 0;
                    if (has_rU) find_ring_nb(ei_U, ws, rk, up_v, up_z, up_dr);
                    if (has_rD) find_ring_nb(ei_D, ws, rk, dn_v, dn_z, dn_dr);

                    int64_t ur_v = -1, ur_dr = 100000;
                    if (has_rU) {
                        for (int dw : {2, 1, 3, -2}) {
                            int32_t s2 = wrap((int32_t)ws + dw);
                            if (ev_v[ei_U][(size_t)s2] >= nz_lo) {
                                ur_v = ev_v[ei_U][(size_t)s2];
                                ur_dr = std::abs((int64_t)rk - ev_r[ei_U][(size_t)s2]);
                                break;
                            }
                        }
                    }

                    if (use_zgate) {
                        int zc0 = (prev_is_z << 3) | ((up_z | dn_z) << 2) | std::min(3, z_run >> 1);
                        int zc1 = std::min(15, (int)(ring_z_ema >> 8));
                        int zc2 = (prev_is_z << 2) | std::min(3, sl_ilog2_abs(dka) >> 2);
                        int zc3 = (last_nz < 16 ? 0 : (last_nz < 32 ? 1 : 2)) | ((cop < 4 ? 0 : 1) << 2) | (((up_v >= nz_lo && up_v < 16) || (dn_v >= nz_lo && dn_v < 16) ? 1 : 0) << 3);
                        const auto& L = lut();
                        int16_t zx[4] = { L.st(m_z0[zc0].prob12()), L.st(m_z1[zc1].prob12()), L.st(m_z2[zc2].prob12()), L.st(m_z3[zc3].prob12()) };
                        uint32_t pz = mz_mix.predict(zx);
                        int is_z = IS_ENC ? (Vin[i] == v_lo ? 1 : 0) : 0;
                        if constexpr (IS_ENC) rc.enc_bit(pz, is_z);
                        else is_z = rc.dec_bit(pz);
                        mz_mix.update(zx, pz, is_z);
                        m_z0[zc0].update(is_z, 6); m_z1[zc1].update(is_z, 6);
                        m_z2[zc2].update(is_z, 6); m_z3[zc3].update(is_z, 6);
                        ring_z_ema = (ring_z_ema * 63 + (is_z ? 4096 : 0)) >> 6;

                        if (is_z) {
                            if constexpr (!IS_ENC) Vout[i] = v_lo;
                            if (wave == 0) { ev_v[b/2][ws] = v_lo; ev_r[b/2][ws] = rk; ev_z[b/2][ws] = 1; }
                            prev_is_z = 1;
                            if (z_run < 15) ++z_run;
                            continue;
                        }
                        prev_is_z = 0; z_run = 0;
                    }

                    int64_t gainU = (up_cnt >= 8 && up_sum > 0) ? std::clamp<int64_t>((cu_sum << 8) / up_sum, 48, 768) : 256;
                    int64_t gainD = (dn_cnt >= 8 && dn_sum > 0) ? std::clamp<int64_t>((cd_sum << 8) / dn_sum, 48, 768) : 256;

                    int64_t up_cal = (up_v >= nz_lo) ? std::clamp<int64_t>((up_v * gainU + 128) >> 8, nz_lo, v_hi) : -1;
                    int64_t ur_cal = (ur_v >= nz_lo) ? std::clamp<int64_t>((ur_v * gainU + 128) >> 8, nz_lo, v_hi) : -1;
                    int64_t dn_cal = (dn_v >= nz_lo) ? std::clamp<int64_t>((dn_v * gainD + 128) >> 8, nz_lo, v_hi) : -1;

                    int64_t up_bl = up_cal;
                    if (up_cal >= nz_lo && ur_cal >= nz_lo && up_dr < 80 && ur_dr < 80) up_bl = (up_cal * 2 + ur_cal + 1) / 3;

                    // Bidirectional vertical bracket!
                    int64_t ud_mid = -1;
                    bool has_ud = false;
                    if (up_bl >= nz_lo && dn_cal >= nz_lo) {
                        // Weight by inverse depth jump (trust whichever ring is on the SAME surface!)
                        if (up_dr < 80 && dn_dr < 80) { ud_mid = (up_bl + dn_cal + 1) >> 1; has_ud = true; }
                        else if (up_dr < dn_dr) { ud_mid = up_bl; has_ud = true; }
                        else { ud_mid = dn_cal; has_ud = true; }
                    } else if (up_bl >= nz_lo) { ud_mid = up_bl; has_ud = true; }
                    else if (dn_cal >= nz_lo) { ud_mid = dn_cal; has_ud = true; }

                    int64_t min_vdr = std::min(up_dr, dn_dr);
                    int edge_cls = 1;
                    if (i > rs[b] && has_ud) {
                        if (dka > 50 && min_vdr < 90) edge_cls = 2;
                        else if (dka < 30 && min_vdr < 90) edge_cls = 0;
                        else if (dka < 30) edge_cls = 1;
                        else edge_cls = 3;
                    }

                    int64_t icands[8] = {
                        last_nz,
                        (last_nz * 2 + last_nz2 + 1) / 3,
                        (last_nz * 4 + last_nz2 * 3 + last_nz3 + 4) >> 3,
                        (up_bl >= nz_lo) ? up_bl : last_nz,
                        (dn_cal >= nz_lo) ? dn_cal : last_nz,
                        has_ud ? ud_mid : last_nz,
                        has_ud ? ((last_nz * 4 + ud_mid * 4 + 4) >> 3) : ((last_nz * 2 + last_nz2 + 1) / 3),
                        has_ud ? ((last_nz * 5 + ud_mid * 3 + 4) >> 3) : ((last_nz * 3 + last_nz2 + 2) >> 2)
                    };
                    bool iav[8] = { true, true, true, (up_bl >= nz_lo), (dn_cal >= nz_lo), has_ud, has_ud, has_ud };

                    int64_t min_is = (1LL << 60); int ibest = 0;
                    for (int e = 0; e < 8; ++e) if (iav[e] && iema[edge_cls][e] < min_is) { min_is = iema[edge_cls][e]; ibest = e; }
                    int64_t wsum = 0, psum = 0;
                    for (int e = 0; e < 8; ++e) {
                        if (!iav[e]) continue;
                        int64_t d = iema[edge_cls][e] - min_is;
                        if (d > 256) continue;
                        int64_t w = 4096 / (d + 64);
                        wsum += w; psum += w * icands[e];
                    }
                    int64_t pred = (wsum > 0) ? ((psum + (wsum >> 1)) / wsum) : icands[ibest];
                    int ibctx = (edge_cls << 3) | (pred < 16 ? 0 : (pred < 26 ? 1 : (pred < 36 ? 2 : 3))) | ((cop < 4 ? 0 : 1) << 2);
                    int64_t bcorr = std::clamp<int64_t>(bias_q8[ibctx] >> 8, -3, 3);
                    pred = std::clamp<int64_t>(pred + bcorr, nz_lo, v_hi);

                    int m0 = std::min(15, le);
                    int m1 = (int)(cop & 15);
                    int m2 = (edge_cls << 2) | std::min(3, sl_ilog2_abs(dka) >> 2);
                    int m3 = has_ud ? std::min(15, sl_ilog2_abs(last_nz - ud_mid)) : std::min(15, sl_ilog2_abs(last_nz - last_nz2));
                    int s0 = (se_h & 15);
                    int s1 = ((last_nz < last_nz2 ? 1 : 0) << 2) | ((has_ud && last_nz < ud_mid ? 1 : 0) << 1) | (pred > 35 ? 1 : 0);
                    int s2 = (edge_cls << 2) | (pred < 15 ? 0 : (pred < 30 ? 1 : (pred < 45 ? 2 : 3)));
                    int s3 = std::min(15, le);

                    int64_t e = cod.template code_bounded_sep<Coder, IS_ENC>(
                        rc, IS_ENC ? (Vin[i] - pred) : 0, pred - nz_lo, v_hi - pred,
                        m0, m1, m2, m3, s0, s1, s2, s3);
                    int64_t v = IS_ENC ? Vin[i] : (pred + e);
                    if constexpr (!IS_ENC) Vout[i] = v;

                    int64_t raw_ie = std::clamp<int64_t>(v - (pred - bcorr), -12, 12);
                    bias_q8[ibctx] = (bias_q8[ibctx] * 31 + (raw_ie << 8)) >> 5;
                    for (int ex = 0; ex < 8; ++ex) if (iav[ex]) {
                        iema[edge_cls][ex] = (iema[edge_cls][ex] * 31 + sl_bit_cost_q8(v - icands[ex])) >> 5;
                    }

                    if (up_v >= nz_lo && v >= nz_lo && up_dr < 80) {
                        cu_sum += v; up_sum += up_v; ++up_cnt;
                        if (up_cnt > 256) { cu_sum >>= 1; up_sum >>= 1; up_cnt >>= 1; }
                    }
                    if (dn_v >= nz_lo && v >= nz_lo && dn_dr < 80) {
                        cd_sum += v; dn_sum += dn_v; ++dn_cnt;
                        if (dn_cnt > 256) { cd_sum >>= 1; dn_sum >>= 1; dn_cnt >>= 1; }
                    }
                    if (wave == 0) { ev_v[b/2][ws] = v; ev_r[b/2][ws] = rk; ev_z[b/2][ws] = 0; }
                    last_nz3 = last_nz2; last_nz2 = last_nz; last_nz = v;
                    le = (le * 3 + sl_ilog2_abs(e)) >> 2;
                    se_h = ((se_h << 1) | (e < 0 ? 1 : 0)) & 15;
                }
            }
        }
    }

    static std::vector<uint8_t> encode(const SensorGridMap& gm, const int64_t* Vin) {
        size_t n = gm.ring_id.size();
        int64_t v_lo = (n > 0) ? Vin[0] : 0, v_hi = v_lo;
        size_t z_cnt = 0;
        for (size_t i = 0; i < n; ++i) { if (Vin[i] < v_lo) v_lo = Vin[i]; if (Vin[i] > v_hi) v_hi = Vin[i]; }
        for (size_t i = 0; i < n; ++i) if (Vin[i] == v_lo) ++z_cnt;
        bool use_zgate = (v_hi > v_lo && z_cnt * 20 >= n);
        std::vector<uint8_t> out;
        out.push_back((uint8_t)(use_zgate ? 1u : 0u));
        sl_write_var_s64(out, v_lo);
        sl_write_var_s64(out, v_hi);
        RangeEnc rc;
        process<RangeEnc, true>(rc, gm, v_lo, v_hi, use_zgate, Vin, nullptr);
        auto body = rc.finish();
        out.insert(out.end(), body.begin(), body.end());
        return out;
    }
    static void decode(const uint8_t* data, size_t len, const SensorGridMap& gm, std::vector<int64_t>& Vout) {
        Vout.resize(gm.ring_id.size());
        if (gm.ring_id.empty()) return;
        size_t pos = 0;
        bool use_zgate = (data[pos++] != 0);
        int64_t v_lo = sl_read_var_s64(data, pos);
        int64_t v_hi = sl_read_var_s64(data, pos);
        RangeDec rc(data + pos, len - pos);
        process<RangeDec, false>(rc, gm, v_lo, v_hi, use_zgate, nullptr, Vout.data());
    }
};




namespace slgpu {

static constexpr uint32_t PROB_BITS = 11;
static constexpr uint32_t PROB_SCALE = 1u << PROB_BITS; // 2048
static constexpr uint32_t RANS_L = 1u << 23;

// Symbol counts per family:
static constexpr int AZ_CTX = 6, AZ_SYM = 8;        // 0:dm=2, 1:dm=1, 2:dm=3, 3:dm=4, 4:dm=5, 5:dm=6, 6:dm=7, 7:ESC
static constexpr int RNG_CTX = 8, RNG_SYM = 60;     // 0:e=0, 1..15:+1..+15, 16..30:-1..-15, 31..44:+oct(4..17), 45..58:-oct(4..17), 59:ESC
static constexpr int SNAP_CTX = 16, SNAP_SYM = 5;   // 0:0, 1:+1, 2:-1, 3:ESC+, 4:ESC-

struct RansTable {
    int n_sym = 0;
    std::vector<uint16_t> freq;   // [n_sym]
    std::vector<uint16_t> cum;    // [n_sym + 1]
    std::vector<uint8_t>  lut;    // [PROB_SCALE] -> sym
};

inline void build_rans_table(const uint32_t* counts, int n_sym, RansTable& out) {
    out.n_sym = n_sym;
    out.freq.assign((size_t)n_sym, 0);
    out.cum.assign((size_t)n_sym + 1, 0);
    uint64_t total = 0;
    int active = 0;
    for (int s = 0; s < n_sym; ++s) { total += counts[s]; if (counts[s] > 0) ++active; }
    if (total == 0) {
        // Uniform fallback
        uint32_t base = PROB_SCALE / (uint32_t)n_sym;
        uint32_t rem = PROB_SCALE - base * (uint32_t)n_sym;
        for (int s = 0; s < n_sym; ++s) out.freq[(size_t)s] = (uint16_t)(base + (s < (int)rem ? 1u : 0u));
    } else {
        uint32_t sum = 0;
        int max_s = 0;
        for (int s = 0; s < n_sym; ++s) {
            if (counts[s] == 0) { out.freq[(size_t)s] = 0; continue; }
            uint32_t f = (uint32_t)(((uint64_t)counts[s] * PROB_SCALE + (total >> 1)) / total);
            if (f == 0) f = 1;
            out.freq[(size_t)s] = (uint16_t)f;
            sum += f;
            if (counts[s] > counts[max_s]) max_s = s;
        }
        // Adjust largest symbol(s) so sum == PROB_SCALE exactly
        while (sum > PROB_SCALE) {
            int best = -1;
            for (int s = 0; s < n_sym; ++s) {
                if (out.freq[(size_t)s] > 1 && (best < 0 || out.freq[(size_t)s] > out.freq[(size_t)best])) best = s;
            }
            out.freq[(size_t)best]--;
            --sum;
        }
        while (sum < PROB_SCALE) {
            out.freq[(size_t)max_s]++;
            ++sum;
        }
    }
    uint16_t c = 0;
    for (int s = 0; s < n_sym; ++s) {
        out.cum[(size_t)s] = c;
        c = (uint16_t)(c + out.freq[(size_t)s]);
    }
    out.cum[(size_t)n_sym] = PROB_SCALE;
    out.lut.resize(PROB_SCALE);
    for (int s = 0; s < n_sym; ++s) {
        for (uint16_t v = out.cum[(size_t)s]; v < out.cum[(size_t)s + 1]; ++v)
            out.lut[v] = (uint8_t)s;
    }
}

inline void build_lut_from_freq(RansTable& t) {
    t.cum.resize((size_t)t.n_sym + 1);
    uint16_t c = 0;
    for (int s = 0; s < t.n_sym; ++s) { t.cum[(size_t)s] = c; c = (uint16_t)(c + t.freq[(size_t)s]); }
    t.cum[(size_t)t.n_sym] = PROB_SCALE;
    t.lut.resize(PROB_SCALE);
    for (int s = 0; s < t.n_sym; ++s) {
        for (uint16_t v = t.cum[(size_t)s]; v < t.cum[(size_t)s + 1]; ++v)
            t.lut[v] = (uint8_t)s;
    }
}

// Write/read compact 11-bit frequency table (sparse: only non-zero entries if < half, or varint)
inline void write_table(std::vector<uint8_t>& out, const RansTable& t) {
    for (int s = 0; s < t.n_sym; ++s) {
        uint16_t f = t.freq[(size_t)s];
        if (f < 128) out.push_back((uint8_t)f);
        else { out.push_back((uint8_t)((f & 0x7Fu) | 0x80u)); out.push_back((uint8_t)(f >> 7)); }
    }
}
inline void read_table(const uint8_t* data, size_t& pos, int n_sym, RansTable& t) {
    t.n_sym = n_sym;
    t.freq.resize((size_t)n_sym);
    for (int s = 0; s < n_sym; ++s) {
        uint8_t b0 = data[pos++];
        if (b0 < 128) t.freq[(size_t)s] = b0;
        else { uint8_t b1 = data[pos++]; t.freq[(size_t)s] = (uint16_t)((b0 & 0x7Fu) | ((uint16_t)b1 << 7)); }
    }
    build_lut_from_freq(t);
}

// Forward-recorded rANS op for exact reverse encoding!
struct RansOp {
    uint16_t start; // cumulative start (or raw bits value if is_raw)
    uint16_t freq;  // frequency (or nbits if is_raw)
    uint8_t  is_raw;
};

inline void rans_encode_ops(const std::vector<RansOp>& ops, std::vector<uint8_t>& out_stream) {
    uint32_t state = RANS_L;
    std::vector<uint8_t> rev;
    rev.reserve(ops.size() + 16);
    for (int i = (int)ops.size() - 1; i >= 0; --i) {
        const auto& op = ops[(size_t)i];
        if (op.is_raw) {
            uint32_t nb = op.freq;
            uint32_t v  = op.start;
            uint32_t x_max = ((RANS_L >> nb) << 8);
            while (state >= x_max) { rev.push_back((uint8_t)(state & 0xFFu)); state >>= 8; }
            state = (state << nb) | v;
        } else {
            uint32_t f = op.freq;
            uint32_t x_max = ((RANS_L >> PROB_BITS) << 8) * f;
            while (state >= x_max) { rev.push_back((uint8_t)(state & 0xFFu)); state >>= 8; }
            state = ((state / f) << PROB_BITS) + (state % f) + op.start;
        }
    }
    // Flush final 4-byte state (big-endian so decoder reads forward!)
    out_stream.clear();
    out_stream.reserve(rev.size() + 4);
    out_stream.push_back((uint8_t)((state >> 24) & 0xFFu));
    out_stream.push_back((uint8_t)((state >> 16) & 0xFFu));
    out_stream.push_back((uint8_t)((state >> 8)  & 0xFFu));
    out_stream.push_back((uint8_t)(state & 0xFFu));
    for (int i = (int)rev.size() - 1; i >= 0; --i) out_stream.push_back(rev[(size_t)i]);
}

struct RansDec {
    const uint8_t* ptr;
    const uint8_t* end;
    uint32_t state;

    inline void init(const uint8_t* data, size_t len) {
        ptr = data; end = data + len;
        state = ((uint32_t)ptr[0] << 24) | ((uint32_t)ptr[1] << 16)
              | ((uint32_t)ptr[2] << 8)  | (uint32_t)ptr[3];
        ptr += 4;
    }
    inline uint8_t dec_sym(const uint16_t* freq, const uint16_t* cum, const uint8_t* lut) {
        uint32_t slot = state & (PROB_SCALE - 1u);
        uint8_t sym = lut[slot];
        state = (uint32_t)freq[sym] * (state >> PROB_BITS) + slot - (uint32_t)cum[sym];
        while (state < RANS_L && ptr < end) { state = (state << 8) | *ptr++; }
        return sym;
    }
    inline uint32_t dec_raw(int nb) {
        uint32_t mask = (1u << nb) - 1u;
        uint32_t v = state & mask;
        state >>= nb;
        while (state < RANS_L && ptr < end) { state = (state << 8) | *ptr++; }
        return v;
    }
};

// Segment metadata (for each half-ring stream, 2*R total)
struct SegMeta {
    uint32_t ring_b;
    uint32_t start_pos;
    uint32_t len;
    int32_t  m0;
    int32_t  k0;
    uint32_t stream_off;
    uint32_t stream_len;
};

// Pure-integer helpers shared identically between CPU and CUDA GPU!
static inline int32_t wrap_ws_fn(int32_t s, uint32_t NT) {
    if (s < 0) s += (int32_t)NT;
    else if (s >= (int32_t)NT) s -= (int32_t)NT;
    return s;
}

static inline int64_t lookup_even_R(const int64_t* arrR, uint32_t NT, int32_t ws) {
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

// Exact shared predictor for both CPU and CUDA GPU (ZERO 128-bit division! Pure 64-bit fast int!)
static inline int64_t predict_gpu_k(
    int wave, uint32_t idx, int32_t cur_k, int32_t prev_k,
    int64_t rU, int64_t rD,
    int64_t ratio_U_q24, int64_t ratio_D_q24, int64_t alpha_q10,
    int32_t d0_b_q16, int32_t QR,
    const int32_t* loc_ema,
    int32_t out_cands[6], bool out_av[6])
{
    int32_t dk1 = cur_k - prev_k;
    int32_t adk1 = (dk1 < 0) ? -dk1 : dk1;
    int32_t p_left = cur_k;
    int32_t p_damp = cur_k + (dk1 >> 1);
    int32_t p_smL2 = (idx >= 2 && adk1 < 30) ? ((2 * cur_k + prev_k + 1) / 3) : p_left;

    out_cands[0] = p_left; out_av[0] = true;
    out_cands[1] = p_damp; out_av[1] = true;
    out_cands[2] = p_smL2; out_av[2] = (idx >= 2 && adk1 < 30);
    out_cands[3] = p_left; out_av[3] = false;
    out_cands[4] = p_left; out_av[4] = false;
    out_cands[5] = p_left; out_av[5] = false;

    int nexp = 3;
    if (wave == 1) {
        nexp = 6;
        if (rU > 0 && ratio_U_q24 > 0) {
            int64_t Rw = (int64_t)(((__int128)rU * ratio_U_q24) >> 24);
            out_cands[3] = (int32_t)((Rw - d0_b_q16 + (QR >> 1)) / QR);
            out_av[3] = true;
        }
        if (rD > 0 && ratio_D_q24 > 0) {
            int64_t Rd = (int64_t)(((__int128)rD * ratio_D_q24) >> 24);
            out_cands[4] = (int32_t)((Rd - d0_b_q16 + (QR >> 1)) / QR);
            out_av[4] = true;
        }
        if (rU > 0 && rD > 0) {
            // Pure 64-bit unsigned reciprocal interpolation (ZERO 128-bit division on GPU!)
            uint64_t u_s = (uint64_t)(rU >> 10);
            uint64_t d_s = (uint64_t)(rD >> 10);
            uint64_t den = (uint64_t)(1024 - alpha_q10) * d_s + (uint64_t)alpha_q10 * u_s;
            if (den > 0) {
                uint64_t Ri_s = (1024ULL * u_s * d_s) / den;
                int64_t Ri = (int64_t)(Ri_s << 10);
                out_cands[5] = (int32_t)((Ri - d0_b_q16 + (QR >> 1)) / QR);
                out_av[5] = true;
            }
        }
    }
    int best = 0;
    int32_t bsc = loc_ema[0];
    for (int e = 1; e < nexp; ++e) {
        if (out_av[e] && loc_ema[e] < bsc) { bsc = loc_ema[e]; best = e; }
    }
    return out_cands[best];
}

// Helper: encode residual ek into (sym, raw_val, raw_nb) using the 60-symbol GPU alphabet!
static inline void split_ek_sym(int64_t ek, uint8_t& sym, uint32_t& raw_v, int& raw_nb, bool& is_esc) {
    is_esc = false; raw_v = 0; raw_nb = 0;
    if (ek == 0) { sym = 0; return; }
    if (ek > 0 && ek <= 15) { sym = (uint8_t)ek; return; }
    if (ek < 0 && ek >= -15) { sym = (uint8_t)(15 - ek); return; } // -1->16 .. -15->30
    int neg = (ek < 0) ? 1 : 0;
    uint64_t mag = neg ? (uint64_t)(-(ek + 1)) + 1ull : (uint64_t)ek;
    int k = 63 - __builtin_clzll(mag); // >= 4
    if (k <= 17) {
        sym = (uint8_t)((neg ? 45 : 31) + (k - 4));
        raw_v = (uint32_t)(mag & ((1ull << k) - 1ull));
        raw_nb = k;
        return;
    }
    sym = 59; is_esc = true;
}

class SensorLatticeGpuCodec {
public:
    static bool encode(
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        std::vector<uint8_t>& out,
        int segs_per_ring = 2)
    {
        SensorLatticeHeader hdr;
        std::vector<int32_t> mv, kv;
        double snap_l1 = 0;
        if (!SensorLatticeCodec::calibrate(X, Y, Z, n, hdr, mv, kv, snap_l1)) return false;

        const uint32_t NT = hdr.n_ticks;
        const int32_t QR = hdr.q_r_q16;
        const size_t R = hdr.rings.size();
        std::vector<size_t> rs(R + 1, 0);
        for (size_t b = 0; b < R; ++b) rs[b + 1] = rs[b] + hdr.rings[b].len;

        std::vector<int32_t> cos_tab(NT), sin_tab(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            uint32_t ang_q32 = (uint32_t)(((uint64_t)t << 32) / NT);
            CordicQ30::sincos_q32(ang_q32, cos_tab[t], sin_tab[t]);
        }

        // Build segments (Wave 0: even rings, Wave 1: odd rings)
        std::vector<SegMeta> segs;
        segs.reserve(R * (size_t)segs_per_ring);
        for (int wave = 0; wave < 2; ++wave) {
            for (size_t b = (size_t)wave; b < R; b += 2) {
                uint32_t rlen = hdr.rings[b].len;
                int S = (rlen >= 64) ? segs_per_ring : 1;
                for (int s = 0; s < S; ++s) {
                    uint32_t a = (uint32_t)((uint64_t)rlen * s / S);
                    uint32_t e = (uint32_t)((uint64_t)rlen * (s + 1) / S);
                    if (e <= a) continue;
                    size_t p0 = rs[b] + a;
                    SegMeta sm{};
                    sm.ring_b = (uint32_t)b;
                    sm.start_pos = (uint32_t)p0;
                    sm.len = e - a;
                    sm.m0 = mv[p0];
                    sm.k0 = kv[p0];
                    segs.push_back(sm);
                }
            }
        }

        // Precompute Wave 0 even_R grid (identical to what Wave 0 decoder produces!)
        const size_t n_even = (R + 1) / 2;
        std::vector<int64_t> even_R(n_even * NT, -1LL);
        for (size_t b = 0; b < R; b += 2) {
            const auto& rh = hdr.rings[b];
            int32_t off_s = (int32_t)((((uint64_t)rh.off_q32 * NT) + (1ULL << 31)) >> 32);
            int64_t* row = &even_R[(b / 2) * NT];
            for (uint32_t idx = 0; idx < rh.len; ++idx) {
                size_t p = rs[b] + idx;
                int32_t ws = (mv[p] + off_s) % (int32_t)NT; if (ws < 0) ws += (int32_t)NT;
                row[ws] = (int64_t)kv[p] * QR + rh.d0_b_q16;
            }
        }

        // Pass 1: Collect exact forward symbols per segment + build global 11-bit static frequency tables!
        uint32_t az_cnt[AZ_CTX][AZ_SYM]{};
        uint32_t rng_cnt[2][RNG_CTX][RNG_SYM]{}; // separate tables for Wave 0 vs Wave 1!
        uint32_t snap_cnt[3][SNAP_CTX][SNAP_SYM]{};

        struct SymRec { uint8_t fam; uint8_t ctx; uint8_t sym; uint32_t raw_v; uint8_t raw_nb; };
        std::vector<std::vector<SymRec>> seg_syms(segs.size());

        for (size_t si = 0; si < segs.size(); ++si) {
            const auto& sm = segs[si];
            size_t b = sm.ring_b;
            int wave = (int)(b & 1u);
            const auto& rh = hdr.rings[b];
            int32_t cos_off, sin_off;
            CordicQ30::sincos_q32(rh.off_q32, cos_off, sin_off);
            int32_t off_s = (int32_t)((((uint64_t)rh.off_q32 * NT) + (1ULL << 31)) >> 32);

            int64_t ratio_U_q24 = 0, ratio_D_q24 = 0;
            int64_t alpha_q10 = 512;
            const int64_t* rowU = nullptr;
            const int64_t* rowD = nullptr;
            if (wave == 1) {
                rowU = &even_R[((b - 1) / 2) * NT];
                int32_t cos_U = hdr.rings[b - 1].cos_t_q30;
                if (rh.cos_t_q30 > 100000) ratio_U_q24 = ((int64_t)cos_U << 24) / rh.cos_t_q30;
                if (b + 1 < R) {
                    rowD = &even_R[((b + 1) / 2) * NT];
                    int32_t cos_D = hdr.rings[b + 1].cos_t_q30;
                    if (rh.cos_t_q30 > 100000) ratio_D_q24 = ((int64_t)cos_D << 24) / rh.cos_t_q30;
                    int64_t tu = (int64_t)(((__int128)hdr.rings[b - 1].sin_t_q30 << 20) / std::max<int32_t>(1, cos_U));
                    int64_t tb = (int64_t)(((__int128)rh.sin_t_q30 << 20) / std::max<int32_t>(1, rh.cos_t_q30));
                    int64_t td = (int64_t)(((__int128)hdr.rings[b + 1].sin_t_q30 << 20) / std::max<int32_t>(1, cos_D));
                    if (std::abs(td - tu) > 100) alpha_q10 = std::clamp<int64_t>(((__int128)(tb - tu) << 10) / (td - tu), 102, 922);
                }
            }

            auto& syms = seg_syms[si];
            syms.reserve((size_t)sm.len * 6);
            int32_t cur_m = sm.m0, cur_k = sm.k0, prev_k = sm.k0;
            int run_twos = 0, lk = 4;
            int32_t loc_ema[6] = {1600, 1600, 1600, 1500, 1500, 1350};

            for (uint32_t idx = 0; idx < sm.len; ++idx) {
                size_t pos = sm.start_pos + idx;
                if (idx > 0) {
                    // 1. Azimuth step
                    int64_t dm = (int64_t)(mv[pos] - cur_m) * (int64_t)hdr.dir;
                    int actx = (run_twos <= 4) ? run_twos : 5;
                    uint8_t asym = 7;
                    if (dm == 2) asym = 0;
                    else if (dm == 1) asym = 1;
                    else if (dm >= 3 && dm <= 7) asym = (uint8_t)(dm - 1);
                    az_cnt[actx][asym]++;
                    syms.push_back({0, (uint8_t)actx, asym, 0, 0});
                    if (asym == 7) {
                        // Signed 16-bit escape (zigzag)
                        uint32_t zz = (uint32_t)((dm << 1) ^ (dm >> 63));
                        syms.push_back({10, 0, 0, zz & 0xFFu, 8});
                        syms.push_back({10, 0, 0, (zz >> 8) & 0xFFu, 8});
                    }
                    cur_m = mv[pos];
                    run_twos = (dm == 2) ? std::min(15, run_twos + 1) : 0;

                    // 2. Range residual
                    int32_t ws = (cur_m + off_s) % (int32_t)NT; if (ws < 0) ws += (int32_t)NT;
                    int64_t rU = rowU ? lookup_even_R(rowU, NT, ws) : -1;
                    int64_t rD = rowD ? lookup_even_R(rowD, NT, ws) : -1;
                    int32_t cands[6]; bool av[6];
                    int64_t pk = predict_gpu_k(wave, idx, cur_k, prev_k, rU, rD, ratio_U_q24, ratio_D_q24, alpha_q10, rh.d0_b_q16, QR, loc_ema, cands, av);
                    int64_t ek = (int64_t)kv[pos] - pk;
                    int rctx = std::min(RNG_CTX - 1, lk >> 1);
                    uint8_t rsym = 0; uint32_t rv = 0; int rnb = 0; bool is_esc = false;
                    split_ek_sym(ek, rsym, rv, rnb, is_esc);
                    rng_cnt[wave][rctx][rsym]++;
                    syms.push_back({(uint8_t)(1 + wave), (uint8_t)rctx, rsym, 0, 0});
                    if (is_esc) {
                        uint32_t zz = (uint32_t)((ek << 1) ^ (ek >> 63));
                        syms.push_back({10, 0, 0, zz & 0xFFu, 8});
                        syms.push_back({10, 0, 0, (zz >> 8) & 0xFFu, 8});
                        syms.push_back({10, 0, 0, (zz >> 16) & 0xFFu, 8});
                    } else if (rnb > 0) {
                        if (rnb <= 10) {
                            syms.push_back({10, 0, 0, rv, (uint8_t)rnb});
                        } else {
                            int hi = rnb - 10;
                            syms.push_back({10, 0, 0, rv >> 10, (uint8_t)hi});
                            syms.push_back({10, 0, 0, rv & 0x3FFu, 10});
                        }
                    }

                    int nexp = (wave == 0) ? 3 : 6;
                    for (int e = 0; e < nexp; ++e) if (av[e]) {
                        loc_ema[e] = (int32_t)((loc_ema[e] * 7 + sl_bit_cost_q8((int64_t)kv[pos] - cands[e])) >> 3);
                    }
                    prev_k = cur_k; cur_k = kv[pos];
                    lk = (lk * 3 + sl_ilog2_abs(ek)) >> 2;
                }

                // 3. Fractional 3D snap residuals
                int64_t Xh, Yh, Zh; int fbx, fby, fbz;
                SensorLatticeCodec::forward_project_int(rh, NT, QR, cos_tab, sin_tab, cos_off, sin_off,
                                                        cur_m, cur_k, Xh, Yh, Zh, fbx, fby, fbz);
                int64_t es[3] = { X[pos] - Xh, Y[pos] - Yh, Z[pos] - Zh };
                int fbs[3] = { fbx, fby, fbz };
                for (int ax = 0; ax < 3; ++ax) {
                    int64_t e = es[ax];
                    uint8_t ss = (e == 0) ? 0 : (e == 1 ? 1 : (e == -1 ? 2 : (e > 0 ? 3 : 4)));
                    snap_cnt[ax][fbs[ax]][ss]++;
                    syms.push_back({(uint8_t)(3 + ax), (uint8_t)fbs[ax], ss, 0, 0});
                    if (ss >= 3) {
                        uint32_t mag = (uint32_t)(std::abs(e) - 2);
                        syms.push_back({10, 0, 0, mag & 0xFFu, 8});
                        syms.push_back({10, 0, 0, (mag >> 8) & 0xFFu, 8});
                    }
                }
            }
        }

        // Build all 11-bit static rANS tables!
        RansTable az_tab[AZ_CTX];
        for (int c = 0; c < AZ_CTX; ++c) build_rans_table(az_cnt[c], AZ_SYM, az_tab[c]);
        RansTable rng_tab[2][RNG_CTX];
        for (int w = 0; w < 2; ++w)
            for (int c = 0; c < RNG_CTX; ++c) build_rans_table(rng_cnt[w][c], RNG_SYM, rng_tab[w][c]);
        RansTable snap_tab[3][SNAP_CTX];
        for (int ax = 0; ax < 3; ++ax)
            for (int c = 0; c < SNAP_CTX; ++c) build_rans_table(snap_cnt[ax][c], SNAP_SYM, snap_tab[ax][c]);

        // Pass 2: Encode each independent segment into its own rANS byte stream!
        std::vector<uint8_t> all_streams;
        all_streams.reserve(n);
        std::vector<RansOp> ops;
        std::vector<uint8_t> seg_buf;
        for (size_t si = 0; si < segs.size(); ++si) {
            ops.clear();
            ops.reserve(seg_syms[si].size());
            for (const auto& r : seg_syms[si]) {
                if (r.fam == 10) {
                    ops.push_back({(uint16_t)r.raw_v, (uint16_t)r.raw_nb, 1});
                } else if (r.fam == 0) {
                    const auto& t = az_tab[r.ctx];
                    ops.push_back({t.cum[r.sym], t.freq[r.sym], 0});
                } else if (r.fam == 1 || r.fam == 2) {
                    const auto& t = rng_tab[r.fam - 1][r.ctx];
                    ops.push_back({t.cum[r.sym], t.freq[r.sym], 0});
                } else {
                    const auto& t = snap_tab[r.fam - 3][r.ctx];
                    ops.push_back({t.cum[r.sym], t.freq[r.sym], 0});
                }
            }
            rans_encode_ops(ops, seg_buf);
            segs[si].stream_off = (uint32_t)all_streams.size();
            segs[si].stream_len = (uint32_t)seg_buf.size();
            all_streams.insert(all_streams.end(), seg_buf.begin(), seg_buf.end());
        }

        // Serialize archive: [version=5][hdr][tables][seg_meta][streams]
        out.clear();
        out.push_back(5u); // v5 = GPU 2-Wave Checkerboard rANS!
        out.push_back((uint8_t)(hdr.dir > 0 ? 1u : 0u));
        sl_write_u32(out, hdr.n_ticks);
        sl_write_u32(out, (uint32_t)hdr.q_r_q16);
        sl_write_u32(out, (uint32_t)R);
        sl_write_u32(out, (uint32_t)segs.size());
        int32_t p_cos = 1073741824, p_sin = 0, p_cb = 0, p_m0 = 0, p_k0 = 0;
        for (const auto& rh : hdr.rings) {
            sl_write_var_s64(out, (int64_t)rh.len);
            sl_write_var_s64(out, (int64_t)rh.cos_t_q30 - p_cos); p_cos = rh.cos_t_q30;
            sl_write_var_s64(out, (int64_t)rh.sin_t_q30 - p_sin); p_sin = rh.sin_t_q30;
            sl_write_var_s64(out, (int64_t)rh.c_b_q16   - p_cb);  p_cb  = rh.c_b_q16;
            sl_write_var_s64(out, (int64_t)rh.h_b_q16);
            sl_write_var_s64(out, (int64_t)rh.d0_b_q16);
            sl_write_u32(out, rh.off_q32);
            sl_write_var_s64(out, (int64_t)rh.m0 - p_m0); p_m0 = rh.m0;
            sl_write_var_s64(out, (int64_t)rh.k0 - p_k0); p_k0 = rh.k0;
        }
        for (int c = 0; c < AZ_CTX; ++c) write_table(out, az_tab[c]);
        for (int w = 0; w < 2; ++w)
            for (int c = 0; c < RNG_CTX; ++c) write_table(out, rng_tab[w][c]);
        for (int ax = 0; ax < 3; ++ax)
            for (int c = 0; c < SNAP_CTX; ++c) write_table(out, snap_tab[ax][c]);

        for (const auto& sm : segs) {
            sl_write_var_s64(out, (int64_t)sm.ring_b);
            sl_write_var_s64(out, (int64_t)sm.start_pos);
            sl_write_var_s64(out, (int64_t)sm.len);
            sl_write_var_s64(out, (int64_t)sm.m0);
            sl_write_var_s64(out, (int64_t)sm.k0);
            sl_write_var_s64(out, (int64_t)sm.stream_len);
        }
        out.insert(out.end(), all_streams.begin(), all_streams.end());
        return true;
    }

    // Parsed archive structure (used identically by CPU decoder AND CUDA GPU decoder!)
    struct DecodedMeta {
        SensorLatticeHeader hdr;
        RansTable az_tab[AZ_CTX];
        RansTable rng_tab[2][RNG_CTX];
        RansTable snap_tab[3][SNAP_CTX];
        std::vector<SegMeta> segs;
        const uint8_t* stream_base = nullptr;
    };

    static bool parse_header(const uint8_t* data, size_t len, DecodedMeta& dm) {
        if (len < 18 || data[0] != 5u) return false;
        size_t pos = 1;
        dm.hdr.dir = (data[pos++] != 0) ? 1 : -1;
        dm.hdr.n_ticks = sl_read_u32(data, pos);
        dm.hdr.q_r_q16 = (int32_t)sl_read_u32(data, pos);
        uint32_t R = sl_read_u32(data, pos);
        uint32_t n_segs = sl_read_u32(data, pos);
        dm.hdr.rings.resize(R);
        int32_t p_cos = 1073741824, p_sin = 0, p_cb = 0, p_m0 = 0, p_k0 = 0;
        for (uint32_t b = 0; b < R; ++b) {
            auto& rh = dm.hdr.rings[b];
            rh.len       = (uint32_t)sl_read_var_s64(data, pos);
            rh.cos_t_q30 = p_cos + (int32_t)sl_read_var_s64(data, pos); p_cos = rh.cos_t_q30;
            rh.sin_t_q30 = p_sin + (int32_t)sl_read_var_s64(data, pos); p_sin = rh.sin_t_q30;
            rh.c_b_q16   = p_cb  + (int32_t)sl_read_var_s64(data, pos); p_cb  = rh.c_b_q16;
            rh.h_b_q16   = (int32_t)sl_read_var_s64(data, pos);
            rh.d0_b_q16  = (int32_t)sl_read_var_s64(data, pos);
            rh.off_q32   = sl_read_u32(data, pos);
            rh.m0        = p_m0 + (int32_t)sl_read_var_s64(data, pos); p_m0 = rh.m0;
            rh.k0        = p_k0 + (int32_t)sl_read_var_s64(data, pos); p_k0 = rh.k0;
        }
        for (int c = 0; c < AZ_CTX; ++c) read_table(data, pos, AZ_SYM, dm.az_tab[c]);
        for (int w = 0; w < 2; ++w)
            for (int c = 0; c < RNG_CTX; ++c) read_table(data, pos, RNG_SYM, dm.rng_tab[w][c]);
        for (int ax = 0; ax < 3; ++ax)
            for (int c = 0; c < SNAP_CTX; ++c) read_table(data, pos, SNAP_SYM, dm.snap_tab[ax][c]);

        dm.segs.resize(n_segs);
        uint32_t off = 0;
        for (uint32_t si = 0; si < n_segs; ++si) {
            auto& sm = dm.segs[si];
            sm.ring_b    = (uint32_t)sl_read_var_s64(data, pos);
            sm.start_pos = (uint32_t)sl_read_var_s64(data, pos);
            sm.len       = (uint32_t)sl_read_var_s64(data, pos);
            sm.m0        = (int32_t)sl_read_var_s64(data, pos);
            sm.k0        = (int32_t)sl_read_var_s64(data, pos);
            sm.stream_len = (uint32_t)sl_read_var_s64(data, pos);
            sm.stream_off = off;
            off += sm.stream_len;
        }
        dm.stream_base = data + pos;
        return true;
    }

    static bool decode_cpu(
        const uint8_t* data, size_t len, size_t n,
        std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout)
    {
        DecodedMeta dm;
        if (!parse_header(data, len, dm)) return false;
        Xout.resize(n); Yout.resize(n); Zout.resize(n);
        const uint32_t NT = dm.hdr.n_ticks;
        const int32_t QR = dm.hdr.q_r_q16;
        const size_t R = dm.hdr.rings.size();

        std::vector<int32_t> cos_tab(NT), sin_tab(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            uint32_t ang_q32 = (uint32_t)(((uint64_t)t << 32) / NT);
            CordicQ30::sincos_q32(ang_q32, cos_tab[t], sin_tab[t]);
        }

        const size_t n_even = (R + 1) / 2;
        std::vector<int64_t> even_R(n_even * NT, -1LL);

        // Execute Wave 0 (even rings), then Wave 1 (odd rings)!
        for (int wave = 0; wave < 2; ++wave) {
            for (size_t si = 0; si < dm.segs.size(); ++si) {
                const auto& sm = dm.segs[si];
                size_t b = sm.ring_b;
                if ((int)(b & 1u) != wave) continue;
                const auto& rh = dm.hdr.rings[b];
                int32_t cos_off, sin_off;
                CordicQ30::sincos_q32(rh.off_q32, cos_off, sin_off);
                int32_t off_s = (int32_t)((((uint64_t)rh.off_q32 * NT) + (1ULL << 31)) >> 32);

                int64_t ratio_U_q24 = 0, ratio_D_q24 = 0;
                int64_t alpha_q10 = 512;
                const int64_t* rowU = nullptr;
                const int64_t* rowD = nullptr;
                if (wave == 1) {
                    rowU = &even_R[((b - 1) / 2) * NT];
                    int32_t cos_U = dm.hdr.rings[b - 1].cos_t_q30;
                    if (rh.cos_t_q30 > 100000) ratio_U_q24 = ((int64_t)cos_U << 24) / rh.cos_t_q30;
                    if (b + 1 < R) {
                        rowD = &even_R[((b + 1) / 2) * NT];
                        int32_t cos_D = dm.hdr.rings[b + 1].cos_t_q30;
                        if (rh.cos_t_q30 > 100000) ratio_D_q24 = ((int64_t)cos_D << 24) / rh.cos_t_q30;
                        int64_t tu = (int64_t)(((__int128)dm.hdr.rings[b - 1].sin_t_q30 << 20) / std::max<int32_t>(1, cos_U));
                        int64_t tb = (int64_t)(((__int128)rh.sin_t_q30 << 20) / std::max<int32_t>(1, rh.cos_t_q30));
                        int64_t td = (int64_t)(((__int128)dm.hdr.rings[b + 1].sin_t_q30 << 20) / std::max<int32_t>(1, cos_D));
                        if (std::abs(td - tu) > 100) alpha_q10 = std::clamp<int64_t>(((__int128)(tb - tu) << 10) / (td - tu), 102, 922);
                    }
                }
                int64_t* rowCur = (wave == 0) ? &even_R[(b / 2) * NT] : nullptr;

                RansDec rd;
                rd.init(dm.stream_base + sm.stream_off, sm.stream_len);
                int32_t cur_m = sm.m0, cur_k = sm.k0, prev_k = sm.k0;
                int run_twos = 0, lk = 4;
                int32_t loc_ema[6] = {1600, 1600, 1600, 1500, 1500, 1350};

                for (uint32_t idx = 0; idx < sm.len; ++idx) {
                    size_t pos = sm.start_pos + idx;
                    if (idx > 0) {
                        int actx = (run_twos <= 4) ? run_twos : 5;
                        const auto& at = dm.az_tab[actx];
                        uint8_t asym = rd.dec_sym(at.freq.data(), at.cum.data(), at.lut.data());
                        int64_t dm_v = 2;
                        if (asym == 0) dm_v = 2;
                        else if (asym == 1) dm_v = 1;
                        else if (asym <= 6) dm_v = asym + 1;
                        else {
                            uint32_t lo = rd.dec_raw(8), hi = rd.dec_raw(8);
                            uint32_t zz = lo | (hi << 8);
                            dm_v = (int64_t)((zz >> 1) ^ (uint32_t)(-(int32_t)(zz & 1u)));
                        }
                        cur_m += (int32_t)(dm_v * dm.hdr.dir);
                        run_twos = (dm_v == 2) ? std::min(15, run_twos + 1) : 0;

                        int32_t ws = (cur_m + off_s) % (int32_t)NT; if (ws < 0) ws += (int32_t)NT;
                        int64_t rU = rowU ? lookup_even_R(rowU, NT, ws) : -1;
                        int64_t rD = rowD ? lookup_even_R(rowD, NT, ws) : -1;
                        int32_t cands[6]; bool av[6];
                        int64_t pk = predict_gpu_k(wave, idx, cur_k, prev_k, rU, rD, ratio_U_q24, ratio_D_q24, alpha_q10, rh.d0_b_q16, QR, loc_ema, cands, av);

                        int rctx = std::min(RNG_CTX - 1, lk >> 1);
                        const auto& rt = dm.rng_tab[wave][rctx];
                        uint8_t rsym = rd.dec_sym(rt.freq.data(), rt.cum.data(), rt.lut.data());
                        int64_t ek = 0;
                        if (rsym == 0) ek = 0;
                        else if (rsym <= 15) ek = (int64_t)rsym;
                        else if (rsym <= 30) ek = -(int64_t)(rsym - 15);
                        else if (rsym <= 58) {
                            int neg = (rsym >= 45) ? 1 : 0;
                            int k = (neg ? (rsym - 45) : (rsym - 31)) + 4;
                            uint32_t rem = 0;
                            if (k <= 10) rem = rd.dec_raw(k);
                            else {
                                uint32_t hi = rd.dec_raw(k - 10);
                                uint32_t lo = rd.dec_raw(10);
                                rem = (hi << 10) | lo;
                            }
                            int64_t mag = (1LL << k) | (int64_t)rem;
                            ek = neg ? -mag : mag;
                        } else {
                            uint32_t b0 = rd.dec_raw(8), b1 = rd.dec_raw(8), b2 = rd.dec_raw(8);
                            uint32_t zz = b0 | (b1 << 8) | (b2 << 16);
                            ek = (int64_t)((zz >> 1) ^ (uint32_t)(-(int32_t)(zz & 1u)));
                        }
                        int32_t new_k = (int32_t)(pk + ek);
                        int nexp = (wave == 0) ? 3 : 6;
                        for (int e = 0; e < nexp; ++e) if (av[e]) {
                            loc_ema[e] = (int32_t)((loc_ema[e] * 7 + sl_bit_cost_q8((int64_t)new_k - cands[e])) >> 3);
                        }
                        prev_k = cur_k; cur_k = new_k;
                        lk = (lk * 3 + sl_ilog2_abs(ek)) >> 2;
                    }

                    int64_t Xh, Yh, Zh; int fbx, fby, fbz;
                    SensorLatticeCodec::forward_project_int(rh, NT, QR, cos_tab, sin_tab, cos_off, sin_off,
                                                            cur_m, cur_k, Xh, Yh, Zh, fbx, fby, fbz);
                    int fbs[3] = { fbx, fby, fbz };
                    int64_t es[3] = {0, 0, 0};
                    for (int ax = 0; ax < 3; ++ax) {
                        const auto& st = dm.snap_tab[ax][fbs[ax]];
                        uint8_t ss = rd.dec_sym(st.freq.data(), st.cum.data(), st.lut.data());
                        if (ss == 0) es[ax] = 0;
                        else if (ss == 1) es[ax] = 1;
                        else if (ss == 2) es[ax] = -1;
                        else {
                            uint32_t lo = rd.dec_raw(8), hi = rd.dec_raw(8);
                            int64_t mag = 2 + (int64_t)(lo | (hi << 8));
                            es[ax] = (ss == 3) ? mag : -mag;
                        }
                    }
                    Xout[pos] = Xh + es[0];
                    Yout[pos] = Yh + es[1];
                    Zout[pos] = Zh + es[2];

                    if (rowCur) {
                        int32_t ws = (cur_m + off_s) % (int32_t)NT; if (ws < 0) ws += (int32_t)NT;
                        rowCur[ws] = (int64_t)cur_k * QR + rh.d0_b_q16;
                    }
                }
            }
        }
        return true;
    }
};

} // namespace slgpu

} // namespace pcc3
