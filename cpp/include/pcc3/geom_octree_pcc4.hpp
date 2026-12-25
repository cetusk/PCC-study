// PCC4 Track B — Order-Free 3D Geometry Breakthrough Engine:
//   O_h-Equivariant Steerable Online 3D Sparse-Convolution + 8-Phase Global Checkerboard Octree
//   - 8-Phase Global Checkerboard Octant Order: Even parity {0,3,5,6} -> Odd parity {1,2,4,7},
//     unlocking full 360-degree child-resolution 6-face, 12-edge, 8-corner, and 24-knight's-move
//     (5x5x5 child receptive field) with ZERO hash lookups during phases!
//   - 48-element Octahedral Group (O_h) canonicalization collapses 64 face topologies -> 10 canonical
//     shapes, feeding 10 steerable O_h-equivariant online 3D sparse-conv kernels (NF=180) +
//     8 orientation-regime kernels + dual O_h-symmetry KT tables + zero-collision phase KT tables.
//   - Symmetric-rounding pure-integer Logistic Mixer + SSE (zero negative-shift drift, zero libm,
//     zero external learned weights, 100% bit-exact deterministic across compilers & ISAs).
#pragma once
#include "mixer_coder.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pcc4 {

using pcc3::RangeEnc;
using pcc3::RangeDec;
using pcc3::BitEst;
using pcc3::SseTable;
using pcc3::FactoredResidualCoder;
using pcc3::lut;

struct OctKtTable {
    std::vector<uint16_t> n0, n1;
    uint16_t cap;
    explicit OctKtTable(size_t sz = 0, uint16_t c = 512) : n0(sz, 0), n1(sz, 0), cap(c) {}
    void reset(size_t sz) { n0.assign(sz, 0); n1.assign(sz, 0); }
    void soft_decay(int shift = 2) {
        for (size_t i = 0; i < n0.size(); ++i) { n0[i] >>= shift; n1[i] >>= shift; }
    }
    inline uint32_t prob(size_t idx) const {
        uint32_t a = n0[idx], b = n1[idx];
        uint32_t p = ((b * 2u + 1u) << 11) / (a + b + 1u);
        return p < 1u ? 1u : (p > 4095u ? 4095u : p);
    }
    inline void update(size_t idx, int bit) {
        if (bit) ++n1[idx]; else ++n0[idx];
        if ((uint32_t)n0[idx] + (uint32_t)n1[idx] >= cap) {
            n0[idx] >>= 1;
            n1[idx] >>= 1;
        }
    }
};

template <int N>
struct OctCleanMixer {
    std::vector<int32_t> w;
    std::vector<uint32_t> cnt;
    int n_ctx = 1;
    explicit OctCleanMixer(int nc = 1) { reset(nc); }
    void reset(int nc) {
        n_ctx = nc;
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
        if (x >  2047) x =  2047;
        return {lut().sq(x), x};
    }
    inline void update(int mc, const int16_t (&s)[N], uint32_t p1, int bit) {
        int32_t* wt = &w[(size_t)mc * (N + 1)];
        uint32_t c = cnt[(size_t)mc]++;
        int lr_shift = (c < 128) ? 14 : (c < 1024 ? 15 : (c < 8192 ? 16 : 17));
        int64_t err = (bit ? 4096LL : 0LL) - (int64_t)p1;
        for (int i = 0; i < N; ++i) {
            int64_t prod = err * (int64_t)s[i];
            int64_t d = (prod >= 0) ? (prod >> lr_shift) : -((-prod) >> lr_shift);
            int32_t nw = wt[i] + (int32_t)d;
            if (nw < -16384) nw = -16384;
            if (nw >  32768) nw =  32768;
            wt[i] = nw;
        }
        int64_t bp = err << 8;
        int64_t db = (bp >= 0) ? (bp >> lr_shift) : -((-bp) >> lr_shift);
        int32_t nb = wt[N] + (int32_t)db;
        if (nb < -16384) nb = -16384;
        if (nb >  16384) nb =  16384;
        wt[N] = nb;
    }
};

template <int NF>
struct OctAdaConv3D {
    int32_t w[NF];
    uint32_t seen = 0;
    OctAdaConv3D() { reset(); }
    void reset() { std::memset(w, 0, sizeof(w)); seen = 0; }
    void soft_warm(uint32_t cap_seen = 512) { if (seen > cap_seen) seen = cap_seen; }
    inline void predict(const int8_t x[NF], int16_t& out_st, uint32_t& out_p) const {
        int64_t acc = 0;
        for (int k = 0; k < NF; ++k) acc += (int64_t)w[k] * (int64_t)x[k];
        int32_t lx = (int32_t)(acc >= 0 ? (acc >> 6) : -((-acc) >> 6));
        if (lx < -2047) lx = -2047;
        if (lx >  2047) lx =  2047;
        out_st = (int16_t)lx;
        out_p = lut().sq(lx);
    }
    inline void update(const int8_t x[NF], uint32_t p, int bit) {
        int32_t err = (bit ? 4096 : 0) - (int32_t)p;
        int sh = (seen < 256) ? 4 : (seen < 1024 ? 5 : (seen < 4096 ? 6 : (seen < 16384 ? 7 : 8)));
        int32_t step = (err >= 0) ? (err >> sh) : -((-err) >> sh);
        if (step != 0) {
            for (int k = 0; k < NF; ++k) {
                int8_t v = x[k];
                if (v == 0) continue;
                int32_t nw = w[k] + step * (int32_t)v;
                if (nw >  262143) nw =  262143;
                if (nw < -262143) nw = -262143;
                w[k] = nw;
            }
        }
        ++seen;
    }
};

class OctNodeMap {
public:
    void reset(size_t expected) {
        size_t sz = 16; while (sz < expected * 2 + 16) sz <<= 1;
        mask_ = sz - 1; keys_.assign(sz, EMPTY); vals_.assign(sz, -1);
    }
    inline void insert(uint32_t x, uint32_t y, uint32_t z, int32_t idx) {
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY && keys_[i] != k) i = (i + 1) & mask_;
        keys_[i] = k; vals_[i] = idx;
    }
    inline int32_t find(uint32_t x, uint32_t y, uint32_t z) const {
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY) { if (keys_[i] == k) return vals_[i]; i = (i + 1) & mask_; }
        return -1;
    }
private:
    static constexpr uint64_t EMPTY = ~0ull;
    static inline uint64_t make_key(uint32_t x, uint32_t y, uint32_t z) {
        uint64_t k = ((uint64_t)(x & 0x1FFFFFu) << 42) | ((uint64_t)(y & 0x1FFFFFu) << 21) | (uint64_t)(z & 0x1FFFFFu);
        if ((x | y | z) >> 21) {
            k ^= ((uint64_t)(x >> 21) * 0x9E3779B97F4A7C15ull) ^
                 ((uint64_t)(y >> 21) * 0xBF58476D1CE4E5B9ull) ^
                 ((uint64_t)(z >> 21) * 0x94D049BB133111EBull);
        }
        return k == EMPTY ? (EMPTY - 1) : k;
    }
    static inline size_t hash64(uint64_t k) {
        k ^= k >> 30; k *= 0xBF58476D1CE4E5B9ull; k ^= k >> 27;
        return (size_t)k;
    }
    size_t mask_ = 0; std::vector<uint64_t> keys_; std::vector<int32_t> vals_;
};


// Pure-integer 4D Temporal Reference Pyramid for OctreeCheckerboardV6 (ZERO floats, ZERO libm!)
// Handles arbitrary non-cubic (bx, by, bz) bounding boxes (e.g. LiDAR bx=11, by=11, bz=7).

// PCC6 Track 6: Measure-Theoretic Non-Rigid Block Optimal Transport Flow (pure integer on decode!)
struct BlockFlow4D {
    int64_t bxy_mm  = 8000;
    int64_t bz_mm   = 4000;
    int64_t step_mm = 50;
    std::vector<uint8_t> moved_bits; // 1 bit per deterministically sorted occupied block
    std::vector<int16_t> dx, dy, dz; // sparse integer shifts in step_mm units

    static inline int64_t floor_div(int64_t a, int64_t b) {
        return (a >= 0) ? (a / b) : ((a - b + 1) / b);
    }
    static inline int64_t round_div(int64_t a, int64_t b) {
        return (a >= 0) ? ((a + (b >> 1)) / b) : -((-a + (b >> 1)) / b);
    }
    static inline uint64_t blk_key(int64_t x, int64_t y, int64_t z) {
        return ((uint64_t)((x + 1048576LL) & 0x1FFFFFLL) << 42)
             | ((uint64_t)((y + 1048576LL) & 0x1FFFFFLL) << 21)
             |  (uint64_t)((z + 1048576LL) & 0x1FFFFFLL);
    }

    template <typename Enc>
    void encode_to(Enc& enc) const {
        enc.enc_raw((uint32_t)bxy_mm, 16);
        enc.enc_raw((uint32_t)bz_mm, 16);
        enc.enc_raw((uint32_t)step_mm, 16);
        uint32_t nblk = (uint32_t)moved_bits.size();
        enc.enc_raw(nblk & 0xFFFFu, 16);
        enc.enc_raw(nblk >> 16, 8);
        pcc3::BitEst b_mv;
        for (uint32_t i = 0; i < nblk; ++i) {
            int b = moved_bits[i] ? 1 : 0;
            enc.enc_bit(b_mv.prob12(), b);
            b_mv.update(b);
        }
        pcc3::BitEst b_nz[3], b_sg[3], b_mag[3][8];
        auto enc_s = [&](int ax, int16_t v) {
            int nz = (v != 0) ? 1 : 0;
            enc.enc_bit(b_nz[ax].prob12(), nz); b_nz[ax].update(nz);
            if (!nz) return;
            int sg = (v < 0) ? 1 : 0;
            enc.enc_bit(b_sg[ax].prob12(), sg); b_sg[ax].update(sg);
            uint32_t mag = (uint32_t)(sg ? -v : v) - 1u;
            int bits = (mag == 0) ? 0 : (32 - __builtin_clz(mag));
            for (int k = 0; k < 7; ++k) {
                int cont = (bits > k) ? 1 : 0;
                enc.enc_bit(b_mag[ax][k].prob12(), cont); b_mag[ax][k].update(cont);
                if (!cont) break;
            }
            if (bits > 1) enc.enc_raw(mag & ((1u << (bits - 1)) - 1u), bits - 1);
        };
        for (size_t i = 0; i < dx.size(); ++i) {
            enc_s(0, dx[i]); enc_s(1, dy[i]); enc_s(2, dz[i]);
        }
    }

    template <typename Dec>
    void decode_from(Dec& dec) {
        bxy_mm  = (int64_t)dec.dec_raw(16);
        bz_mm   = (int64_t)dec.dec_raw(16);
        step_mm = (int64_t)dec.dec_raw(16);
        uint32_t lo = dec.dec_raw(16), hi = dec.dec_raw(8);
        uint32_t nblk = lo | (hi << 16);
        moved_bits.resize(nblk);
        pcc3::BitEst b_mv;
        size_t nmv = 0;
        for (uint32_t i = 0; i < nblk; ++i) {
            int b = dec.dec_bit(b_mv.prob12());
            b_mv.update(b);
            moved_bits[i] = (uint8_t)b;
            if (b) ++nmv;
        }
        pcc3::BitEst b_nz[3], b_sg[3], b_mag[3][8];
        auto dec_s = [&](int ax) -> int16_t {
            int nz = dec.dec_bit(b_nz[ax].prob12()); b_nz[ax].update(nz);
            if (!nz) return 0;
            int sg = dec.dec_bit(b_sg[ax].prob12()); b_sg[ax].update(sg);
            int bits = 0;
            for (int k = 0; k < 7; ++k) {
                int cont = dec.dec_bit(b_mag[ax][k].prob12()); b_mag[ax][k].update(cont);
                if (!cont) break;
                bits = k + 1;
            }
            uint32_t mag = 0;
            if (bits == 1) mag = 1;
            else if (bits > 1) mag = (1u << (bits - 1)) | (uint32_t)dec.dec_raw(bits - 1);
            int32_t val = (int32_t)(mag + 1u);
            return (int16_t)(sg ? -val : val);
        };
        dx.resize(nmv); dy.resize(nmv); dz.resize(nmv);
        for (size_t i = 0; i < nmv; ++i) {
            dx[i] = dec_s(0); dy[i] = dec_s(1); dz[i] = dec_s(2);
        }
    }

    // Deterministic pure-integer rigid warp + sorted occupied block partition
    static void rigid_warp_and_partition(
        const int64_t* pX, const int64_t* pY, const int64_t* pZ, size_t np,
        const int32_t R_q16[9], const int32_t t_mm[3],
        int64_t bxy, int64_t bz,
        std::vector<int64_t>& wX, std::vector<int64_t>& wY, std::vector<int64_t>& wZ,
        std::vector<uint32_t>& pt_blk_idx, size_t& out_nblk)
    {
        wX.resize(np); wY.resize(np); wZ.resize(np);
        std::vector<std::pair<uint64_t, uint32_t>> kpt(np);
        for (size_t i = 0; i < np; ++i) {
            int64_t x = pX[i], y = pY[i], z = pZ[i];
            int64_t wx = (((int64_t)R_q16[0]*x + (int64_t)R_q16[1]*y + (int64_t)R_q16[2]*z + 32768LL) >> 16) + t_mm[0];
            int64_t wy = (((int64_t)R_q16[3]*x + (int64_t)R_q16[4]*y + (int64_t)R_q16[5]*z + 32768LL) >> 16) + t_mm[1];
            int64_t wz = (((int64_t)R_q16[6]*x + (int64_t)R_q16[7]*y + (int64_t)R_q16[8]*z + 32768LL) >> 16) + t_mm[2];
            wX[i] = wx; wY[i] = wy; wZ[i] = wz;
            kpt[i] = {blk_key(floor_div(wx, bxy), floor_div(wy, bxy), floor_div(wz, bz)), (uint32_t)i};
        }
        std::sort(kpt.begin(), kpt.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        pt_blk_idx.resize(np);
        uint32_t bi = 0;
        for (size_t i = 0; i < np; ) {
            uint64_t k = kpt[i].first;
            while (i < np && kpt[i].first == k) { pt_blk_idx[kpt[i].second] = bi; ++i; }
            ++bi;
        }
        out_nblk = bi;
    }

    // Encoder-only multi-scale discrete Block Optimal Transport solver
    static BlockFlow4D solve(
        const int64_t* pX, const int64_t* pY, const int64_t* pZ, size_t np,
        const int64_t* cX, const int64_t* cY, const int64_t* cZ, size_t nc,
        const int32_t R_q16[9], const int32_t t_mm[3], int64_t q_mm,
        int64_t bxy = 8000, int64_t bz = 4000)
    {
        BlockFlow4D bf;
        bf.bxy_mm = bxy; bf.bz_mm = bz;
        if (q_mm < 1) q_mm = 1;
        bf.step_mm = std::max<int64_t>(q_mm, 20);
        if (np == 0 || nc == 0) return bf;

        int64_t g0 = q_mm;
        int64_t g1 = std::max<int64_t>(q_mm * 2, 80);
        int64_t g2 = std::max<int64_t>(q_mm * 4, 200);

        auto build_set = [&](int64_t g) {
            std::vector<uint64_t> ks; ks.reserve(nc);
            for (size_t i = 0; i < nc; ++i)
                ks.push_back(blk_key(round_div(cX[i], g), round_div(cY[i], g), round_div(cZ[i], g)));
            std::sort(ks.begin(), ks.end());
            ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
            return ks;
        };
        auto has_key = [](const std::vector<uint64_t>& ks, uint64_t k) -> bool {
            return std::binary_search(ks.begin(), ks.end(), k);
        };
        auto set0 = build_set(g0);
        auto set1 = build_set(g1);
        auto set2 = (q_mm < 50) ? build_set(g2) : std::vector<uint64_t>{};

        std::vector<int64_t> wX, wY, wZ;
        std::vector<uint32_t> pt_blk;
        size_t nblk = 0;
        rigid_warp_and_partition(pX, pY, pZ, np, R_q16, t_mm, bxy, bz, wX, wY, wZ, pt_blk, nblk);
        std::vector<std::vector<uint32_t>> blk_pts(nblk);
        for (size_t i = 0; i < np; ++i) blk_pts[pt_blk[i]].push_back((uint32_t)i);

        bf.moved_bits.assign(nblk, 0);
        int64_t max_xy = std::min<int64_t>(30, std::max<int64_t>(6, 600 / bf.step_mm));
        int64_t max_z  = std::min<int64_t>(3,  std::max<int64_t>(1, 100 / bf.step_mm));
        int w0 = (q_mm >= 50) ? 4 : 3;
        int w1 = 2;
        int w2 = (q_mm >= 50) ? 0 : 1;
        int wsum = w0 + w1 + w2;

        for (size_t b = 0; b < nblk; ++b) {
            const auto& idxs = blk_pts[b];
            if (idxs.size() < 80) continue;
            size_t stride = std::max<size_t>(1, idxs.size() / 256);
            auto score_mm = [&](int64_t dmx, int64_t dmy, int64_t dmz) -> int {
                int sc = 0;
                for (size_t u = 0; u < idxs.size(); u += stride) {
                    size_t i = idxs[u];
                    int64_t x = wX[i] + dmx, y = wY[i] + dmy, z = wZ[i] + dmz;
                    if (has_key(set0, blk_key(round_div(x, g0), round_div(y, g0), round_div(z, g0)))) sc += w0;
                    if (w1 && has_key(set1, blk_key(round_div(x, g1), round_div(y, g1), round_div(z, g1)))) sc += w1;
                    if (w2 && has_key(set2, blk_key(round_div(x, g2), round_div(y, g2), round_div(z, g2)))) sc += w2;
                }
                return sc;
            };
            int base_sc = score_mm(0, 0, 0);
            int best_sc = base_sc;
            int64_t bx = 0, by = 0, bz_s = 0;
            int64_t cstep = std::max<int64_t>(2, max_xy / 3);
            for (int64_t sx = -max_xy; sx <= max_xy; sx += cstep)
                for (int64_t sy = -max_xy; sy <= max_xy; sy += cstep) {
                    if (sx == 0 && sy == 0) continue;
                    int s = score_mm(sx * bf.step_mm, sy * bf.step_mm, 0);
                    if (s > best_sc) { best_sc = s; bx = sx; by = sy; bz_s = 0; }
                }
            if (cstep > 2) {
                int64_t cx = bx, cy = by, ms = std::max<int64_t>(1, cstep / 2);
                for (int64_t sx = cx - cstep; sx <= cx + cstep; sx += ms)
                    for (int64_t sy = cy - cstep; sy <= cy + cstep; sy += ms) {
                        if (std::abs(sx) > max_xy || std::abs(sy) > max_xy) continue;
                        int s = score_mm(sx * bf.step_mm, sy * bf.step_mm, 0);
                        if (s > best_sc) { best_sc = s; bx = sx; by = sy; bz_s = 0; }
                    }
            }
            int64_t fx = bx, fy = by;
            for (int64_t sx = fx - 2; sx <= fx + 2; ++sx)
                for (int64_t sy = fy - 2; sy <= fy + 2; ++sy)
                    for (int64_t sz = -max_z; sz <= max_z; ++sz) {
                        if (std::abs(sx) > max_xy || std::abs(sy) > max_xy) continue;
                        if (sx == 0 && sy == 0 && sz == 0) continue;
                        int s = score_mm(sx * bf.step_mm, sy * bf.step_mm, sz * bf.step_mm);
                        if (s > best_sc) { best_sc = s; bx = sx; by = sy; bz_s = sz; }
                    }
            if ((best_sc - base_sc) * (int)stride >= 18 * wsum && (bx != 0 || by != 0 || bz_s != 0)) {
                bf.moved_bits[b] = 1;
                bf.dx.push_back((int16_t)bx);
                bf.dy.push_back((int16_t)by);
                bf.dz.push_back((int16_t)bz_s);
            }
        }
        return bf;
    }
};

struct Oct4DRefPyramid {
    struct LevelRef {
        std::vector<uint64_t> keys; // sorted 63-bit Morton parent keys at level d
        std::vector<uint8_t>  occ;  // 8-bit child occupancy mask
        static inline uint64_t morton3(uint32_t x, uint32_t y, uint32_t z) {
            auto sp = [](uint32_t v) -> uint64_t {
                uint64_t a = v & 0x1FFFFFull;
                a = (a | (a << 32)) & 0x1f00000000ffffull;
                a = (a | (a << 16)) & 0x1f0000ff0000ffull;
                a = (a | (a <<  8)) & 0x100f00f00f00f00full;
                a = (a | (a <<  4)) & 0x10c30c30c30c30c3ull;
                a = (a | (a <<  2)) & 0x1249249249249249ull;
                return a;
            };
            return (sp(x) << 2) | (sp(y) << 1) | sp(z);
        }
        inline uint8_t find_occ(uint32_t x, uint32_t y, uint32_t z) const {
            if (keys.empty()) return 0u;
            uint64_t k = morton3(x, y, z);
            size_t lo = 0, hi = keys.size();
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1;
                if (keys[mid] < k) lo = mid + 1; else hi = mid;
            }
            return (lo < keys.size() && keys[lo] == k) ? occ[lo] : 0u;
        }
    };
    std::vector<LevelRef> levels;

    static Oct4DRefPyramid build_from_warped(
        const int64_t* pX, const int64_t* pY, const int64_t* pZ, size_t np,
        const int32_t R_q16[9], const int32_t t_mm[3],
        int64_t xmin, int64_t ymin, int64_t zmin,
        uint64_t gx, uint64_t gy, uint64_t gz,
        int bx, int by, int bz,
        const BlockFlow4D* bf = nullptr)
    {
        Oct4DRefPyramid P;
        int max_b = std::max({bx, by, bz});
        if (max_b <= 0 || np == 0) return P;
        P.levels.resize((size_t)max_b);
        uint64_t limx = (bx > 0) ? (1ull << bx) : 1ull;
        uint64_t limy = (by > 0) ? (1ull << by) : 1ull;
        uint64_t limz = (bz > 0) ? (1ull << bz) : 1ull;

        struct U3 { uint32_t x, y, z; };
        std::vector<U3> pts;
        pts.reserve(np);
        if (bf && !bf->moved_bits.empty()) {
            std::vector<int64_t> wX, wY, wZ;
            std::vector<uint32_t> pt_blk;
            size_t nblk = 0;
            BlockFlow4D::rigid_warp_and_partition(
                pX, pY, pZ, np, R_q16, t_mm, bf->bxy_mm, bf->bz_mm, wX, wY, wZ, pt_blk, nblk);
            std::vector<int64_t> sx(nblk, 0), sy(nblk, 0), sz(nblk, 0);
            size_t mi = 0;
            for (size_t b = 0; b < nblk && b < bf->moved_bits.size(); ++b) {
                if (bf->moved_bits[b]) {
                    sx[b] = (int64_t)bf->dx[mi] * bf->step_mm;
                    sy[b] = (int64_t)bf->dy[mi] * bf->step_mm;
                    sz[b] = (int64_t)bf->dz[mi] * bf->step_mm;
                    ++mi;
                }
            }
            for (size_t i = 0; i < np; ++i) {
                uint32_t b = pt_blk[i];
                int64_t dx = (wX[i] + sx[b]) - xmin;
                int64_t dy = (wY[i] + sy[b]) - ymin;
                int64_t dz = (wZ[i] + sz[b]) - zmin;
                if (dx < 0 || dy < 0 || dz < 0) continue;
                uint64_t ux = ((uint64_t)dx + (gx >> 1)) / gx;
                uint64_t uy = ((uint64_t)dy + (gy >> 1)) / gy;
                uint64_t uz = ((uint64_t)dz + (gz >> 1)) / gz;
                if (ux >= limx || uy >= limy || uz >= limz) continue;
                pts.push_back({(uint32_t)ux, (uint32_t)uy, (uint32_t)uz});
            }
        } else {
            for (size_t i = 0; i < np; ++i) {
                int64_t x = pX[i], y = pY[i], z = pZ[i];
                int64_t wx = (((int64_t)R_q16[0]*x + (int64_t)R_q16[1]*y + (int64_t)R_q16[2]*z + 32768LL) >> 16) + t_mm[0];
                int64_t wy = (((int64_t)R_q16[3]*x + (int64_t)R_q16[4]*y + (int64_t)R_q16[5]*z + 32768LL) >> 16) + t_mm[1];
                int64_t wz = (((int64_t)R_q16[6]*x + (int64_t)R_q16[7]*y + (int64_t)R_q16[8]*z + 32768LL) >> 16) + t_mm[2];
                int64_t dx = wx - xmin, dy = wy - ymin, dz = wz - zmin;
                if (dx < 0 || dy < 0 || dz < 0) continue;
                uint64_t ux = ((uint64_t)dx + (gx >> 1)) / gx;
                uint64_t uy = ((uint64_t)dy + (gy >> 1)) / gy;
                uint64_t uz = ((uint64_t)dz + (gz >> 1)) / gz;
                if (ux >= limx || uy >= limy || uz >= limz) continue;
                pts.push_back({(uint32_t)ux, (uint32_t)uy, (uint32_t)uz});
            }
        }
        std::vector<std::pair<uint64_t, uint8_t>> tmp;
        tmp.reserve(pts.size());
        for (int d = 0; d < max_b; ++d) {
            tmp.clear();
            for (const auto& p : pts) {
                uint32_t px = (d + 1 < bx) ? (p.x >> (d + 1)) : 0u;
                uint32_t py = (d + 1 < by) ? (p.y >> (d + 1)) : 0u;
                uint32_t pz = (d + 1 < bz) ? (p.z >> (d + 1)) : 0u;
                uint8_t ox = (d < bx) ? (uint8_t)((p.x >> d) & 1u) : 0u;
                uint8_t oy = (d < by) ? (uint8_t)((p.y >> d) & 1u) : 0u;
                uint8_t oz = (d < bz) ? (uint8_t)((p.z >> d) & 1u) : 0u;
                uint8_t o = (uint8_t)((ox << 2) | (oy << 1) | oz);
                tmp.push_back({LevelRef::morton3(px, py, pz), (uint8_t)(1u << o)});
            }
            std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            auto& L = P.levels[(size_t)d];
            L.keys.reserve(tmp.size());
            L.occ.reserve(tmp.size());
            for (size_t i = 0; i < tmp.size(); ) {
                uint64_t pk = tmp[i].first;
                uint8_t mask = 0;
                while (i < tmp.size() && tmp[i].first == pk) { mask |= tmp[i].second; ++i; }
                L.keys.push_back(pk);
                L.occ.push_back(mask);
            }
        }
        return P;
    }
};

class OctreeCheckerboardV6 {
public:
    static constexpr uint8_t MAGIC    = 0xC9; // Legacy PCC4 OctV6 (level-reset)
    static constexpr uint8_t MAGIC_RG = 0xCA; // PCC6 Real-Space RG Cross-Scale Flow

    static constexpr int8_t NB26[26][3] = {
        {-1,0,0}, {1,0,0}, {0,-1,0}, {0,1,0}, {0,0,-1}, {0,0,1},
        {-1,-1,0}, {-1,1,0}, {1,-1,0}, {1,1,0},
        {-1,0,-1}, {-1,0,1}, {1,0,-1}, {1,0,1},
        {0,-1,-1}, {0,-1,1}, {0,1,-1}, {0,1,1},
        {-1,-1,-1}, {-1,-1,1}, {-1,1,-1}, {-1,1,1},
        {1,-1,-1},  {1,-1,1},  {1,1,-1},  {1,1,1}
    };
    static constexpr int8_t KNIGHT24[24][3] = {
        {-2,-1,0},{-2,1,0},{2,-1,0},{2,1,0},{-2,0,-1},{-2,0,1},{2,0,-1},{2,0,1},
        {-1,-2,0},{1,-2,0},{-1,2,0},{1,2,0},{0,-2,-1},{0,-2,1},{0,2,-1},{0,2,1},
        {-1,0,-2},{1,0,-2},{-1,0,2},{1,0,2},{0,-1,-2},{0,1,-2},{0,-1,2},{0,1,2}
    };
    static constexpr int8_t EXTRA30[30][3] = {
        {-2,0,0},{2,0,0},{0,-2,0},{0,2,0},{0,0,-2},{0,0,2},
        {-2,-1,-1},{-2,-1,1},{-2,1,-1},{-2,1,1},{ 2,-1,-1},{ 2,-1,1},{ 2,1,-1},{ 2,1,1},
        {-1,-2,-1},{-1,-2,1},{ 1,-2,-1},{ 1,-2,1},{-1, 2,-1},{-1, 2,1},{ 1, 2,-1},{ 1, 2,1},
        {-1,-1,-2},{-1, 1,-2},{ 1,-1,-2},{ 1, 1,-2},{-1,-1, 2},{-1, 1, 2},{ 1,-1, 2},{ 1, 1, 2}
    };
    static constexpr uint8_t PHASE_OCT[8] = {0, 3, 5, 6, 1, 2, 4, 7};
    static constexpr uint8_t OCT_PHASE[8] = {0, 4, 5, 1, 6, 2, 3, 7};

    static inline int off_to_nb26(int dx, int dy, int dz) {
        if (!dx && !dy && !dz) return 26;
        for (int j = 0; j < 26; ++j) if (NB26[j][0]==dx && NB26[j][1]==dy && NB26[j][2]==dz) return j;
        return 26;
    }
    static inline int off_to_kn24(int dx, int dy, int dz) {
        for (int j = 0; j < 24; ++j) if (KNIGHT24[j][0]==dx && KNIGHT24[j][1]==dy && KNIGHT24[j][2]==dz) return j;
        return 0;
    }
    static inline int off_to_ex30(int dx, int dy, int dz) {
        for (int j = 0; j < 30; ++j) if (EXTRA30[j][0]==dx && EXTRA30[j][1]==dy && EXTRA30[j][2]==dz) return j;
        return 0;
    }
    static inline int off_to_p5(int dx, int dy, int dz) {
        for (int j = 0; j < 6; ++j) if (EXTRA30[j][0]==dx && EXTRA30[j][1]==dy && EXTRA30[j][2]==dz) return j;
        for (int j = 0; j < 24; ++j) if (KNIGHT24[j][0]==dx && KNIGHT24[j][1]==dy && KNIGHT24[j][2]==dz) return 6 + j;
        return 0;
    }

    struct OhGroup {
        static constexpr int8_t PERMS[6][3] = {
            {0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}
        };
        uint8_t perm26[48][26];
        uint8_t perm24[48][24];
        uint8_t perm30[48][30];
        uint8_t perm_p5[48][30];
        uint8_t face_canon_id[64];
        uint8_t face_best_sym[64];

        static void apply_sym(int s, int x, int y, int z, int& ox, int& oy, int& oz) {
            int p = s >> 3, fl = s & 7;
            int in[3] = {x, y, z}, out[3];
            for (int a = 0; a < 3; ++a) {
                int v = in[PERMS[p][a]];
                if ((fl >> a) & 1) v = -v;
                out[a] = v;
            }
            ox = out[0]; oy = out[1]; oz = out[2];
        }

        OhGroup() {
            for (int s = 0; s < 48; ++s) {
                for (int k = 0; k < 26; ++k) {
                    int ox, oy, oz; apply_sym(s, NB26[k][0], NB26[k][1], NB26[k][2], ox, oy, oz);
                    perm26[s][k] = (uint8_t)off_to_nb26(ox, oy, oz);
                }
                for (int k = 0; k < 24; ++k) {
                    int ox, oy, oz; apply_sym(s, KNIGHT24[k][0], KNIGHT24[k][1], KNIGHT24[k][2], ox, oy, oz);
                    perm24[s][k] = (uint8_t)off_to_kn24(ox, oy, oz);
                }
                for (int k = 0; k < 30; ++k) {
                    int ox, oy, oz; apply_sym(s, EXTRA30[k][0], EXTRA30[k][1], EXTRA30[k][2], ox, oy, oz);
                    perm30[s][k] = (uint8_t)off_to_ex30(ox, oy, oz);
                }
                for (int k = 0; k < 6; ++k) {
                    int ox, oy, oz; apply_sym(s, EXTRA30[k][0], EXTRA30[k][1], EXTRA30[k][2], ox, oy, oz);
                    perm_p5[s][k] = (uint8_t)off_to_p5(ox, oy, oz);
                }
                for (int k = 0; k < 24; ++k) {
                    int ox, oy, oz; apply_sym(s, KNIGHT24[k][0], KNIGHT24[k][1], KNIGHT24[k][2], ox, oy, oz);
                    perm_p5[s][6 + k] = (uint8_t)off_to_p5(ox, oy, oz);
                }
            }
            std::vector<uint8_t> reps;
            for (int m = 0; m < 64; ++m) {
                uint8_t best_m = 255, best_s = 0;
                for (int s = 0; s < 48; ++s) {
                    uint8_t tm = 0;
                    for (int k = 0; k < 6; ++k) if ((m >> perm26[s][k]) & 1) tm |= (uint8_t)(1u << k);
                    if (tm < best_m) { best_m = tm; best_s = (uint8_t)s; }
                }
                face_best_sym[m] = best_s;
                int id = -1;
                for (size_t i = 0; i < reps.size(); ++i) if (reps[i] == best_m) { id = (int)i; break; }
                if (id < 0) { id = (int)reps.size(); reps.push_back(best_m); }
                face_canon_id[m] = (uint8_t)id;
            }
        }
    };

    struct CL { uint8_t p_off, c_oct, c_phase; };
    struct Tables {
        CL cl26[8][26], cl_kn[8][24], cl_ex[8][30];
        uint8_t canon_p[8][26], canon_p5[8][30];
        uint8_t kn_edges[8][12], n_kn_edges[8];
        OhGroup oh;

        static CL make_cl(int ox, int oy, int oz, int rdx, int rdy, int rdz) {
            int cx = ox + rdx, cy = oy + rdy, cz = oz + rdz;
            int pdx = (cx >= 0) ? (cx >> 1) : -((-cx + 1) >> 1);
            int pdy = (cy >= 0) ? (cy >> 1) : -((-cy + 1) >> 1);
            int pdz = (cz >= 0) ? (cz >> 1) : -((-cz + 1) >> 1);
            int ncx = cx - pdx * 2, ncy = cy - pdy * 2, ncz = cz - pdz * 2;
            uint8_t coct = (uint8_t)((ncx << 2) | (ncy << 1) | ncz);
            return {(uint8_t)off_to_nb26(pdx, pdy, pdz), coct, OCT_PHASE[coct]};
        }
        Tables() {
            for (int ph = 0; ph < 8; ++ph) {
                int o = PHASE_OCT[ph];
                int ox = (o>>2)&1, oy = (o>>1)&1, oz = o&1;
                int sx = ox?1:-1, sy = oy?1:-1, sz = oz?1:-1;
                uint8_t ke = 0;
                for (int k = 0; k < 26; ++k) {
                    int rdx = NB26[k][0]*sx, rdy = NB26[k][1]*sy, rdz = NB26[k][2]*sz;
                    canon_p[o][k] = (uint8_t)off_to_nb26(rdx, rdy, rdz);
                    cl26[o][k] = make_cl(ox, oy, oz, rdx, rdy, rdz);
                    if (k >= 6 && k < 18 && cl26[o][k].c_phase < ph) kn_edges[ph][ke++] = (uint8_t)k;
                }
                n_kn_edges[ph] = ke;
                for (int k = 0; k < 24; ++k) {
                    cl_kn[o][k] = make_cl(ox, oy, oz, KNIGHT24[k][0]*sx, KNIGHT24[k][1]*sy, KNIGHT24[k][2]*sz);
                    canon_p5[o][6 + k] = (uint8_t)off_to_p5(KNIGHT24[k][0]*sx, KNIGHT24[k][1]*sy, KNIGHT24[k][2]*sz);
                }
                for (int k = 0; k < 6; ++k)
                    canon_p5[o][k] = (uint8_t)off_to_p5(EXTRA30[k][0]*sx, EXTRA30[k][1]*sy, EXTRA30[k][2]*sz);
                for (int k = 0; k < 30; ++k)
                    cl_ex[o][k] = make_cl(ox, oy, oz, EXTRA30[k][0]*sx, EXTRA30[k][1]*sy, EXTRA30[k][2]*sz);
            }
        }
    };
    static const Tables& tables() { static const Tables t; return t; }

    template <bool USE_4D = false>
    struct PhaseBufT {
        static constexpr int NF = 180;
        static constexpr int NF_T = 32;
        static constexpr int NMIX = USE_4D ? 14 : 11;
        bool use_rg = false;
        bool has_pe = false, has_po = false;
        OctAdaConv3D<NF> conv_oh[10];
        OctAdaConv3D<NF> conv_oh_pe[10], conv_oh_po[10];
        OctAdaConv3D<NF> conv_ori[8];
        OctAdaConv3D<NF> conv_ori_pe[8], conv_ori_po[8];
        OctAdaConv3D<NF_T> conv_t;
        OctKtTable t0, t1, t2, t3, t4, t5, t6, t_oh, t_oh2, t_tmp0, t_tmp1;
        OctKtTable t_oh_pe, t_oh_po, t_oh2_pe, t_oh2_po;
        OctCleanMixer<NMIX> mix;
        SseTable sse;

        explicit PhaseBufT(bool rg = false)
            : use_rg(rg),
              t0(65536), t1(65536), t2(32768), t3(16384), t4(16384), t5(4096), t6(512),
              t_oh(16384), t_oh2(4096), t_tmp0(USE_4D ? 4096 : 1), t_tmp1(USE_4D ? 8192 : 1),
              t_oh_pe(rg ? 16384 : 1), t_oh_po(rg ? 16384 : 1),
              t_oh2_pe(rg ? 4096 : 1), t_oh2_po(rg ? 4096 : 1),
              mix(64), sse(64) {}

        void reset_level() {
            if (!use_rg) t_oh2.reset(4096);
            if constexpr (USE_4D) { t_tmp0.reset(4096); t_tmp1.reset(8192); conv_t.reset(); }
        }

        void save_rg(int ph) {
            if (!use_rg) return;
            if (ph == 3) {
                for (int r = 0; r < 10; ++r) conv_oh_pe[r]  = conv_oh[r];
                for (int r = 0; r < 8;  ++r) conv_ori_pe[r] = conv_ori[r];
                t_oh_pe = t_oh; t_oh2_pe = t_oh2;
                has_pe = true;
            } else if (ph == 7) {
                for (int r = 0; r < 10; ++r) conv_oh_po[r]  = conv_oh[r];
                for (int r = 0; r < 8;  ++r) conv_ori_po[r] = conv_ori[r];
                t_oh_po = t_oh; t_oh2_po = t_oh2;
                has_po = true;
            }
        }

        void reset_phase(int ph, size_t M) {
            bool is_e = (ph < 4);
            bool have = use_rg && (is_e ? has_pe : has_po);
            if (ph == 0 || ph == 4) {
                if (have) {
                    for (int r = 0; r < 10; ++r) {
                        conv_oh[r] = is_e ? conv_oh_pe[r] : conv_oh_po[r];
                        conv_oh[r].soft_warm(256);
                    }
                    for (int r = 0; r < 8; ++r) {
                        conv_ori[r] = is_e ? conv_ori_pe[r] : conv_ori_po[r];
                        conv_ori[r].soft_warm(256);
                    }
                } else {
                    for (int r = 0; r < 10; ++r) conv_oh[r].reset();
                    for (int r = 0; r < 8;  ++r) conv_ori[r].reset();
                }
            } else {
                for (int r = 0; r < 10; ++r) conv_oh[r].soft_warm(512);
                if (use_rg) {
                    for (int r = 0; r < 8; ++r) conv_ori[r].soft_warm(256);
                } else {
                    for (int r = 0; r < 8; ++r) conv_ori[r].reset();
                }
            }
            t0.reset(65536); t1.reset(65536); t2.reset(32768);
            t3.reset(16384); t4.reset(16384); t5.reset(4096); t6.reset(512);
            if (use_rg) {
                if (ph == 0 || ph == 4) {
                    if (have) {
                        t_oh  = is_e ? t_oh_pe  : t_oh_po;  t_oh.soft_decay(2);
                        t_oh2 = is_e ? t_oh2_pe : t_oh2_po; t_oh2.soft_decay(2);
                    } else {
                        t_oh.reset(16384); t_oh2.reset(4096);
                    }
                } else {
                    t_oh.soft_decay(2);
                    t_oh2.soft_decay(2);
                }
            } else {
                t_oh.reset(16384);
                if (ph == 0 || ph == 4) t_oh2.reset(4096);
                else t_oh2.soft_decay(2);
            }
            if constexpr (USE_4D) {
                if (ph == 0 || ph == 4) { conv_t.reset(); t_tmp0.reset(4096); t_tmp1.reset(8192); }
                else { conv_t.soft_warm(512); t_tmp0.soft_decay(2); t_tmp1.soft_decay(2); }
            }
            int n_mc = (M >= 8192) ? 64 : ((M >= 1024) ? 16 : 4);
            mix.reset(n_mc);
            sse = SseTable(n_mc);
        }
    };
    using PhaseBuf = PhaseBufT<false>;

    template <typename Coder, bool IS_ENC, bool USE_4D = false>
    static void process_level(Coder& rc, int d,
                              const std::vector<uint32_t>& nx,
                              const std::vector<uint32_t>& ny,
                              const std::vector<uint32_t>& nz,
                              const std::vector<uint8_t>& true_occ,
                              const std::vector<uint8_t>& is_single_in,
                              const std::vector<uint32_t>& single_x,
                              const std::vector<uint32_t>& single_y,
                              const std::vector<uint32_t>& single_z,
                              std::vector<uint8_t>& dec_occ,
                              std::vector<uint8_t>& was_idcm,
                              std::vector<uint32_t>& idcm_out_x,
                              std::vector<uint32_t>& idcm_out_y,
                              std::vector<uint32_t>& idcm_out_z,
                              int bx, int by, int bz,
                              PhaseBufT<USE_4D>& buf,
                              BitEst idcm_flag[32],
                              BitEst idcm_bit[3][16],
                              const Oct4DRefPyramid* ref4d = nullptr) {
        const size_t M = nx.size();
        dec_occ.assign(M, 0);
        was_idcm.assign(M, 0);
        if (M == 0) return;

        int ax = (d < bx) ? 1 : 0, ay = (d < by) ? 1 : 0, az = (d < bz) ? 1 : 0;

        OctNodeMap nmap;
        nmap.reset(M);
        for (size_t i = 0; i < M; ++i) nmap.insert(nx[i], ny[i], nz[i], (int32_t)i);

        std::vector<int32_t> pnb(M * 26, -1);
        std::vector<uint8_t> pcnt26(M, 0);
        for (size_t i = 0; i < M; ++i) {
            uint32_t x = nx[i], y = ny[i], z = nz[i];
            int32_t* row = pnb.data() + i * 26;
            uint8_t cnt = 0;
            for (int k = 0; k < 26; ++k) {
                int64_t tx = (int64_t)x + NB26[k][0], ty = (int64_t)y + NB26[k][1], tz = (int64_t)z + NB26[k][2];
                if (tx < 0 || ty < 0 || tz < 0) { row[k] = -1; continue; }
                int32_t idx = nmap.find((uint32_t)tx, (uint32_t)ty, (uint32_t)tz);
                row[k] = idx;
                if (idx >= 0) ++cnt;
            }
            pcnt26[i] = cnt;
        }

        if (d >= 2 && d <= 12) {
            for (size_t i = 0; i < M; ++i) {
                if (pcnt26[i] != 0) continue;
                BitEst& bm = idcm_flag[std::min(31, d - 2)];
                int is_dir = 0;
                if constexpr (IS_ENC) { is_dir = is_single_in[i]; rc.enc_bit(bm.prob12(), is_dir); }
                else is_dir = rc.dec_bit(bm.prob12());
                bm.update(is_dir, 7);
                if (is_dir) {
                    was_idcm[i] = 1;
                    uint32_t coords[3] = {nx[i], ny[i], nz[i]};
                    uint32_t src[3] = {0, 0, 0};
                    if constexpr (IS_ENC) { src[0] = single_x[i]; src[1] = single_y[i]; src[2] = single_z[i]; }
                    int abits[3] = {bx, by, bz};
                    for (int a = 0; a < 3; ++a) {
                        for (int b = d; b >= 0; --b) {
                            if (b >= abits[a]) continue;
                            BitEst& bb = idcm_bit[a][std::min(15, b)];
                            int bit = 0;
                            if constexpr (IS_ENC) { bit = (int)((src[a] >> b) & 1u); rc.enc_bit(bb.prob12(), bit); }
                            else bit = rc.dec_bit(bb.prob12());
                            bb.update(bit, 7);
                            coords[a] = (coords[a] << 1) | (uint32_t)bit;
                        }
                    }
                    if constexpr (!IS_ENC) {
                        idcm_out_x.push_back(coords[0]);
                        idcm_out_y.push_back(coords[1]);
                        idcm_out_z.push_back(coords[2]);
                    }
                }
            }
        }
        if constexpr (IS_ENC) { (void)idcm_out_x; (void)idcm_out_y; (void)idcm_out_z; }
        else { (void)true_occ; (void)is_single_in; (void)single_x; (void)single_y; (void)single_z; }

        std::vector<uint32_t> p5_mask(M, 0);
        const bool use_p5 = (M >= 64);
        if (use_p5) {
            for (size_t i = 0; i < M; ++i) {
                if (was_idcm[i]) continue;
                uint32_t m = 0;
                uint32_t x = nx[i], y = ny[i], z = nz[i];
                for (int k = 0; k < 6; ++k) {
                    int64_t tx = (int64_t)x + EXTRA30[k][0], ty = (int64_t)y + EXTRA30[k][1], tz = (int64_t)z + EXTRA30[k][2];
                    if (tx >= 0 && ty >= 0 && tz >= 0 && nmap.find((uint32_t)tx, (uint32_t)ty, (uint32_t)tz) >= 0) m |= (1u << k);
                }
                for (int k = 0; k < 24; ++k) {
                    int64_t tx = (int64_t)x + KNIGHT24[k][0], ty = (int64_t)y + KNIGHT24[k][1], tz = (int64_t)z + KNIGHT24[k][2];
                    if (tx >= 0 && ty >= 0 && tz >= 0 && nmap.find((uint32_t)tx, (uint32_t)ty, (uint32_t)tz) >= 0) m |= (1u << (6 + k));
                }
                p5_mask[i] = m;
            }
        }

        int active_phases[8];
        int n_act_ph = 0;
        for (int ph = 0; ph < 8; ++ph) {
            uint8_t o = PHASE_OCT[ph];
            if (!ax && ((o >> 2) & 1)) continue;
            if (!ay && ((o >> 1) & 1)) continue;
            if (!az && (o & 1)) continue;
            active_phases[n_act_ph++] = ph;
        }

        const auto& T = tables();
        const auto& OH = T.oh;
        const int n_mc = (M >= 8192) ? 64 : ((M >= 1024) ? 16 : 4);
        std::vector<uint8_t> r_self;
        std::vector<std::array<uint8_t, 6>> r_nb6;
        bool has_ref_lvl = false;
        if constexpr (USE_4D) {
            if (ref4d && d >= 0 && (size_t)d < ref4d->levels.size() && !ref4d->levels[(size_t)d].keys.empty()) {
                has_ref_lvl = true;
                const auto& RL = ref4d->levels[(size_t)d];
                r_self.resize(M, 0u);
                r_nb6.resize(M);
                static constexpr int8_t F6[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
                for (size_t i = 0; i < M; ++i) {
                    uint32_t x = nx[i], y = ny[i], z = nz[i];
                    r_self[i] = RL.find_occ(x, y, z);
                    for (int k = 0; k < 6; ++k) {
                        int32_t qx = (int32_t)x + F6[k][0];
                        int32_t qy = (int32_t)y + F6[k][1];
                        int32_t qz = (int32_t)z + F6[k][2];
                        r_nb6[i][k] = (qx >= 0 && qy >= 0 && qz >= 0) ? RL.find_occ((uint32_t)qx, (uint32_t)qy, (uint32_t)qz) : 0u;
                    }
                }
            }
        }
        (void)ref4d; (void)has_ref_lvl;

        uint8_t coded_mask = 0u;
        buf.reset_level();

        for (int pi = 0; pi < n_act_ph; ++pi) {
            int ph = active_phases[pi];
            uint8_t o = PHASE_OCT[ph];
            bool is_last_phase = (pi == n_act_ph - 1);
            buf.reset_phase(ph, M);

            const CL* cl26 = T.cl26[o];
            const CL* cl_kn = T.cl_kn[o];
            const CL* cl_ex = T.cl_ex[o];
            const uint8_t* cp = T.canon_p[o];
            const uint8_t* cp5 = T.canon_p5[o];
            const uint8_t* ke_idx = T.kn_edges[ph];
            const int n_ke = T.n_kn_edges[ph];

            for (size_t i = 0; i < M; ++i) {
                if (was_idcm[i]) continue;
                if (is_last_phase && dec_occ[i] == 0) {
                    dec_occ[i] |= (uint8_t)(1u << o);
                    continue;
                }

                const int32_t* row = pnb.data() + i * 26;
                int8_t feat[PhaseBuf::NF];
                uint32_t p6 = 0;
                for (int k = 0; k < 26; ++k) {
                    bool occ = (row[cp[k]] >= 0);
                    feat[k] = occ ? 1 : -1;
                    if (k < 6 && occ) p6 |= (1u << k);
                }
                uint32_t p_touch_10 = ((row[cp[1]] >= 0) ? 1u : 0u)
                                    | ((row[cp[3]] >= 0) ? 2u : 0u)
                                    | ((row[cp[5]] >= 0) ? 4u : 0u)
                                    | ((row[cp[0]] >= 0) ? 8u : 0u)
                                    | ((row[cp[2]] >= 0) ? 16u : 0u)
                                    | ((row[cp[4]] >= 0) ? 32u : 0u)
                                    | ((row[cp[9]] >= 0) ? 64u : 0u)
                                    | ((row[cp[13]] >= 0) ? 128u : 0u)
                                    | ((row[cp[17]] >= 0) ? 256u : 0u)
                                    | ((row[cp[25]] >= 0) ? 512u : 0u);
                uint32_t pf_touch3 = p_touch_10 & 7u;

                auto eval_cl = [&](const CL& c) -> int8_t {
                    int32_t pidx = (c.p_off == 26) ? (int32_t)i : row[c.p_off];
                    if (pidx < 0) return -1;
                    if (was_idcm[(size_t)pidx]) return 0;
                    if (c.c_phase < ph || (c.c_phase == ph && pidx < (int32_t)i))
                        return ((dec_occ[(size_t)pidx] >> c.c_oct) & 1u) ? 1 : -1;
                    return 0;
                };

                uint32_t c_face6 = 0, c_corn8 = 0;
                int cf_cnt = 0;
                for (int k = 0; k < 26; ++k) {
                    int8_t v = eval_cl(cl26[k]);
                    feat[26 + k] = v;
                    if (v == 1) {
                        if (k < 6) { c_face6 |= (1u << k); ++cf_cnt; }
                        else if (k >= 18) c_corn8 |= (1u << (k - 18));
                    }
                }
                uint32_t c_edge_pack = 0;
                for (int j = 0; j < n_ke; ++j)
                    if (feat[26 + ke_idx[j]] == 1) c_edge_pack |= (1u << j);

                uint32_t kn_face6 = 0;
                for (int k = 0; k < 24; ++k) {
                    int8_t v = eval_cl(cl_kn[k]);
                    feat[52 + k] = v;
                    if (v == 1) {
                        int grp = (k < 8) ? ((k & 2) ? 1 : 0) : ((k < 16) ? ((k & 2) ? 3 : 2) : ((k & 2) ? 5 : 4));
                        kn_face6 |= (1u << grp);
                    }
                }
                for (int k = 0; k < 30; ++k) feat[76 + k] = eval_cl(cl_ex[k]);

                uint32_t pm = p5_mask[i];
                uint32_t p_ax2_canon = 0;
                if (use_p5) {
                    for (int k = 0; k < 30; ++k) {
                        bool occ = ((pm >> cp5[k]) & 1u) != 0;
                        feat[106 + k] = occ ? 1 : -1;
                        if (k < 6 && occ) p_ax2_canon |= (1u << k);
                    }
                } else {
                    for (int k = 0; k < 30; ++k) feat[106 + k] = 0;
                }

                for (int k = 0; k < 12; ++k) {
                    int32_t pidx = row[cp[6 + k]];
                    int8_t v = 0;
                    if (pidx < 0) v = -1;
                    else if (pidx < (int32_t)i && !was_idcm[(size_t)pidx]) v = ((dec_occ[(size_t)pidx] >> o) & 1u) ? 1 : -1;
                    feat[136 + k] = v;
                }

                int sib_cnt = __builtin_popcount((unsigned)dec_occ[i]);
                auto fill_nonlinear = [&](int8_t f[PhaseBuf::NF]) {
                    f[148] = (f[26+0]==1 && f[26+1]==1) ? 1 : 0;
                    f[149] = (f[26+2]==1 && f[26+3]==1) ? 1 : 0;
                    f[150] = (f[26+4]==1 && f[26+5]==1) ? 1 : 0;
                    f[151] = (f[26+0]==-1 && f[26+1]==-1) ? 1 : 0;
                    f[152] = (f[26+2]==-1 && f[26+3]==-1) ? 1 : 0;
                    f[153] = (f[26+4]==-1 && f[26+5]==-1) ? 1 : 0;
                    f[154] = (f[0]==1 && f[1]==1) ? 1 : 0;
                    f[155] = (f[2]==1 && f[3]==1) ? 1 : 0;
                    f[156] = (f[4]==1 && f[5]==1) ? 1 : 0;
                    f[157] = (f[0]==-1 && f[1]==-1) ? 1 : 0;
                    f[158] = (f[2]==-1 && f[3]==-1) ? 1 : 0;
                    f[159] = (f[4]==-1 && f[5]==-1) ? 1 : 0;
                    for (int a = 0; a < 6; ++a) f[160 + a] = (int8_t)(f[a] * f[106 + a]);
                    for (int a = 0; a < 6; ++a) f[166 + a] = (int8_t)(f[26 + a] * f[76 + a]);
                    int in_xy = (f[26+0]==1)+(f[26+1]==1)+(f[26+2]==1)+(f[26+3]==1);
                    int in_xz = (f[26+0]==1)+(f[26+1]==1)+(f[26+4]==1)+(f[26+5]==1);
                    int in_yz = (f[26+2]==1)+(f[26+3]==1)+(f[26+4]==1)+(f[26+5]==1);
                    f[172] = (f[153] && in_xy >= 2) ? 1 : 0;
                    f[173] = (f[152] && in_xz >= 2) ? 1 : 0;
                    f[174] = (f[151] && in_yz >= 2) ? 1 : 0;
                    f[175] = (sib_cnt == 0) ? 1 : -1;
                    f[176] = (sib_cnt == 1) ? 1 : -1;
                    f[177] = (sib_cnt == 2) ? 1 : -1;
                    f[178] = (sib_cnt >= 3) ? 1 : -1;
                    f[179] = 1;
                };
                fill_nonlinear(feat);

                uint32_t oh_key6 = (ph >= 4) ? c_face6 : p6;
                int cid = (int)OH.face_canon_id[oh_key6];
                int sym = (int)OH.face_best_sym[oh_key6];
                const uint8_t* p26 = OH.perm26[sym];
                const uint8_t* p24 = OH.perm24[sym];
                const uint8_t* p30 = OH.perm30[sym];
                const uint8_t* pp5 = OH.perm_p5[sym];

                int8_t feat_oh[PhaseBuf::NF];
                for (int k = 0; k < 26; ++k) feat_oh[k]       = feat[p26[k]];
                for (int k = 0; k < 26; ++k) feat_oh[26 + k]  = feat[26 + p26[k]];
                for (int k = 0; k < 24; ++k) feat_oh[52 + k]  = feat[52 + p24[k]];
                for (int k = 0; k < 30; ++k) feat_oh[76 + k]  = feat[76 + p30[k]];
                for (int k = 0; k < 30; ++k) feat_oh[106 + k] = feat[106 + pp5[k]];
                for (int k = 0; k < 12; ++k) feat_oh[136 + k] = feat[136 + (p26[6 + k] - 6)];
                fill_nonlinear(feat_oh);

                int sib_bin = (sib_cnt == 0) ? 0 : (sib_cnt == 1 ? 1 : (sib_cnt == 2 ? 2 : 3));
                size_t k_oh = 0, k_oh2 = 0;
                uint32_t pf_oh = 0;
                for (int k = 0; k < 6; ++k) if (feat_oh[k] == 1) pf_oh |= (1u << k);
                if (ph >= 4) {
                    uint32_t corn_oh = 0;
                    for (int k = 0; k < 8; ++k) if (feat_oh[26 + 18 + k] == 1) corn_oh |= (1u << k);
                    uint32_t edge_oh = 0;
                    for (int k = 0; k < 12; ++k) if (feat_oh[26 + 6 + k] == 1) edge_oh |= (1u << k);
                    if (ph == 4) {
                        k_oh = (((size_t)cid << 10) | ((size_t)corn_oh << 2) | (size_t)(pf_oh & 3u)) & 16383u;
                    } else {
                        uint32_t eh = ((edge_oh * 2654435761u) >> 22) & 1023u;
                        k_oh = (((size_t)cid << 10) | (size_t)eh) & 16383u;
                    }
                    k_oh2 = (((size_t)cid << 8) | ((size_t)pf_oh << 2) | (size_t)sib_bin) & 4095u;
                } else {
                    uint32_t ce_oh = 0;
                    for (int k = 0; k < 12; ++k) if (feat_oh[26 + 6 + k] == 1) ce_oh |= (1u << k);
                    uint32_t ax_oh = 0;
                    for (int k = 0; k < 6; ++k) if (feat_oh[106 + k] == 1) ax_oh |= (1u << k);
                    uint32_t h = ((ce_oh ^ (ax_oh << 6)) * 2654435761u) >> 22;
                    k_oh = (((size_t)cid << 10) | (size_t)(h & 1023u)) & 16383u;
                    k_oh2 = (((size_t)cid << 8) | ((size_t)ax_oh << 2) | (size_t)sib_bin) & 4095u;
                }

                uint32_t d2_raw6 = 0;
                static constexpr int8_t CAUSAL6[6] = {0, 2, 4, 6, 10, 14};
                for (int j = 0; j < 6; ++j) {
                    int32_t pidx = row[CAUSAL6[j]];
                    if (pidx >= 0 && pidx < (int32_t)i && !was_idcm[(size_t)pidx] && ((dec_occ[(size_t)pidx] >> o) & 1u))
                        d2_raw6 |= (1u << j);
                }

                size_t k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, k5 = 0, k6 = 0;
                if (ph == 0) {
                    k0 = ((size_t)p_touch_10 << 6) | (size_t)d2_raw6;
                    k1 = ((size_t)p6 << 6) | (size_t)d2_raw6;
                    k2 = ((size_t)p6 << 6) | (size_t)p_ax2_canon;
                    k3 = ((size_t)p_touch_10 << 3) | (size_t)(d2_raw6 & 7u);
                    uint32_t pe12 = 0;
                    for (int k = 6; k < 18; ++k) if (feat[k] == 1) pe12 |= (1u << (k - 6));
                    k4 = (((pe12 ^ (p_ax2_canon << 6)) * 2654435761u) >> 18) & 16383u;
                } else if (ph == 1) {
                    k0 = ((size_t)c_edge_pack << 12) | ((size_t)p6 << 6) | (size_t)d2_raw6;
                    k1 = ((size_t)c_edge_pack << 10) | (size_t)p_touch_10;
                    k2 = ((size_t)c_edge_pack << 6)  | (size_t)p6;
                    k3 = ((size_t)c_edge_pack << 6)  | (size_t)d2_raw6;
                    k4 = ((size_t)c_edge_pack << 6)  | (size_t)p_ax2_canon;
                } else if (ph == 2) {
                    k0 = ((size_t)c_edge_pack << 6) | (size_t)p6;
                    k1 = ((size_t)c_edge_pack << 6) | (size_t)d2_raw6;
                    k2 = ((size_t)c_edge_pack << 3) | (size_t)pf_touch3;
                    k3 = ((size_t)p_touch_10 << 3)  | (size_t)(d2_raw6 & 7u);
                    k4 = ((size_t)c_edge_pack << 6) | (size_t)p_ax2_canon;
                } else if (ph == 3) {
                    k0 = ((size_t)c_edge_pack << 3) | (size_t)pf_touch3;
                    k1 = ((size_t)c_edge_pack << 3) | (size_t)(d2_raw6 & 7u);
                    k2 = (size_t)c_edge_pack;
                    k3 = ((size_t)p6 << 6) | (size_t)d2_raw6;
                    k4 = (((size_t)dec_occ[i] << 6) | (size_t)p6) & 16383u;
                } else if (ph == 4) {
                    k0 = ((size_t)c_face6 << 8) | (size_t)c_corn8;
                    k1 = ((size_t)c_face6 << 6) | (size_t)p6;
                    k2 = ((size_t)c_face6 << 6) | (size_t)d2_raw6;
                    k3 = ((size_t)c_face6 << 6) | (size_t)kn_face6;
                    k4 = ((size_t)c_face6 << 8) | (size_t)dec_occ[i];
                } else if (ph == 5) {
                    k0 = ((size_t)c_face6 << 10) | ((size_t)c_edge_pack << 6) | (size_t)p6;
                    k1 = ((size_t)c_face6 << 8)  | (size_t)c_corn8;
                    k2 = ((size_t)c_face6 << 7)  | ((size_t)c_edge_pack << 3) | (size_t)pf_touch3;
                    k3 = ((size_t)c_face6 << 6)  | (size_t)kn_face6;
                    k4 = ((size_t)c_face6 << 8)  | (size_t)dec_occ[i];
                } else if (ph == 6) {
                    k0 = ((size_t)c_face6 << 8) | (size_t)c_edge_pack;
                    k1 = ((size_t)c_face6 << 8) | (size_t)c_corn8;
                    k2 = ((size_t)c_face6 << 6) | (size_t)p6;
                    k3 = ((size_t)c_face6 << 6) | (size_t)kn_face6;
                    k4 = ((size_t)c_face6 << 8) | (size_t)dec_occ[i];
                } else {
                    uint32_t h18 = (c_face6 << 12) | c_edge_pack;
                    k0 = ((h18 * 2654435761u) >> 16) & 65535u;
                    k1 = ((size_t)c_face6 << 8) | (size_t)(c_edge_pack & 255u);
                    k2 = ((size_t)c_face6 << 8) | (size_t)((c_edge_pack >> 4) & 255u);
                    k3 = ((size_t)c_face6 << 8) | (size_t)c_corn8;
                    k4 = ((size_t)c_face6 << 6) | (size_t)kn_face6;
                }
                k5 = ((size_t)sib_bin << 10) | (size_t)p_touch_10;
                k6 = (ph >= 4) ? (((size_t)sib_bin << 6) | (size_t)c_face6)
                               : (((size_t)sib_bin << 6) | (size_t)p6);

                int r_ori = (int)pf_touch3;
                int16_t cst_oh = 0, cst_ori = 0;
                uint32_t cp_oh = 2048, cp_ori = 2048;
                buf.conv_oh[cid].predict(feat_oh, cst_oh, cp_oh);
                buf.conv_ori[r_ori].predict(feat, cst_ori, cp_ori);

                size_t kt0 = 0, kt1 = 0;
                int8_t feat_t[PhaseBufT<USE_4D>::NF_T]{};
                int16_t cst_t = 0; uint32_t cp_t = 2048;
                if constexpr (USE_4D) {
                    if (has_ref_lvl) {
                        uint8_t rs = r_self[i];
                        uint8_t t_self = (rs >> o) & 1u;
                        int ox = (o >> 2) & 1, oy = (o >> 1) & 1, oz = o & 1;
                        uint8_t tf_raw[6];
                        tf_raw[0] = ox ? ((rs >> (o ^ 4)) & 1u) : ((r_nb6[i][0] >> (o ^ 4)) & 1u);
                        tf_raw[1] = ox ? ((r_nb6[i][1] >> (o ^ 4)) & 1u) : ((rs >> (o ^ 4)) & 1u);
                        tf_raw[2] = oy ? ((rs >> (o ^ 2)) & 1u) : ((r_nb6[i][2] >> (o ^ 2)) & 1u);
                        tf_raw[3] = oy ? ((r_nb6[i][3] >> (o ^ 2)) & 1u) : ((rs >> (o ^ 2)) & 1u);
                        tf_raw[4] = oz ? ((rs >> (o ^ 1)) & 1u) : ((r_nb6[i][4] >> (o ^ 1)) & 1u);
                        tf_raw[5] = oz ? ((r_nb6[i][5] >> (o ^ 1)) & 1u) : ((rs >> (o ^ 1)) & 1u);
                        uint32_t tf6 = 0; int tf_cnt = 0;
                        uint8_t tf_can[6] = {
                            ox ? tf_raw[0] : tf_raw[1], ox ? tf_raw[1] : tf_raw[0],
                            oy ? tf_raw[2] : tf_raw[3], oy ? tf_raw[3] : tf_raw[2],
                            oz ? tf_raw[4] : tf_raw[5], oz ? tf_raw[5] : tf_raw[4]
                        };
                        for (int k = 0; k < 6; ++k) { if (tf_can[k]) { tf6 |= (1u << k); ++tf_cnt; } }
                        int t_pop = __builtin_popcount((unsigned)rs);
                        int t_pop_b = (t_pop > 3) ? 3 : t_pop;
                        int t_ag = 0;
                        if (rs == 0 && tf_cnt == 0) t_ag = 0;
                        else if (coded_mask == 0) t_ag = 2;
                        else {
                            int mm = __builtin_popcount((unsigned)((dec_occ[i] ^ rs) & coded_mask));
                            int cm = __builtin_popcount((unsigned)coded_mask);
                            t_ag = (mm == 0) ? 3 : ((mm * 2 <= cm) ? 2 : 1);
                        }
                        kt0 = (((size_t)t_self << 11) | ((size_t)tf6 << 5) | ((size_t)t_ag << 3)
                             | ((size_t)t_pop_b << 1) | (size_t)(ph >= 4 ? 1 : 0)) & 4095u;
                        uint32_t sk6 = (ph >= 4) ? c_face6 : p6;
                        int tf_b = (tf_cnt > 5) ? 5 : tf_cnt;
                        kt1 = (((size_t)t_self << 12) | ((size_t)(tf_b & 7) << 9) | ((size_t)sk6 << 3)
                             | ((size_t)t_ag << 1) | (size_t)(sib_bin > 0 ? 1 : 0)) & 8191u;

                        feat_t[0] = t_self ? 1 : -1;
                        for (int k = 0; k < 6; ++k) {
                            int8_t tv = tf_can[k] ? 1 : -1;
                            int8_t sv = (ph >= 4) ? feat[26 + k] : feat[k];
                            feat_t[1 + k]  = tv;
                            feat_t[7 + k]  = (int8_t)(feat_t[0] * sv);
                            feat_t[13 + k] = (int8_t)(tv * sv);
                            feat_t[19 + k] = (r_nb6[i][k] != 0) ? 1 : -1;
                        }
                        feat_t[25] = (t_pop == 0) ? 1 : -1;
                        feat_t[26] = (t_pop == 1) ? 1 : -1;
                        feat_t[27] = (t_pop >= 2) ? 1 : -1;
                        feat_t[28] = (t_ag == 3) ? 1 : -1;
                        feat_t[29] = (t_ag == 1) ? 1 : -1;
                        feat_t[30] = (tf_cnt >= 2) ? 1 : -1;
                        feat_t[31] = 1;
                        buf.conv_t.predict(feat_t, cst_t, cp_t);
                    }
                }
                (void)kt0; (void)kt1; (void)cst_t; (void)cp_t; (void)feat_t;

                const auto& L = lut();
                int16_t st[PhaseBufT<USE_4D>::NMIX];
                st[0] = cst_oh; st[1] = cst_ori;
                st[2] = L.st(buf.t0.prob(k0)); st[3] = L.st(buf.t1.prob(k1)); st[4] = L.st(buf.t2.prob(k2));
                st[5] = L.st(buf.t3.prob(k3)); st[6] = L.st(buf.t4.prob(k4)); st[7] = L.st(buf.t5.prob(k5));
                st[8] = L.st(buf.t6.prob(k6)); st[9] = L.st(buf.t_oh.prob(k_oh)); st[10] = L.st(buf.t_oh2.prob(k_oh2));
                if constexpr (USE_4D) {
                    st[11] = has_ref_lvl ? cst_t : 0;
                    st[12] = has_ref_lvl ? L.st(buf.t_tmp0.prob(kt0)) : 0;
                    st[13] = has_ref_lvl ? L.st(buf.t_tmp1.prob(kt1)) : 0;
                }

                int mc_full = (r_ori << 3) | ((sib_bin & 3) << 1) | ((cf_cnt >= 2) ? 1 : 0);
                int mc = (n_mc == 64) ? mc_full : ((n_mc == 16) ? (mc_full >> 2) : (mc_full >> 4));

                auto [pmix, xmix] = buf.mix.predict(mc, st);
                int sidx, sw;
                uint32_t psse = buf.sse.map(mc, xmix, sidx, sw);
                uint32_t pfin = (psse * 3 + pmix) >> 2;
                if (pfin < 1) pfin = 1;
                if (pfin > 4095) pfin = 4095;

                int bit = 0;
                if constexpr (IS_ENC) {
                    bit = (true_occ[i] >> o) & 1;
                    rc.enc_bit(pfin, bit);
                } else {
                    bit = rc.dec_bit(pfin);
                }

                buf.conv_oh[cid].update(feat_oh, cp_oh, bit);
                buf.conv_ori[r_ori].update(feat, cp_ori, bit);
                buf.t0.update(k0, bit); buf.t1.update(k1, bit); buf.t2.update(k2, bit);
                buf.t3.update(k3, bit); buf.t4.update(k4, bit); buf.t5.update(k5, bit);
                buf.t6.update(k6, bit); buf.t_oh.update(k_oh, bit); buf.t_oh2.update(k_oh2, bit);
                if constexpr (USE_4D) {
                    if (has_ref_lvl) {
                        buf.conv_t.update(feat_t, cp_t, bit);
                        buf.t_tmp0.update(kt0, bit);
                        buf.t_tmp1.update(kt1, bit);
                    }
                }
                buf.mix.update(mc, st, pmix, bit);
                buf.sse.update(sidx, bit, 6);
                if (bit) dec_occ[i] |= (uint8_t)(1u << o);
            }
            buf.save_rg(ph);
            coded_mask |= (uint8_t)(1u << o);
        }
    }

    static std::vector<uint8_t> encode_set(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                                           std::vector<uint32_t>* out_perm = nullptr,
                                           bool use_rg = true) {
        if (out_perm) { out_perm->clear(); out_perm->reserve(n); }
        RangeEnc enc;
        enc.enc_raw(use_rg ? MAGIC_RG : MAGIC, 8);
        if (n == 0) {
            enc.enc_raw(0, 64); enc.enc_raw(0, 64); enc.enc_raw(0, 64);
            enc.enc_raw(0, 8);  enc.enc_raw(0, 8);  enc.enc_raw(0, 8);
            enc.enc_raw(0, 1);  enc.enc_raw(0, 64);
            return enc.finish();
        }

        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        auto gcd_u = [](uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; };
        uint64_t gx = 0, gy = 0, gz = 0;
        for (size_t i = 0; i < n; ++i) {
            gx = gcd_u(gx, (uint64_t)(X[i] - xmin));
            gy = gcd_u(gy, (uint64_t)(Y[i] - ymin));
            gz = gcd_u(gz, (uint64_t)(Z[i] - zmin));
            if (gx == 1 && gy == 1 && gz == 1) break;
        }
        if (!gx) gx = 1;
        if (!gy) gy = 1;
        if (!gz) gz = 1;
        bool has_gcd = (gx > 1 || gy > 1 || gz > 1);
        uint64_t rx = (uint64_t)(xmax - xmin) / gx;
        uint64_t ry = (uint64_t)(ymax - ymin) / gy;
        uint64_t rz = (uint64_t)(zmax - zmin) / gz;
        auto bits_of = [](uint64_t r) -> int { return r == 0 ? 0 : (64 - __builtin_clzll(r)); };
        int bx = bits_of(rx), by = bits_of(ry), bz = bits_of(rz);
        int max_b = std::max({bx, by, bz});

        enc.enc_raw((uint64_t)xmin, 64); enc.enc_raw((uint64_t)ymin, 64); enc.enc_raw((uint64_t)zmin, 64);
        enc.enc_raw((uint64_t)bx, 8); enc.enc_raw((uint64_t)by, 8); enc.enc_raw((uint64_t)bz, 8);
        enc.enc_raw(has_gcd ? 1u : 0u, 1);
        if (has_gcd) { enc.enc_raw(gx, 64); enc.enc_raw(gy, 64); enc.enc_raw(gz, 64); }
        if (max_b == 0) {
            enc.enc_raw((uint64_t)n, 64);
            if (out_perm) for (size_t i = 0; i < n; ++i) out_perm->push_back((uint32_t)i);
            return enc.finish();
        }

        struct RawPt { uint32_t x, y, z, orig; };
        struct Pt { uint32_t x, y, z, cnt, orig_beg; };
        std::vector<RawPt> raw(n);
        for (size_t i = 0; i < n; ++i) {
            raw[i] = {(uint32_t)((uint64_t)(X[i] - xmin) / gx),
                      (uint32_t)((uint64_t)(Y[i] - ymin) / gy),
                      (uint32_t)((uint64_t)(Z[i] - zmin) / gz),
                      (uint32_t)i};
        }
        std::sort(raw.begin(), raw.end(), [&](const RawPt& a, const RawPt& b) {
            for (int d = max_b - 1; d >= 0; --d) {
                uint32_t oa = (((a.x >> d) & 1u) << 2) | (((a.y >> d) & 1u) << 1) | ((a.z >> d) & 1u);
                uint32_t ob = (((b.x >> d) & 1u) << 2) | (((b.y >> d) & 1u) << 1) | ((b.z >> d) & 1u);
                if (oa != ob) return oa < ob;
            }
            return a.orig < b.orig;
        });

        std::vector<uint32_t> orig_idx;
        if (out_perm) { orig_idx.resize(n); for (size_t i = 0; i < n; ++i) orig_idx[i] = raw[i].orig; }
        std::vector<Pt> pts; pts.reserve(n);
        bool has_dups = false;
        for (size_t i = 0; i < n; ) {
            size_t j = i + 1;
            while (j < n && raw[j].x == raw[i].x && raw[j].y == raw[i].y && raw[j].z == raw[i].z) ++j;
            uint32_t cnt = (uint32_t)(j - i);
            if (cnt > 1) has_dups = true;
            pts.push_back({raw[i].x, raw[i].y, raw[i].z, cnt, (uint32_t)i});
            i = j;
        }
        std::vector<RawPt>().swap(raw);
        enc.enc_raw(has_dups ? 1u : 0u, 1);

        std::vector<uint32_t> cur_x{0}, cur_y{0}, cur_z{0}, cur_beg{0}, cur_end{(uint32_t)pts.size()};
        std::vector<uint32_t> nxt_x, nxt_y, nxt_z, nxt_beg, nxt_end;
        std::vector<uint8_t> true_occ, dec_occ, is_single, was_idcm;
        std::vector<uint32_t> single_x, single_y, single_z, idcm_pt_idx, dummy_out;
        PhaseBuf buf(use_rg);
        BitEst idcm_flag[32];
        BitEst idcm_bit[3][16];

        for (int d = max_b - 1; d >= 0; --d) {
            int ax = (d < bx) ? 1 : 0, ay = (d < by) ? 1 : 0, az = (d < bz) ? 1 : 0;
            size_t M = cur_x.size();
            true_occ.assign(M, 0);
            is_single.assign(M, 0);
            single_x.assign(M, 0); single_y.assign(M, 0); single_z.assign(M, 0);
            std::vector<std::array<uint32_t, 9>> child_bounds(M);
            for (size_t i = 0; i < M; ++i) {
                uint32_t p = cur_beg[i], pe = cur_end[i];
                if (pe - p == 1) {
                    is_single[i] = 1;
                    single_x[i] = pts[p].x; single_y[i] = pts[p].y; single_z[i] = pts[p].z;
                }
                uint8_t occ = 0;
                for (int o = 0; o < 8; ++o) {
                    child_bounds[i][o] = p;
                    while (p < pe) {
                        uint32_t po = (((pts[p].x >> d) & 1u) << 2) |
                                      (((pts[p].y >> d) & 1u) << 1) |
                                      ((pts[p].z >> d) & 1u);
                        if ((int)po != o) break;
                        ++p;
                    }
                    if (p > child_bounds[i][o]) occ |= (uint8_t)(1u << o);
                }
                child_bounds[i][8] = pe;
                true_occ[i] = occ;
            }
            process_level<RangeEnc, true>(enc, d, cur_x, cur_y, cur_z, true_occ,
                                          is_single, single_x, single_y, single_z,
                                          dec_occ, was_idcm, dummy_out, dummy_out, dummy_out,
                                          bx, by, bz, buf, idcm_flag, idcm_bit);
            nxt_x.clear(); nxt_y.clear(); nxt_z.clear(); nxt_beg.clear(); nxt_end.clear();
            nxt_x.reserve(M * 2); nxt_y.reserve(M * 2); nxt_z.reserve(M * 2);
            nxt_beg.reserve(M * 2); nxt_end.reserve(M * 2);
            for (size_t i = 0; i < M; ++i) {
                if (was_idcm[i]) { idcm_pt_idx.push_back(cur_beg[i]); continue; }
                uint8_t occ = true_occ[i];
                for (int o = 0; o < 8; ++o) {
                    if (!((occ >> o) & 1u)) continue;
                    nxt_x.push_back(ax ? ((cur_x[i] << 1) | ((o >> 2) & 1u)) : cur_x[i]);
                    nxt_y.push_back(ay ? ((cur_y[i] << 1) | ((o >> 1) & 1u)) : cur_y[i]);
                    nxt_z.push_back(az ? ((cur_z[i] << 1) | (o & 1u)) : cur_z[i]);
                    nxt_beg.push_back(child_bounds[i][o]);
                    nxt_end.push_back(child_bounds[i][o + 1]);
                }
            }
            cur_x.swap(nxt_x); cur_y.swap(nxt_y); cur_z.swap(nxt_z);
            cur_beg.swap(nxt_beg); cur_end.swap(nxt_end);
        }

        std::vector<uint32_t> final_pt_order;
        final_pt_order.reserve(pts.size());
        for (uint32_t pi : idcm_pt_idx) final_pt_order.push_back(pi);
        for (size_t i = 0; i < cur_beg.size(); ++i) final_pt_order.push_back(cur_beg[i]);

        if (has_dups) {
            FactoredResidualCoder dup_cod(16, 16, 8, 8);
            for (uint32_t pi : final_pt_order)
                dup_cod.code_residual<RangeEnc, true>(enc, (int64_t)(pts[pi].cnt - 1), 0, 0, 0, 0);
        }
        if (out_perm) {
            for (uint32_t pi : final_pt_order)
                for (uint32_t k = 0; k < pts[pi].cnt; ++k) out_perm->push_back(orig_idx[pts[pi].orig_beg + k]);
        }
        return enc.finish();
    }

    static bool decode_set(const uint8_t* data, size_t len,
                           std::vector<int64_t>& X, std::vector<int64_t>& Y, std::vector<int64_t>& Z) {
        X.clear(); Y.clear(); Z.clear();
        if (len < 1) return false;
        RangeDec dec(data, len);
        uint32_t magic = dec.dec_raw(8);
        if (magic != MAGIC && magic != MAGIC_RG) return false;
        const bool use_rg = (magic == MAGIC_RG);
        int64_t xmin = (int64_t)dec.dec_raw(64), ymin = (int64_t)dec.dec_raw(64), zmin = (int64_t)dec.dec_raw(64);
        int bx = (int)dec.dec_raw(8), by = (int)dec.dec_raw(8), bz = (int)dec.dec_raw(8);
        bool has_gcd = dec.dec_raw(1) != 0;
        uint64_t gx = 1, gy = 1, gz = 1;
        if (has_gcd) { gx = dec.dec_raw(64); gy = dec.dec_raw(64); gz = dec.dec_raw(64); }
        int max_b = std::max({bx, by, bz});
        if (max_b == 0) {
            uint64_t cnt = dec.dec_raw(64);
            X.assign((size_t)cnt, xmin); Y.assign((size_t)cnt, ymin); Z.assign((size_t)cnt, zmin);
            return true;
        }
        bool has_dups = dec.dec_raw(1) != 0;

        std::vector<uint32_t> cur_x{0}, cur_y{0}, cur_z{0}, nxt_x, nxt_y, nxt_z;
        std::vector<uint32_t> idcm_x, idcm_y, idcm_z, dummy_u;
        std::vector<uint8_t> dummy_occ, dec_occ, was_idcm;
        PhaseBuf buf(use_rg);
        BitEst idcm_flag[32];
        BitEst idcm_bit[3][16];

        for (int d = max_b - 1; d >= 0; --d) {
            int ax = (d < bx) ? 1 : 0, ay = (d < by) ? 1 : 0, az = (d < bz) ? 1 : 0;
            process_level<RangeDec, false>(dec, d, cur_x, cur_y, cur_z, dummy_occ,
                                           dummy_occ, dummy_u, dummy_u, dummy_u,
                                           dec_occ, was_idcm, idcm_x, idcm_y, idcm_z,
                                           bx, by, bz, buf, idcm_flag, idcm_bit);
            nxt_x.clear(); nxt_y.clear(); nxt_z.clear();
            nxt_x.reserve(cur_x.size() * 2); nxt_y.reserve(cur_x.size() * 2); nxt_z.reserve(cur_x.size() * 2);
            for (size_t i = 0; i < cur_x.size(); ++i) {
                if (was_idcm[i]) continue;
                uint8_t occ = dec_occ[i];
                for (int o = 0; o < 8; ++o) {
                    if (!((occ >> o) & 1u)) continue;
                    nxt_x.push_back(ax ? ((cur_x[i] << 1) | ((o >> 2) & 1u)) : cur_x[i]);
                    nxt_y.push_back(ay ? ((cur_y[i] << 1) | ((o >> 1) & 1u)) : cur_y[i]);
                    nxt_z.push_back(az ? ((cur_z[i] << 1) | (o & 1u)) : cur_z[i]);
                }
            }
            cur_x.swap(nxt_x); cur_y.swap(nxt_y); cur_z.swap(nxt_z);
        }

        size_t n_idcm = idcm_x.size(), n_leaf = cur_x.size(), M = n_idcm + n_leaf;
        auto emit_pt = [&](uint32_t ux, uint32_t uy, uint32_t uz, int64_t cnt) {
            int64_t px = xmin + (int64_t)((uint64_t)ux * gx);
            int64_t py = ymin + (int64_t)((uint64_t)uy * gy);
            int64_t pz = zmin + (int64_t)((uint64_t)uz * gz);
            for (int64_t k = 0; k < cnt; ++k) { X.push_back(px); Y.push_back(py); Z.push_back(pz); }
        };
        if (!has_dups) {
            X.reserve(M); Y.reserve(M); Z.reserve(M);
            for (size_t i = 0; i < n_idcm; ++i) emit_pt(idcm_x[i], idcm_y[i], idcm_z[i], 1);
            for (size_t i = 0; i < n_leaf; ++i) emit_pt(cur_x[i], cur_y[i], cur_z[i], 1);
        } else {
            FactoredResidualCoder dup_cod(16, 16, 8, 8);
            X.reserve(M); Y.reserve(M); Z.reserve(M);
            for (size_t i = 0; i < n_idcm; ++i) {
                int64_t extra = dup_cod.code_residual<RangeDec, false>(dec, 0, 0, 0, 0, 0);
                emit_pt(idcm_x[i], idcm_y[i], idcm_z[i], extra + 1);
            }
            for (size_t i = 0; i < n_leaf; ++i) {
                int64_t extra = dup_cod.code_residual<RangeDec, false>(dec, 0, 0, 0, 0, 0);
                emit_pt(cur_x[i], cur_y[i], cur_z[i], extra + 1);
            }
        }
        return true;
    }

    // PCC4-Oct4D: Pure-Integer 4D Temporal-Spatial Order-Free Octree (ZERO weights, ZERO libm on decode!)
    static std::vector<uint8_t> encode_set_4d(
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        const int64_t* prevX, const int64_t* prevY, const int64_t* prevZ, size_t n_prev,
        const int32_t R_q16[9], const int32_t t_mm[3],
        std::vector<uint32_t>* out_perm = nullptr,
        bool use_rg = true,
        const BlockFlow4D* block_flow = nullptr)
    {
        if (!prevX || n_prev == 0) {
            auto inner = encode_set(X, Y, Z, n, out_perm, use_rg);
            std::vector<uint8_t> out;
            out.reserve(1 + inner.size());
            out.push_back(0u);
            out.insert(out.end(), inner.begin(), inner.end());
            return out;
        }
        const bool use_ot = (block_flow != nullptr && !block_flow->moved_bits.empty());
        if (out_perm) { out_perm->clear(); out_perm->reserve(n); }
        RangeEnc enc;
        auto enc_u32 = [&](uint32_t v) { enc.enc_raw(v & 0xFFFFu, 16); enc.enc_raw(v >> 16, 16); };
        auto enc_u64 = [&](uint64_t v) { enc_u32((uint32_t)v); enc_u32((uint32_t)(v >> 32)); };
        enc.enc_raw(use_rg ? MAGIC_RG : MAGIC, 8);
        enc_u32((uint32_t)n);
        if (n == 0) {
            auto b = enc.finish();
            std::vector<uint8_t> out{1u};
            out.insert(out.end(), b.begin(), b.end());
            return out;
        }

        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        auto gcd_u = [](uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; };
        uint64_t gx = 0, gy = 0, gz = 0;
        for (size_t i = 0; i < n; ++i) {
            gx = gcd_u(gx, (uint64_t)(X[i] - xmin));
            gy = gcd_u(gy, (uint64_t)(Y[i] - ymin));
            gz = gcd_u(gz, (uint64_t)(Z[i] - zmin));
            if (gx == 1 && gy == 1 && gz == 1) break;
        }
        if (!gx) gx = 1;
        if (!gy) gy = 1;
        if (!gz) gz = 1;
        uint64_t rx = (uint64_t)(xmax - xmin) / gx;
        uint64_t ry = (uint64_t)(ymax - ymin) / gy;
        uint64_t rz = (uint64_t)(zmax - zmin) / gz;
        auto bits_of = [](uint64_t r) { return r == 0 ? 0 : (64 - __builtin_clzll(r)); };
        int bx = bits_of(rx), by = bits_of(ry), bz = bits_of(rz);
        int max_b = std::max({bx, by, bz});

        enc_u64((uint64_t)xmin); enc_u64((uint64_t)ymin); enc_u64((uint64_t)zmin);
        bool has_gcd = (gx > 1 || gy > 1 || gz > 1);
        enc.enc_raw((uint32_t)bx, 6); enc.enc_raw((uint32_t)by, 6); enc.enc_raw((uint32_t)bz, 6);
        enc.enc_raw(has_gcd ? 1u : 0u, 1);
        if (has_gcd) { enc_u64(gx); enc_u64(gy); enc_u64(gz); }
        for (int i = 0; i < 9; ++i) enc_u32((uint32_t)R_q16[i]);
        for (int i = 0; i < 3; ++i) enc_u32((uint32_t)t_mm[i]);
        if (use_ot) block_flow->encode_to(enc);

        if (max_b == 0) {
            if (out_perm) for (size_t i = 0; i < n; ++i) out_perm->push_back((uint32_t)i);
            auto b = enc.finish();
            std::vector<uint8_t> out{1u};
            out.insert(out.end(), b.begin(), b.end());
            return out;
        }

        struct RawPt { uint32_t x, y, z, orig; };
        struct Pt { uint32_t x, y, z, cnt, orig_beg; };
        std::vector<RawPt> raw(n);
        for (size_t i = 0; i < n; ++i)
            raw[i] = {(uint32_t)((uint64_t)(X[i]-xmin)/gx), (uint32_t)((uint64_t)(Y[i]-ymin)/gy),
                      (uint32_t)((uint64_t)(Z[i]-zmin)/gz), (uint32_t)i};
        auto morton_lt = [](const RawPt& a, const RawPt& b) {
            uint32_t dx = a.x ^ b.x, dy = a.y ^ b.y, dz = a.z ^ b.z;
            uint32_t m = dx | dy | dz;
            if (!m) return a.orig < b.orig;
            int sh = 31 - __builtin_clz(m);
            uint32_t oa = (((a.x >> sh) & 1u) << 2) | (((a.y >> sh) & 1u) << 1) | ((a.z >> sh) & 1u);
            uint32_t ob = (((b.x >> sh) & 1u) << 2) | (((b.y >> sh) & 1u) << 1) | ((b.z >> sh) & 1u);
            return oa < ob;
        };
        std::sort(raw.begin(), raw.end(), morton_lt);

        std::vector<uint32_t> orig_idx(n);
        for (size_t i = 0; i < n; ++i) orig_idx[i] = raw[i].orig;
        std::vector<Pt> pts; pts.reserve(n);
        bool has_dups = false;
        for (size_t i = 0; i < n; ) {
            size_t j = i + 1;
            while (j < n && raw[j].x == raw[i].x && raw[j].y == raw[i].y && raw[j].z == raw[i].z) ++j;
            uint32_t c = (uint32_t)(j - i);
            if (c > 1) has_dups = true;
            pts.push_back({raw[i].x, raw[i].y, raw[i].z, c, (uint32_t)i});
            i = j;
        }
        std::vector<RawPt>().swap(raw);
        enc.enc_raw(has_dups ? 1u : 0u, 1);

        Oct4DRefPyramid ref4d = Oct4DRefPyramid::build_from_warped(
            prevX, prevY, prevZ, n_prev, R_q16, t_mm, xmin, ymin, zmin, gx, gy, gz, bx, by, bz,
            use_ot ? block_flow : nullptr);

        std::vector<uint32_t> cur_x{0}, cur_y{0}, cur_z{0}, cur_beg{0}, cur_end{(uint32_t)pts.size()};
        std::vector<uint32_t> nxt_x, nxt_y, nxt_z, nxt_beg, nxt_end, dummy_out, idcm_pt_idx;
        PhaseBufT<true> buf(use_rg);
        BitEst idcm_flag[32], idcm_bit[3][16];

        for (int d = max_b - 1; d >= 0; --d) {
            int ax = (d < bx) ? 1 : 0, ay = (d < by) ? 1 : 0, az = (d < bz) ? 1 : 0;
            size_t M = cur_x.size();
            std::vector<uint8_t> true_occ(M, 0), is_single(M, 0), dec_occ, was_idcm;
            std::vector<uint32_t> single_x(M, 0), single_y(M, 0), single_z(M, 0);
            std::vector<std::array<uint32_t, 9>> child_bounds(M);
            for (size_t i = 0; i < M; ++i) {
                uint32_t p = cur_beg[i], pe = cur_end[i];
                if (pe - p == 1) {
                    is_single[i] = 1;
                    single_x[i] = pts[p].x; single_y[i] = pts[p].y; single_z[i] = pts[p].z;
                }
                uint8_t occ = 0;
                for (int o = 0; o < 8; ++o) {
                    child_bounds[i][o] = p;
                    while (p < pe) {
                        uint32_t ox = ax ? ((pts[p].x >> d) & 1u) : 0u;
                        uint32_t oy = ay ? ((pts[p].y >> d) & 1u) : 0u;
                        uint32_t oz = az ? ((pts[p].z >> d) & 1u) : 0u;
                        if (((ox << 2) | (oy << 1) | oz) != (uint32_t)o) break;
                        ++p;
                    }
                    if (p > child_bounds[i][o]) occ |= (uint8_t)(1u << o);
                }
                child_bounds[i][8] = pe;
                true_occ[i] = occ;
            }
            process_level<RangeEnc, true, true>(enc, d, cur_x, cur_y, cur_z, true_occ,
                                                is_single, single_x, single_y, single_z,
                                                dec_occ, was_idcm, dummy_out, dummy_out, dummy_out,
                                                bx, by, bz, buf, idcm_flag, idcm_bit, &ref4d);
            nxt_x.clear(); nxt_y.clear(); nxt_z.clear(); nxt_beg.clear(); nxt_end.clear();
            for (size_t i = 0; i < M; ++i) {
                if (was_idcm[i]) { idcm_pt_idx.push_back(cur_beg[i]); continue; }
                uint8_t occ = true_occ[i];
                for (int o = 0; o < 8; ++o) {
                    if (!((occ >> o) & 1u)) continue;
                    nxt_x.push_back(ax ? ((cur_x[i] << 1) | ((o >> 2) & 1u)) : cur_x[i]);
                    nxt_y.push_back(ay ? ((cur_y[i] << 1) | ((o >> 1) & 1u)) : cur_y[i]);
                    nxt_z.push_back(az ? ((cur_z[i] << 1) | (o & 1u)) : cur_z[i]);
                    nxt_beg.push_back(child_bounds[i][o]); nxt_end.push_back(child_bounds[i][o + 1]);
                }
            }
            cur_x.swap(nxt_x); cur_y.swap(nxt_y); cur_z.swap(nxt_z);
            cur_beg.swap(nxt_beg); cur_end.swap(nxt_end);
        }

        std::vector<uint32_t> final_pt_order;
        final_pt_order.reserve(pts.size());
        for (uint32_t pi : idcm_pt_idx) final_pt_order.push_back(pi);
        for (size_t i = 0; i < cur_beg.size(); ++i) final_pt_order.push_back(cur_beg[i]);

        if (has_dups) {
            FactoredResidualCoder dup_cod(16, 16, 8, 8);
            for (uint32_t pi : final_pt_order)
                dup_cod.code_residual<RangeEnc, true>(enc, (int64_t)(pts[pi].cnt - 1), 0, 0, 0, 0);
        }
        if (out_perm) {
            for (uint32_t pi : final_pt_order)
                for (uint32_t k = 0; k < pts[pi].cnt; ++k) out_perm->push_back(orig_idx[pts[pi].orig_beg + k]);
        }
        auto b = enc.finish();
        std::vector<uint8_t> out{static_cast<uint8_t>(use_ot ? 2u : 1u)};
        out.insert(out.end(), b.begin(), b.end());
        return out;
    }

    static bool decode_set_4d(
        const uint8_t* data, size_t len,
        const int64_t* prevX, const int64_t* prevY, const int64_t* prevZ, size_t n_prev,
        std::vector<int64_t>& X, std::vector<int64_t>& Y, std::vector<int64_t>& Z)
    {
        if (len < 1) return false;
        uint8_t mode = data[0];
        if (mode == 0u) return decode_set(data + 1, len - 1, X, Y, Z);
        if (mode != 1u && mode != 2u) return false;
        const bool use_ot = (mode == 2u);
        RangeDec dec(data + 1, len - 1);
        auto dec_u32 = [&]() -> uint32_t {
            uint32_t lo = dec.dec_raw(16); uint32_t hi = dec.dec_raw(16);
            return lo | (hi << 16);
        };
        auto dec_u64 = [&]() -> uint64_t {
            uint64_t lo = dec_u32(); uint64_t hi = dec_u32();
            return lo | (hi << 32);
        };
        uint32_t magic = dec.dec_raw(8);
        if (magic != MAGIC && magic != MAGIC_RG) return false;
        const bool use_rg = (magic == MAGIC_RG);
        uint32_t n = dec_u32();
        X.clear(); Y.clear(); Z.clear();
        X.reserve(n); Y.reserve(n); Z.reserve(n);
        if (n == 0) return true;

        int64_t xmin = (int64_t)dec_u64(), ymin = (int64_t)dec_u64(), zmin = (int64_t)dec_u64();
        int bx = (int)dec.dec_raw(6), by = (int)dec.dec_raw(6), bz = (int)dec.dec_raw(6);
        int max_b = std::max({bx, by, bz});
        bool has_gcd = (dec.dec_raw(1) != 0);
        uint64_t gx = 1, gy = 1, gz = 1;
        if (has_gcd) { gx = dec_u64(); gy = dec_u64(); gz = dec_u64(); }
        int32_t R_q16[9]{}, t_mm[3]{};
        for (int i = 0; i < 9; ++i) R_q16[i] = (int32_t)dec_u32();
        for (int i = 0; i < 3; ++i) t_mm[i]  = (int32_t)dec_u32();
        BlockFlow4D bf;
        if (use_ot) bf.decode_from(dec);

        if (max_b == 0) { X.assign(n, xmin); Y.assign(n, ymin); Z.assign(n, zmin); return true; }
        bool has_dups = (dec.dec_raw(1) != 0);

        Oct4DRefPyramid ref4d = Oct4DRefPyramid::build_from_warped(
            prevX, prevY, prevZ, n_prev, R_q16, t_mm, xmin, ymin, zmin, gx, gy, gz, bx, by, bz,
            use_ot ? &bf : nullptr);

        std::vector<uint32_t> cur_x{0}, cur_y{0}, cur_z{0}, nxt_x, nxt_y, nxt_z;
        std::vector<uint32_t> idcm_x, idcm_y, idcm_z, empty_u32;
        std::vector<uint8_t> empty_u8;
        PhaseBufT<true> buf(use_rg);
        BitEst idcm_flag[32], idcm_bit[3][16];

        for (int d = max_b - 1; d >= 0; --d) {
            int ax = (d < bx) ? 1 : 0, ay = (d < by) ? 1 : 0, az = (d < bz) ? 1 : 0;
            size_t M = cur_x.size();
            std::vector<uint8_t> dec_occ, was_idcm;
            process_level<RangeDec, false, true>(dec, d, cur_x, cur_y, cur_z, empty_u8,
                                                 empty_u8, empty_u32, empty_u32, empty_u32,
                                                 dec_occ, was_idcm, idcm_x, idcm_y, idcm_z,
                                                 bx, by, bz, buf, idcm_flag, idcm_bit, &ref4d);
            nxt_x.clear(); nxt_y.clear(); nxt_z.clear();
            for (size_t i = 0; i < M; ++i) {
                if (was_idcm[i]) continue;
                uint8_t occ = dec_occ[i];
                for (int o = 0; o < 8; ++o) {
                    if (!((occ >> o) & 1u)) continue;
                    nxt_x.push_back(ax ? ((cur_x[i] << 1) | ((o >> 2) & 1u)) : cur_x[i]);
                    nxt_y.push_back(ay ? ((cur_y[i] << 1) | ((o >> 1) & 1u)) : cur_y[i]);
                    nxt_z.push_back(az ? ((cur_z[i] << 1) | (o & 1u)) : cur_z[i]);
                }
            }
            cur_x.swap(nxt_x); cur_y.swap(nxt_y); cur_z.swap(nxt_z);
        }

        size_t nu = idcm_x.size() + cur_x.size();
        std::vector<uint32_t> cnts(nu, 1u);
        if (has_dups) {
            FactoredResidualCoder dup_cod(16, 16, 8, 8);
            for (size_t i = 0; i < nu; ++i)
                cnts[i] = 1u + (uint32_t)dup_cod.code_residual<RangeDec, false>(dec, 0, 0, 0, 0, 0);
        }
        size_t k = 0;
        for (size_t i = 0; i < idcm_x.size(); ++i, ++k)
            for (uint32_t c = 0; c < cnts[k]; ++c) {
                X.push_back(xmin + (int64_t)((uint64_t)idcm_x[i] * gx));
                Y.push_back(ymin + (int64_t)((uint64_t)idcm_y[i] * gy));
                Z.push_back(zmin + (int64_t)((uint64_t)idcm_z[i] * gz));
            }
        for (size_t i = 0; i < cur_x.size(); ++i, ++k)
            for (uint32_t c = 0; c < cnts[k]; ++c) {
                X.push_back(xmin + (int64_t)((uint64_t)cur_x[i] * gx));
                Y.push_back(ymin + (int64_t)((uint64_t)cur_y[i] * gy));
                Z.push_back(zmin + (int64_t)((uint64_t)cur_z[i] * gz));
            }
        return X.size() == n;
    }
};

} // namespace pcc4
