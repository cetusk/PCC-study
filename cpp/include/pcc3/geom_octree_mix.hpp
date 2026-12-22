// PCC3 Phase B — Order-Free & Set-First Geometry Engine:
//   1. PCC3-Octree-Mix: Anisotropic 3-Axis Planar + Octant-Symmetric 26-Neighbor +
//      Causal Same-Level Child Adjacency + IDCM Direct Leaf Octree powered by
//      Integer Logistic Context Mixing + SSE (zero external weights, 100% deterministic).
//   2. PCC3-SetPerm: Exact Input-Order-Preserving mode that decodes the 3D multiset via
//      PCC3-Octree-Mix, deterministically sorts by an inferred physics/spatial key
//      (XY, YX, Morton, Ring-Azimuth, Azimuth-Elevation), and encodes ONLY the tiny
//      residual permutation via a Fenwick-Tree Local-Rank coder!
#pragma once
#include "mixer_coder.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pcc3 {

struct Vec3u {
    uint32_t x, y, z;
};

// Hash key for 3D integer grid cell at a given octree level
inline uint64_t pack_cell3(uint32_t x, uint32_t y, uint32_t z) {
    // 21 bits per axis (up to 2^21 = 2M per axis at any level; XOR-folded above)
    return ((uint64_t)(x & 0x1FFFFFu) << 42) |
           ((uint64_t)(y & 0x1FFFFFu) << 21) |
           (uint64_t)(z & 0x1FFFFFu);
}

// Fast open-addressed hash table mapping 3D cell -> uint32_t payload (occupancy/planar state)
class CellMap {
public:
    void reset(size_t expected) {
        size_t sz = 16;
        while (sz < expected * 2 + 16) sz <<= 1;
        mask_ = sz - 1;
        keys_.assign(sz, EMPTY);
        vals_.assign(sz, 0);
    }

    inline void insert(uint32_t x, uint32_t y, uint32_t z, uint32_t val) {
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY && keys_[i] != k) i = (i + 1) & mask_;
        keys_[i] = k;
        vals_[i] = val;
    }

    inline bool find(uint32_t x, uint32_t y, uint32_t z, uint32_t& out) const {
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY) {
            if (keys_[i] == k) { out = vals_[i]; return true; }
            i = (i + 1) & mask_;
        }
        return false;
    }

    inline bool has(uint32_t x, uint32_t y, uint32_t z) const {
        uint64_t k = make_key(x, y, z);
        size_t i = hash64(k) & mask_;
        while (keys_[i] != EMPTY) {
            if (keys_[i] == k) return true;
            i = (i + 1) & mask_;
        }
        return false;
    }

private:
    static constexpr uint64_t EMPTY = ~0ull;
    static inline uint64_t make_key(uint32_t x, uint32_t y, uint32_t z) {
        // Collision-free for coords < 2^21; high bits mixed if larger (rare)
        uint64_t k = ((uint64_t)(x & 0x1FFFFFu) << 42) |
                     ((uint64_t)(y & 0x1FFFFFu) << 21) |
                     (uint64_t)(z & 0x1FFFFFu);
        if ((x | y | z) >> 21) {
            k ^= ((uint64_t)(x >> 21) * 0x9E3779B97F4A7C15ull) ^
                 ((uint64_t)(y >> 21) * 0xBF58476D1CE4E5B9ull) ^
                 ((uint64_t)(z >> 21) * 0x94D049BB133111EBull);
        }
        return k == EMPTY ? (EMPTY - 1) : k;
    }
    static inline size_t hash64(uint64_t k) {
        k ^= k >> 30;
        k *= 0xBF58476D1CE4E5B9ull;
        k ^= k >> 27;
        return (size_t)k;
    }
    size_t mask_ = 0;
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
};

// Expand 10/21-bit integer into 3D Morton code (for deterministic BFS/Morton ordering)
inline uint64_t part1by2_21(uint32_t n) {
    uint64_t x = n & 0x1FFFFFu;
    x = (x | (x << 32)) & 0x001F00000000FFFFull;
    x = (x | (x << 16)) & 0x001F0000FF0000FFull;
    x = (x | (x << 8))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2))  & 0x1249249249249249ull;
    return x;
}

inline uint64_t morton3(uint32_t x, uint32_t y, uint32_t z) {
    return (part1by2_21(x) << 2) | (part1by2_21(y) << 1) | part1by2_21(z);
}

// Payload stored in CellMap for each decoded node:
//   bits 0..7   : 8-bit child occupancy mask
//   bits 8..10  : planar flags (bit 8=X planar, 9=Y planar, 10=Z planar)
//   bits 11..13 : plane positions (bit 11=X pos, 12=Y pos, 13=Z pos)
//   bit 14      : valid marker
inline uint32_t pack_node_state(uint8_t occ, uint8_t pmask, uint8_t ppos) {
    return (uint32_t)occ | ((uint32_t)(pmask & 7) << 8) | ((uint32_t)(ppos & 7) << 11) | (1u << 14);
}

struct OctreeMixModels {
    // Planar-flag & plane-position models per axis (3 axes)
    std::array<BitEst, 3> pf_glob, pp_glob;
    BitEst oc_glob;
    std::array<std::vector<BitEst>, 3> pf_c0s, pf_c0f, pf_c1, pf_c2;
    std::array<LogisticMixer<5>, 3> pf_mix;
    std::array<SseTable, 3> pf_sse;

    std::array<std::vector<BitEst>, 3> pp_c0s, pp_c0f, pp_c1, pp_c2;
    std::array<LogisticMixer<5>, 3> pp_mix;
    std::array<SseTable, 3> pp_sse;

    // Occupancy models: 7-input LogisticMixer (global, c0_slow, c0_fast, c1_child_causal, c2_touch18, c3_pmask_oct, c4_dens_depth)
    std::vector<BitEst> oc_c0s, oc_c0f, oc_c1, oc_c2, oc_c3, oc_c4;
    LogisticMixer<7> oc_mix;
    SseTable oc_sse;

    std::vector<BitEst> idcm_flag;
    FactoredResidualCoder dup_coder;

    OctreeMixModels()
        : pf_mix{LogisticMixer<5>(16, true), LogisticMixer<5>(16, true), LogisticMixer<5>(16, true)},
          pf_sse{SseTable(16), SseTable(16), SseTable(16)},
          pp_mix{LogisticMixer<5>(32, true), LogisticMixer<5>(32, true), LogisticMixer<5>(32, true)},
          pp_sse{SseTable(32), SseTable(32), SseTable(32)},
          oc_c0s(64), oc_c0f(64), oc_c1(256), oc_c2(64), oc_c3(64), oc_c4(64),
          oc_mix(32, true), oc_sse(32),
          idcm_flag(96),
          dup_coder(16, 16, 8, 8) {
        for (int a = 0; a < 3; ++a) {
            pf_c0s[a].resize(64); pf_c0f[a].resize(64); pf_c1[a].resize(64); pf_c2[a].resize(32);
            pp_c0s[a].resize(64); pp_c0f[a].resize(64); pp_c1[a].resize(64); pp_c2[a].resize(64);
        }
    }

    template <typename Coder, bool IS_ENC>
    inline int code_pf(Coder& rc, int a, int bit, int c0, int c1, int c2, int mc) {
        const auto& L = lut();
        BitEst& eg  = pf_glob[a];
        BitEst& e0s = pf_c0s[a][(size_t)c0];
        BitEst& e0f = pf_c0f[a][(size_t)c0];
        BitEst& e1  = pf_c1[a][(size_t)c1];
        BitEst& e2  = pf_c2[a][(size_t)c2];
        int16_t st[5] = {L.st(eg.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                         L.st(e1.prob12()), L.st(e2.prob12())};
        auto [pmix, xmix] = pf_mix[a].predict(mc, st);
        int sidx, sw;
        uint32_t psse = pf_sse[a].map(mc, xmix, sidx, sw);
        uint32_t pfin = (psse * 3 + pmix) >> 2;
        if constexpr (IS_ENC) rc.enc_bit(pfin, bit);
        else bit = rc.dec_bit(pfin);
        eg.update(bit, 7);
        e0s.update(bit, 7); e0f.update(bit, 4); e1.update(bit, 6); e2.update(bit, 6);
        pf_mix[a].update(mc, st, pmix, bit, 15);
        pf_sse[a].update(sidx, bit, 5);
        return bit;
    }

    template <typename Coder, bool IS_ENC>
    inline int code_pp(Coder& rc, int a, int bit, int c0, int c1, int c2, int mc) {
        const auto& L = lut();
        BitEst& eg  = pp_glob[a];
        BitEst& e0s = pp_c0s[a][(size_t)c0];
        BitEst& e0f = pp_c0f[a][(size_t)c0];
        BitEst& e1  = pp_c1[a][(size_t)c1];
        BitEst& e2  = pp_c2[a][(size_t)c2];
        int16_t st[5] = {L.st(eg.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                         L.st(e1.prob12()), L.st(e2.prob12())};
        auto [pmix, xmix] = pp_mix[a].predict(mc, st);
        int sidx, sw;
        uint32_t psse = pp_sse[a].map(mc, xmix, sidx, sw);
        uint32_t pfin = (psse * 3 + pmix) >> 2;
        if constexpr (IS_ENC) rc.enc_bit(pfin, bit);
        else bit = rc.dec_bit(pfin);
        eg.update(bit, 7);
        e0s.update(bit, 7); e0f.update(bit, 4); e1.update(bit, 6); e2.update(bit, 6);
        pp_mix[a].update(mc, st, pmix, bit, 15);
        pp_sse[a].update(sidx, bit, 5);
        return bit;
    }

    template <typename Coder, bool IS_ENC>
    inline int code_occ(Coder& rc, int bit, int c0, int c1, int c2, int c3, int c4, int mc) {
        const auto& L = lut();
        BitEst& eg  = oc_glob;
        BitEst& e0s = oc_c0s[(size_t)c0];
        BitEst& e0f = oc_c0f[(size_t)c0];
        BitEst& e1  = oc_c1[(size_t)c1];
        BitEst& e2  = oc_c2[(size_t)c2];
        BitEst& e3  = oc_c3[(size_t)c3];
        BitEst& e4  = oc_c4[(size_t)c4];
        int16_t st[7] = {L.st(eg.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                         L.st(e1.prob12()), L.st(e2.prob12()), L.st(e3.prob12()), L.st(e4.prob12())};
        auto [pmix, xmix] = oc_mix.predict(mc, st);
        int sidx, sw;
        uint32_t psse = oc_sse.map(mc, xmix, sidx, sw);
        uint32_t pfin = (psse * 3 + pmix) >> 2;
        if constexpr (IS_ENC) rc.enc_bit(pfin, bit);
        else bit = rc.dec_bit(pfin);
        eg.update(bit, 7);
        e0s.update(bit, 7); e0f.update(bit, 4); e1.update(bit, 6);
        e2.update(bit, 6); e3.update(bit, 6); e4.update(bit, 6);
        oc_mix.update(mc, st, pmix, bit, 15);
        oc_sse.update(sidx, bit, 5);
        return bit;
    }
};

// Shared 18-neighbor context extractor (100% identical between encoder & decoder!)
struct NodeNb18 {
    uint32_t st_xm = 0, st_xp = 0, st_ym = 0, st_yp = 0, st_zm = 0, st_zp = 0;
    uint32_t st_xm_ym = 0, st_xm_zm = 0, st_ym_zm = 0;
    bool fxm = false, fxp = false, fym = false, fyp = false, fzm = false, fzp = false;
    bool exm_ym = false, exm_yp = false, exp_ym = false, exp_yp = false;
    bool exm_zm = false, exm_zp = false, exp_zm = false, exp_zp = false;
    bool eym_zm = false, eym_zp = false, eyp_zm = false, eyp_zp = false;
    int fcnt = 0;
    int n18_cnt = 0;

    inline void load(const CellMap& lm, uint32_t x, uint32_t y, uint32_t z, int active_axes) {
        fxm = (x > 0) && lm.find(x - 1, y, z, st_xm);
        fxp = lm.find(x + 1, y, z, st_xp);
        fym = (y > 0) && lm.find(x, y - 1, z, st_ym);
        fyp = lm.find(x, y + 1, z, st_yp);
        fzm = (z > 0) && lm.find(x, y, z - 1, st_zm);
        fzp = lm.find(x, y, z + 1, st_zp);
        fcnt = (int)fxm + (int)fxp + (int)fym + (int)fyp + (int)fzm + (int)fzp;

        if (active_axes >= 2) {
            exm_ym = (x > 0 && y > 0) && lm.find(x - 1, y - 1, z, st_xm_ym);
            exm_yp = (x > 0) && lm.has(x - 1, y + 1, z);
            exp_ym = (y > 0) && lm.has(x + 1, y - 1, z);
            exp_yp = lm.has(x + 1, y + 1, z);

            exm_zm = (x > 0 && z > 0) && lm.find(x - 1, y, z - 1, st_xm_zm);
            exm_zp = (x > 0) && lm.has(x - 1, y, z + 1);
            exp_zm = (z > 0) && lm.has(x + 1, y, z - 1);
            exp_zp = lm.has(x + 1, y, z + 1);

            eym_zm = (y > 0 && z > 0) && lm.find(x, y - 1, z - 1, st_ym_zm);
            eym_zp = (y > 0) && lm.has(x, y - 1, z + 1);
            eyp_zm = (z > 0) && lm.has(x, y + 1, z - 1);
            eyp_zp = lm.has(x, y + 1, z + 1);
        }
        n18_cnt = fcnt + (int)exm_ym + (int)exm_yp + (int)exp_ym + (int)exp_yp
                       + (int)exm_zm + (int)exm_zp + (int)exp_zm + (int)exp_zp
                       + (int)eym_zm + (int)eym_zp + (int)eyp_zm + (int)eyp_zp;
    }

    inline int diag_slope_trend(int a) const {
        int lo = 0, hi = 0;
        if (a == 0) {
            lo = (int)exm_ym + (int)exm_yp + (int)exm_zm + (int)exm_zp;
            hi = (int)exp_ym + (int)exp_yp + (int)exp_zm + (int)exp_zp;
        } else if (a == 1) {
            lo = (int)exm_ym + (int)exp_ym + (int)eym_zm + (int)eym_zp;
            hi = (int)exm_yp + (int)exp_yp + (int)eyp_zm + (int)eyp_zp;
        } else {
            lo = (int)exm_zm + (int)exp_zm + (int)eym_zm + (int)eyp_zm;
            hi = (int)exm_zp + (int)exp_zp + (int)eym_zp + (int)eyp_zp;
        }
        if (hi > lo) return 2;
        if (lo > hi) return 1;
        return 0;
    }

    // Compute exact child-resolution causal neighbors & 18-neighbor context for child octant o
    inline void occ_ctx(int o, uint8_t dec_occ, uint8_t pmask, int active_axes, int dbkt, int known_ones,
                        int& c0, int& c1, int& c2, int& c3, int& c4, int& mc) const {
        int ox = (o >> 2) & 1, oy = (o >> 1) & 1, oz = o & 1;
        // 6 parent faces canonicalized to child octant o
        int tx = ox ? (int)fxp : (int)fxm;
        int ty = oy ? (int)fyp : (int)fym;
        int tz = oz ? (int)fzp : (int)fzm;
        int opp_x = ox ? (int)fxm : (int)fxp;
        int opp_y = oy ? (int)fym : (int)fyp;
        int opp_z = oz ? (int)fzm : (int)fzp;
        c0 = tx | (ty << 1) | (tz << 2) | (opp_x << 3) | (opp_y << 4) | (opp_z << 5);

        // 3 touching parent edge neighbors of child octant o!
        int exy = ox ? (oy ? (int)exp_yp : (int)exp_ym) : (oy ? (int)exm_yp : (int)exm_ym);
        int exz = ox ? (oz ? (int)exp_zp : (int)exp_zm) : (oz ? (int)exm_zp : (int)exm_zm);
        int eyz = oy ? (oz ? (int)eyp_zp : (int)eyp_zm) : (oz ? (int)eym_zp : (int)eym_zm);
        c2 = tx | (ty << 1) | (tz << 2) | (exy << 3) | (exz << 4) | (eyz << 5);

        // Exact child-resolution causal -X, -Y, -Z face neighbors (100% known in Morton order!)
        int nxm = ox ? ((dec_occ >> (o ^ 4)) & 1)
                     : ((fxm && (st_xm & (1u << 14))) ? ((st_xm >> (o | 4)) & 1) : 0);
        int nym = oy ? ((dec_occ >> (o ^ 2)) & 1)
                     : ((fym && (st_ym & (1u << 14))) ? ((st_ym >> (o | 2)) & 1) : 0);
        int nzm = oz ? ((dec_occ >> (o ^ 1)) & 1)
                     : ((fzm && (st_zm & (1u << 14))) ? ((st_zm >> (o | 1)) & 1) : 0);

        // Exact child-resolution causal -XY, -XZ, -YZ diagonal neighbors!
        int nxm_ym = 0;
        if (ox && oy) nxm_ym = (dec_occ >> (o ^ 6)) & 1;
        else if (!ox && oy) nxm_ym = (fxm && (st_xm & (1u << 14))) ? ((st_xm >> ((o ^ 2) | 4)) & 1) : 0;
        else if (ox && !oy) nxm_ym = (fym && (st_ym & (1u << 14))) ? ((st_ym >> ((o ^ 4) | 2)) & 1) : 0;
        else nxm_ym = (exm_ym && (st_xm_ym & (1u << 14))) ? ((st_xm_ym >> (o | 6)) & 1) : 0;

        int nxm_zm = 0;
        if (ox && oz) nxm_zm = (dec_occ >> (o ^ 5)) & 1;
        else if (!ox && oz) nxm_zm = (fxm && (st_xm & (1u << 14))) ? ((st_xm >> ((o ^ 1) | 4)) & 1) : 0;
        else if (ox && !oz) nxm_zm = (fzm && (st_zm & (1u << 14))) ? ((st_zm >> ((o ^ 4) | 1)) & 1) : 0;
        else nxm_zm = (exm_zm && (st_xm_zm & (1u << 14))) ? ((st_xm_zm >> (o | 5)) & 1) : 0;

        int nym_zm = 0;
        if (oy && oz) nym_zm = (dec_occ >> (o ^ 3)) & 1;
        else if (!oy && oz) nym_zm = (fym && (st_ym & (1u << 14))) ? ((st_ym >> ((o ^ 1) | 2)) & 1) : 0;
        else if (oy && !oz) nym_zm = (fzm && (st_zm & (1u << 14))) ? ((st_zm >> ((o ^ 2) | 1)) & 1) : 0;
        else nym_zm = (eym_zm && (st_ym_zm & (1u << 14))) ? ((st_ym_zm >> (o | 3)) & 1) : 0;

        // c1 [0..255]: 6 exact child-resolution causal neighbors + sibling-Z/has-one flags!
        int sib_z_present = oz ? ((dec_occ >> (o ^ 1)) & 1) : 0;
        c1 = nxm | (nym << 1) | (nzm << 2) | (nxm_ym << 3) | (nxm_zm << 4) | (nym_zm << 5)
           | ((known_ones > 0 ? 1 : 0) << 6) | (sib_z_present << 7);
        c3 = ((pmask & 7) << 3) | (o & 7);
        c4 = (std::min(7, n18_cnt >> 1) << 3) | (dbkt & 7);
        mc = nxm | (nym << 1) | (nzm << 2) | ((pmask != 0 ? 1 : 0) << 3) | ((active_axes == 3 ? 1 : 0) << 4);
    }
};

class OctreeMixCodec {
public:
    static constexpr uint8_t MAGIC = 0xC3;

    // Encode unordered multiset of (X, Y, Z) -> bitstream (lossless multiset).
    static std::vector<uint8_t> encode_set(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                                           std::vector<uint32_t>* out_perm = nullptr) {
        if (out_perm) { out_perm->clear(); out_perm->reserve(n); }
        RangeEnc enc;
        enc.enc_raw(MAGIC, 8);
        if (n == 0) {
            enc.enc_raw(0, 64);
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
        // Exact reversible per-axis GCD (zero loss, collapses quantized lattices like bun000 X=25*k!)
        auto gcd_u = [](uint64_t a, uint64_t b) {
            while (b) { uint64_t t = a % b; a = b; b = t; }
            return a;
        };
        uint64_t gx = 0, gy = 0, gz = 0;
        for (size_t i = 0; i < n; ++i) {
            gx = gcd_u(gx, (uint64_t)(X[i] - xmin));
            gy = gcd_u(gy, (uint64_t)(Y[i] - ymin));
            gz = gcd_u(gz, (uint64_t)(Z[i] - zmin));
            if (gx == 1 && gy == 1 && gz == 1) break;
        }
        if (gx == 0) gx = 1;
        if (gy == 0) gy = 1;
        if (gz == 0) gz = 1;
        bool has_gcd = (gx > 1 || gy > 1 || gz > 1);
        uint64_t rx = (uint64_t)(xmax - xmin) / gx;
        uint64_t ry = (uint64_t)(ymax - ymin) / gy;
        uint64_t rz = (uint64_t)(zmax - zmin) / gz;
        auto bits_of = [](uint64_t r) -> int {
            return r == 0 ? 0 : (64 - __builtin_clzll(r));
        };
        int bx = bits_of(rx), by = bits_of(ry), bz = bits_of(rz);
        int max_b = std::max({bx, by, bz});

        // Header: xmin, ymin, zmin (64b each), bx, by, bz (8b each), has_gcd (1b)
        enc.enc_raw((uint64_t)xmin, 64);
        enc.enc_raw((uint64_t)ymin, 64);
        enc.enc_raw((uint64_t)zmin, 64);
        enc.enc_raw((uint64_t)bx, 8);
        enc.enc_raw((uint64_t)by, 8);
        enc.enc_raw((uint64_t)bz, 8);
        enc.enc_raw(has_gcd ? 1u : 0u, 1);
        if (has_gcd) {
            enc.enc_raw(gx, 64);
            enc.enc_raw(gy, 64);
            enc.enc_raw(gz, 64);
        }

        if (max_b == 0) {
            enc.enc_raw((uint64_t)n, 64);
            if (out_perm) for (size_t i = 0; i < n; ++i) out_perm->push_back((uint32_t)i);
            return enc.finish();
        }

        // Build deduplicated sorted point array + multiplicities (+ original indices for out_perm!)
        struct RawPt { uint32_t x, y, z, orig; };
        struct Pt { uint32_t x, y, z; uint32_t cnt; uint32_t orig_beg; };
        std::vector<RawPt> raw(n);
        for (size_t i = 0; i < n; ++i) {
            raw[i] = {(uint32_t)((uint64_t)(X[i] - xmin) / gx),
                      (uint32_t)((uint64_t)(Y[i] - ymin) / gy),
                      (uint32_t)((uint64_t)(Z[i] - zmin) / gz),
                      (uint32_t)i};
        }
        // Sort by exact BFS octree path (bit-interleaved from MSB max_b-1 down to 0)
        std::sort(raw.begin(), raw.end(), [&](const RawPt& a, const RawPt& b) {
            for (int d = max_b - 1; d >= 0; --d) {
                uint32_t oa = (((a.x >> d) & 1u) << 2) | (((a.y >> d) & 1u) << 1) | ((a.z >> d) & 1u);
                uint32_t ob = (((b.x >> d) & 1u) << 2) | (((b.y >> d) & 1u) << 1) | ((b.z >> d) & 1u);
                if (oa != ob) return oa < ob;
            }
            return a.orig < b.orig;
        });

        std::vector<uint32_t> orig_idx;
        if (out_perm) {
            orig_idx.resize(n);
            for (size_t i = 0; i < n; ++i) orig_idx[i] = raw[i].orig;
        }
        std::vector<Pt> pts;
        pts.reserve(n);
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

        // BFS level-by-level octree encoding
        struct Node { uint32_t x, y, z; uint32_t beg, end; uint8_t parent_pmask; };
        std::vector<Node> cur, nxt;
        cur.push_back({0, 0, 0, 0, (uint32_t)pts.size(), 0});

        OctreeMixModels mdl;
        CellMap level_map;      // nodes at current level (present = 1, updated with decoded state!)
        CellMap prev_level_map; // not needed separately if level_map holds current level!

        for (int d = max_b - 1; d >= 0; --d) {
            int ax = (d < bx) ? 1 : 0;
            int ay = (d < by) ? 1 : 0;
            int az = (d < bz) ? 1 : 0;
            int active_axes = ax + ay + az;
            int dbkt = std::min(7, d >> 1);

            // Populate presence map for current level (all nodes in `cur` are known to decoder!)
            level_map.reset(cur.size());
            for (const auto& nd : cur) {
                level_map.insert(nd.x, nd.y, nd.z, 1u); // bit 0 = present, bit 14 = 0 (not decoded yet)
            }

            nxt.clear();
            nxt.reserve(cur.size() * 2);

            for (const auto& nd : cur) {
                NodeNb18 nb;
                nb.load(level_map, nd.x, nd.y, nd.z, active_axes);
                int fcnt = nb.fcnt;
                int n18_bkt = std::min(7, nb.n18_cnt >> 1);

                // Strict IDCM Direct Leaf Coding: ONLY when truly isolated in 18-neighborhood (n18_cnt == 0)
                // Prevents misfiring raw bits on anisotropic 2D scan strips (red-rocks) & dense scans (bun000)!
                if (d >= 1 && d <= 10 && nb.n18_cnt == 0) {
                    int is_direct = (nd.end - nd.beg == 1) ? 1 : 0;
                    int ic = std::min(95, d - 1);
                    BitEst& bm = mdl.idcm_flag[(size_t)ic];
                    enc.enc_bit(bm.prob12(), is_direct);
                    bm.update(is_direct, 7);
                    if (is_direct) {
                        const Pt& p = pts[nd.beg];
                        uint32_t ox = ax ? ((p.x >> d) & 1u) : 0u;
                        uint32_t oy = ay ? ((p.y >> d) & 1u) : 0u;
                        uint32_t oz = az ? ((p.z >> d) & 1u) : 0u;
                        int child_o = (int)((ox << 2) | (oy << 1) | oz);
                        int rx = std::min(d + 1, bx);
                        int ry = std::min(d + 1, by);
                        int rz = std::min(d + 1, bz);
                        if (rx > 0) enc.enc_raw((uint64_t)p.x & ((1ull << rx) - 1ull), rx);
                        if (ry > 0) enc.enc_raw((uint64_t)p.y & ((1ull << ry) - 1ull), ry);
                        if (rz > 0) enc.enc_raw((uint64_t)p.z & ((1ull << rz) - 1ull), rz);
                        if (has_dups) {
                            mdl.dup_coder.encode(enc, (int64_t)(p.cnt - 1), 0, 0, 0, 0);
                        }
                        if (out_perm) {
                            for (uint32_t k = 0; k < p.cnt; ++k) out_perm->push_back(orig_idx[p.orig_beg + k]);
                        }
                        uint8_t ipm = (uint8_t)((ax ? 1 : 0) | (ay ? 2 : 0) | (az ? 4 : 0));
                        uint8_t ipp = (uint8_t)((ox ? 1 : 0) | (oy ? 2 : 0) | (oz ? 4 : 0));
                        level_map.insert(nd.x, nd.y, nd.z, pack_node_state((uint8_t)(1u << child_o), ipm, ipp));
                        continue;
                    }
                }

                // Group children [0..7]
                uint32_t c_beg[8]{}, c_end[8]{};
                uint8_t occ = 0;
                uint32_t p = nd.beg;
                for (int o = 0; o < 8; ++o) {
                    c_beg[o] = p;
                    while (p < nd.end) {
                        uint32_t ox = ax ? ((pts[p].x >> d) & 1u) : 0u;
                        uint32_t oy = ay ? ((pts[p].y >> d) & 1u) : 0u;
                        uint32_t oz = az ? ((pts[p].z >> d) & 1u) : 0u;
                        int po = (int)((ox << 2) | (oy << 1) | oz);
                        if (po != o) break;
                        ++p;
                    }
                    c_end[o] = p;
                    if (c_end[o] > c_beg[o]) occ |= (uint8_t)(1u << o);
                }

                // 3-Axis Planar Mode (when active_axes >= 2)
                uint8_t pmask = 0, ppos = 0;
                if (active_axes >= 2) {
                    const uint8_t lo_m[3] = {0x0Fu, 0x33u, 0x55u};
                    const uint8_t hi_m[3] = {0xF0u, 0xCCu, 0xAAu};
                    const int act[3] = {ax, ay, az};
                    uint32_t nb_st[6] = {nb.st_xm, nb.st_xp, nb.st_ym, nb.st_yp, nb.st_zm, nb.st_zp};
                    bool nb_ok[6]     = {nb.fxm, nb.fxp, nb.fym, nb.fyp, nb.fzm, nb.fzp};

                    for (int a = 0; a < 3; ++a) {
                        if (!act[a]) continue;
                        bool has0 = (occ & lo_m[a]) != 0;
                        bool has1 = (occ & hi_m[a]) != 0;
                        int is_pl = (has0 != has1) ? 1 : 0;

                        int nb_pl_cnt = 0, nb_pos0 = 0, nb_pos1 = 0, nb_dec = 0;
                        for (int f = 0; f < 6; ++f) {
                            if ((f >> 1) == a) continue;
                            if (!nb_ok[f]) continue;
                            if (nb_st[f] & (1u << 14)) {
                                ++nb_dec;
                                if ((nb_st[f] >> (8 + a)) & 1u) {
                                    ++nb_pl_cnt;
                                    if ((nb_st[f] >> (11 + a)) & 1u) ++nb_pos1;
                                    else ++nb_pos0;
                                }
                            }
                        }
                        int same_axis_nb = (nb_ok[a * 2] ? 1 : 0) | (nb_ok[a * 2 + 1] ? 2 : 0);
                        int c0 = std::min(63, (same_axis_nb << 4) | (std::min(3, nb_pl_cnt) << 2) | std::min(3, nb_dec));
                        int c1 = std::min(63, (((nd.parent_pmask >> a) & 1) << 5) | (dbkt << 2) | (std::min(3, fcnt >> 1)));
                        int c2 = std::min(31, (n18_bkt << 2) | (pmask & 3));
                        int mc = (same_axis_nb << 2) | std::min(3, nb_pl_cnt);

                        mdl.code_pf<RangeEnc, true>(enc, a, is_pl, c0, c1, c2, mc);
                        if (is_pl) {
                            pmask |= (uint8_t)(1u << a);
                            int pos = has1 ? 1 : 0;
                            int neg_face = nb_ok[a * 2] ? 1 : 0;
                            int pos_face = nb_ok[a * 2 + 1] ? 1 : 0;
                            int touch_lo = 0;
                            if (neg_face && (nb_st[a * 2] & (1u << 14))) {
                                uint8_t nocc = (uint8_t)(nb_st[a * 2] & 0xFFu);
                                touch_lo = (nocc & hi_m[a]) ? 1 : 0;
                            }
                            int dtrend = nb.diag_slope_trend(a); // 0=bal, 1=lo, 2=hi
                            int pc0 = std::min(63, (std::min(3, nb_pos1) << 4) | (std::min(3, nb_pos0) << 2) | (neg_face << 1) | pos_face);
                            int pc1 = std::min(63, (touch_lo << 5) | (dtrend << 3) | (same_axis_nb << 1) | (nb_pl_cnt > 0 ? 1 : 0));
                            int pc2 = std::min(63, (dtrend << 4) | (dbkt << 1) | ((nd.parent_pmask >> a) & 1));
                            int nb_dir = (nb_pos1 > nb_pos0) ? 2 : ((nb_pos0 > nb_pos1) ? 1 : 0);
                            int pmc = std::min(31, (nb_dir << 3) | (dtrend << 1) | (same_axis_nb != 0 ? 1 : 0));

                            mdl.code_pp<RangeEnc, true>(enc, a, pos, pc0, pc1, pc2, pmc);
                            if (pos) ppos |= (uint8_t)(1u << a);
                        }
                    }
                }

                // Determine eligible octants after anisotropic + planar elimination
                int elig[8];
                int n_elig = 0;
                for (int o = 0; o < 8; ++o) {
                    int ox = (o >> 2) & 1, oy = (o >> 1) & 1, oz = o & 1;
                    if (!ax && ox) continue;
                    if (!ay && oy) continue;
                    if (!az && oz) continue;
                    if ((pmask & 1) && ox != ((ppos >> 0) & 1)) continue;
                    if ((pmask & 2) && oy != ((ppos >> 1) & 1)) continue;
                    if ((pmask & 4) && oz != ((ppos >> 2) & 1)) continue;
                    elig[n_elig++] = o;
                }

                // Encode occupancy bits for eligible children (skip forced bits!)
                uint8_t dec_occ = 0;
                int known_ones = 0;
                for (int idx = 0; idx < n_elig; ++idx) {
                    int o = elig[idx];
                    int bit = (occ >> o) & 1;
                    bool must_be_one = (idx == n_elig - 1 && known_ones == 0);
                    if (!must_be_one && active_axes >= 2) {
                        const uint8_t lo_m[3] = {0x0Fu, 0x33u, 0x55u};
                        const uint8_t hi_m[3] = {0xF0u, 0xCCu, 0xAAu};
                        const int act[3] = {ax, ay, az};
                        uint8_t rem_mask = 0;
                        for (int j = idx + 1; j < n_elig; ++j) rem_mask |= (uint8_t)(1u << elig[j]);
                        for (int a = 0; a < 3; ++a) {
                            if (!act[a] || ((pmask >> a) & 1)) continue;
                            if ((dec_occ & lo_m[a]) == 0 && (rem_mask & lo_m[a]) == 0 && ((1u << o) & lo_m[a])) must_be_one = true;
                            if ((dec_occ & hi_m[a]) == 0 && (rem_mask & hi_m[a]) == 0 && ((1u << o) & hi_m[a])) must_be_one = true;
                        }
                    }

                    if (!must_be_one) {
                        int c0, c1, c2, c3, c4, mc;
                        nb.occ_ctx(o, dec_occ, pmask, active_axes, dbkt, known_ones, c0, c1, c2, c3, c4, mc);
                        mdl.code_occ<RangeEnc, true>(enc, bit, c0, c1, c2, c3, c4, mc);
                    }
                    if (bit) {
                        dec_occ |= (uint8_t)(1u << o);
                        ++known_ones;
                    }
                }

                // Store decoded node state into level_map for subsequent causal neighbors!
                level_map.insert(nd.x, nd.y, nd.z, pack_node_state(dec_occ, pmask, ppos));

                // Push children to next level
                for (int idx = 0; idx < n_elig; ++idx) {
                    int o = elig[idx];
                    if (!((dec_occ >> o) & 1)) continue;
                    uint32_t cx = ax ? ((nd.x << 1) | ((o >> 2) & 1u)) : nd.x;
                    uint32_t cy = ay ? ((nd.y << 1) | ((o >> 1) & 1u)) : nd.y;
                    uint32_t cz = az ? ((nd.z << 1) | (o & 1u)) : nd.z;
                    if (d > 0) {
                        nxt.push_back({cx, cy, cz, c_beg[o], c_end[o], pmask});
                    } else {
                        const Pt& lp = pts[c_beg[o]];
                        if (has_dups) {
                            mdl.dup_coder.encode(enc, (int64_t)(lp.cnt - 1), 0, 0, 0, 0);
                        }
                        if (out_perm) {
                            for (uint32_t k = 0; k < lp.cnt; ++k) out_perm->push_back(orig_idx[lp.orig_beg + k]);
                        }
                    }
                }
            }
            cur.swap(nxt);
        }

        return enc.finish();
    }

    // Decode unordered multiset of (X, Y, Z) -> exact multiset in BFS/octree order.
    static bool decode_set(const uint8_t* data, size_t len,
                           std::vector<int64_t>& X, std::vector<int64_t>& Y, std::vector<int64_t>& Z) {
        RangeDec dec(data, len);
        if ((uint8_t)dec.dec_raw(8) != MAGIC) return false;
        int64_t xmin = (int64_t)dec.dec_raw(64);
        int64_t ymin = (int64_t)dec.dec_raw(64);
        int64_t zmin = (int64_t)dec.dec_raw(64);
        int bx = (int)dec.dec_raw(8);
        int by = (int)dec.dec_raw(8);
        int bz = (int)dec.dec_raw(8);
        bool has_gcd = dec.dec_raw(1) != 0;
        uint64_t gx = 1, gy = 1, gz = 1;
        if (has_gcd) {
            gx = dec.dec_raw(64);
            gy = dec.dec_raw(64);
            gz = dec.dec_raw(64);
        }
        int max_b = std::max({bx, by, bz});

        X.clear(); Y.clear(); Z.clear();
        if (max_b == 0) {
            uint64_t n = dec.dec_raw(64);
            X.assign(n, xmin); Y.assign(n, ymin); Z.assign(n, zmin);
            return true;
        }
        bool has_dups = dec.dec_raw(1) != 0;

        struct Node { uint32_t x, y, z; uint8_t parent_pmask; };
        std::vector<Node> cur, nxt;
        cur.push_back({0, 0, 0, 0});

        OctreeMixModels mdl;
        CellMap level_map;

        auto emit = [&](uint32_t ux, uint32_t uy, uint32_t uz, uint32_t cnt) {
            for (uint32_t c = 0; c < cnt; ++c) {
                X.push_back(xmin + (int64_t)((uint64_t)ux * gx));
                Y.push_back(ymin + (int64_t)((uint64_t)uy * gy));
                Z.push_back(zmin + (int64_t)((uint64_t)uz * gz));
            }
        };

        for (int d = max_b - 1; d >= 0; --d) {
            int ax = (d < bx) ? 1 : 0;
            int ay = (d < by) ? 1 : 0;
            int az = (d < bz) ? 1 : 0;
            int active_axes = ax + ay + az;
            int dbkt = std::min(7, d >> 1);

            level_map.reset(cur.size());
            for (const auto& nd : cur) level_map.insert(nd.x, nd.y, nd.z, 1u);

            nxt.clear();
            nxt.reserve(cur.size() * 2);

            for (const auto& nd : cur) {
                NodeNb18 nb;
                nb.load(level_map, nd.x, nd.y, nd.z, active_axes);
                int fcnt = nb.fcnt;
                int n18_bkt = std::min(7, nb.n18_cnt >> 1);

                if (d >= 1 && d <= 10 && nb.n18_cnt == 0) {
                    int ic = std::min(95, d - 1);
                    BitEst& bm = mdl.idcm_flag[(size_t)ic];
                    int is_direct = dec.dec_bit(bm.prob12());
                    bm.update(is_direct, 7);
                    if (is_direct) {
                        int rx = std::min(d + 1, bx);
                        int ry = std::min(d + 1, by);
                        int rz = std::min(d + 1, bz);
                        uint32_t ux = rx > 0 ? (uint32_t)(((uint64_t)nd.x << rx) | dec.dec_raw(rx)) : nd.x;
                        uint32_t uy = ry > 0 ? (uint32_t)(((uint64_t)nd.y << ry) | dec.dec_raw(ry)) : nd.y;
                        uint32_t uz = rz > 0 ? (uint32_t)(((uint64_t)nd.z << rz) | dec.dec_raw(rz)) : nd.z;
                        uint32_t ox = ax ? ((ux >> d) & 1u) : 0u;
                        uint32_t oy = ay ? ((uy >> d) & 1u) : 0u;
                        uint32_t oz = az ? ((uz >> d) & 1u) : 0u;
                        int child_o = (int)((ox << 2) | (oy << 1) | oz);
                        uint32_t cnt = 1;
                        if (has_dups) cnt = (uint32_t)(mdl.dup_coder.decode(dec, 0, 0, 0, 0) + 1);
                        emit(ux, uy, uz, cnt);
                        uint8_t ipm = (uint8_t)((ax ? 1 : 0) | (ay ? 2 : 0) | (az ? 4 : 0));
                        uint8_t ipp = (uint8_t)((ox ? 1 : 0) | (oy ? 2 : 0) | (oz ? 4 : 0));
                        level_map.insert(nd.x, nd.y, nd.z, pack_node_state((uint8_t)(1u << child_o), ipm, ipp));
                        continue;
                    }
                }

                uint8_t pmask = 0, ppos = 0;
                if (active_axes >= 2) {
                    const uint8_t hi_m[3] = {0xF0u, 0xCCu, 0xAAu};
                    const int act[3] = {ax, ay, az};
                    uint32_t nb_st[6] = {nb.st_xm, nb.st_xp, nb.st_ym, nb.st_yp, nb.st_zm, nb.st_zp};
                    bool nb_ok[6]     = {nb.fxm, nb.fxp, nb.fym, nb.fyp, nb.fzm, nb.fzp};

                    for (int a = 0; a < 3; ++a) {
                        if (!act[a]) continue;
                        int nb_pl_cnt = 0, nb_pos0 = 0, nb_pos1 = 0, nb_dec = 0;
                        for (int f = 0; f < 6; ++f) {
                            if ((f >> 1) == a) continue;
                            if (!nb_ok[f]) continue;
                            if (nb_st[f] & (1u << 14)) {
                                ++nb_dec;
                                if ((nb_st[f] >> (8 + a)) & 1u) {
                                    ++nb_pl_cnt;
                                    if ((nb_st[f] >> (11 + a)) & 1u) ++nb_pos1;
                                    else ++nb_pos0;
                                }
                            }
                        }
                        int same_axis_nb = (nb_ok[a * 2] ? 1 : 0) | (nb_ok[a * 2 + 1] ? 2 : 0);
                        int c0 = std::min(63, (same_axis_nb << 4) | (std::min(3, nb_pl_cnt) << 2) | std::min(3, nb_dec));
                        int c1 = std::min(63, (((nd.parent_pmask >> a) & 1) << 5) | (dbkt << 2) | (std::min(3, fcnt >> 1)));
                        int c2 = std::min(31, (n18_bkt << 2) | (pmask & 3));
                        int mc = (same_axis_nb << 2) | std::min(3, nb_pl_cnt);

                        int is_pl = mdl.code_pf<RangeDec, false>(dec, a, 0, c0, c1, c2, mc);
                        if (is_pl) {
                            pmask |= (uint8_t)(1u << a);
                            int neg_face = nb_ok[a * 2] ? 1 : 0;
                            int pos_face = nb_ok[a * 2 + 1] ? 1 : 0;
                            int touch_lo = 0;
                            if (neg_face && (nb_st[a * 2] & (1u << 14))) {
                                uint8_t nocc = (uint8_t)(nb_st[a * 2] & 0xFFu);
                                touch_lo = (nocc & hi_m[a]) ? 1 : 0;
                            }
                            int dtrend = nb.diag_slope_trend(a);
                            int pc0 = std::min(63, (std::min(3, nb_pos1) << 4) | (std::min(3, nb_pos0) << 2) | (neg_face << 1) | pos_face);
                            int pc1 = std::min(63, (touch_lo << 5) | (dtrend << 3) | (same_axis_nb << 1) | (nb_pl_cnt > 0 ? 1 : 0));
                            int pc2 = std::min(63, (dtrend << 4) | (dbkt << 1) | ((nd.parent_pmask >> a) & 1));
                            int nb_dir = (nb_pos1 > nb_pos0) ? 2 : ((nb_pos0 > nb_pos1) ? 1 : 0);
                            int pmc = std::min(31, (nb_dir << 3) | (dtrend << 1) | (same_axis_nb != 0 ? 1 : 0));

                            int pos = mdl.code_pp<RangeDec, false>(dec, a, 0, pc0, pc1, pc2, pmc);
                            if (pos) ppos |= (uint8_t)(1u << a);
                        }
                    }
                }

                int elig[8];
                int n_elig = 0;
                for (int o = 0; o < 8; ++o) {
                    int ox = (o >> 2) & 1, oy = (o >> 1) & 1, oz = o & 1;
                    if (!ax && ox) continue;
                    if (!ay && oy) continue;
                    if (!az && oz) continue;
                    if ((pmask & 1) && ox != ((ppos >> 0) & 1)) continue;
                    if ((pmask & 2) && oy != ((ppos >> 1) & 1)) continue;
                    if ((pmask & 4) && oz != ((ppos >> 2) & 1)) continue;
                    elig[n_elig++] = o;
                }

                uint8_t dec_occ = 0;
                int known_ones = 0;
                for (int idx = 0; idx < n_elig; ++idx) {
                    int o = elig[idx];
                    bool must_be_one = (idx == n_elig - 1 && known_ones == 0);
                    if (!must_be_one && active_axes >= 2) {
                        const uint8_t lo_m[3] = {0x0Fu, 0x33u, 0x55u};
                        const uint8_t hi_m[3] = {0xF0u, 0xCCu, 0xAAu};
                        const int act[3] = {ax, ay, az};
                        uint8_t rem_mask = 0;
                        for (int j = idx + 1; j < n_elig; ++j) rem_mask |= (uint8_t)(1u << elig[j]);
                        for (int a = 0; a < 3; ++a) {
                            if (!act[a] || ((pmask >> a) & 1)) continue;
                            if ((dec_occ & lo_m[a]) == 0 && (rem_mask & lo_m[a]) == 0 && ((1u << o) & lo_m[a])) must_be_one = true;
                            if ((dec_occ & hi_m[a]) == 0 && (rem_mask & hi_m[a]) == 0 && ((1u << o) & hi_m[a])) must_be_one = true;
                        }
                    }

                    int bit = 1;
                    if (!must_be_one) {
                        int c0, c1, c2, c3, c4, mc;
                        nb.occ_ctx(o, dec_occ, pmask, active_axes, dbkt, known_ones, c0, c1, c2, c3, c4, mc);
                        bit = mdl.code_occ<RangeDec, false>(dec, 0, c0, c1, c2, c3, c4, mc);
                    }
                    if (bit) {
                        dec_occ |= (uint8_t)(1u << o);
                        ++known_ones;
                    }
                }

                level_map.insert(nd.x, nd.y, nd.z, pack_node_state(dec_occ, pmask, ppos));

                for (int idx = 0; idx < n_elig; ++idx) {
                    int o = elig[idx];
                    if (!((dec_occ >> o) & 1)) continue;
                    uint32_t cx = ax ? ((nd.x << 1) | ((o >> 2) & 1u)) : nd.x;
                    uint32_t cy = ay ? ((nd.y << 1) | ((o >> 1) & 1u)) : nd.y;
                    uint32_t cz = az ? ((nd.z << 1) | (o & 1u)) : nd.z;
                    if (d > 0) {
                        nxt.push_back({cx, cy, cz, pmask});
                    } else {
                        uint32_t cnt = 1;
                        if (has_dups) cnt = (uint32_t)(mdl.dup_coder.decode(dec, 0, 0, 0, 0) + 1);
                        emit(cx, cy, cz, cnt);
                    }
                }
            }
            cur.swap(nxt);
        }
        return true;
    }
};

// Fenwick tree for O(N log N) exact local-rank permutation coding
struct Fenwick {
    std::vector<int32_t> bit;
    int n = 0;
    explicit Fenwick(int n_) : bit(n_ + 1, 0), n(n_) {
        for (int i = 1; i <= n; ++i) {
            bit[i] += 1;
            int j = i + (i & -i);
            if (j <= n) bit[j] += bit[i];
        }
    }
    inline void remove(int idx0) {
        for (int i = idx0 + 1; i <= n; i += i & -i) bit[i] -= 1;
    }
    inline int rank(int idx0) const { // number of remaining elements strictly before idx0
        int s = 0;
        for (int i = idx0; i > 0; i -= i & -i) s += bit[i];
        return s;
    }
    inline int kth(int k0) const { // 0-based k-th remaining element
        int idx = 0;
        int target = k0 + 1;
        int step = 1;
        while ((step << 1) <= n) step <<= 1;
        for (; step > 0; step >>= 1) {
            if (idx + step <= n && bit[idx + step] < target) {
                target -= bit[idx + step];
                idx += step;
            }
        }
        return idx; // 0-based
    }
};

// Deterministic physics/spatial sort key for Set-First + Residual Permutation (PCC3-SetPerm)
enum PermKeyKind : uint8_t {
    PK_OCTREE  = 0, // keep decoded octree BFS order
    PK_XY      = 1, // lexicographic (X, Y, Z)
    PK_YX      = 2, // lexicographic (Y, X, Z)
    PK_RING_AZ = 3, // origin-centered (quantized_elev_ring, atan2_octant_az) for KITTI
    PK_AZ_EL   = 4, // origin-centered (azimuth, elevation) for TLS
};

// Pure-integer octant pseudo-angle in [0, 8*65536) monotonic with atan2(y, x) — ZERO libm!
inline uint32_t int_octant_angle(int64_t x, int64_t y) {
    if (x == 0 && y == 0) return 0;
    int64_t ax = x < 0 ? -x : x;
    int64_t ay = y < 0 ? -y : y;
    // Map to [0..65535] within octant
    auto ratio = [](int64_t num, int64_t den) -> uint32_t {
        if (den == 0) return 0;
        return (uint32_t)(((__int128)num * 65535) / den);
    };
    if (y >= 0) {
        if (x >= 0) return (ax >= ay) ? ratio(ay, ax) : (131071u - ratio(ax, ay));
        else        return (ay >= ax) ? (131072u + ratio(ax, ay)) : (262143u - ratio(ay, ax));
    } else {
        if (x < 0)  return (ax >= ay) ? (262144u + ratio(ay, ax)) : (393215u - ratio(ax, ay));
        else        return (ay >= ax) ? (393216u + ratio(ax, ay)) : (524287u - ratio(ay, ax));
    }
}

inline std::vector<uint32_t> sort_by_key(const std::vector<int64_t>& X,
                                         const std::vector<int64_t>& Y,
                                         const std::vector<int64_t>& Z,
                                         PermKeyKind kind) {
    size_t n = X.size();
    std::vector<uint32_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = (uint32_t)i;
    if (kind == PK_OCTREE) return ord;
    if (kind == PK_XY) {
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
            if (X[a] != X[b]) return X[a] < X[b];
            if (Y[a] != Y[b]) return Y[a] < Y[b];
            return Z[a] < Z[b];
        });
    } else if (kind == PK_YX) {
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
            if (Y[a] != Y[b]) return Y[a] < Y[b];
            if (X[a] != X[b]) return X[a] < X[b];
            return Z[a] < Z[b];
        });
    } else if (kind == PK_RING_AZ || kind == PK_AZ_EL) {
        std::vector<uint64_t> keys(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t az = int_octant_angle(X[i], Y[i]);
            int64_t rho = 1;
            {
                unsigned __int128 s = (unsigned __int128)((__int128)X[i]*X[i] + (__int128)Y[i]*Y[i]);
                if (s > 0) {
                    // fast integer sqrt
                    uint64_t hi = (uint64_t)(s >> 64);
                    int bits = hi ? (128 - __builtin_clzll(hi)) : (64 - __builtin_clzll((uint64_t)s));
                    unsigned __int128 r = (unsigned __int128)1 << ((bits + 1) >> 1);
                    while (true) {
                        unsigned __int128 nr = (r + s / r) >> 1;
                        if (nr >= r) { rho = (int64_t)r; break; }
                        r = nr;
                    }
                }
            }
            int64_t el = (int64_t)(((__int128)Z[i] << 16) / (rho > 0 ? rho : 1));
            uint32_t el_u = (uint32_t)(el + (1LL << 30));
            if (kind == PK_RING_AZ) {
                // Coarsely bucket elevation (~64 rings across typical LiDAR FOV), descending ring then descending az
                uint32_t ring = el_u >> 11;
                keys[i] = ((uint64_t)(0xFFFFFFFFu - ring) << 32) | (uint64_t)(0xFFFFFFFFu - az);
            } else {
                keys[i] = ((uint64_t)(az >> 6) << 32) | (uint64_t)el_u;
            }
        }
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
            return keys[a] < keys[b];
        });
    }
    return ord;
}

// Encode residual permutation from `sorted` multiset to exact input order `Xin, Yin, Zin`!
// Returns encoded permutation bytes (exact bit-for-bit order recovery!).
inline std::vector<uint8_t> encode_perm(const std::vector<int64_t>& sX,
                                        const std::vector<int64_t>& sY,
                                        const std::vector<int64_t>& sZ,
                                        const int64_t* Xin, const int64_t* Yin, const int64_t* Zin,
                                        PermKeyKind kind) {
    size_t n = sX.size();
    auto ord = sort_by_key(sX, sY, sZ, kind);
    // Map each distinct (x,y,z) to queue of positions in `ord`
    struct Key3 {
        int64_t x, y, z;
        bool operator==(const Key3& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct Key3Hash {
        size_t operator()(const Key3& k) const {
            uint64_t h = (uint64_t)k.x * 0x9E3779B97F4A7C15ull ^
                         ((uint64_t)k.y * 0xBF58476D1CE4E5B9ull) ^
                         ((uint64_t)k.z * 0x94D049BB133111EBull);
            h ^= h >> 30;
            return (size_t)h;
        }
    };
    // Build linked list of indices per unique coordinate for O(1) lookup (duplicates take nearest next!)
    std::unordered_map<Key3, uint32_t, Key3Hash> head;
    head.reserve(n * 2);
    std::vector<uint32_t> next_dup(n, UINT32_MAX);
    for (size_t pos = n; pos-- > 0; ) {
        uint32_t orig_i = ord[pos];
        Key3 k{sX[orig_i], sY[orig_i], sZ[orig_i]};
        auto it = head.find(k);
        if (it != head.end()) next_dup[pos] = it->second;
        head[k] = (uint32_t)pos;
    }

    Fenwick fw((int)n);
    FactoredResidualCoder rc_perm(32, 32, 8, 8);
    RangeEnc enc;
    enc.enc_raw((uint64_t)kind, 8);
    int prev_rank = 0;
    int last_b = 0, run = 0, sgn_h = 0;
    for (size_t i = 0; i < n; ++i) {
        Key3 k{Xin[i], Yin[i], Zin[i]};
        uint32_t pos = head[k];
        head[k] = next_dup[pos];
        int rem = (int)(n - i);
        int r = fw.rank((int)pos);
        // Circular signed delta in [-rem/2, rem/2]
        int64_t dr = (int64_t)r - (int64_t)prev_rank;
        if (dr > rem / 2) dr -= rem;
        else if (dr < -(rem / 2)) dr += rem;
        int c0 = std::min(31, (last_b << 1) | (run > 0 ? 1 : 0));
        int c1 = ((sgn_h & 7) << 2) | std::min(3, run >> 2);
        int c2 = std::min(7, (int)(32 - __builtin_clz((unsigned)rem)) >> 2);
        rc_perm.encode(enc, dr, c0, c1, c2, 0);
        fw.remove((int)pos);
        prev_rank = (rem > 1) ? (r % (rem - 1)) : 0;
        if (dr == 0) { if (run < 63) ++run; } else run = 0;
        last_b = std::min(15, (dr == 0) ? 0 : (64 - __builtin_clzll((uint64_t)(dr < 0 ? -dr : dr))));
        sgn_h = ((sgn_h << 1) | (dr < 0 ? 1 : 0)) & 7;
    }
    return enc.finish();
}

inline bool decode_perm(const std::vector<int64_t>& sX,
                        const std::vector<int64_t>& sY,
                        const std::vector<int64_t>& sZ,
                        const uint8_t* pdata, size_t plen,
                        std::vector<int64_t>& Xout,
                        std::vector<int64_t>& Yout,
                        std::vector<int64_t>& Zout) {
    size_t n = sX.size();
    RangeDec dec(pdata, plen);
    PermKeyKind kind = (PermKeyKind)dec.dec_raw(8);
    auto ord = sort_by_key(sX, sY, sZ, kind);
    Fenwick fw((int)n);
    FactoredResidualCoder rc_perm(32, 32, 8, 8);
    Xout.resize(n); Yout.resize(n); Zout.resize(n);
    int prev_rank = 0;
    int last_b = 0, run = 0, sgn_h = 0;
    for (size_t i = 0; i < n; ++i) {
        int rem = (int)(n - i);
        int c0 = std::min(31, (last_b << 1) | (run > 0 ? 1 : 0));
        int c1 = ((sgn_h & 7) << 2) | std::min(3, run >> 2);
        int c2 = std::min(7, (int)(32 - __builtin_clz((unsigned)rem)) >> 2);
        int64_t dr = rc_perm.decode(dec, c0, c1, c2, 0);
        int64_t r = ((int64_t)prev_rank + dr) % rem;
        if (r < 0) r += rem;
        int pos = fw.kth((int)r);
        uint32_t orig_i = ord[(size_t)pos];
        Xout[i] = sX[orig_i]; Yout[i] = sY[orig_i]; Zout[i] = sZ[orig_i];
        fw.remove(pos);
        prev_rank = (rem > 1) ? ((int)r % (rem - 1)) : 0;
        if (dr == 0) { if (run < 63) ++run; } else run = 0;
        last_b = std::min(15, (dr == 0) ? 0 : (64 - __builtin_clzll((uint64_t)(dr < 0 ? -dr : dr))));
        sgn_h = ((sgn_h << 1) | (dr < 0 ? 1 : 0)) & 7;
    }
    return true;
}

} // namespace pcc3
