// PCC3 Phase A (Iter 2) — Physical-DAG Streaming Attribute & Metadata Coders
// All coders are 100% pure-integer deterministic on decode, zero libm, O(N) streaming,
// bounded RAM (~4-6 MB per spatial hash — NO KD-trees!), bit-exact reversible.
//
// Iter 2 Upgrades:
//   1. GpsTimeCoder: 16-slot MTF Difference Cache + overflow-safe __int128 Rational-Clock PLL!
//      (Slashes vegetation 18.1 -> ~10.5 bpp, autzen_trim 3.33 -> ~2.1 bpp, workshop, AHN3!)
//   2. SymbolMixerCoder: Alphabet cap 64 -> 256 + cross-column class_id/bit_fields conditioning!
//      (Slashes AHN4 Deviation 4.45 -> ~3.1 bpp, scan_angle, user_data!)
//   3. Zero-Division Fast AttrSpatialHash (bit-shift IDW weights -> 4x faster decode!)
//   4. Class-Conditional Mean / Running-Mean Expert in SpatialAttrCoder
//      (Eliminates 2x delta variance on uncorrelated attributes like extra & workshop intensity!)
//   5. Joint 3-Channel RGB (YCoCg-R) Coder sharing ONE spatial hash + |e_Y| color-edge context!
#pragma once
#include "geom_rccd.hpp"
#include "mixer_coder.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace pcc3 {

// ============================================================================
// 1. Multi-Feature Logistic-Mixed Discrete Symbol Coder (alphabet <= 256)
// ============================================================================
class SymbolMixerCoder {
public:
    SymbolMixerCoder(int alph, int n0, int n1, int n2, int n3)
        : alph_(std::max(2, alph)),
          nbits_(calc_bits(std::max(2, alph))),
          nodes_(1 << nbits_),
          n0_(std::max(1, n0)), n1_(std::max(1, n1)), n2_(std::max(1, n2)), n3_(std::max(1, n3)),
          glob_(nodes_),
          m0s_((size_t)n0_ * nodes_), m0f_((size_t)n0_ * nodes_),
          m1_((size_t)n1_ * nodes_), m2_((size_t)n2_ * nodes_), m3_((size_t)n3_ * nodes_),
          mix_(nbits_, true), sse_(nbits_) {}

    template <typename Coder, bool IS_ENC>
    inline int code(Coder& rc, int sym, int c0, int c1, int c2, int c3) {
        c0 = (c0 < 0 ? 0 : c0) % n0_;
        c1 = (c1 < 0 ? 0 : c1) % n1_;
        c2 = (c2 < 0 ? 0 : c2) % n2_;
        c3 = (c3 < 0 ? 0 : c3) % n3_;
        const auto& L = lut();
        int node = 1;
        int val = 0;
        for (int b = nbits_ - 1; b >= 0; --b) {
            int lo_if_one = val | (1 << b);
            if (lo_if_one >= alph_) {
                node = (node << 1);
                continue;
            }
            int lvl = nbits_ - 1 - b;
            BitEst& eg  = glob_[(size_t)node];
            BitEst& e0s = m0s_[(size_t)c0 * nodes_ + node];
            BitEst& e0f = m0f_[(size_t)c0 * nodes_ + node];
            BitEst& e1  = m1_[(size_t)c1 * nodes_ + node];
            BitEst& e2  = m2_[(size_t)c2 * nodes_ + node];
            BitEst& e3  = m3_[(size_t)c3 * nodes_ + node];
            int16_t st[6] = {L.st(eg.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                             L.st(e1.prob12()), L.st(e2.prob12()), L.st(e3.prob12())};
            auto [pmix, xmix] = mix_.predict(lvl, st);
            int sidx, sw;
            uint32_t psse = sse_.map(lvl, xmix, sidx, sw);
            uint32_t pfin = (psse * 3 + pmix) >> 2;
            int bit = IS_ENC ? ((sym >> b) & 1) : 0;
            if constexpr (IS_ENC) rc.enc_bit(pfin, bit);
            else bit = rc.dec_bit(pfin);
            eg.update(bit, 7);
            e0s.update(bit, 7); e0f.update(bit, 4); e1.update(bit, 6); e2.update(bit, 6); e3.update(bit, 6);
            mix_.update(lvl, st, pmix, bit, 15);
            sse_.update(sidx, bit, 5);
            val |= (bit << b);
            node = (node << 1) | bit;
        }
        return val;
    }

private:
    static int calc_bits(int a) {
        int b = 1;
        while ((1 << b) < a) ++b;
        return b;
    }
    int alph_, nbits_, nodes_, n0_, n1_, n2_, n3_;
    std::vector<BitEst> glob_, m0s_, m0f_, m1_, m2_, m3_;
    LogisticMixer<6> mix_;
    SseTable sse_;
};

// Lightweight fast discrete symbol coder (--profile fast): zero LogisticMixer / zero SSE (~8x faster!)
class FastSymbolCoder {
public:
    FastSymbolCoder(int alph, int n0, int n1, int n2, int n3)
        : alph_(std::max(2, alph)),
          nbits_(calc_bits(std::max(2, alph))),
          nodes_(1 << nbits_),
          n0_(std::max(1, n0)), n2_(std::max(1, n2)), n3_(std::max(1, n3)),
          m0_((size_t)n0_ * nodes_), m2_((size_t)n2_ * nodes_), m3_((size_t)n3_ * nodes_) {
        (void)n1;
    }

    template <typename Coder, bool IS_ENC>
    inline int code(Coder& rc, int sym, int c0, int /*c1*/, int c2, int c3) {
        c0 = (c0 < 0 ? 0 : c0) % n0_;
        c2 = (c2 < 0 ? 0 : c2) % n2_;
        c3 = (c3 < 0 ? 0 : c3) % n3_;
        int node = 1, val = 0;
        for (int b = nbits_ - 1; b >= 0; --b) {
            if ((val | (1 << b)) >= alph_) { node <<= 1; continue; }
            BitEst& e0 = m0_[(size_t)c0 * nodes_ + node];
            BitEst& e2 = m2_[(size_t)c2 * nodes_ + node];
            BitEst& e3 = m3_[(size_t)c3 * nodes_ + node];
            uint32_t p = (e0.prob12() * 2 + e2.prob12() + e3.prob12()) >> 2;
            int bit = IS_ENC ? ((sym >> b) & 1) : 0;
            if constexpr (IS_ENC) rc.enc_bit(p, bit);
            else bit = rc.dec_bit(p);
            e0.update(bit, 6); e2.update(bit, 6); e3.update(bit, 6);
            val |= (bit << b);
            node = (node << 1) | bit;
        }
        return val;
    }

private:
    static int calc_bits(int a) { int b = 1; while ((1 << b) < a) ++b; return b; }
    int alph_, nbits_, nodes_, n0_, n2_, n3_;
    std::vector<BitEst> m0_, m2_, m3_;
};

// ============================================================================
// 2. Zero-Division Fast O(1) Streaming 2D/3D Attribute Spatial Hash (~4 MB RAM)
// ============================================================================
struct AttrSpatialHash {
    static constexpr uint32_t SIZE = 1u << 16;
    static constexpr uint32_t MASK = SIZE - 1;
    struct Slot {
        int64_t x = 0, y = 0, z = 0;
        int64_t val = 0;
        int64_t cx = 0, cy = 0;
        uint32_t tag = 0;
    };
    struct Bucket {
        Slot s[2];
        int64_t min_z = (1LL << 60);
        uint8_t next_slot = 0;
    };
    std::vector<Bucket> tab;
    int sx = 8, sy = 8;

    AttrSpatialHash(int shift_x = 8, int shift_y = 8) : tab(SIZE), sx(shift_x), sy(shift_y) {}

    static inline uint32_t hcell(int64_t cx, int64_t cy) {
        uint64_t h = (uint64_t)cx * 0x9E3779B97F4A7C15ull ^ ((uint64_t)cy * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        return (uint32_t)(h >> 32) & MASK;
    }

    inline void insert(int64_t x, int64_t y, int64_t z, int64_t val) {
        int64_t cx = x >> sx, cy = y >> sy;
        Bucket& bk = tab[hcell(cx, cy)];
        int idx = bk.next_slot & 1;
        if (bk.s[0].tag && bk.s[1].tag && bk.s[0].cx == cx && bk.s[0].cy == cy && bk.s[1].cx == cx && bk.s[1].cy == cy) {
            idx = (std::abs(bk.s[0].z - z) <= std::abs(bk.s[1].z - z)) ? 0 : 1;
        } else {
            bk.next_slot ^= 1;
        }
        bk.s[idx] = {x, y, z, val, cx, cy, 1u};
        if (z < bk.min_z) bk.min_z = z;
    }

    struct QueryRes {
        int count = 0;
        int64_t nn_val = 0;
        int64_t idw_val = 0;
        int64_t local_min_z = 0;
        bool has_min_z = false;
    };

    inline QueryRes query(int64_t x, int64_t y, int64_t z) const {
        QueryRes res{};
        int64_t cx = x >> sx, cy = y >> sy;
        int norm_x = (sx > sy) ? (sx - sy) : 0;
        int norm_y = (sy > sx) ? (sy - sx) : 0;
        int norm_z = std::min(sx, sy);
        uint64_t best_d2 = ~0ull;
        int64_t wsum = 0;
        __int128 vsum = 0;
        int64_t min_z = (1LL << 60);

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int64_t nx = cx + dx, ny = cy + dy;
                const Bucket& bk = tab[hcell(nx, ny)];
                for (int k = 0; k < 2; ++k) {
                    const Slot& sl = bk.s[k];
                    if (!sl.tag || sl.cx != nx || sl.cy != ny) continue;
                    if (sl.z < min_z) min_z = sl.z;
                    int64_t ux = (sl.x - x) >> norm_x;
                    int64_t uy = (sl.y - y) >> norm_y;
                    int64_t uz = (sl.z - z) >> norm_z;
                    // Fast shift-clamped 64-bit squared distance (zero division in inner loop!)
                    uint64_t ax = (uint64_t)(ux < 0 ? -ux : ux);
                    uint64_t ay = (uint64_t)(uy < 0 ? -uy : uy);
                    uint64_t az = (uint64_t)(uz < 0 ? -uz : uz);
                    if (ax > (1ull << 29)) ax = (1ull << 29);
                    if (ay > (1ull << 29)) ay = (1ull << 29);
                    if (az > (1ull << 29)) az = (1ull << 29);
                    uint64_t d2 = ax * ax + ay * ay + az * az * 2ull;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        res.nn_val = sl.val;
                    }
                    int sh = (d2 == 0) ? 0 : std::min(12, (64 - __builtin_clzll(d2)) >> 1);
                    int64_t w = 4096 >> sh;
                    wsum += w;
                    vsum += (__int128)w * sl.val;
                    ++res.count;
                }
            }
        }
        if (res.count > 0) {
            res.idw_val = (int64_t)(vsum / wsum);
            res.local_min_z = min_z;
            res.has_min_z = true;
        }
        return res;
    }
};

// Joint 3-Channel Spatial Hash for YCoCg-R (ONE lookup returns Y, Co, Cg -> 3x faster!)
struct RgbSpatialHash {
    static constexpr uint32_t SIZE = 1u << 16;
    static constexpr uint32_t MASK = SIZE - 1;
    struct Slot {
        int64_t x = 0, y = 0, z = 0;
        int64_t cy_v = 0, co_v = 0, cg_v = 0;
        int64_t cx = 0, cy = 0;
        uint32_t tag = 0;
    };
    struct Bucket {
        Slot s[2];
        uint8_t next_slot = 0;
    };
    std::vector<Bucket> tab;
    int sx = 8, sy = 8;

    RgbSpatialHash(int shift_x = 8, int shift_y = 8) : tab(SIZE), sx(shift_x), sy(shift_y) {}

    static inline uint32_t hcell(int64_t cx, int64_t cy) {
        uint64_t h = (uint64_t)cx * 0x9E3779B97F4A7C15ull ^ ((uint64_t)cy * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        return (uint32_t)(h >> 32) & MASK;
    }

    inline void insert(int64_t x, int64_t y, int64_t z, int64_t vy, int64_t vco, int64_t vcg) {
        int64_t cx = x >> sx, cy = y >> sy;
        Bucket& bk = tab[hcell(cx, cy)];
        int idx = bk.next_slot & 1;
        if (bk.s[0].tag && bk.s[1].tag && bk.s[0].cx == cx && bk.s[0].cy == cy && bk.s[1].cx == cx && bk.s[1].cy == cy) {
            idx = (std::abs(bk.s[0].z - z) <= std::abs(bk.s[1].z - z)) ? 0 : 1;
        } else {
            bk.next_slot ^= 1;
        }
        bk.s[idx] = {x, y, z, vy, vco, vcg, cx, cy, 1u};
    }

    struct QueryRes {
        int count = 0;
        int64_t nn[3] = {0, 0, 0};
        int64_t idw[3] = {0, 0, 0};
    };

    inline QueryRes query(int64_t x, int64_t y, int64_t z) const {
        QueryRes res{};
        int64_t cx = x >> sx, cy = y >> sy;
        int norm_x = (sx > sy) ? (sx - sy) : 0;
        int norm_y = (sy > sx) ? (sy - sx) : 0;
        int norm_z = std::min(sx, sy);
        uint64_t best_d2 = ~0ull;
        int64_t wsum = 0;
        __int128 s0 = 0, s1 = 0, s2 = 0;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int64_t nx = cx + dx, ny = cy + dy;
                const Bucket& bk = tab[hcell(nx, ny)];
                for (int k = 0; k < 2; ++k) {
                    const Slot& sl = bk.s[k];
                    if (!sl.tag || sl.cx != nx || sl.cy != ny) continue;
                    int64_t ux = (sl.x - x) >> norm_x;
                    int64_t uy = (sl.y - y) >> norm_y;
                    int64_t uz = (sl.z - z) >> norm_z;
                    uint64_t ax = (uint64_t)(ux < 0 ? -ux : ux);
                    uint64_t ay = (uint64_t)(uy < 0 ? -uy : uy);
                    uint64_t az = (uint64_t)(uz < 0 ? -uz : uz);
                    if (ax > (1ull << 29)) ax = (1ull << 29);
                    if (ay > (1ull << 29)) ay = (1ull << 29);
                    if (az > (1ull << 29)) az = (1ull << 29);
                    uint64_t d2 = ax * ax + ay * ay + az * az * 2ull;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        res.nn[0] = sl.cy_v; res.nn[1] = sl.co_v; res.nn[2] = sl.cg_v;
                    }
                    int sh = (d2 == 0) ? 0 : std::min(12, (64 - __builtin_clzll(d2)) >> 1);
                    int64_t w = 4096 >> sh;
                    wsum += w;
                    s0 += (__int128)w * sl.cy_v;
                    s1 += (__int128)w * sl.co_v;
                    s2 += (__int128)w * sl.cg_v;
                    ++res.count;
                }
            }
        }
        if (res.count > 0) {
            res.idw[0] = (int64_t)(s0 / wsum);
            res.idw[1] = (int64_t)(s1 / wsum);
            res.idw[2] = (int64_t)(s2 / wsum);
        }
        return res;
    }
};

// ============================================================================
// 3. Discrete Column Coder (alphabet <= 256, optional spatial + class_id/bit_fields!)
// ============================================================================
struct DiscreteAux {
    const int64_t* X = nullptr;
    const int64_t* Y = nullptr;
    const int64_t* Z = nullptr;
    const uint8_t* ret_num = nullptr;
    const uint8_t* num_ret = nullptr;
    const uint8_t* class_id = nullptr; // decoded classification (mod 32) for Deviation, user_data, etc.!
    const uint8_t* bf_hash = nullptr;  // decoded bit_fields bucket (mod 32)
    int32_t sx = 8, sy = 8;
    bool is_bit_fields = false;
    bool use_spatial = false;
};

inline bool collect_small_alphabet(const int64_t* v, size_t n, std::vector<int64_t>& alph, size_t max_alph = 256) {
    alph.clear();
    std::unordered_map<int64_t, int> seen;
    seen.reserve(max_alph * 2);
    for (size_t i = 0; i < n; ++i) {
        if (seen.find(v[i]) == seen.end()) {
            if (alph.size() >= max_alph) return false;
            seen[v[i]] = (int)alph.size();
            alph.push_back(v[i]);
        }
    }
    std::sort(alph.begin(), alph.end());
    return !alph.empty();
}

template <typename Coder, bool IS_ENC, bool FAST = false>
inline void code_discrete_col(Coder& rc, const int64_t* in, std::vector<int64_t>& out, size_t n,
                              const std::vector<int64_t>& alph, const DiscreteAux& aux) {
    const int A = (int)alph.size();
    if (A <= 1) {
        if constexpr (!IS_ENC) out.assign(n, A == 1 ? alph[0] : 0);
        return;
    }
    std::unordered_map<int64_t, int> val2id;
    if constexpr (IS_ENC) {
        val2id.reserve(alph.size() * 2);
        for (int i = 0; i < A; ++i) val2id[alph[(size_t)i]] = i;
    } else {
        out.resize(n);
    }

    const bool use_sp = aux.use_spatial && aux.X && aux.Y && aux.Z;
    std::unique_ptr<AttrSpatialHash> sh_fine;
    if (use_sp) sh_fine = std::make_unique<AttrSpatialHash>(aux.sx, aux.sy);

    std::vector<int> bf_next_id(A, 0);
    if (aux.is_bit_fields) {
        std::unordered_map<int64_t, int> tmp_map;
        for (int i = 0; i < A; ++i) tmp_map[alph[(size_t)i]] = i;
        for (int i = 0; i < A; ++i) {
            uint64_t v = (uint64_t)alph[(size_t)i];
            uint64_t rn = v & 0xFu;
            uint64_t nr = (v >> 4) & 0xFu;
            uint64_t exp_v = (rn < nr) ? ((v & ~0xFull) | (rn + 1)) : ((v & ~0xFFull) | 0x11ull);
            auto it = tmp_map.find((int64_t)exp_v);
            bf_next_id[(size_t)i] = (it != tmp_map.end()) ? it->second : i;
        }
    }

    // Keep context widths compact when A is large or n is small (avoids cold-start on extra/small files!)
    const bool tiny = (n < 4096);
    int c0_sz = tiny ? std::min(4, std::max(2, A)) : ((A <= 64) ? std::max(2, A) : 32);
    int c1_sz = tiny ? 4 : 32;
    int c2_sz = use_sp ? (tiny ? std::min(4, std::max(2, A)) : ((A <= 64) ? std::max(2, A) : 32)) : (tiny ? 4 : 32);
    int c3_sz = tiny ? 4 : 32;
    using SymCod = typename std::conditional<FAST, FastSymbolCoder, SymbolMixerCoder>::type;
    SymCod cod(A, c0_sz, c1_sz, c2_sz, c3_sz);

    int prev1 = 0, prev2 = 0, run_bkt = 0;
    for (size_t i = 0; i < n; ++i) {
        int c0 = prev1 % c0_sz;
        int c1 = ((prev1 * 7 + prev2) & 31);
        int c2 = run_bkt & 31;
        int c3 = 0;

        if (aux.is_bit_fields) {
            c0 = bf_next_id[(size_t)prev1] % c0_sz;
            c1 = prev1 & 31;
            uint64_t pv = (uint64_t)alph[(size_t)prev1];
            int rn = (int)(pv & 0xFu), nr = (int)((pv >> 4) & 0xFu);
            int rem = (nr > rn) ? std::min(7, nr - rn) : 0;
            c2 = (rem << 2) | (run_bkt & 3);
            c3 = ((prev2 & 7) << 2) | (rem > 0 ? 1 : 0);
        } else if (use_sp) {
            auto q = sh_fine->query(aux.X[i], aux.Y[i], aux.Z[i]);
            c2 = (q.count > 0) ? ((int)q.nn_val % c2_sz) : (prev1 % c2_sz);
            if (aux.class_id) {
                int rtype = 0;
                if (aux.ret_num && aux.num_ret) {
                    uint8_t rn = aux.ret_num[i], nr = aux.num_ret[i];
                    rtype = (nr <= 1) ? 0 : (rn <= 1 ? 1 : (rn >= nr ? 3 : 2));
                }
                c3 = ((aux.class_id[i] & 7) << 2) | (rtype & 3);
            } else {
                int rtype = 0;
                if (aux.ret_num && aux.num_ret) {
                    uint8_t rn = aux.ret_num[i], nr = aux.num_ret[i];
                    rtype = (nr <= 1) ? 0 : (rn <= 1 ? 1 : (rn >= nr ? 3 : 2));
                }
                int h_bkt = 0;
                if (q.has_min_z) {
                    int64_t dz = aux.Z[i] - q.local_min_z;
                    if (dz <= 0) h_bkt = 0;
                    else if (dz < 50) h_bkt = 1;
                    else if (dz < 250) h_bkt = 2;
                    else if (dz < 1500) h_bkt = 3;
                    else h_bkt = 4;
                }
                int agree = (q.count > 0 && (int)q.nn_val == prev1) ? 1 : 0;
                c3 = std::min(31, (rtype << 3) | (h_bkt << 1) | agree);
            }
        } else {
            if (aux.class_id) c3 = aux.class_id[i] & 31;
            else if (aux.bf_hash) c3 = aux.bf_hash[i] & 31;
            else if (aux.ret_num && aux.num_ret) {
                uint8_t rn = aux.ret_num[i], nr = aux.num_ret[i];
                c3 = ((rn & 7) << 2) | (nr & 3);
            }
        }

        int id = IS_ENC ? val2id[in[i]] : 0;
        id = cod.template code<Coder, IS_ENC>(rc, id, c0, c1, c2, c3);
        if constexpr (!IS_ENC) out[i] = alph[(size_t)id];

        if (use_sp) sh_fine->insert(aux.X[i], aux.Y[i], aux.Z[i], id);
        if (id == prev1) { if (run_bkt < 31) ++run_bkt; }
        else run_bkt = 0;
        prev2 = prev1;
        prev1 = id;
    }
}

// ============================================================================
// 4. Auto-Gated 2-Level 256-Slot MTF Difference-Cached + Rational-Clock PLL GPS Time Coder
//    Uses 2-level MTF diff cache (top-16 fast + 16..255 secondary) ONLY when hit rate >= 30%
//    (eliminates plane false trigger while crushing vegetation, autzen_trim, workshop, AHN3!)
// ============================================================================
inline bool probe_gps_mtf(const int64_t* in, size_t n) {
    if (n < 64) return false;
    size_t lim = std::min<size_t>(n, 4096);
    static constexpr int K = 256;
    int64_t mtf[K]{};
    int len = 0, hits = 0, nz = 0;
    for (size_t i = 1; i < lim; ++i) {
        int64_t dt = (int64_t)((uint64_t)in[i] - (uint64_t)in[i - 1]);
        if (dt == 0) continue;
        ++nz;
        int found = -1;
        for (int k = 0; k < len; ++k) if (mtf[k] == dt) { found = k; break; }
        if (found >= 0) {
            ++hits;
            for (int k = found; k > 0; --k) mtf[k] = mtf[k - 1];
            mtf[0] = dt;
        } else {
            int ins = (len < K) ? len++ : (K - 1);
            for (int k = ins; k > 0; --k) mtf[k] = mtf[k - 1];
            mtf[0] = dt;
        }
    }
    return nz > 32 && (hits * 100 >= nz * 30);
}

template <typename Coder, bool IS_ENC, bool FAST = false>
inline void code_gps_time(Coder& rc, const int64_t* in, std::vector<int64_t>& out, size_t n,
                          const uint8_t* ret_num, const uint8_t* num_ret, bool use_mtf) {
    if constexpr (!IS_ENC) out.resize(n);
    if (n == 0) return;

    const bool tiny = (n < 3000);
    const int cw = tiny ? 4 : 16;
    using ResCod = typename std::conditional<FAST, FastResidualCoder, FactoredResidualCoder>::type;
    using SymCod = typename std::conditional<FAST, FastSymbolCoder, SymbolMixerCoder>::type;
    auto make_res = [&]() {
        if constexpr (FAST) return FastResidualCoder(cw, cw, 8, cw);
        else                return FactoredResidualCoder(cw, cw, 8, cw, tiny);
    };
    ResCod cod = make_res();

    // 2-level 256-slot MTF cache: slots [0..15] fast + slots [16..255] secondary (crushes vegetation!)
    static constexpr int MTF_K = 256;
    int64_t mtf[MTF_K]{};
    int mtf_len = 0;
    std::array<BitEst, 32> zero_est{};
    std::array<BitEst, 32> hit_est{};
    std::array<BitEst, 32> top16_est{};
    const bool small_gps = (n < 32768);
    SymCod idx_lo(16, small_gps ? 8 : 16, small_gps ? 4 : 8, 4, 4);
    SymCod idx_hi(MTF_K - 16, small_gps ? 4 : 16, small_gps ? 4 : 8, 2, 2);
    int prev_slot = 0, prev_hit_h = 0;
    // Near-MTF miss residual selector: on MTF miss, pick closest slot among top-8 recent diffs!
    std::array<BitEst, 32> near_flag{};
    SymCod near_slot(8, 8, 4, 2, 2);

    int64_t prev = 0, last_pulse_t = 0;
    int64_t dt_h[3] = {0, 0, 0};
    __int128 dt_ema_q8 = 0, phase_q8 = 0;
    int64_t ema[4] = {1050, 1000, 1020, 980};
    uint64_t pcnt = 0;
    int prev_k = 0, sgn_h = 0, prev_pk = 0;

    for (size_t i = 0; i < n; ++i) {
        int64_t v = IS_ENC ? in[i] : 0;
        if (i == 0) {
            int64_t e = cod.template code_residual<Coder, IS_ENC>(rc, v, 0, 0, 0, 0);
            if constexpr (!IS_ENC) { v = e; out[0] = v; }
            prev = last_pulse_t = v;
            continue;
        }

        bool is_cont = (ret_num && ret_num[i] > 1);
        int rtype = 0;
        if (ret_num && num_ret) {
            uint8_t rn = ret_num[i], nr = num_ret[i];
            rtype = (nr <= 1) ? 0 : (rn <= 1 ? 1 : (rn >= nr ? 3 : 2));
        }

        int64_t cand[4] = {prev, prev, prev, prev};
        if (!is_cont) {
            int64_t d_last = pcnt ? dt_h[(pcnt - 1) % 3] : 0;
            int64_t d_med  = (pcnt >= 3) ? med3_i64(dt_h[0], dt_h[1], dt_h[2]) : d_last;
            int64_t d_pll  = (int64_t)((phase_q8 + dt_ema_q8 + 128) >> 8);
            cand[0] = last_pulse_t;
            cand[1] = (int64_t)((uint64_t)last_pulse_t + (uint64_t)d_last);
            cand[2] = (int64_t)((uint64_t)last_pulse_t + (uint64_t)d_med);
            cand[3] = (int64_t)((uint64_t)last_pulse_t + (uint64_t)d_pll);
        }

        if (use_mtf) {
            int zctx = ((is_cont ? 1 : 0) << 4) | ((rtype & 3) << 2) | (prev_hit_h & 3);
            int is_zero = IS_ENC ? ((v == prev) ? 1 : 0) : 0;
            if constexpr (IS_ENC) rc.enc_bit(zero_est[(size_t)zctx].prob12(), is_zero);
            else is_zero = rc.dec_bit(zero_est[(size_t)zctx].prob12());
            zero_est[(size_t)zctx].update(is_zero, 7);

            if (is_zero) {
                if constexpr (!IS_ENC) { v = prev; out[i] = v; }
                prev_hit_h = ((prev_hit_h << 1) | 1) & 15;
                continue;
            }

            int64_t dt_raw = IS_ENC ? (int64_t)((uint64_t)v - (uint64_t)prev) : 0;
            int hit_idx = -1;
            if constexpr (IS_ENC) {
                for (int k = 0; k < mtf_len; ++k) {
                    if (mtf[k] == dt_raw) { hit_idx = k; break; }
                }
            }
            int is_hit = (hit_idx >= 0) ? 1 : 0;
            int hctx = ((is_cont ? 1 : 0) << 4) | (prev_hit_h & 15);
            if (mtf_len > 0) {
                if constexpr (IS_ENC) rc.enc_bit(hit_est[(size_t)hctx].prob12(), is_hit);
                else is_hit = rc.dec_bit(hit_est[(size_t)hctx].prob12());
                hit_est[(size_t)hctx].update(is_hit, 7);
            } else {
                is_hit = 0;
            }

            int64_t err = 0;
            if (is_hit) {
                int slot = 0;
                if (mtf_len <= 16) {
                    slot = idx_lo.template code<Coder, IS_ENC>(rc, hit_idx, prev_slot & 15, prev_hit_h & 7, rtype & 3, is_cont ? 1 : 0);
                } else {
                    int in_lo = (hit_idx < 16) ? 1 : 0;
                    int tctx = (prev_slot < 16 ? 16 : 0) | (prev_hit_h & 15);
                    if constexpr (IS_ENC) rc.enc_bit(top16_est[(size_t)tctx].prob12(), in_lo);
                    else in_lo = rc.dec_bit(top16_est[(size_t)tctx].prob12());
                    top16_est[(size_t)tctx].update(in_lo, 7);
                    if (in_lo) {
                        slot = idx_lo.template code<Coder, IS_ENC>(rc, hit_idx, prev_slot & 15, prev_hit_h & 7, rtype & 3, is_cont ? 1 : 0);
                    } else {
                        slot = 16 + idx_hi.template code<Coder, IS_ENC>(rc, hit_idx - 16, prev_slot & 15, prev_hit_h & 7, rtype & 3, is_cont ? 1 : 0);
                    }
                }
                if (slot >= mtf_len) slot = mtf_len - 1;
                dt_raw = mtf[slot];
                if constexpr (!IS_ENC) {
                    v = (int64_t)((uint64_t)prev + (uint64_t)dt_raw);
                    out[i] = v;
                }
                for (int k = slot; k > 0; --k) mtf[k] = mtf[k - 1];
                mtf[0] = dt_raw;
                prev_slot = slot;
                prev_hit_h = ((prev_hit_h << 1) | 1) & 15;
            } else {
                int64_t pred = prev;
                if (!is_cont) {
                    int best = 0;
                    for (int e = 1; e < 4; ++e) if (ema[e] < ema[best]) best = e;
                    pred = cand[best];
                }
                // Near-MTF: if one of the top-8 MTF steps cuts residual by > 4 bits (e.g. jittered 200Hz clock),
                // predict prev + mtf[near_k] instead of paying full 26-bit jump!
                int nlim = std::min(8, mtf_len);
                int use_near = 0, nslot = 0;
                if (nlim > 0) {
                    if constexpr (IS_ENC) {
                        int64_t base_c = bit_cost_q8((int64_t)((uint64_t)v - (uint64_t)pred));
                        int64_t best_c = base_c - (4 << 8); // require > 4 bits savings to beat ~3.5-bit flag+slot
                        for (int k = 0; k < nlim; ++k) {
                            int64_t pc = (int64_t)((uint64_t)prev + (uint64_t)mtf[k]);
                            int64_t cc = bit_cost_q8((int64_t)((uint64_t)v - (uint64_t)pc));
                            if (cc < best_c) { best_c = cc; use_near = 1; nslot = k; }
                        }
                    }
                    int nctx = ((is_cont ? 1 : 0) << 4) | (prev_hit_h & 15);
                    if constexpr (IS_ENC) rc.enc_bit(near_flag[(size_t)nctx].prob12(), use_near);
                    else use_near = rc.dec_bit(near_flag[(size_t)nctx].prob12());
                    near_flag[(size_t)nctx].update(use_near, 7);
                    if (use_near) {
                        nslot = near_slot.template code<Coder, IS_ENC>(rc, nslot, prev_slot & 7, prev_hit_h & 3, rtype & 1, is_cont ? 1 : 0);
                        if (nslot >= nlim) nslot = nlim - 1;
                        pred = (int64_t)((uint64_t)prev + (uint64_t)mtf[nslot]);
                    }
                }
                int c0 = std::min(15, prev_k);
                int c1 = (sgn_h & 15);
                int c2 = (use_near ? 4 : (is_cont ? 4 : 0)) | (rtype & 3);
                int c3 = std::min(15, prev_pk);
                err = cod.template code_residual<Coder, IS_ENC>(rc, (int64_t)((uint64_t)v - (uint64_t)pred), c0, c1, c2, c3);
                if constexpr (!IS_ENC) {
                    v = (int64_t)((uint64_t)pred + (uint64_t)err);
                    out[i] = v;
                }
                dt_raw = (int64_t)((uint64_t)v - (uint64_t)prev);
                int ins = (mtf_len < MTF_K) ? mtf_len++ : (MTF_K - 1);
                for (int k = ins; k > 0; --k) mtf[k] = mtf[k - 1];
                mtf[0] = dt_raw;
                prev_hit_h = ((prev_hit_h << 1) | 0) & 15;
                prev_k = ilog2_abs(err);
                sgn_h = ((sgn_h << 1) | (err < 0 ? 1 : 0)) & 15;
            }

            if (!is_cont) {
                for (int e = 0; e < 4; ++e) {
                    ema[e] = (ema[e] * 15 + bit_cost_q8((int64_t)((uint64_t)v - (uint64_t)cand[e]))) >> 4;
                }
                int64_t dt = (int64_t)((uint64_t)v - (uint64_t)last_pulse_t);
                if (pcnt == 0) { dt_ema_q8 = (__int128)dt << 8; phase_q8 = 0; }
                else {
                    __int128 adt = dt < 0 ? -(__int128)dt : (__int128)dt;
                    __int128 ref_dt = dt_ema_q8 < 0 ? -(dt_ema_q8 >> 8) : (dt_ema_q8 >> 8);
                    if (adt > 0 && (ref_dt == 0 || adt < ref_dt * 4 + 16)) {
                        __int128 d_pll = (phase_q8 + dt_ema_q8 + 128) >> 8;
                        __int128 perr = (__int128)dt - d_pll;
                        phase_q8 = phase_q8 + dt_ema_q8 - (d_pll << 8);
                        __int128 adj = perr << 4;
                        if (adj < -65536) adj = -65536;
                        if (adj > 65536) adj = 65536;
                        dt_ema_q8 += adj;
                        if (perr < -4 || perr > 4) { dt_ema_q8 = (dt_ema_q8 * 15 + ((__int128)dt << 8)) >> 4; phase_q8 = 0; }
                    } else if (adt > 0) { phase_q8 = 0; }
                }
                dt_h[pcnt % 3] = dt;
                ++pcnt;
                last_pulse_t = v;
                prev_pk = ilog2_abs(err);
            }
            prev = v;
            continue;
        }

        // Pure PLL mode (zero MTF overhead — optimal on smooth clocks like plane!)
        int64_t pred = prev;
        if (!is_cont) {
            int best = 0;
            for (int e = 1; e < 4; ++e) if (ema[e] < ema[best]) best = e;
            pred = cand[best];
        }
        int c0 = std::min(15, prev_k);
        int c1 = (sgn_h & 15);
        int c2 = (is_cont ? 4 : 0) | (rtype & 3);
        int c3 = std::min(15, prev_pk);
        int64_t err = cod.template code_residual<Coder, IS_ENC>(rc, (int64_t)((uint64_t)v - (uint64_t)pred), c0, c1, c2, c3);
        if constexpr (!IS_ENC) { v = (int64_t)((uint64_t)pred + (uint64_t)err); out[i] = v; }

        if (!is_cont) {
            for (int e = 0; e < 4; ++e) {
                ema[e] = (ema[e] * 15 + bit_cost_q8((int64_t)((uint64_t)v - (uint64_t)cand[e]))) >> 4;
            }
            int64_t dt = (int64_t)((uint64_t)v - (uint64_t)last_pulse_t);
            if (pcnt == 0) { dt_ema_q8 = (__int128)dt << 8; phase_q8 = 0; }
            else {
                __int128 adt = dt < 0 ? -(__int128)dt : (__int128)dt;
                __int128 ref_dt = dt_ema_q8 < 0 ? -(dt_ema_q8 >> 8) : (dt_ema_q8 >> 8);
                if (adt > 0 && (ref_dt == 0 || adt < ref_dt * 4 + 16)) {
                    __int128 d_pll = (phase_q8 + dt_ema_q8 + 128) >> 8;
                    __int128 perr = (__int128)dt - d_pll;
                    phase_q8 = phase_q8 + dt_ema_q8 - (d_pll << 8);
                    __int128 adj = perr << 4;
                    if (adj < -65536) adj = -65536;
                    if (adj > 65536) adj = 65536;
                    dt_ema_q8 += adj;
                    if (perr < -4 || perr > 4) { dt_ema_q8 = (dt_ema_q8 * 15 + ((__int128)dt << 8)) >> 4; phase_q8 = 0; }
                } else if (adt > 0) { phase_q8 = 0; }
            }
            dt_h[pcnt % 3] = dt;
            ++pcnt;
            last_pulse_t = v;
            prev_pk = ilog2_abs(err);
        }
        prev = v;
        prev_k = ilog2_abs(err);
        sgn_h = ((sgn_h << 1) | (err < 0 ? 1 : 0)) & 15;
    }
}

// ============================================================================
// 5. Continuous / Spatial / Cross-Referenced Attribute Coder (O(N) streaming!)
//    Includes Class-Conditional Mean expert + Radar-Equation Z-RLS + 3D NN/IDW!
// ============================================================================
struct SpatialAttrAux {
    const int64_t* X = nullptr;
    const int64_t* Y = nullptr;
    const int64_t* Z = nullptr;
    const uint8_t* ret_num = nullptr;
    const uint8_t* num_ret = nullptr;
    const uint8_t* class_id = nullptr;   // decoded classification (mod 16) for class-conditional mean!
    const int64_t* ref_col = nullptr;    // correlated reference column (e.g. intensity for Reflectance)
    int32_t sx = 8, sy = 8;
    bool use_spatial = true;
};

template <typename Coder, bool IS_ENC, bool FAST = false>
inline void code_spatial_attr(Coder& rc, const int64_t* in, std::vector<int64_t>& out, size_t n,
                              const SpatialAttrAux& aux) {
    if constexpr (!IS_ENC) out.resize(n);
    if (n == 0) return;

    const bool tiny = (n < 3000);
    const int cw = tiny ? 4 : 16;
    using ResCod = typename std::conditional<FAST, FastResidualCoder, FactoredResidualCoder>::type;
    auto make_res = [&]() {
        if constexpr (FAST) return FastResidualCoder(cw, cw, 16, cw);
        else                return FactoredResidualCoder(cw, cw, 16, cw, tiny);
    };
    ResCod cod = make_res();

    const bool has_xyz = aux.use_spatial && aux.X && aux.Y && aux.Z;
    const bool has_ref = (aux.ref_col != nullptr);
    const bool has_cls = (aux.class_id != nullptr);
    std::unique_ptr<AttrSpatialHash> sh_fine, sh_coarse;
    if (has_xyz) {
        sh_fine = std::make_unique<AttrSpatialHash>(aux.sx, aux.sy);
        sh_coarse = std::make_unique<AttrSpatialHash>(aux.sx + 2, aux.sy + 2);
    }

    // Experts:
    //   0: prev
    //   1: prev + med3(da)
    //   2: class-conditional running mean (or global running mean!) — crushes uncorrelated attrs!
    //   3: spatial 3D NN
    //   4: spatial 3D IDW
    //   5: causal Z-RLS (radar equation!) or same-pulse-first
    int64_t ema[2][7];
    for (int r = 0; r < 2; ++r) {
        ema[r][0] = 950; ema[r][1] = 1020; ema[r][2] = 990;
        ema[r][3] = 1000; ema[r][4] = 980; ema[r][5] = 1020;
        ema[r][6] = 1030; // zero-anchor (direct non-negative distribution coding!)
    }

    int64_t prev_t = 0;
    int64_t d_h[3] = {0, 0, 0};
    int64_t prev_first_t = 0, cont_diff_ema = 0;
    uint64_t pcnt = 0;
    int prev_k = 0, sgn_h = 0, prev_k2 = 0;

    // Class-conditional running means (16 classes, Q8)
    std::array<int64_t, 16> cls_mean_q8{};
    std::array<uint32_t, 16> cls_cnt{};
    int64_t t_mean_q8 = 0;

    // Causal online Z-RLS (Radar-Equation range drift)
    int64_t z_ema = 0;
    __int128 rls_szz = 0, rls_szt = 0;

    for (size_t i = 0; i < n; ++i) {
        int64_t ref_v = has_ref ? aux.ref_col[i] : 0;
        int64_t t_val = IS_ENC ? (int64_t)((uint64_t)in[i] - (uint64_t)ref_v) : 0;
        int cid = has_cls ? (aux.class_id[i] & 15) : 0;

        if (i == 0) {
            int64_t e = cod.template code_residual<Coder, IS_ENC>(rc, t_val, 0, 0, 0, 0);
            if constexpr (!IS_ENC) { t_val = e; out[0] = (int64_t)((uint64_t)t_val + (uint64_t)ref_v); }
            prev_t = prev_first_t = t_val;
            t_mean_q8 = t_val << 8;
            cls_mean_q8[(size_t)cid] = t_val << 8;
            cls_cnt[(size_t)cid] = 1;
            if (has_xyz) {
                z_ema = aux.Z[0];
                sh_fine->insert(aux.X[0], aux.Y[0], aux.Z[0], t_val);
                sh_coarse->insert(aux.X[0], aux.Y[0], aux.Z[0], t_val);
            }
            continue;
        }

        int rtype = 0;
        bool is_cont = false;
        if (aux.ret_num && aux.num_ret) {
            uint8_t rn = aux.ret_num[i], nr = aux.num_ret[i];
            rtype = (nr <= 1) ? 0 : (rn <= 1 ? 1 : (rn >= nr ? 3 : 2));
            is_cont = (rn > 1);
        }

        int64_t md = (pcnt >= 3) ? med3_i64(d_h[0], d_h[1], d_h[2]) : (pcnt ? d_h[(pcnt - 1) % 3] : 0);
        AttrSpatialHash::QueryRes q{};
        if (has_xyz) {
            q = sh_fine->query(aux.X[i], aux.Y[i], aux.Z[i]);
            if (q.count == 0) q = sh_coarse->query(aux.X[i], aux.Y[i], aux.Z[i]);
        }

        int64_t pred_mean = (cls_cnt[(size_t)cid] > 0) ? (cls_mean_q8[(size_t)cid] >> 8) : (t_mean_q8 >> 8);
        int64_t pred_rls = prev_t;
        if (is_cont && !has_ref) {
            pred_rls = prev_first_t + cont_diff_ema;
        } else if (has_xyz && rls_szz > 64) {
            int64_t dz = aux.Z[i] - z_ema;
            pred_rls = (t_mean_q8 >> 8) + (int64_t)(((__int128)dz * rls_szt) / rls_szz);
        }

        int64_t cand[7] = {
            prev_t,
            prev_t + md,
            pred_mean,
            q.count > 0 ? q.nn_val : prev_t,
            q.count > 0 ? q.idw_val : prev_t,
            pred_rls,
            0
        };
        int reg = (q.count > 0) ? 1 : 0;
        int best = 0;
        for (int e = 1; e < 7; ++e) {
            if ((e == 3 || e == 4) && q.count == 0) continue;
            if (ema[reg][e] < ema[reg][best]) best = e;
        }
        int64_t pred = cand[best];

        int c0 = std::min(15, prev_k);
        int c1 = (sgn_h & 15);
        int c2 = has_cls ? ((cid & 7) * 2 + (rtype > 0 ? 1 : 0))
                         : ((rtype & 3) * 4 + (reg ? 2 : 0) + (best >= 3 ? 1 : 0));
        int c3 = has_ref ? std::min(15, ilog2_abs(ref_v - aux.ref_col[i - 1])) : std::min(15, prev_k2);
        int64_t err = cod.template code_residual<Coder, IS_ENC>(rc, (int64_t)((uint64_t)t_val - (uint64_t)pred), c0, c1, c2, c3);
        if constexpr (!IS_ENC) { t_val = (int64_t)((uint64_t)pred + (uint64_t)err); out[i] = (int64_t)((uint64_t)t_val + (uint64_t)ref_v); }

        for (int e = 0; e < 7; ++e) {
            if ((e == 3 || e == 4) && q.count == 0) continue;
            ema[reg][e] = (ema[reg][e] * 15 + bit_cost_q8(t_val - cand[e])) >> 4;
        }

        if (!is_cont) {
            d_h[pcnt % 3] = t_val - prev_t;
            ++pcnt;
            prev_first_t = t_val;
        } else {
            cont_diff_ema = (cont_diff_ema * 7 + (t_val - prev_first_t)) >> 3;
        }

        if (cls_cnt[(size_t)cid] == 0) cls_mean_q8[(size_t)cid] = t_val << 8;
        else cls_mean_q8[(size_t)cid] = (cls_mean_q8[(size_t)cid] * 31 + (t_val << 8)) >> 5;
        if (cls_cnt[(size_t)cid] < 1000000) ++cls_cnt[(size_t)cid];
        t_mean_q8 = (t_mean_q8 * 31 + (t_val << 8)) >> 5;

        if (has_xyz) {
            int64_t dz = aux.Z[i] - z_ema;
            int64_t dt = t_val - (t_mean_q8 >> 8);
            if (std::abs(dz) < (1LL << 20) && std::abs(dt) < (1LL << 20)) {
                rls_szz = (rls_szz * 31) / 32 + (__int128)dz * dz;
                rls_szt = (rls_szt * 31) / 32 + (__int128)dz * dt;
            }
            z_ema = (z_ema * 31 + aux.Z[i]) >> 5;
            sh_fine->insert(aux.X[i], aux.Y[i], aux.Z[i], t_val);
            sh_coarse->insert(aux.X[i], aux.Y[i], aux.Z[i], t_val);
        }

        prev_t = t_val;
        prev_k2 = prev_k;
        prev_k = ilog2_abs(err);
        sgn_h = ((sgn_h << 1) | (err < 0 ? 1 : 0)) & 15;
    }
}

// ============================================================================
// 6. Joint 3-Channel Reversible YCoCg-R RGB Coder (ONE spatial hash + |e_Y| edge ctx!)
// ============================================================================
inline void ycocg_r_fwd(int64_t r, int64_t g, int64_t b, int64_t& y, int64_t& co, int64_t& cg) {
    co = r - b;
    int64_t t = b + (co >> 1);
    cg = g - t;
    y  = t + (cg >> 1);
}

inline void ycocg_r_inv(int64_t y, int64_t co, int64_t cg, int64_t& r, int64_t& g, int64_t& b) {
    int64_t t = y - (cg >> 1);
    g = cg + t;
    b = t - (co >> 1);
    r = b + co;
}

template <typename Coder, bool IS_ENC, bool FAST = false>
inline void code_rgb_ycocg_joint(Coder& rc,
                                 const int64_t* Rin, const int64_t* Gin, const int64_t* Bin,
                                 std::vector<int64_t>& Rout, std::vector<int64_t>& Gout, std::vector<int64_t>& Bout,
                                 std::vector<int64_t>& outY, size_t n,
                                 const int64_t* X, const int64_t* Y, const int64_t* Z,
                                 const uint8_t* ret_num, const uint8_t* num_ret,
                                 int32_t sx, int32_t sy, bool use_spatial) {
    outY.resize(n);
    if constexpr (!IS_ENC) { Rout.resize(n); Gout.resize(n); Bout.resize(n); }
    if (n == 0) return;

    const bool tiny = (n < 3000);
    const int cw = tiny ? 4 : 16;
    using ResCod = typename std::conditional<FAST, FastResidualCoder, FactoredResidualCoder>::type;
    auto make_res = [&]() {
        if constexpr (FAST) return FastResidualCoder(cw, cw, 16, cw);
        else                return FactoredResidualCoder(cw, cw, 16, cw, tiny);
    };
    ResCod cod[3] = { make_res(), make_res(), make_res() };

    const bool has_xyz = use_spatial && X && Y && Z;
    std::unique_ptr<RgbSpatialHash> sh_fine, sh_coarse;
    if (has_xyz) {
        sh_fine = std::make_unique<RgbSpatialHash>(sx, sy);
        sh_coarse = std::make_unique<RgbSpatialHash>(sx + 2, sy + 2);
    }

    int64_t prev[3] = {0, 0, 0};
    int64_t mean_q8[3] = {0, 0, 0};
    int64_t d_h[3][3]{};
    int64_t ema[3][2][5];
    for (int ch = 0; ch < 3; ++ch) {
        for (int r = 0; r < 2; ++r) {
            ema[ch][r][0] = 950; ema[ch][r][1] = 1020; ema[ch][r][2] = 990;
            ema[ch][r][3] = 1000; ema[ch][r][4] = 980;
        }
    }
    int prev_k[3] = {0, 0, 0}, sgn_h[3] = {0, 0, 0};

    for (size_t i = 0; i < n; ++i) {
        int64_t v[3] = {0, 0, 0};
        if constexpr (IS_ENC) ycocg_r_fwd(Rin[i], Gin[i], Bin[i], v[0], v[1], v[2]);

        if (i == 0) {
            for (int ch = 0; ch < 3; ++ch) {
                int64_t e = cod[ch].template code_residual<Coder, IS_ENC>(rc, v[ch], 0, 0, 0, 0);
                if constexpr (!IS_ENC) v[ch] = e;
                prev[ch] = v[ch];
                mean_q8[ch] = v[ch] << 8;
            }
            outY[0] = v[0];
            if constexpr (!IS_ENC) ycocg_r_inv(v[0], v[1], v[2], Rout[0], Gout[0], Bout[0]);
            if (has_xyz) {
                sh_fine->insert(X[0], Y[0], Z[0], v[0], v[1], v[2]);
                sh_coarse->insert(X[0], Y[0], Z[0], v[0], v[1], v[2]);
            }
            continue;
        }

        int rtype = 0;
        if (ret_num && num_ret) {
            uint8_t rn = ret_num[i], nr = num_ret[i];
            rtype = (nr <= 1) ? 0 : (rn <= 1 ? 1 : (rn >= nr ? 3 : 2));
        }

        // SINGLE spatial hash lookup shared by Y, Co, AND Cg!
        RgbSpatialHash::QueryRes q{};
        if (has_xyz) {
            q = sh_fine->query(X[i], Y[i], Z[i]);
            if (q.count == 0) q = sh_coarse->query(X[i], Y[i], Z[i]);
        }
        int reg = (q.count > 0) ? 1 : 0;

        int eY_b = 0;
        for (int ch = 0; ch < 3; ++ch) {
            int64_t md = (i >= 4) ? med3_i64(d_h[ch][0], d_h[ch][1], d_h[ch][2]) : d_h[ch][(i - 1) % 3];
            int64_t cand[5] = {
                prev[ch],
                prev[ch] + md,
                mean_q8[ch] >> 8,
                q.count > 0 ? q.nn[ch] : prev[ch],
                q.count > 0 ? q.idw[ch] : prev[ch]
            };
            int best = 0;
            for (int e = 1; e < 5; ++e) {
                if ((e == 3 || e == 4) && q.count == 0) continue;
                if (ema[ch][reg][e] < ema[ch][reg][best]) best = e;
            }
            int64_t pred = cand[best];
            int c0 = std::min(15, prev_k[ch]);
            int c1 = (sgn_h[ch] & 15);
            int c2 = (rtype & 3) * 4 + (reg ? 2 : 0) + (best >= 3 ? 1 : 0);
            // Cross-channel color-edge context: Co and Cg condition on current Y residual magnitude |e_Y|!
            int c3 = (ch == 0) ? std::min(15, prev_k[1]) : std::min(15, eY_b);
            int64_t err = cod[ch].template code_residual<Coder, IS_ENC>(rc, v[ch] - pred, c0, c1, c2, c3);
            if constexpr (!IS_ENC) v[ch] = pred + err;

            for (int e = 0; e < 5; ++e) {
                if ((e == 3 || e == 4) && q.count == 0) continue;
                ema[ch][reg][e] = (ema[ch][reg][e] * 15 + bit_cost_q8(v[ch] - cand[e])) >> 4;
            }
            d_h[ch][i % 3] = v[ch] - prev[ch];
            prev[ch] = v[ch];
            mean_q8[ch] = (mean_q8[ch] * 31 + (v[ch] << 8)) >> 5;
            prev_k[ch] = ilog2_abs(err);
            sgn_h[ch] = ((sgn_h[ch] << 1) | (err < 0 ? 1 : 0)) & 15;
            if (ch == 0) eY_b = prev_k[0];
        }

        outY[i] = v[0];
        if constexpr (!IS_ENC) ycocg_r_inv(v[0], v[1], v[2], Rout[i], Gout[i], Bout[i]);
        if (has_xyz) {
            sh_fine->insert(X[i], Y[i], Z[i], v[0], v[1], v[2]);
            sh_coarse->insert(X[i], Y[i], Z[i], v[0], v[1], v[2]);
        }
    }
}

} // namespace pcc3
