// PCC3 Tier 1 — Exact `PCC3 v4 --profile fast` Bit-Compatible Chunk-Parallel CUDA Engine
// Every chunk encoded on GPU is 100% byte-for-byte SHA-256 identical to CPU
// pcc3::GeomRccdCodec::encode(..., fast_mode=true), and decodes identically on CPU or GPU!
// Uses an O(1) generation-counter SpatialSurfaceHash workspace pool so resetting 9 MB/worker
// between chunks costs 0 ns!
#pragma once
#include "pcc3/geom_rccd.hpp"
#include "gpu_tier2_cuda.cuh"
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace pcc3_gpu {

static constexpr int      T1_PBITS = 12;
static constexpr uint32_t T1_PONE  = 1u << T1_PBITS;
static constexpr uint32_t T1_RTOP  = 1u << 24;

__device__ __forceinline__ int64_t t1_abs64(int64_t v) { return v < 0 ? -v : v; }
__device__ __forceinline__ __int128 t1_abs128(__int128 v) { return v < 0 ? -v : v; }
__device__ __forceinline__ int64_t t1_clamp64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
__device__ __forceinline__ int64_t t1_med3(int64_t a, int64_t b, int64_t c) {
    if (a > b) { int64_t t = a; a = b; b = t; }
    if (b > c) { int64_t t = b; b = c; c = t; }
    if (a > b) { int64_t t = a; a = b; b = t; }
    return b;
}
__device__ __forceinline__ int t1_ilog2_abs(int64_t v) {
    uint64_t a = v < 0 ? ((uint64_t)(-(v + 1)) + 1ull) : (uint64_t)v;
    if (a == 0) return 0;
    int b = 64 - __clzll((long long)a);
    return b > 15 ? 15 : b;
}
__device__ __forceinline__ int64_t t1_bit_cost_q8(int64_t err) {
    uint64_t a = err < 0 ? ((uint64_t)(-(err + 1)) + 1ull) : (uint64_t)err;
    if (a == 0) return 0;
    int b = 64 - __clzll((long long)a);
    uint64_t frac = (b > 4) ? ((a >> (b - 5)) & 15ull) : ((a << (5 - b)) & 15ull);
    return ((int64_t)b << 8) + ((int64_t)frac << 4);
}
__device__ __forceinline__ int64_t t1_isqrt128(__int128 v) {
    if (v <= 0) return 0;
    unsigned __int128 uv = (unsigned __int128)v;
    uint64_t hi = (uint64_t)(uv >> 64);
    int bits = hi ? (128 - __clzll((long long)hi)) : (64 - __clzll((long long)(uint64_t)uv));
    unsigned __int128 x = (unsigned __int128)1 << ((bits + 1) >> 1);
    while (true) {
        unsigned __int128 y = (x + uv / x) >> 1;
        if (y >= x) return (int64_t)x;
        x = y;
    }
}
__device__ __forceinline__ uint32_t t1_az_bin_4096(int64_t x, int64_t y) {
    if (x == 0 && y == 0) return 0;
    int64_t ax = x < 0 ? -x : x;
    int64_t ay = y < 0 ? -y : y;
    auto r512 = [](int64_t num, int64_t den) -> uint32_t {
        if (den == 0) return 0;
        return (uint32_t)(((__int128)num * 511) / den);
    };
    if (y >= 0) {
        if (x >= 0) return (ax >= ay) ? r512(ay, ax) : (1023u - r512(ax, ay));
        else        return (ay >= ax) ? (1024u + r512(ax, ay)) : (2047u - r512(ay, ax));
    } else {
        if (x < 0)  return (ax >= ay) ? (2048u + r512(ay, ax)) : (3071u - r512(ax, ay));
        else        return (ay >= ax) ? (3072u + r512(ax, ay)) : (4095u - r512(ay, ax));
    }
}

struct RangeEncDev {
    uint64_t low_ = 0;
    uint32_t range_ = 0xFFFFFFFFu;
    uint8_t  cache_ = 0;
    uint32_t cache_size_ = 1;
    uint8_t* out_ = nullptr;
    uint32_t pos_ = 0;

    __device__ void init(uint8_t* buf) {
        low_ = 0; range_ = 0xFFFFFFFFu; cache_ = 0; cache_size_ = 1;
        out_ = buf; pos_ = 0;
    }
    __device__ __forceinline__ void shift_low() {
        if (low_ < 0xFF000000ull || low_ > 0xFFFFFFFFull) {
            uint8_t carry = (uint8_t)(low_ >> 32);
            uint8_t t = cache_;
            do {
                out_[pos_++] = (uint8_t)(t + carry);
                t = 0xFF;
            } while (--cache_size_);
            cache_ = (uint8_t)((low_ >> 24) & 0xFF);
        }
        ++cache_size_;
        low_ = (low_ << 8) & 0xFFFFFFFFull;
    }
    __device__ __forceinline__ void enc_bit(uint32_t p1, int bit) {
        if (p1 < 1) p1 = 1;
        if (p1 >= T1_PONE) p1 = T1_PONE - 1;
        uint32_t p0 = T1_PONE - p1;
        uint32_t bound = (range_ >> T1_PBITS) * p0;
        if (bit) { low_ += bound; range_ -= bound; }
        else     { range_ = bound; }
        while (range_ < T1_RTOP) { range_ <<= 8; shift_low(); }
    }
    __device__ __forceinline__ void enc_raw(uint64_t v, int nbits) {
        for (int i = nbits - 1; i >= 0; --i) {
            range_ >>= 1;
            if ((v >> i) & 1ull) low_ += range_;
            while (range_ < T1_RTOP) { range_ <<= 8; shift_low(); }
        }
    }
    __device__ uint32_t finish() {
        for (int i = 0; i < 5; ++i) shift_low();
        return pos_;
    }
};

struct RangeDecDev {
    const uint8_t* buf_ = nullptr;
    uint32_t n_ = 0, pos_ = 1;
    uint32_t range_ = 0xFFFFFFFFu;
    uint32_t code_ = 0;

    __device__ __forceinline__ uint8_t next_byte() { return pos_ < n_ ? buf_[pos_++] : 0; }
    __device__ void init(const uint8_t* data, uint32_t n) {
        buf_ = data; n_ = n; pos_ = 1; range_ = 0xFFFFFFFFu; code_ = 0;
        for (int i = 0; i < 4; ++i) code_ = (code_ << 8) | next_byte();
    }
    __device__ __forceinline__ int dec_bit(uint32_t p1) {
        if (p1 < 1) p1 = 1;
        if (p1 >= T1_PONE) p1 = T1_PONE - 1;
        uint32_t p0 = T1_PONE - p1;
        uint32_t bound = (range_ >> T1_PBITS) * p0;
        int bit;
        if (code_ >= bound) { code_ -= bound; range_ -= bound; bit = 1; }
        else                { range_ = bound; bit = 0; }
        while (range_ < T1_RTOP) { range_ <<= 8; code_ = (code_ << 8) | next_byte(); }
        return bit;
    }
    __device__ __forceinline__ uint64_t dec_raw(int nbits) {
        uint64_t v = 0;
        for (int i = 0; i < nbits; ++i) {
            range_ >>= 1;
            uint32_t bit = (code_ >= range_) ? 1u : 0u;
            if (bit) code_ -= range_;
            v = (v << 1) | bit;
            while (range_ < T1_RTOP) { range_ <<= 8; code_ = (code_ << 8) | next_byte(); }
        }
        return v;
    }
};

struct BitEstDev {
    uint16_t p1;
    uint8_t  cnt;
    uint8_t  pad;
    __device__ __forceinline__ void reset() { p1 = 32768; cnt = 0; pad = 0; }
    __device__ __forceinline__ uint32_t prob12() const {
        uint32_t p = p1 >> 4;
        return p < 1 ? 1 : (p >= T1_PONE ? T1_PONE - 1 : p);
    }
    __device__ __forceinline__ void update(int bit, int max_shift = 7) {
        int s;
        if (cnt < 2) s = 1;
        else if (cnt < 6) s = 2;
        else if (cnt < 14) s = 3;
        else if (cnt < 30) s = 4;
        else if (cnt < 64) s = 5;
        else if (cnt < 140) s = 6;
        else s = 7;
        if (s > max_shift) s = max_shift;
        if (cnt < 255) ++cnt;
        if (bit) p1 = (uint16_t)(p1 + ((65536u - p1) >> s));
        else     p1 = (uint16_t)(p1 - (p1 >> s));
    }
};

// Flat-memory FastResidualCoderDev (1,216 BitEstDev = 4,864 B per axis!)
struct FastResCodDev {
    static constexpr int MAX_K = 63;
    static constexpr int UNARY_MAX = 20;
    int n0_, n1_, n2_;
    BitEstDev z0_[16], z1_[16], s0_[16], s1_[16];
    BitEstDev k0_[16 * UNARY_MAX], k1_[16 * UNARY_MAX], k2_[16 * UNARY_MAX];
    BitEstDev m_top_[24 * 8];

    __device__ void init(int n0, int n1, int n2) {
        n0_ = n0; n1_ = n1; n2_ = n2;
        for (int i = 0; i < n0_; ++i) { z0_[i].reset(); s1_[i].reset(); }
        for (int i = 0; i < n1_; ++i) { s0_[i].reset(); }
        for (int i = 0; i < n2_; ++i) { z1_[i].reset(); }
        for (int i = 0; i < n0_ * UNARY_MAX; ++i) k0_[i].reset();
        for (int i = 0; i < n1_ * UNARY_MAX; ++i) k1_[i].reset();
        for (int i = 0; i < n2_ * UNARY_MAX; ++i) k2_[i].reset();
        for (int i = 0; i < 24 * 8; ++i) m_top_[i].reset();
    }

    template <typename Coder, bool IS_ENC>
    __device__ __forceinline__ int64_t code_residual(Coder& rc, int64_t val, int c0, int c1, int c2) {
        c0 = c0 % n0_; c1 = c1 % n1_; c2 = c2 % n2_;
        int nz = IS_ENC ? (val != 0 ? 1 : 0) : 0;
        {
            BitEstDev& e0 = z0_[c0]; BitEstDev& e1 = z1_[c2];
            uint32_t p = (e0.prob12() * 3 + e1.prob12()) >> 2;
            if constexpr (IS_ENC) rc.enc_bit(p, nz); else nz = rc.dec_bit(p);
            e0.update(nz, 6); e1.update(nz, 6);
        }
        if (!nz) return 0;

        int neg = IS_ENC ? (val < 0 ? 1 : 0) : 0;
        {
            BitEstDev& e0 = s0_[c1]; BitEstDev& e1 = s1_[c0];
            uint32_t p = (e0.prob12() * 3 + e1.prob12()) >> 2;
            if constexpr (IS_ENC) rc.enc_bit(p, neg); else neg = rc.dec_bit(p);
            e0.update(neg, 6); e1.update(neg, 6);
        }

        uint64_t mag = 0;
        int k = 0;
        if constexpr (IS_ENC) {
            uint64_t av = neg ? ((uint64_t)(-(val + 1)) + 1ull) : (uint64_t)val;
            mag = av - 1ull;
            k = (mag == 0) ? 0 : (64 - __clzll((long long)mag));
            if (k > MAX_K) k = MAX_K;
        }
        auto code_k_bit = [&](int j, int bit_in) -> int {
            BitEstDev& e0 = k0_[c0 * UNARY_MAX + j];
            BitEstDev& e1 = k1_[c1 * UNARY_MAX + j];
            BitEstDev& e2 = k2_[c2 * UNARY_MAX + j];
            uint32_t p = (e0.prob12() * 2 + e1.prob12() + e2.prob12()) >> 2;
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(p, bit); else bit = rc.dec_bit(p);
            e0.update(bit, 6); e1.update(bit, 6); e2.update(bit, 6);
            return bit;
        };
        if constexpr (IS_ENC) {
            int u = (k < UNARY_MAX) ? k : UNARY_MAX;
            for (int j = 0; j < u; ++j) code_k_bit(j, 1);
            if (k < UNARY_MAX) code_k_bit(u, 0);
            else rc.enc_raw((uint64_t)(k - UNARY_MAX), 6);
        } else {
            k = 0;
            while (k < UNARY_MAX) { if (!code_k_bit(k, 0)) break; ++k; }
            if (k == UNARY_MAX) {
                k = UNARY_MAX + (int)rc.dec_raw(6);
                if (k > MAX_K) k = MAX_K;
            }
        }
        if (k == 0) {
            mag = 0;
        } else {
            int rem_bits = k - 1;
            int modeled = rem_bits < 3 ? rem_bits : 3;
            int kb = (k - 1) < 23 ? (k - 1) : 23;
            uint32_t tree = 1;
            uint64_t rem = 0;
            for (int t = 0; t < modeled; ++t) {
                int bit_pos = rem_bits - 1 - t;
                BitEstDev& bm = m_top_[kb * 8 + tree];
                int bit;
                if constexpr (IS_ENC) { bit = (int)((mag >> bit_pos) & 1ull); rc.enc_bit(bm.prob12(), bit); }
                else { bit = rc.dec_bit(bm.prob12()); rem = (rem << 1) | (uint64_t)bit; }
                bm.update(bit, 7);
                tree = (tree << 1) | (uint32_t)bit;
            }
            int raw_rem = rem_bits - modeled;
            if (raw_rem > 0) {
                if constexpr (IS_ENC) {
                    uint64_t mask = (raw_rem == 64) ? ~0ull : ((1ull << raw_rem) - 1ull);
                    rc.enc_raw(mag & mask, raw_rem);
                } else {
                    rem = (rem << raw_rem) | rc.dec_raw(raw_rem);
                }
            }
            if constexpr (!IS_ENC) mag = (1ull << rem_bits) | rem;
        }
        if constexpr (IS_ENC) return val;
        uint64_t av = mag + 1ull;
        return neg ? -(int64_t)(av - 1ull) - 1 : (int64_t)av;
    }
};

// O(1)-reset SpatialSurfaceHash using generation tag (100% identical semantics to CPU!)
struct T1HashEntry {
    int64_t  x, y, z, cx, cy;
    uint32_t tag;
    uint32_t pad;
};
struct T1HashView {
    static constexpr uint32_t SIZE = 1u << 16;
    static constexpr uint32_t MASK = SIZE - 1u;
    T1HashEntry* tab;
    int sx, sy;
    uint32_t gen;

    __device__ __forceinline__ static uint32_t hash_cell(int64_t cx, int64_t cy) {
        uint64_t h = (uint64_t)cx * 0x9E3779B97F4A7C15ull ^ ((uint64_t)cy * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        return (uint32_t)(h >> 32) & MASK;
    }
    __device__ __forceinline__ void insert(int64_t x, int64_t y, int64_t z) {
        int64_t cx = x >> sx, cy = y >> sy;
        tab[hash_cell(cx, cy)] = {x, y, z, cx, cy, gen, 0u};
    }
    struct QueryRes { int count = 0; int64_t nn_z = 0, idw_z = 0, plane_z = 0; bool has_plane = false; };
    __device__ inline QueryRes query(int64_t x, int64_t y) const {
        QueryRes res;
        int64_t cx0 = x >> sx, cy0 = y >> sy;
        int64_t max_rx = (int64_t)3 << sx, max_ry = (int64_t)3 << sy;
        int norm_x = (sx > sy) ? (sx - sy) : 0;
        int norm_y = (sy > sx) ? (sy - sx) : 0;
        struct CandPt { int64_t dx, dy, z; uint64_t d2; };
        CandPt pts[9];
        int n = 0;
        for (int ox = -1; ox <= 1; ++ox) {
            for (int oy = -1; oy <= 1; ++oy) {
                int64_t cx = cx0 + ox, cy = cy0 + oy;
                const T1HashEntry& e = tab[hash_cell(cx, cy)];
                if (e.tag != gen || e.cx != cx || e.cy != cy) continue;
                int64_t dx = e.x - x, dy = e.y - y;
                if (t1_abs64(dx) > max_rx || t1_abs64(dy) > max_ry) continue;
                int64_t ndx = dx >> norm_x, ndy = dy >> norm_y;
                uint64_t d2 = (uint64_t)((__int128)ndx * ndx + (__int128)ndy * ndy);
                pts[n++] = {dx, dy, e.z, d2};
            }
        }
        res.count = n;
        if (n == 0) return res;
        for (int i = 1; i < n; ++i) {
            CandPt key = pts[i];
            int j = i - 1;
            while (j >= 0 && pts[j].d2 > key.d2) { pts[j + 1] = pts[j]; --j; }
            pts[j + 1] = key;
        }
        res.nn_z = pts[0].z;
        if (pts[0].d2 == 0) {
            res.idw_z = pts[0].z;
        } else {
            int k = n < 4 ? n : 4;
            __int128 wsum = 0, zsum = 0;
            uint64_t ref = pts[k - 1].d2 + 1ull;
            for (int i = 0; i < k; ++i) {
                uint64_t w = (ref * 64ull) / (pts[i].d2 + 1ull) + 1ull;
                wsum += w; zsum += (__int128)w * pts[i].z;
            }
            res.idw_z = (int64_t)(zsum / wsum);
        }
        if (n >= 3) {
            int k = n < 5 ? n : 5;
            __int128 best_det = 0;
            int bi = 0, bj = 1, bk = 2;
            for (int i = 0; i < k; ++i) {
                for (int j = i + 1; j < k; ++j) {
                    for (int m = j + 1; m < k; ++m) {
                        __int128 x1 = pts[j].dx - pts[i].dx, y1 = pts[j].dy - pts[i].dy;
                        __int128 x2 = pts[m].dx - pts[i].dx, y2 = pts[m].dy - pts[i].dy;
                        __int128 det = x1 * y2 - x2 * y1;
                        if (det < 0) det = -det;
                        if (det > best_det) { best_det = det; bi = i; bj = j; bk = m; }
                    }
                }
            }
            if (best_det > 64) {
                __int128 xi = pts[bi].dx, yi = pts[bi].dy;
                __int128 xj = pts[bj].dx, yj = pts[bj].dy;
                __int128 xk = pts[bk].dx, yk = pts[bk].dy;
                __int128 D = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi);
                if (D != 0) {
                    __int128 wi = xj * yk - xk * yj;
                    __int128 wj = xk * yi - xi * yk;
                    __int128 wk = xi * yj - xj * yi;
                    __int128 aD = D < 0 ? -D : D;
                    if (t1_abs128(wi) <= 2 * aD && t1_abs128(wj) <= 2 * aD && t1_abs128(wk) <= 2 * aD) {
                        __int128 num = wi * pts[bi].z + wj * pts[bj].z + wk * pts[bk].z;
                        int64_t pz = (int64_t)(num / D);
                        int64_t zmin = pts[bi].z; if (pts[bj].z < zmin) zmin = pts[bj].z; if (pts[bk].z < zmin) zmin = pts[bk].z;
                        int64_t zmax = pts[bi].z; if (pts[bj].z > zmax) zmax = pts[bj].z; if (pts[bk].z > zmax) zmax = pts[bk].z;
                        int64_t span = zmax - zmin;
                        res.plane_z = t1_clamp64(pz, zmin - span, zmax + span);
                        res.has_plane = true;
                    }
                }
            }
        }
        return res;
    }
};

struct T1PrevRingPt { int64_t rho, z; uint32_t tag; uint32_t pad; };
struct T1RingCone   { int64_t slope_q16, off_z; uint32_t cnt; uint32_t pad; };

struct T1WorkerMem {
    T1HashEntry   dsm_fine[T1HashView::SIZE];
    T1HashEntry   dsm_coarse[T1HashView::SIZE];
    T1HashEntry   dtm_fine[T1HashView::SIZE];
    T1PrevRingPt  prev_ring[4096];
    T1RingCone    ring_cones[256];
    FastResCodDev codX, codY, codZ;
    BitEstDev     bp_nz[16];
    BitEstDev     bp_tree[16][16];
};

struct T1ChunkMeta {
    uint64_t off;
    uint32_t n;
    uint8_t  is_orig, use_bp, no_slope, has_gcd;
    int32_t  csx, csy;
    int64_t  x0, y0, z0, gx, gy, gz;
};

template <typename Coder, bool IS_ENC>
__device__ void t1_process_chunk(
    Coder& rc,
    const int64_t* Xin, const int64_t* Yin, const int64_t* Zin,
    int64_t* Xout, int64_t* Yout, int64_t* Zout,
    uint32_t n,
    const uint8_t* ret_num, const uint8_t* num_ret, const int64_t* gps_time,
    bool is_orig, bool use_bp, bool no_slope, int csx, int csy,
    bool has_gcd, int64_t x0, int64_t y0, int64_t z0, int64_t gx, int64_t gy, int64_t gz,
    T1WorkerMem* mem, uint32_t gen)
{
    if (n == 0) return;
    const bool tiny = (n < 3000u);
    const int cw = tiny ? 4 : 16;
    mem->codX.init(cw, cw, 16);
    mem->codY.init(cw, cw, 16);
    mem->codZ.init(cw, cw, 16);
    for (int i = 0; i < 16; ++i) {
        mem->bp_nz[i].reset();
        for (int j = 0; j < 16; ++j) mem->bp_tree[i][j].reset();
    }
    int prev_bp = 0;

    T1HashView dsm_fine{mem->dsm_fine, csx, csy, gen};
    T1HashView dsm_coarse{mem->dsm_coarse, csx + 2, csy + 2, gen};
    T1HashView dtm_fine{mem->dtm_fine, csx, csy, gen};

    static constexpr int WIN = 32;
    int64_t wx[WIN]{}, wy[WIN]{}, wz[WIN]{};
    int w_len = 0, w_head = 0;

    int64_t px = 0, py = 0, pz = 0;
    int64_t dx_h[3]{0, 0, 0}, dy_h[3]{0, 0, 0}, dz_h[3]{0, 0, 0};
    uint64_t prim_cnt = 0;

    int64_t ema_x[7] = {1050, 1020, 950, 1020, 1050, 1050, 1050};
    int64_t ema_y[7] = {1050, 1020, 950, 1020, 1050, 1050, 1050};
    int64_t ema_z[3][7];
    for (int r = 0; r < 3; ++r) {
        for (int e = 0; e < 7; ++e) ema_z[r][e] = 1050;
        ema_z[r][1] = 950;
    }
    const int ema_sh = 4, ema_m = 15;
    __int128 rls_sxx = 0, rls_sxy = 0, rls_sxz = 0, rls_syy = 0, rls_syz = 0;

    int64_t ray_ux = 0, ray_uy = 0, ray_uz = 0;
    int64_t last_cont_z = 0, cont_dz_ema = 0;
    bool has_ray = false;

    if (is_orig) {
        for (int b = 0; b < 256; ++b) { mem->ring_cones[b] = {0, 0, 0, 0}; }
    }
    int cur_ring_bucket = 128;
    int64_t cos_dp = (1 << 20), sin_dp = 0;
    int64_t prev_rho = 0, drho_h[3]{0, 0, 0};

    int lx = 0, ly = 0, lz = 0;
    int sx_h = 0, sy_h = 0, sz_h = 0;
    int64_t prev_dx_nz = 0, prev_dy_nz = 0;
    int64_t prev_gps = 0, gps_step_ema = 0;
    int64_t last_pt_x = 0, last_pt_y = 0, last_pt_z = 0;

    auto read_in = [&](uint32_t i, int64_t& x, int64_t& y, int64_t& z) {
        if constexpr (IS_ENC) {
            if (has_gcd) {
                x = (Xin[i] - x0) / gx; y = (Yin[i] - y0) / gy; z = (Zin[i] - z0) / gz;
            } else {
                x = Xin[i]; y = Yin[i]; z = Zin[i];
            }
        }
    };
    auto write_out = [&](uint32_t i, int64_t x, int64_t y, int64_t z) {
        last_pt_x = x; last_pt_y = y; last_pt_z = z;
        if constexpr (!IS_ENC) {
            if (has_gcd) {
                Xout[i] = x0 + x * gx; Yout[i] = y0 + y * gy; Zout[i] = z0 + z * gz;
            } else {
                Xout[i] = x; Yout[i] = y; Zout[i] = z;
            }
        }
    };

    for (uint32_t i = 0; i < n; ++i) {
        int64_t x = 0, y = 0, z = 0;
        read_in(i, x, y, z);

        int rtype = 0;
        bool is_cont = false;
        if (ret_num && num_ret) {
            uint8_t rn = ret_num[i], nr = num_ret[i];
            if (nr <= 1) rtype = 0;
            else if (rn <= 1) rtype = 1;
            else if (rn >= nr) rtype = 3;
            else rtype = 2;
            if (rn > 1 && i > 0) {
                bool same_t = (!gps_time) || (gps_time[i] == gps_time[i - 1]);
                if (same_t) is_cont = true;
            }
        }

        int gps_cat = 0;
        if (gps_time && i > 0) {
            int64_t dt = gps_time[i] - prev_gps;
            int64_t adt = dt < 0 ? -dt : dt;
            if (adt == 0) gps_cat = 1;
            else if (gps_step_ema > 0 && adt > gps_step_ema * 8) gps_cat = 3;
            else if (gps_step_ema > 0 && adt > gps_step_ema * 2) gps_cat = 2;
            if (adt > 0) {
                if (gps_step_ema == 0) gps_step_ema = adt;
                else if (adt < gps_step_ema * 4) gps_step_ema = (gps_step_ema * 15 + adt) >> 4;
            }
            prev_gps = gps_time[i];
        } else if (gps_time) {
            prev_gps = gps_time[i];
        }

        if (i == 0) {
            int64_t ex = mem->codX.code_residual<Coder, IS_ENC>(rc, x, 0, 0, 0);
            int64_t ey = mem->codY.code_residual<Coder, IS_ENC>(rc, y, 0, 0, 0);
            int64_t ez = mem->codZ.code_residual<Coder, IS_ENC>(rc, z, 0, 0, 0);
            if constexpr (!IS_ENC) { x = ex; y = ey; z = ez; }
            write_out(0, x, y, z);
            px = x; py = y; pz = z;
            wx[0] = x; wy[0] = y; wz[0] = z; w_len = 1; w_head = 1;
            dsm_fine.insert(x, y, z); dsm_coarse.insert(x, y, z); dtm_fine.insert(x, y, z);
            if (is_orig) prev_rho = t1_isqrt128((__int128)x * x + (__int128)y * y);
            continue;
        }

        // PATH 1: MULTI-RETURN CONTINUATION
        if (is_cont) {
            int64_t x_prev_pt = last_pt_x, y_prev_pt = last_pt_y, z_prev_pt = last_pt_z;
            int64_t pred_z = z_prev_pt + cont_dz_ema;
            int z_has_dtm = 0;
            if (rtype == 3) {
                auto qdtm = dtm_fine.query(x_prev_pt, y_prev_pt);
                if (qdtm.count > 0) { pred_z = qdtm.has_plane ? qdtm.plane_z : qdtm.idw_z; z_has_dtm = 1; }
            } else if (last_cont_z != 0 && t1_abs64(last_cont_z - z_prev_pt) < 50000) {
                pred_z = (z_prev_pt + last_cont_z) >> 1;
            }
            int c0_z = lz < 15 ? lz : 15;
            int c1_z = sz_h & 15;
            int c2_z = 8 + (rtype & 3) * 2 + z_has_dtm;
            int64_t ez = mem->codZ.code_residual<Coder, IS_ENC>(rc, z - pred_z, c0_z, c1_z, c2_z);
            if constexpr (!IS_ENC) z = pred_z + ez;

            int64_t dz_ray = z - z_prev_pt;
            int64_t pred_x = x_prev_pt, pred_y = y_prev_pt;
            if (has_ray && ray_uz != 0) {
                pred_x = x_prev_pt + (int64_t)(((__int128)dz_ray * ray_ux) / ray_uz);
                pred_y = y_prev_pt + (int64_t)(((__int128)dz_ray * ray_uy) / ray_uz);
            }
            int dz_b = t1_ilog2_abs(dz_ray);
            int64_t ex = mem->codX.code_residual<Coder, IS_ENC>(rc, x - pred_x, dz_b < 15 ? dz_b : 15, sx_h & 15, 12 + (rtype & 3));
            if constexpr (!IS_ENC) x = pred_x + ex;

            int ex_b = t1_ilog2_abs(ex);
            int64_t ey = mem->codY.code_residual<Coder, IS_ENC>(rc, y - pred_y, ex_b < 15 ? ex_b : 15, sy_h & 15, 12 + (rtype & 3));
            if constexpr (!IS_ENC) y = pred_y + ey;

            write_out(i, x, y, z);
            int64_t rdx = x - x_prev_pt, rdy = y - y_prev_pt, rdz = z - z_prev_pt;
            if (t1_abs64(rdz) >= 50 && t1_abs64(rdx) < 200000 && t1_abs64(rdy) < 200000) {
                int64_t nux = (int64_t)(((__int128)rdx * 65536) / rdz);
                int64_t nuy = (int64_t)(((__int128)rdy * 65536) / rdz);
                if (!has_ray) { ray_ux = nux; ray_uy = nuy; ray_uz = 65536; has_ray = true; }
                else { ray_ux = (ray_ux * 3 + nux) >> 2; ray_uy = (ray_uy * 3 + nuy) >> 2; }
            }
            cont_dz_ema = (cont_dz_ema * 7 + dz_ray) >> 3;
            last_cont_z = z;
            if (rtype == 3) dtm_fine.insert(x, y, z);
            wx[w_head] = x; wy[w_head] = y; wz[w_head] = z;
            w_head = (w_head + 1) & (WIN - 1);
            if (w_len < WIN) ++w_len;
            continue;
        }

        // PATH 2: ORIGIN-CENTERED LIDAR
        if (is_orig) {
            int64_t rx = (int64_t)(((__int128)px * cos_dp - (__int128)py * sin_dp) >> 20);
            int64_t ry = (int64_t)(((__int128)px * sin_dp + (__int128)py * cos_dp) >> 20);
            int64_t d_rho = (prim_cnt >= 3) ? t1_med3(drho_h[0], drho_h[1], drho_h[2]) : 0;
            uint32_t pred_az = t1_az_bin_4096(rx, ry);
            const T1PrevRingPt& pr_pt = mem->prev_ring[pred_az];
            bool pr_valid = (pr_pt.tag == gen);
            int64_t sx_rot = rx, sy_rot = ry, sx_pring = rx, sy_pring = ry;
            if (prev_rho > 100) {
                if (t1_abs64(d_rho) < prev_rho) {
                    int64_t nr = prev_rho + (d_rho >> 1);
                    sx_rot = (int64_t)(((__int128)rx * nr) / prev_rho);
                    sy_rot = (int64_t)(((__int128)ry * nr) / prev_rho);
                }
                if (pr_valid && pr_pt.rho > 100) {
                    sx_pring = (int64_t)(((__int128)rx * pr_pt.rho) / prev_rho);
                    sy_pring = (int64_t)(((__int128)ry * pr_pt.rho) / prev_rho);
                }
            }
            int64_t mx = (prim_cnt >= 3) ? t1_med3(dx_h[0], dx_h[1], dx_h[2]) : (prim_cnt ? dx_h[(prim_cnt - 1) % 3] : 0);
            int64_t my = (prim_cnt >= 3) ? t1_med3(dy_h[0], dy_h[1], dy_h[2]) : (prim_cnt ? dy_h[(prim_cnt - 1) % 3] : 0);
            int64_t mz = (prim_cnt >= 3) ? t1_med3(dz_h[0], dz_h[1], dz_h[2]) : (prim_cnt ? dz_h[(prim_cnt - 1) % 3] : 0);

            bool lead_x = (t1_abs64(rx) >= t1_abs64(ry));
            int64_t pred0_c[6];
            if (lead_x) {
                pred0_c[0] = px + mx; pred0_c[1] = px + (mx >> 1); pred0_c[2] = px;
                pred0_c[3] = sx_rot; pred0_c[4] = sx_pring; pred0_c[5] = rx;
            } else {
                pred0_c[0] = py + my; pred0_c[1] = py + (my >> 1); pred0_c[2] = py;
                pred0_c[3] = sy_rot; pred0_c[4] = sy_pring; pred0_c[5] = ry;
            }
            int best0 = 0;
            for (int e = 1; e < 6; ++e) {
                if (e == 4 && !pr_valid) continue;
                if (ema_x[e] < ema_x[best0]) best0 = e;
            }
            int64_t p0 = pred0_c[best0];
            int64_t v0_in = lead_x ? x : y;
            int64_t e0 = mem->codX.code_residual<Coder, IS_ENC>(rc, v0_in - p0, lx < 15 ? lx : 15, sx_h & 15, (lead_x ? 0 : 8) | best0);
            int64_t v0 = IS_ENC ? v0_in : (p0 + e0);
            if (lead_x) x = v0; else y = v0;
            for (int e = 0; e < 6; ++e) {
                if (e == 4 && !pr_valid) continue;
                ema_x[e] = (ema_x[e] * ema_m + t1_bit_cost_q8(v0 - pred0_c[e])) >> ema_sh;
            }

            int64_t pred1_ray = lead_x
                ? ((t1_abs64(rx) > 10) ? (int64_t)(((__int128)v0 * ry) / rx) : py)
                : ((t1_abs64(ry) > 10) ? (int64_t)(((__int128)v0 * rx) / ry) : px);
            int64_t dv0 = v0 - (lead_x ? px : py);
            int64_t pred1_dir = lead_x
                ? ((t1_abs64(prev_dx_nz) > 4) ? (py + (int64_t)(((__int128)dv0 * prev_dy_nz) / prev_dx_nz)) : (py + my))
                : ((t1_abs64(prev_dy_nz) > 4) ? (px + (int64_t)(((__int128)dv0 * prev_dx_nz) / prev_dy_nz)) : (px + mx));
            int64_t pred1_c[4];
            if (lead_x) { pred1_c[0] = py + my; pred1_c[1] = sy_rot; pred1_c[2] = pred1_dir; pred1_c[3] = pred1_ray; }
            else        { pred1_c[0] = px + mx; pred1_c[1] = sx_rot; pred1_c[2] = pred1_dir; pred1_c[3] = pred1_ray; }
            int e0_b = t1_ilog2_abs(e0);
            int best1 = 3;
            if (e0_b <= 8) { best1 = 0; for (int e = 1; e < 4; ++e) if (ema_y[e] < ema_y[best1]) best1 = e; }
            else           { best1 = (ema_y[3] <= ema_y[2] + 512) ? 3 : 2; }
            int64_t p1 = pred1_c[best1];
            int64_t v1_in = lead_x ? y : x;
            int64_t e1 = mem->codY.code_residual<Coder, IS_ENC>(rc, v1_in - p1, e0_b < 15 ? e0_b : 15, sy_h & 15, (e0_b > 8 ? 8 : 0) | best1);
            int64_t v1 = IS_ENC ? v1_in : (p1 + e1);
            if (lead_x) y = v1; else x = v1;
            for (int e = 0; e < 4; ++e) ema_y[e] = (ema_y[e] * ema_m + t1_bit_cost_q8(v1 - pred1_c[e])) >> ema_sh;

            int64_t rho = t1_isqrt128((__int128)x * x + (__int128)y * y);
            const T1RingCone& rc_cur = mem->ring_cones[cur_ring_bucket];
            int64_t pred_z_cone = (rc_cur.cnt >= 2 && rho > 0)
                ? (int64_t)((((__int128)rc_cur.slope_q16 * rho) >> 16) + rc_cur.off_z) : pz;
            auto qz = dsm_fine.query(x, y);
            int64_t pred_z_hash = (qz.count > 0) ? (qz.has_plane ? qz.plane_z : qz.idw_z) : pz;
            int zreg = (e0_b > 8) ? 2 : (qz.count > 0 ? 1 : 0);
            int64_t pz_c[4] = {pz + mz, pz, pred_z_cone, pred_z_hash};
            int best_z = 2;
            if (e0_b <= 8) {
                best_z = 0;
                for (int e = 1; e < 4; ++e) {
                    if (e == 3 && qz.count == 0) continue;
                    if (ema_z[zreg][e] < ema_z[zreg][best_z]) best_z = e;
                }
            } else if (rc_cur.cnt < 2) {
                best_z = (qz.count > 0) ? 3 : 1;
            }
            int64_t pred_z = pz_c[best_z];
            int e1_b = t1_ilog2_abs(e1);
            int64_t ez = mem->codZ.code_residual<Coder, IS_ENC>(rc, z - pred_z, ((e0_b + e1_b) >> 1) < 15 ? ((e0_b + e1_b) >> 1) : 15, sz_h & 15, (e0_b > 8 ? 8 : 0) | best_z);
            if constexpr (!IS_ENC) z = pred_z + ez;
            write_out(i, x, y, z);

            for (int e = 0; e < 4; ++e) {
                if (e == 3 && qz.count == 0) continue;
                ema_z[zreg][e] = (ema_z[zreg][e] * ema_m + t1_bit_cost_q8(z - pz_c[e])) >> ema_sh;
            }
            if (rho > 500) {
                uint32_t az = t1_az_bin_4096(x, y);
                mem->prev_ring[az] = {rho, z, gen, 0u};
                int64_t sl = (int64_t)(((__int128)z * 65536) / rho);
                int bkt = (int)t1_clamp64((sl >> 9) + 128, 0, 255);
                cur_ring_bucket = bkt;
                T1RingCone& rc_b = mem->ring_cones[bkt];
                if (rc_b.cnt == 0) { rc_b.slope_q16 = sl; rc_b.off_z = 0; rc_b.cnt = 1; }
                else {
                    int64_t zhat = (int64_t)(((__int128)rc_b.slope_q16 * rho) >> 16) + rc_b.off_z;
                    int64_t err = z - zhat;
                    if (t1_abs64(err) < 2000) {
                        int64_t dsl = (int64_t)(((__int128)err * 16384) / rho);
                        rc_b.slope_q16 += t1_clamp64(dsl, -512, 512);
                        rc_b.off_z += err >> 3;
                        if (rc_b.cnt < 1000000) ++rc_b.cnt;
                    } else {
                        rc_b.slope_q16 = (rc_b.slope_q16 * 7 + sl) >> 3;
                        rc_b.off_z = (rc_b.off_z * 7) >> 3;
                    }
                }
                if (prev_rho > 500) {
                    __int128 dot = (__int128)px * x + (__int128)py * y;
                    __int128 crs = (__int128)px * y - (__int128)py * x;
                    __int128 den = (__int128)prev_rho * rho;
                    if (dot > 0 && den > 0) {
                        int64_t c_new = (int64_t)((dot * (1 << 20)) / den);
                        int64_t s_new = (int64_t)((crs * (1 << 20)) / den);
                        if (c_new > (1 << 19) && t1_abs64(s_new) < (1 << 16)) {
                            cos_dp = (cos_dp * 7 + c_new) >> 3;
                            sin_dp = (sin_dp * 7 + s_new) >> 3;
                        }
                    }
                }
                drho_h[prim_cnt % 3] = rho - prev_rho;
                prev_rho = rho;
            }
            int64_t ddx = x - px, ddy = y - py, ddz = z - pz;
            dx_h[prim_cnt % 3] = ddx; dy_h[prim_cnt % 3] = ddy; dz_h[prim_cnt % 3] = ddz;
            if (ddx != 0 && ddy != 0 && t1_abs64(ddx) < 100000 && t1_abs64(ddy) < 100000) {
                prev_dx_nz = ddx; prev_dy_nz = ddy;
            }
            px = x; py = y; pz = z; ++prim_cnt;
            dsm_fine.insert(x, y, z);
            lx = e0_b; ly = e1_b; lz = t1_ilog2_abs(ez);
            sx_h = ((sx_h << 1) | (e0 < 0 ? 1 : 0)) & 15;
            sy_h = ((sy_h << 1) | (e1 < 0 ? 1 : 0)) & 15;
            sz_h = ((sz_h << 1) | (ez < 0 ? 1 : 0)) & 15;
            continue;
        }

        // PATH 3: GENERAL / ALS
        int64_t mx = (prim_cnt >= 3) ? t1_med3(dx_h[0], dx_h[1], dx_h[2]) : (prim_cnt ? dx_h[(prim_cnt - 1) % 3] : 0);
        int64_t my = (prim_cnt >= 3) ? t1_med3(dy_h[0], dy_h[1], dy_h[2]) : (prim_cnt ? dy_h[(prim_cnt - 1) % 3] : 0);
        int64_t mz = (prim_cnt >= 3) ? t1_med3(dz_h[0], dz_h[1], dz_h[2]) : (prim_cnt ? dz_h[(prim_cnt - 1) % 3] : 0);

        int bp = 0;
        int64_t ax = px, ay = py, az_pt = pz;
        if (use_bp && w_len > 1) {
            int max_b = (w_len - 1) < 15 ? (w_len - 1) : 15;
            if constexpr (IS_ENC) {
                int best_cost = t1_ilog2_abs(t1_abs64(x - px)) + t1_ilog2_abs(t1_abs64(y - py)) + t1_ilog2_abs(t1_abs64(z - pz));
                int best_b = 0;
                for (int b = 1; b <= max_b; ++b) {
                    int idx = (w_head - 1 - b + WIN) & (WIN - 1);
                    int c = t1_ilog2_abs(t1_abs64(x - wx[idx])) + t1_ilog2_abs(t1_abs64(y - wy[idx])) + t1_ilog2_abs(t1_abs64(z - wz[idx])) + 3;
                    if (c < best_cost) { best_cost = c; best_b = b; }
                }
                bp = best_b;
            }
            int is_nz = (bp > 0) ? 1 : 0;
            BitEstDev& bnz = mem->bp_nz[prev_bp & 15];
            if constexpr (IS_ENC) rc.enc_bit(bnz.prob12(), is_nz); else is_nz = rc.dec_bit(bnz.prob12());
            bnz.update(is_nz, 7);
            if (is_nz) {
                BitEstDev* tr = mem->bp_tree[prev_bp & 15];
                int node = 1, val = IS_ENC ? bp : 0;
                for (int sh = 3; sh >= 0; --sh) {
                    int bit = IS_ENC ? ((val >> sh) & 1) : 0;
                    if constexpr (IS_ENC) rc.enc_bit(tr[node].prob12(), bit);
                    else { bit = rc.dec_bit(tr[node].prob12()); val = (val << 1) | bit; }
                    tr[node].update(bit, 7);
                    node = (node << 1) | bit;
                }
                if constexpr (!IS_ENC) bp = val < max_b ? val : max_b;
            } else bp = 0;
            prev_bp = bp;
            if (bp > 0) {
                int idx = (w_head - 1 - bp + WIN) & (WIN - 1);
                ax = wx[idx]; ay = wy[idx]; az_pt = wz[idx];
            }
        }

        int64_t pred_x_c[4] = {ax + mx, ax + (mx >> 1), ax, ax + (mx >> 2)};
        int best_x = (bp > 0 || no_slope) ? 2 : 0;
        if (bp == 0 && !no_slope) { for (int e = 1; e < 4; ++e) if (ema_x[e] < ema_x[best_x]) best_x = e; }
        int64_t pred_x = pred_x_c[best_x];
        int64_t ex = mem->codX.code_residual<Coder, IS_ENC>(rc, x - pred_x, lx < 15 ? lx : 15, sx_h & 15, (rtype & 3) * 4 + (gps_cat & 3));
        if constexpr (!IS_ENC) x = pred_x + ex;
        if (bp == 0 && !no_slope) { for (int e = 0; e < 4; ++e) ema_x[e] = (ema_x[e] * ema_m + t1_bit_cost_q8(x - pred_x_c[e])) >> ema_sh; }

        int nn_idx = -1; int64_t best_xd = (1LL << 60);
        for (int j = 0; j < w_len; ++j) {
            int64_t d = t1_abs64(wx[j] - x);
            if (d < best_xd) { best_xd = d; nn_idx = j; }
        }
        int64_t dx_cur = x - ax;
        int64_t pred_y_rls = (rls_sxx > 64) ? (ay + (int64_t)(((__int128)dx_cur * rls_sxy) / rls_sxx)) : (ay + my);
        int64_t pred_y_dir = (t1_abs64(prev_dx_nz) > 4) ? (ay + (int64_t)(((__int128)dx_cur * prev_dy_nz) / prev_dx_nz)) : (ay + my);
        int64_t pred_y_nn = (nn_idx >= 0) ? wy[nn_idx] : ay;
        int64_t pred_y_c[7] = {ay + my, ay + (my >> 1), ay, pred_y_nn, pred_y_nn + (my >> 1), pred_y_dir, pred_y_rls};
        int best_y = (bp > 0 || no_slope) ? 2 : 0;
        if (bp == 0 && !no_slope) { for (int e = 1; e < 7; ++e) if (ema_y[e] < ema_y[best_y]) best_y = e; }
        int64_t pred_y = pred_y_c[best_y];
        int ex_b = t1_ilog2_abs(ex);
        int64_t ey = mem->codY.code_residual<Coder, IS_ENC>(rc, y - pred_y, ex_b < 15 ? ex_b : 15, sy_h & 15, (rtype & 3) * 4 + (gps_cat & 3));
        if constexpr (!IS_ENC) y = pred_y + ey;
        if (bp == 0 && !no_slope) { for (int e = 0; e < 7; ++e) ema_y[e] = (ema_y[e] * ema_m + t1_bit_cost_q8(y - pred_y_c[e])) >> ema_sh; }

        int nn2_idx = -1; unsigned __int128 best_d2 = ~((unsigned __int128)0);
        int norm_x = (csx > csy) ? (csx - csy) : 0;
        int norm_y = (csy > csx) ? (csy - csx) : 0;
        for (int j = 0; j < w_len; ++j) {
            int64_t ux = (wx[j] - x) >> norm_x, uy = (wy[j] - y) >> norm_y;
            unsigned __int128 d2 = (unsigned __int128)((__int128)ux * ux + (__int128)uy * uy);
            if (d2 < best_d2) { best_d2 = d2; nn2_idx = j; }
        }
        int64_t pred_z_wnn = (nn2_idx >= 0) ? wz[nn2_idx] : az_pt;
        int64_t dy_cur = y - ay;
        int64_t pred_z_rls = az_pt;
        {
            __int128 sxx = rls_sxx, syy = rls_syy, sxy = rls_sxy, sxz = rls_sxz, syz = rls_syz;
            while (sxx > ((__int128)1 << 38) || syy > ((__int128)1 << 38)) {
                sxx >>= 2; syy >>= 2; sxy >>= 2; sxz >>= 2; syz >>= 2;
            }
            __int128 det = sxx * syy - sxy * sxy;
            bool well_cond = (sxx > 64 && syy > 64 && det > ((sxx * syy) >> 5) + 256 &&
                              sxx < (syy << 12) && syy < (sxx << 12));
            if (well_cond) {
                __int128 num_a = syy * sxz - sxy * syz;
                __int128 num_b = sxx * syz - sxy * sxz;
                while (t1_abs128(num_a) > ((__int128)1 << 80) || t1_abs128(num_b) > ((__int128)1 << 80)) {
                    num_a >>= 4; num_b >>= 4; det >>= 4;
                }
                if (det > 0) {
                    __int128 dz_p = (num_a * (__int128)dx_cur + num_b * (__int128)dy_cur) / det;
                    pred_z_rls = az_pt + t1_clamp64((int64_t)dz_p, -(1LL << 40), (1LL << 40));
                }
            } else if (rls_sxx > rls_syy && rls_sxx > 64) {
                pred_z_rls = az_pt + (int64_t)(((__int128)dx_cur * rls_sxz) / rls_sxx);
            } else if (rls_syy > 64) {
                pred_z_rls = az_pt + (int64_t)(((__int128)dy_cur * rls_syz) / rls_syy);
            }
        }
        const T1HashView& primary_hash = (rtype == 3) ? dtm_fine : dsm_fine;
        auto qz = primary_hash.query(x, y);
        if (qz.count == 0) qz = dsm_coarse.query(x, y);
        int zreg = qz.has_plane ? 2 : (qz.count > 0 ? 1 : 0);
        int64_t pred_z_c[7] = {
            az_pt + mz, az_pt, pred_z_wnn,
            qz.count > 0 ? qz.nn_z : pred_z_wnn,
            qz.count > 0 ? qz.idw_z : pred_z_wnn,
            qz.has_plane ? qz.plane_z : (qz.count > 0 ? qz.idw_z : pred_z_wnn),
            pred_z_rls
        };
        int best_z = no_slope ? 1 : 0;
        if (!no_slope) {
            for (int e = 1; e < 7; ++e) {
                if ((e >= 3 && e <= 5) && qz.count == 0) continue;
                if (e == 5 && !qz.has_plane) continue;
                if (ema_z[zreg][e] < ema_z[zreg][best_z]) best_z = e;
            }
        }
        int64_t pred_z = pred_z_c[best_z];
        int ey_b = t1_ilog2_abs(ey);
        int c0_z = no_slope ? (((ex_b >> 2 < 3 ? ex_b >> 2 : 3) << 2) | (ey_b >> 2 < 3 ? ey_b >> 2 : 3))
                            : (((ex_b + ey_b) >> 1) < 15 ? ((ex_b + ey_b) >> 1) : 15);
        int64_t ez = mem->codZ.code_residual<Coder, IS_ENC>(rc, z - pred_z, c0_z, sz_h & 15, (rtype & 3) * 4 + (gps_cat & 3));
        if constexpr (!IS_ENC) z = pred_z + ez;
        write_out(i, x, y, z);

        if (!no_slope) {
            for (int e = 0; e < 7; ++e) {
                if ((e >= 3 && e <= 5) && qz.count == 0) continue;
                if (e == 5 && !qz.has_plane) continue;
                ema_z[zreg][e] = (ema_z[zreg][e] * ema_m + t1_bit_cost_q8(z - pred_z_c[e])) >> ema_sh;
            }
        }
        int64_t ddx = x - ax, ddy = y - ay, ddz = z - az_pt;
        if (bp == 0) {
            dx_h[prim_cnt % 3] = ddx; dy_h[prim_cnt % 3] = ddy; dz_h[prim_cnt % 3] = ddz;
            if (ddx != 0 && ddy != 0 && t1_ilog2_abs(ddx) <= t1_ilog2_abs(mx) + 4) { prev_dx_nz = ddx; prev_dy_nz = ddy; }
            int64_t adx = t1_abs64(ddx), ady = t1_abs64(ddy), adz = t1_abs64(ddz);
            if (adx < (1LL << 20) && ady < (1LL << 20) && adz < (1LL << 20)) {
                rls_sxx = (rls_sxx * 31) / 32 + (__int128)ddx * ddx;
                rls_sxy = (rls_sxy * 31) / 32 + (__int128)ddx * ddy;
                rls_sxz = (rls_sxz * 31) / 32 + (__int128)ddx * ddz;
                rls_syy = (rls_syy * 31) / 32 + (__int128)ddy * ddy;
                rls_syz = (rls_syz * 31) / 32 + (__int128)ddy * ddz;
                if (rls_sxx > ((__int128)1 << 56) || rls_syy > ((__int128)1 << 56)) {
                    rls_sxx >>= 2; rls_sxy >>= 2; rls_sxz >>= 2; rls_syy >>= 2; rls_syz >>= 2;
                }
            }
            ++prim_cnt;
        }
        px = x; py = y; pz = z;
        wx[w_head] = x; wy[w_head] = y; wz[w_head] = z;
        w_head = (w_head + 1) & (WIN - 1);
        if (w_len < WIN) ++w_len;
        if (rtype == 0 || rtype == 1) { dsm_fine.insert(x, y, z); dsm_coarse.insert(x, y, z); }
        if (rtype == 0 || rtype == 3) { dtm_fine.insert(x, y, z); }
        lx = ex_b; ly = ey_b; lz = t1_ilog2_abs(ez);
        sx_h = ((sx_h << 1) | (ex < 0 ? 1 : 0)) & 15;
        sy_h = ((sy_h << 1) | (ey < 0 ? 1 : 0)) & 15;
        sz_h = ((sz_h << 1) | (ez < 0 ? 1 : 0)) & 15;
    }
}

__global__ void k_t1_encode_workers(
    const int64_t* X, const int64_t* Y, const int64_t* Z,
    const uint8_t* ret_num, const uint8_t* num_ret, const int64_t* gps_time,
    const T1ChunkMeta* metas, uint32_t num_chunks,
    uint8_t* out_pool, uint32_t max_chunk_bytes, uint32_t* out_sizes,
    T1WorkerMem* workers, uint32_t* next_chunk_atomic)
{
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    T1WorkerMem* mem = workers + wid;
    uint32_t gen = 1u;
    while (true) {
        uint32_t c = atomicAdd(next_chunk_atomic, 1u);
        if (c >= num_chunks) break;
        const T1ChunkMeta& m = metas[c];
        RangeEncDev enc;
        enc.init(out_pool + (size_t)c * max_chunk_bytes);
        uint8_t flags = (m.is_orig ? 1u : 0u) | (m.use_bp ? 2u : 0u)
                      | (m.has_gcd ? 8u : 0u) | (m.no_slope ? 16u : 0u) | 32u; // fast_mode = 32
        enc.enc_raw(pcc3::GeomRccdCodec::MAGIC, 8);
        enc.enc_raw(flags, 8);
        enc.enc_raw((uint64_t)(m.csx & 0xFF), 8);
        enc.enc_raw((uint64_t)(m.csy & 0xFF), 8);
        if (m.has_gcd) {
            enc.enc_raw((uint64_t)m.x0, 64); enc.enc_raw((uint64_t)m.y0, 64); enc.enc_raw((uint64_t)m.z0, 64);
            enc.enc_raw((uint64_t)m.gx, 64); enc.enc_raw((uint64_t)m.gy, 64); enc.enc_raw((uint64_t)m.gz, 64);
        }
        t1_process_chunk<RangeEncDev, true>(
            enc, X + m.off, Y + m.off, Z + m.off, nullptr, nullptr, nullptr, m.n,
            ret_num ? ret_num + m.off : nullptr,
            num_ret ? num_ret + m.off : nullptr,
            gps_time ? gps_time + m.off : nullptr,
            m.is_orig != 0, m.use_bp != 0, m.no_slope != 0, m.csx, m.csy,
            m.has_gcd != 0, m.x0, m.y0, m.z0, m.gx, m.gy, m.gz, mem, gen++);
        out_sizes[c] = enc.finish();
    }
}

__global__ void k_t1_decode_workers(
    const uint8_t* in_pool, const uint64_t* in_offs, const uint32_t* in_sizes,
    const uint64_t* pt_offs, const uint32_t* pt_cnts, uint32_t num_chunks,
    const uint8_t* ret_num, const uint8_t* num_ret, const int64_t* gps_time,
    int64_t* Xout, int64_t* Yout, int64_t* Zout,
    T1WorkerMem* workers, uint32_t* next_chunk_atomic)
{
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    T1WorkerMem* mem = workers + wid;
    uint32_t gen = 1u;
    while (true) {
        uint32_t c = atomicAdd(next_chunk_atomic, 1u);
        if (c >= num_chunks) break;
        RangeDecDev dec;
        dec.init(in_pool + in_offs[c], in_sizes[c]);
        uint8_t magic = (uint8_t)dec.dec_raw(8);
        if (magic != pcc3::GeomRccdCodec::MAGIC) continue;
        uint8_t flags = (uint8_t)dec.dec_raw(8);
        bool is_orig  = (flags & 1u) != 0;
        bool use_bp   = (flags & 2u) != 0;
        bool has_gcd  = (flags & 8u) != 0;
        bool no_slope = (flags & 16u) != 0;
        int csx = (int)dec.dec_raw(8);
        int csy = (int)dec.dec_raw(8);
        int64_t x0 = 0, y0 = 0, z0 = 0, gx = 1, gy = 1, gz = 1;
        if (has_gcd) {
            x0 = (int64_t)dec.dec_raw(64); y0 = (int64_t)dec.dec_raw(64); z0 = (int64_t)dec.dec_raw(64);
            gx = (int64_t)dec.dec_raw(64); gy = (int64_t)dec.dec_raw(64); gz = (int64_t)dec.dec_raw(64);
        }
        uint64_t off = pt_offs[c];
        uint32_t n   = pt_cnts[c];
        t1_process_chunk<RangeDecDev, false>(
            dec, nullptr, nullptr, nullptr, Xout + off, Yout + off, Zout + off, n,
            ret_num ? ret_num + off : nullptr,
            num_ret ? num_ret + off : nullptr,
            gps_time ? gps_time + off : nullptr,
            is_orig, use_bp, no_slope, csx, csy,
            has_gcd, x0, y0, z0, gx, gy, gz, mem, gen++);
    }
}

struct T1Result {
    std::vector<std::vector<uint8_t>> chunks;
    size_t total_bytes = 0;
    double enc_kernel_ms = 0.0, enc_total_ms = 0.0;
    double dec_kernel_ms = 0.0, dec_total_ms = 0.0;
};

// Host wrapper for Tier 1 chunk-parallel CUDA encode + decode!
inline T1Result run_tier1_gpu(
    const int64_t* hX, const int64_t* hY, const int64_t* hZ, size_t n,
    const pcc3::GeomAux& hAux, size_t chunk_size, uint32_t max_workers,
    std::vector<int64_t>& decX, std::vector<int64_t>& decY, std::vector<int64_t>& decZ)
{
    T1Result res;
    if (n == 0) return res;
    uint32_t nc = (uint32_t)((n + chunk_size - 1) / chunk_size);
    std::vector<T1ChunkMeta> metas(nc);
    std::vector<uint64_t> pt_offs(nc);
    std::vector<uint32_t> pt_cnts(nc);

    // Prepare exact same chunk metadata as CPU GeomRccdCodec::encode(..., fast_mode=true)
    for (uint32_t c = 0; c < nc; ++c) {
        size_t off = (size_t)c * chunk_size;
        uint32_t cn = (uint32_t)std::min(chunk_size, n - off);
        pt_offs[c] = off; pt_cnts[c] = cn;
        int64_t gx = pcc3::axis_diff_gcd(hX + off, cn);
        int64_t gy = pcc3::axis_diff_gcd(hY + off, cn);
        int64_t gz = pcc3::axis_diff_gcd(hZ + off, cn);
        bool has_gcd = (cn > 0) && (gx > 1 || gy > 1 || gz > 1);
        int64_t x0 = hX[off], y0 = hY[off], z0 = hZ[off];
        const int64_t *X = hX + off, *Y = hY + off, *Z = hZ + off;
        std::vector<int64_t> sX, sY, sZ;
        if (has_gcd) {
            sX.resize(cn); sY.resize(cn); sZ.resize(cn);
            for (uint32_t i = 0; i < cn; ++i) {
                sX[i] = (hX[off + i] - x0) / gx; sY[i] = (hY[off + i] - y0) / gy; sZ[i] = (hZ[off + i] - z0) / gz;
            }
            X = sX.data(); Y = sY.data(); Z = sZ.data();
        }
        bool is_orig  = hAux.origin_lidar || pcc3::detect_origin_lidar(X, Y, Z, cn);
        bool use_bp   = (!is_orig) && pcc3::detect_needs_backptr(X, Y, Z, cn);
        bool no_slope = (!is_orig) && pcc3::GeomRccdCodec::detect_no_slope(X, Y, Z, cn);
        int32_t csx   = pcc3::choose_axis_shift(X, cn);
        int32_t csy   = pcc3::choose_axis_shift(Y, cn);
        metas[c] = {off, cn, (uint8_t)is_orig, (uint8_t)use_bp, (uint8_t)no_slope, (uint8_t)has_gcd,
                    csx, csy, x0, y0, z0, gx, gy, gz};
    }

    uint32_t num_workers = std::min<uint32_t>(nc, max_workers);
    uint32_t max_cb = (uint32_t)(chunk_size * 12 + 4096);

    int64_t *dX = nullptr, *dY = nullptr, *dZ = nullptr;
    uint8_t *d_rn = nullptr, *d_nr = nullptr, *d_out = nullptr;
    int64_t *d_gps = nullptr;
    T1ChunkMeta* d_metas = nullptr;
    T1WorkerMem* d_workers = nullptr;
    uint32_t *d_sizes = nullptr, *d_atomic = nullptr;

    PCC3_CUDA_CHECK(cudaMalloc(&dX, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dY, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&dZ, n * sizeof(int64_t)));
    if (hAux.ret_num)  PCC3_CUDA_CHECK(cudaMalloc(&d_rn, n));
    if (hAux.num_ret)  PCC3_CUDA_CHECK(cudaMalloc(&d_nr, n));
    if (hAux.gps_time) PCC3_CUDA_CHECK(cudaMalloc(&d_gps, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_metas,   nc * sizeof(T1ChunkMeta)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_out,     (size_t)nc * max_cb));
    PCC3_CUDA_CHECK(cudaMalloc(&d_sizes,   nc * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_workers, (size_t)num_workers * sizeof(T1WorkerMem)));
    PCC3_CUDA_CHECK(cudaMemset(d_workers, 0, (size_t)num_workers * sizeof(T1WorkerMem)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_atomic,  sizeof(uint32_t)));

    cudaEvent_t ev_t0, ev_t1, ev_k0, ev_k1;
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_t0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_t1));
    PCC3_CUDA_CHECK(cudaEventCreate(&ev_k0)); PCC3_CUDA_CHECK(cudaEventCreate(&ev_k1));

    // ENCODE
    PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));
    PCC3_CUDA_CHECK(cudaMemcpy(dX, hX, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(dY, hY, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(dZ, hZ, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    if (d_rn)  PCC3_CUDA_CHECK(cudaMemcpy(d_rn,  hAux.ret_num,  n, cudaMemcpyHostToDevice));
    if (d_nr)  PCC3_CUDA_CHECK(cudaMemcpy(d_nr,  hAux.num_ret,  n, cudaMemcpyHostToDevice));
    if (d_gps) PCC3_CUDA_CHECK(cudaMemcpy(d_gps, hAux.gps_time, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_metas, metas.data(), nc * sizeof(T1ChunkMeta), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemset(d_atomic, 0, sizeof(uint32_t)));

    uint32_t tpb = 32;
    uint32_t grid = (num_workers + tpb - 1) / tpb;
    // Wait: launch exact num_workers threads via (grid, tpb) — ensure wid < num_workers
    // Allocate grid * tpb workers cleanly:
    if (grid * tpb != num_workers) {
        cudaFree(d_workers);
        num_workers = grid * tpb;
        PCC3_CUDA_CHECK(cudaMalloc(&d_workers, (size_t)num_workers * sizeof(T1WorkerMem)));
        PCC3_CUDA_CHECK(cudaMemset(d_workers, 0, (size_t)num_workers * sizeof(T1WorkerMem)));
    }

    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    k_t1_encode_workers<<<grid, tpb>>>(
        dX, dY, dZ, d_rn, d_nr, d_gps, d_metas, nc, d_out, max_cb, d_sizes, d_workers, d_atomic);
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_k1));

    std::vector<uint32_t> h_sizes(nc);
    PCC3_CUDA_CHECK(cudaMemcpy(h_sizes.data(), d_sizes, nc * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    res.chunks.resize(nc);
    res.total_bytes = 0;
    std::vector<uint64_t> h_in_offs(nc);
    std::vector<uint8_t> flat_in;
    for (uint32_t c = 0; c < nc; ++c) {
        res.chunks[c].resize(h_sizes[c]);
        PCC3_CUDA_CHECK(cudaMemcpy(res.chunks[c].data(), d_out + (size_t)c * max_cb, h_sizes[c], cudaMemcpyDeviceToHost));
        h_in_offs[c] = flat_in.size();
        flat_in.insert(flat_in.end(), res.chunks[c].begin(), res.chunks[c].end());
        res.total_bytes += h_sizes[c];
    }
    PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
    float km = 0, tm = 0;
    cudaEventElapsedTime(&km, ev_k0, ev_k1); cudaEventElapsedTime(&tm, ev_t0, ev_t1);
    res.enc_kernel_ms = km; res.enc_total_ms = tm;

    // DECODE
    cudaFree(d_out);
    uint8_t* d_in = nullptr;
    uint64_t *d_in_offs = nullptr, *d_pt_offs = nullptr;
    uint32_t *d_pt_cnts = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_in,      std::max<size_t>(flat_in.size(), 16)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_in_offs, nc * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_pt_offs, nc * sizeof(uint64_t)));
    PCC3_CUDA_CHECK(cudaMalloc(&d_pt_cnts, nc * sizeof(uint32_t)));
    PCC3_CUDA_CHECK(cudaMemset(d_workers, 0, (size_t)num_workers * sizeof(T1WorkerMem)));
    PCC3_CUDA_CHECK(cudaMemset(dX, 0, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMemset(dY, 0, n * sizeof(int64_t)));
    PCC3_CUDA_CHECK(cudaMemset(dZ, 0, n * sizeof(int64_t)));

    PCC3_CUDA_CHECK(cudaEventRecord(ev_t0));
    PCC3_CUDA_CHECK(cudaMemcpy(d_in, flat_in.data(), flat_in.size(), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_in_offs, h_in_offs.data(), nc * sizeof(uint64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_pt_offs, pt_offs.data(), nc * sizeof(uint64_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemcpy(d_pt_cnts, pt_cnts.data(), nc * sizeof(uint32_t), cudaMemcpyHostToDevice));
    PCC3_CUDA_CHECK(cudaMemset(d_atomic, 0, sizeof(uint32_t)));

    PCC3_CUDA_CHECK(cudaEventRecord(ev_k0));
    k_t1_decode_workers<<<grid, tpb>>>(
        d_in, d_in_offs, d_sizes, d_pt_offs, d_pt_cnts, nc, d_rn, d_nr, d_gps, dX, dY, dZ, d_workers, d_atomic);
    PCC3_CUDA_CHECK(cudaEventRecord(ev_k1));

    decX.resize(n); decY.resize(n); decZ.resize(n);
    PCC3_CUDA_CHECK(cudaMemcpy(decX.data(), dX, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
    PCC3_CUDA_CHECK(cudaMemcpy(decY.data(), dY, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
    PCC3_CUDA_CHECK(cudaMemcpy(decZ.data(), dZ, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
    PCC3_CUDA_CHECK(cudaEventRecord(ev_t1));
    PCC3_CUDA_CHECK(cudaEventSynchronize(ev_t1));
    cudaEventElapsedTime(&km, ev_k0, ev_k1); cudaEventElapsedTime(&tm, ev_t0, ev_t1);
    res.dec_kernel_ms = km; res.dec_total_ms = tm;

    cudaFree(dX); cudaFree(dY); cudaFree(dZ);
    if (d_rn) cudaFree(d_rn); if (d_nr) cudaFree(d_nr); if (d_gps) cudaFree(d_gps);
    cudaFree(d_metas); cudaFree(d_sizes); cudaFree(d_workers); cudaFree(d_atomic);
    cudaFree(d_in); cudaFree(d_in_offs); cudaFree(d_pt_offs); cudaFree(d_pt_cnts);
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_k0); cudaEventDestroy(ev_k1);
    return res;
}

} // namespace pcc3_gpu
