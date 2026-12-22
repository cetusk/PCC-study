// PCC3 Phase B (Iter 2) — Order-Preserving Geometry Engine (PCC3-RCCD-MoE v2)
// Upgrades in Iter 2:
//   1. Exact Reversible 3-Shear Integer Principal-Axis Rotation (24B header, pure int64)
//      — auto-evaluated ONLY when off-axis scan tilt is detected (at most 2 passes!)
//   2. Rate-Optimal Window Back-Pointer (back in [0..15]) auto-enabled for spatially
//      jumping / dual-channel / interleaved inputs (AHN3, AHN5, workshop, vegetation)
//   3. Fixed detect_origin_lidar (requires true concentric laser-ring cone geometry;
//      eliminates bun000 false positive!) + anisotropic per-axis spatial hash shifts
//   4. Previous-Ring Azimuth-Indexed 2D Buffer (4096 bins) for KITTI / TLS rotating LiDAR
//   5. Regime-Split Expert EMAs (plane-available vs hash-only vs sparse)
//   6. Hierarchical Factored Residual Coder (6-input Logistic Mixer + Adaptive SSE)
//
// 100% pure-integer deterministic on decode, bit-exact lossless, exact input-order preserving.
#pragma once
#include "mixer_coder.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace pcc3 {

inline int64_t isqrt128(__int128 v) {
    if (v <= 0) return 0;
    unsigned __int128 uv = (unsigned __int128)v;
    uint64_t hi = (uint64_t)(uv >> 64);
    int bits = hi ? (128 - __builtin_clzll(hi)) : (64 - __builtin_clzll((uint64_t)uv));
    unsigned __int128 x = (unsigned __int128)1 << ((bits + 1) >> 1);
    while (true) {
        unsigned __int128 y = (x + uv / x) >> 1;
        if (y >= x) return (int64_t)x;
        x = y;
    }
}

inline int64_t bit_cost_q8(int64_t err) {
    uint64_t a = err < 0 ? (uint64_t)(-(err + 1)) + 1ull : (uint64_t)err;
    if (a == 0) return 0;
    int b = 64 - __builtin_clzll(a);
    uint64_t frac = (b > 4) ? ((a >> (b - 5)) & 15ull) : ((a << (5 - b)) & 15ull);
    return ((int64_t)b << 8) + ((int64_t)frac << 4);
}

inline int ilog2_abs(int64_t v) {
    uint64_t a = v < 0 ? (uint64_t)(-(v + 1)) + 1ull : (uint64_t)v;
    if (a == 0) return 0;
    int b = 64 - __builtin_clzll(a);
    return b > 15 ? 15 : b;
}

inline int64_t med3_i64(int64_t a, int64_t b, int64_t c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

inline int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Pure-integer octant azimuth bin in [0..4095] (monotonic with atan2, zero libm)
inline uint32_t az_bin_4096(int64_t x, int64_t y) {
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

// Exact reversible 3-plane integer shear rotation (SL(3, Z), 100% bijective on int64!).
// Decode uses ONLY integer shifts & multiplies — zero libm!
struct IntRot3 {
    static constexpr int SH = 20;
    int32_t t2[3] = {0, 0, 0}; // tan(-theta/2) * 2^SH
    int32_t sn[3] = {0, 0, 0}; // sin(-theta) * 2^SH
    bool active = false;

    static inline void shear2_fwd(int64_t& a, int64_t& b, int32_t t2v, int32_t snv) {
        int64_t x = a - (((__int128)t2v * b) >> SH);
        int64_t y = b + (((__int128)snv * x) >> SH);
        a = x - (((__int128)t2v * y) >> SH);
        b = y;
    }
    static inline void shear2_inv(int64_t& a, int64_t& b, int32_t t2v, int32_t snv) {
        int64_t x1 = a + (((__int128)t2v * b) >> SH);
        b = b - (((__int128)snv * x1) >> SH);
        a = x1 + (((__int128)t2v * b) >> SH);
    }

    inline void fwd(int64_t& x, int64_t& y, int64_t& z) const {
        if (!active) return;
        shear2_fwd(x, y, t2[0], sn[0]);
        shear2_fwd(x, z, t2[1], sn[1]);
        shear2_fwd(y, z, t2[2], sn[2]);
    }
    inline void inv(int64_t& x, int64_t& y, int64_t& z) const {
        if (!active) return;
        shear2_inv(y, z, t2[2], sn[2]);
        shear2_inv(x, z, t2[1], sn[1]);
        shear2_inv(x, y, t2[0], sn[0]);
    }
};

// Encoder-side principal-axis rotation estimator (finds off-axis scan tilt in XY/XZ/YZ).
// Only coefficients (6 x int32 = 24 bytes) are written to the bitstream; decoder never calls libm!
inline IntRot3 estimate_principal_rot(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
    IntRot3 rot;
    if (n < 256) return rot;
    // Gather typical step deltas (trimmed to ignore huge jumps)
    size_t step = std::max<size_t>(1, n / 8192);
    std::vector<double> dxs, dys, dzs, mags;
    dxs.reserve(8192); dys.reserve(8192); dzs.reserve(8192); mags.reserve(8192);
    for (size_t i = step; i < n; i += step) {
        double dx = (double)(X[i] - X[i - 1]);
        double dy = (double)(Y[i] - Y[i - 1]);
        double dz = (double)(Z[i] - Z[i - 1]);
        double m = std::abs(dx) + std::abs(dy) + std::abs(dz);
        if (m > 0) { dxs.push_back(dx); dys.push_back(dy); dzs.push_back(dz); mags.push_back(m); }
    }
    if (mags.size() < 64) return rot;
    std::vector<double> ms = mags;
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    double cut = ms[ms.size() / 2] * 4.0;

    // 3x3 covariance of trimmed deltas
    double C[3][3] = {};
    int cnt = 0;
    for (size_t i = 0; i < mags.size(); ++i) {
        if (mags[i] > cut) continue;
        double v[3] = {dxs[i], dys[i], dzs[i]};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                C[a][b] += v[a] * v[b];
        ++cnt;
    }
    if (cnt < 32) return rot;

    // Power iteration for dominant eigenvector (scan direction)
    double e0[3] = {1.0, 0.3, 0.1};
    for (int it = 0; it < 30; ++it) {
        double nxt[3] = {0, 0, 0};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                nxt[a] += C[a][b] * e0[b];
        double nm = std::sqrt(nxt[0]*nxt[0] + nxt[1]*nxt[1] + nxt[2]*nxt[2]);
        if (nm < 1e-12) return rot;
        for (int a = 0; a < 3; ++a) e0[a] = nxt[a] / nm;
    }
    // Check if principal axis is off-axis enough (> 2 degrees from nearest coordinate axis)
    double mx = std::max({std::abs(e0[0]), std::abs(e0[1]), std::abs(e0[2])});
    if (mx > 0.9994) return rot; // already aligned within ~2 deg

    // Compute XY rotation angle to align e0 onto nearest horizontal axis, etc.
    // Clamp each shear angle to [-45, +45] deg so shear integer distortion stays tiny!
    auto make_plane = [](double a, double b, int32_t& t2_out, int32_t& sn_out) {
        double ang = std::atan2(b, a);
        // Wrap to [-pi/4, +pi/4] (align to nearest axis without permuting axis roles!)
        const double pi = 3.14159265358979323846;
        while (ang > pi * 0.25) ang -= pi * 0.5;
        while (ang < -pi * 0.25) ang += pi * 0.5;
        if (std::abs(ang) < 0.025) { t2_out = 0; sn_out = 0; return; } // < 1.4 deg
        double th = -ang;
        t2_out = (int32_t)std::llround(std::tan(th * 0.5) * (double)(1 << IntRot3::SH));
        sn_out = (int32_t)std::llround(std::sin(th) * (double)(1 << IntRot3::SH));
    };

    // Plane 0: XY
    make_plane(e0[0], e0[1], rot.t2[0], rot.sn[0]);
    // Apply plane 0 to e0 for plane 1 (XZ)
    double c0 = std::sqrt(std::max(0.0, 1.0 - std::pow((double)rot.sn[0] / (1 << IntRot3::SH), 2)));
    double s0 = (double)rot.sn[0] / (1 << IntRot3::SH);
    double ex1 = c0 * e0[0] - s0 * e0[1];
    double ey1 = s0 * e0[0] + c0 * e0[1];
    double ez1 = e0[2];
    make_plane(ex1, ez1, rot.t2[1], rot.sn[1]);
    make_plane(ey1, ez1, rot.t2[2], rot.sn[2]);

    rot.active = (rot.t2[0] != 0 || rot.t2[1] != 0 || rot.t2[2] != 0);
    return rot;
}

// Pure-integer 3D Warped Ray-Surface CSR + 3D Voxel Z-Hash from previous frame (zero libm!)
// Solves 2D spherical ring-crossing parallax via exact sub-ring elevation interpolation + 3D voxel Z lookup.
struct InterFrameGrid {
    static constexpr int AZ_BINS = 2048;
    static constexpr uint32_t ZHASH_SZ = 1u << 16;
    static constexpr uint32_t ZHASH_MASK = ZHASH_SZ - 1;
    struct RayPt {
        int32_t sl_q16;
        int32_t rho;
    };
    struct ZVox {
        int32_t cx = 0, cy = 0;
        int64_t x = 0, y = 0, z = 0;
        uint32_t tag = 0;
    };
    std::vector<uint32_t> col_off;
    std::vector<RayPt> pts;
    std::vector<ZVox> ztab;

    static inline uint32_t zhash_key(int32_t cx, int32_t cy) {
        uint64_t h = (uint64_t)(uint32_t)cx * 0x9E3779B97F4A7C15ull ^ ((uint64_t)(uint32_t)cy * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        return (uint32_t)(h >> 32) & ZHASH_MASK;
    }

    void build_from_prev(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                         const int32_t R_q20[9], const int32_t T[3], bool build_z = true) {
        col_off.assign((size_t)AZ_BINS + 1, 0);
        if (build_z) ztab.assign(ZHASH_SZ, ZVox{});

        struct Tmp { uint16_t az; int32_t sl; int32_t rho; };
        std::vector<Tmp> tmp;
        tmp.reserve(n);

        for (size_t i = 0; i < n; ++i) {
            int64_t px = X[i], py = Y[i], pz = Z[i];
            int64_t wx = (int64_t)(((__int128)R_q20[0] * px + (__int128)R_q20[1] * py + (__int128)R_q20[2] * pz + (1 << 19)) >> 20) + T[0];
            int64_t wy = (int64_t)(((__int128)R_q20[3] * px + (__int128)R_q20[4] * py + (__int128)R_q20[5] * pz + (1 << 19)) >> 20) + T[1];
            int64_t wz = (int64_t)(((__int128)R_q20[6] * px + (__int128)R_q20[7] * py + (__int128)R_q20[8] * pz + (1 << 19)) >> 20) + T[2];
            int64_t rho = isqrt128((__int128)wx * wx + (__int128)wy * wy);
            if (rho <= 500 || rho > 2000000000LL) continue;
            uint16_t az = (uint16_t)(az_bin_4096(wx, wy) >> 1);
            int64_t sl64 = (int64_t)(((__int128)wz << 16) / rho);
            int32_t sl = (int32_t)clamp_i64(sl64, -2000000000LL, 2000000000LL);
            tmp.push_back({az, sl, (int32_t)rho});
            ++col_off[(size_t)az + 1];

            if (build_z) {
                int32_t cx = (int32_t)(wx >> 8);
                int32_t cy = (int32_t)(wy >> 8);
                ztab[zhash_key(cx, cy)] = {cx, cy, wx, wy, wz, 1u};
            }
        }
        for (int a = 1; a <= AZ_BINS; ++a) col_off[(size_t)a] += col_off[(size_t)a - 1];
        pts.resize(tmp.size());
        std::vector<uint32_t> cur(col_off.begin(), col_off.begin() + AZ_BINS);
        for (const auto& t : tmp) {
            pts[cur[t.az]++] = {t.sl, t.rho};
        }
        // Sort each azimuth column by elevation slope (tiny ~60-element columns)
        for (int a = 0; a < AZ_BINS; ++a) {
            uint32_t lo = col_off[(size_t)a], hi = col_off[(size_t)a + 1];
            if (hi > lo + 1) {
                std::sort(pts.begin() + lo, pts.begin() + hi,
                          [](const RayPt& u, const RayPt& v) { return u.sl_q16 < v.sl_q16; });
            }
        }
    }

    inline int64_t query_col(int az, int32_t sl_q16) const {
        uint32_t lo = col_off[(size_t)az], hi = col_off[(size_t)az + 1];
        if (lo == hi) return 0;
        // Binary search first entry with sl_q16 >= target
        uint32_t l = lo, r = hi;
        while (l < r) {
            uint32_t m = l + ((r - l) >> 1);
            if (pts[m].sl_q16 < sl_q16) l = m + 1;
            else r = m;
        }
        // Exact bracket interpolation across continuous warped 3D surface!
        if (l > lo && l < hi) {
            const RayPt& a = pts[l - 1];
            const RayPt& b = pts[l];
            int64_t dsl = (int64_t)b.sl_q16 - (int64_t)a.sl_q16;
            int64_t drho = (int64_t)b.rho - (int64_t)a.rho;
            if (dsl > 0 && dsl <= 2400 && std::abs(drho) <= 1800) {
                return (int64_t)a.rho + (int64_t)(((__int128)drho * (sl_q16 - a.sl_q16)) / dsl);
            }
        }
        int64_t best_d = 513;
        int64_t best_r = 0;
        if (l < hi) {
            int64_t d = std::abs((int64_t)pts[l].sl_q16 - (int64_t)sl_q16);
            if (d < best_d) { best_d = d; best_r = pts[l].rho; }
        }
        if (l > lo) {
            int64_t d = std::abs((int64_t)pts[l - 1].sl_q16 - (int64_t)sl_q16);
            if (d < best_d) { best_d = d; best_r = pts[l - 1].rho; }
        }
        return best_r;
    }

    inline int64_t query_ray_rho(int64_t sl_q16, uint32_t az4096) const {
        if (col_off.empty()) return 0;
        int32_t sl = (int32_t)clamp_i64(sl_q16, -2000000000LL, 2000000000LL);
        int az = (int)(az4096 >> 1) & (AZ_BINS - 1);
        int64_t r0 = query_col(az, sl);
        if (r0 > 0) return r0;
        int64_t rl = query_col((az - 1) & (AZ_BINS - 1), sl);
        int64_t rr = query_col((az + 1) & (AZ_BINS - 1), sl);
        if (rl > 0 && rr > 0) return (rl + rr) >> 1;
        return rl > 0 ? rl : rr;
    }

    inline int64_t query(int bkt, uint32_t az4096) const {
        return query_ray_rho((int64_t)(bkt - 128) << 9, az4096);
    }

    inline bool query_z(int64_t x, int64_t y, int64_t& z_out) const {
        if (ztab.empty()) return false;
        int32_t cx0 = (int32_t)(x >> 8), cy0 = (int32_t)(y >> 8);
        uint64_t best_d2 = (uint64_t)1 << 62;
        bool found = false;
        for (int ox = -1; ox <= 1; ++ox) {
            for (int oy = -1; oy <= 1; ++oy) {
                int32_t cx = cx0 + ox, cy = cy0 + oy;
                const ZVox& e = ztab[zhash_key(cx, cy)];
                if (!e.tag || e.cx != cx || e.cy != cy) continue;
                int64_t dx = e.x - x, dy = e.y - y;
                if (std::abs(dx) > 512 || std::abs(dy) > 512) continue;
                uint64_t d2 = (uint64_t)((__int128)dx * dx + (__int128)dy * dy);
                if (d2 < best_d2) { best_d2 = d2; z_out = e.z; found = true; }
            }
        }
        return found;
    }
};

struct GeomAux {
    const uint8_t* ret_num = nullptr;
    const uint8_t* num_ret = nullptr;
    const int64_t* gps_time = nullptr;
    const InterFrameGrid* inter_grid = nullptr;
    bool origin_lidar = false;
    bool fast_mode = false;
    int32_t cell_shift_x = 0;
    int32_t cell_shift_y = 0;
};

// Anisotropic rolling 2D spatial surface hash (bounded ~2.5 MB RAM).
struct SpatialSurfaceHash {
    static constexpr uint32_t SIZE = 1u << 16;
    static constexpr uint32_t MASK = SIZE - 1;
    struct Entry {
        int64_t x = 0, y = 0, z = 0;
        int64_t cx = 0, cy = 0;
        uint32_t tag = 0;
    };
    std::vector<Entry> tab;
    int sx = 8, sy = 8;

    SpatialSurfaceHash(int shift_x = 8, int shift_y = 8) : tab(SIZE), sx(shift_x), sy(shift_y) {}

    static inline uint32_t hash_cell(int64_t cx, int64_t cy) {
        uint64_t h = (uint64_t)cx * 0x9E3779B97F4A7C15ull ^ ((uint64_t)cy * 0xBF58476D1CE4E5B9ull);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        return (uint32_t)(h >> 32) & MASK;
    }

    inline void insert(int64_t x, int64_t y, int64_t z) {
        int64_t cx = x >> sx;
        int64_t cy = y >> sy;
        tab[hash_cell(cx, cy)] = {x, y, z, cx, cy, 1u};
    }

    struct QueryRes {
        int count = 0;
        int64_t nn_z = 0;
        int64_t idw_z = 0;
        int64_t plane_z = 0;
        bool has_plane = false;
    };

    QueryRes query(int64_t x, int64_t y) const {
        QueryRes res;
        int64_t cx0 = x >> sx;
        int64_t cy0 = y >> sy;
        int64_t max_rx = (int64_t)3 << sx;
        int64_t max_ry = (int64_t)3 << sy;
        // Scale normalization shift so anisotropic X/Y distances compare cleanly
        int norm_x = (sx > sy) ? (sx - sy) : 0;
        int norm_y = (sy > sx) ? (sy - sx) : 0;

        struct CandPt { int64_t dx, dy, z; uint64_t d2; };
        CandPt pts[9];
        int n = 0;
        for (int ox = -1; ox <= 1; ++ox) {
            for (int oy = -1; oy <= 1; ++oy) {
                int64_t cx = cx0 + ox;
                int64_t cy = cy0 + oy;
                const Entry& e = tab[hash_cell(cx, cy)];
                if (!e.tag || e.cx != cx || e.cy != cy) continue;
                int64_t dx = e.x - x;
                int64_t dy = e.y - y;
                if (std::abs(dx) > max_rx || std::abs(dy) > max_ry) continue;
                int64_t ndx = dx >> norm_x;
                int64_t ndy = dy >> norm_y;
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
            int k = std::min(n, 4);
            __int128 wsum = 0, zsum = 0;
            uint64_t ref = pts[k - 1].d2 + 1ull;
            for (int i = 0; i < k; ++i) {
                uint64_t w = (ref * 64ull) / (pts[i].d2 + 1ull) + 1ull;
                wsum += w;
                zsum += (__int128)w * pts[i].z;
            }
            res.idw_z = (int64_t)(zsum / wsum);
        }

        if (n >= 3) {
            int k = std::min(n, 5);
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
                    auto abs128 = [](__int128 v) { return v < 0 ? -v : v; };
                    if (abs128(wi) <= 2 * aD && abs128(wj) <= 2 * aD && abs128(wk) <= 2 * aD) {
                        __int128 num = wi * pts[bi].z + wj * pts[bj].z + wk * pts[bk].z;
                        int64_t pz = (int64_t)(num / D);
                        int64_t zmin = std::min({pts[bi].z, pts[bj].z, pts[bk].z});
                        int64_t zmax = std::max({pts[bi].z, pts[bj].z, pts[bk].z});
                        int64_t span = zmax - zmin;
                        res.plane_z = clamp_i64(pz, zmin - span, zmax + span);
                        res.has_plane = true;
                    }
                }
            }
        }
        return res;
    }
};

inline int32_t choose_axis_shift(const int64_t* A, size_t n) {
    if (n < 64) return 8;
    std::vector<int64_t> ds;
    size_t step = std::max<size_t>(1, n / 4096);
    ds.reserve(4096);
    for (size_t i = step; i < n; i += step) {
        int64_t d = std::abs(A[i] - A[i - 1]);
        if (d > 0) ds.push_back(d);
    }
    if (ds.empty()) return 4;
    std::nth_element(ds.begin(), ds.begin() + ds.size() / 2, ds.end());
    int64_t med = ds[ds.size() / 2];
    int s = 0;
    int64_t target = std::max<int64_t>(1, med); // 1x spacing preserves exact grid pixels on plane/simple1_4!
    while (s < 28 && ((int64_t)1 << s) < target) ++s;
    return s;
}

// Strict origin-LiDAR detector: checks BOTH origin-centered XY AND true laser-ring elevation stability
// (eliminates false positives on centered object scans like Stanford bunny!).
inline bool detect_origin_lidar(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
    if (n < 2000) return false;
    int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0];
    size_t step = std::max<size_t>(1, n / 4000);
    for (size_t i = 0; i < n; i += step) {
        if (X[i] < xmin) xmin = X[i];
        if (X[i] > xmax) xmax = X[i];
        if (Y[i] < ymin) ymin = Y[i];
        if (Y[i] > ymax) ymax = Y[i];
    }
    if (xmin >= 0 || xmax <= 0 || ymin >= 0 || ymax <= 0) return false;
    int64_t sx = xmax - xmin, sy = ymax - ymin;
    if (sx <= 0 || sy <= 0) return false;
    if (sx > sy * 8 || sy > sx * 8) return false; // incompatible axis units (like bun000!)

    // Check concentric angular sweep AND cone-ray Z consistency (z/rho stable across consecutive points)
    int mono = 0, tot_ang = 0;
    int cone_wins = 0, cone_tot = 0;
    int64_t prev_cross = 0;
    size_t lim = std::min<size_t>(n, 5000);
    for (size_t i = 2; i < lim; ++i) {
        __int128 c = (__int128)X[i - 1] * Y[i] - (__int128)Y[i - 1] * X[i];
        if (c != 0) {
            int s = c > 0 ? 1 : -1;
            if (prev_cross != 0) { if (s == prev_cross) ++mono; ++tot_ang; }
            prev_cross = s;
        }
        int64_t r0 = isqrt128((__int128)X[i - 1] * X[i - 1] + (__int128)Y[i - 1] * Y[i - 1]);
        int64_t r1 = isqrt128((__int128)X[i] * X[i] + (__int128)Y[i] * Y[i]);
        if (r0 > 500 && r1 > 500 && std::abs(r1 - r0) > 200) { // genuine depth step!
            int64_t z_cone = (int64_t)(((__int128)Z[i - 1] * r1) / r0);
            if (std::abs(Z[i] - z_cone) * 2 < std::abs(Z[i] - Z[i - 1])) ++cone_wins;
            ++cone_tot;
        }
    }
    if (tot_ang < 200 || (mono * 100 / tot_ang) < 80) return false;
    if (cone_tot < 20 || (cone_wins * 100 / cone_tot) < 60) return false;
    return true;
}

// Check if a recent window back-pointer (back in [1..15]) saves bits on this cloud
inline bool detect_needs_backptr(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
    if (n < 4000) return false;
    size_t lim = std::min<size_t>(n, 8192);
    int64_t net_gain_q8 = 0;
    int tot = 0;
    for (size_t i = 16; i < lim; i += 2) {
        // Compare against BEST of 1st-order and 2nd-order sequential prediction!
        int64_t c_d1 = bit_cost_q8(X[i] - X[i - 1]) + bit_cost_q8(Y[i] - Y[i - 1]) + bit_cost_q8(Z[i] - Z[i - 1]);
        int64_t c_d2 = bit_cost_q8(X[i] - (2 * X[i - 1] - X[i - 2]))
                     + bit_cost_q8(Y[i] - (2 * Y[i - 1] - Y[i - 2]))
                     + bit_cost_q8(Z[i] - (2 * Z[i - 1] - Z[i - 2]));
        int64_t c0 = std::min(c_d1, c_d2);
        int64_t best = c0;
        for (size_t b = 1; b < 16; ++b) {
            int64_t c = bit_cost_q8(X[i] - X[i - 1 - b]) + bit_cost_q8(Y[i] - Y[i - 1 - b]) + bit_cost_q8(Z[i] - Z[i - 1 - b]) + (4 << 8);
            if (c < best) best = c;
        }
        if (best < c0) net_gain_q8 += (c0 - best);
        ++tot;
    }
    return tot > 100 && net_gain_q8 > (int64_t)tot * 140; // require > 0.55 bpp real net savings over d1/d2
}

inline int64_t gcd64_abs(int64_t a, int64_t b) {
    uint64_t ua = a < 0 ? (uint64_t)(-(a + 1)) + 1ull : (uint64_t)a;
    uint64_t ub = b < 0 ? (uint64_t)(-(b + 1)) + 1ull : (uint64_t)b;
    while (ub) { uint64_t t = ua % ub; ua = ub; ub = t; }
    return (int64_t)ua;
}

inline int64_t axis_diff_gcd(const int64_t* A, size_t n) {
    if (n < 2) return 1;
    int64_t g = 0;
    for (size_t i = 1; i < n; ++i) {
        g = gcd64_abs(g, A[i] - A[i - 1]);
        if (g == 1) return 1;
    }
    return g > 1 ? g : 1;
}

class GeomRccdCodec {
public:
    static constexpr uint8_t MAGIC = 0xB5;

    static std::vector<uint8_t> encode(const int64_t* Xin, const int64_t* Yin, const int64_t* Zin,
                                       size_t n, const GeomAux& aux_in = {}) {
        GeomAux aux = aux_in;
        // Exact reversible per-axis difference GCD normalization (zero loss, fixes bun000 X=25*k!)
        int64_t gx = axis_diff_gcd(Xin, n);
        int64_t gy = axis_diff_gcd(Yin, n);
        int64_t gz = axis_diff_gcd(Zin, n);
        bool has_gcd = (n > 0) && (gx > 1 || gy > 1 || gz > 1);
        std::vector<int64_t> sX, sY, sZ;
        const int64_t *X = Xin, *Y = Yin, *Z = Zin;
        int64_t x0 = n ? Xin[0] : 0, y0 = n ? Yin[0] : 0, z0 = n ? Zin[0] : 0;
        if (has_gcd) {
            sX.resize(n); sY.resize(n); sZ.resize(n);
            for (size_t i = 0; i < n; ++i) {
                sX[i] = (Xin[i] - x0) / gx;
                sY[i] = (Yin[i] - y0) / gy;
                sZ[i] = (Zin[i] - z0) / gz;
            }
            X = sX.data(); Y = sY.data(); Z = sZ.data();
        }

        bool is_orig = aux.origin_lidar || detect_origin_lidar(X, Y, Z, n);
        bool use_bp = (!is_orig) && detect_needs_backptr(X, Y, Z, n);
        bool no_slope = (!is_orig) && detect_no_slope(X, Y, Z, n);

        // Candidate 1: unrotated (with auto backptr & no_slope)
        IntRot3 id_rot;
        auto best = encode_single(X, Y, Z, n, aux, is_orig, use_bp, no_slope, id_rot, has_gcd, x0, y0, z0, gx, gy, gz);

        // Candidate 2: if non-origin and principal axis is tilted off-axis > 2 deg, try exact 3-shear rotation
        if (!is_orig && !aux.fast_mode && n >= 256) {
            IntRot3 rot = estimate_principal_rot(X, Y, Z, n);
            if (rot.active) {
                std::vector<int64_t> rX(n), rY(n), rZ(n);
                for (size_t i = 0; i < n; ++i) {
                    int64_t x = X[i], y = Y[i], z = Z[i];
                    rot.fwd(x, y, z);
                    rX[i] = x; rY[i] = y; rZ[i] = z;
                }
                bool rot_no_slope = detect_no_slope(rX.data(), rY.data(), rZ.data(), n);
                auto cand = encode_single(rX.data(), rY.data(), rZ.data(), n, aux, false, use_bp, rot_no_slope, rot,
                                          has_gcd, x0, y0, z0, gx, gy, gz);
                if (cand.size() < best.size()) best = std::move(cand);
            }
        }
        return best;
    }

    static bool detect_no_slope(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
        if (n < 64) return false;
        size_t lim = std::min(n, (size_t)4096);
        int64_t c1x = 0, c2x = 0, c1y = 0, c2y = 0, c1z = 0, c2z = 0;
        for (size_t i = 2; i < lim; ++i) {
            int64_t dx1 = X[i] - X[i - 1], dy1 = Y[i] - Y[i - 1], dz1 = Z[i] - Z[i - 1];
            int64_t dx0 = X[i - 1] - X[i - 2], dy0 = Y[i - 1] - Y[i - 2], dz0 = Z[i - 1] - Z[i - 2];
            c1x += bit_cost_q8(dx1); c2x += bit_cost_q8(dx1 - dx0);
            c1y += bit_cost_q8(dy1); c2y += bit_cost_q8(dy1 - dy0);
            c1z += bit_cost_q8(dz1); c2z += bit_cost_q8(dz1 - dz0);
        }
        // Only activate zero-slope when ALL 3 axes prefer 1st-diff over 2nd-diff (e.g. vegetation, extra; never bun000!)
        return (c1x * 100 < c2x * 96) && (c1y * 100 < c2y * 96) && (c1z * 100 < c2z * 96);
    }

    static bool decode(const uint8_t* data, size_t len, size_t n,
                       std::vector<int64_t>& X, std::vector<int64_t>& Y, std::vector<int64_t>& Z,
                       const GeomAux& aux_in = {}) {
        RangeDec dec(data, len);
        if ((uint8_t)dec.dec_raw(8) != MAGIC) return false;
        uint8_t flags = (uint8_t)dec.dec_raw(8);
        bool is_orig   = (flags & 1u) != 0;
        bool use_bp    = (flags & 2u) != 0;
        bool has_rot   = (flags & 4u) != 0;
        bool has_gcd   = (flags & 8u) != 0;
        bool no_slope  = (flags & 16u) != 0;
        bool fast_mode = (flags & 32u) != 0;

        GeomAux aux = aux_in;
        aux.fast_mode = fast_mode;
        aux.cell_shift_x = (int32_t)dec.dec_raw(8);
        aux.cell_shift_y = (int32_t)dec.dec_raw(8);

        int64_t x0 = 0, y0 = 0, z0 = 0, gx = 1, gy = 1, gz = 1;
        if (has_gcd) {
            x0 = (int64_t)dec.dec_raw(64); y0 = (int64_t)dec.dec_raw(64); z0 = (int64_t)dec.dec_raw(64);
            gx = (int64_t)dec.dec_raw(64); gy = (int64_t)dec.dec_raw(64); gz = (int64_t)dec.dec_raw(64);
        }

        IntRot3 rot;
        if (has_rot) {
            rot.active = true;
            for (int k = 0; k < 3; ++k) {
                rot.t2[k] = (int32_t)dec.dec_raw(32);
                rot.sn[k] = (int32_t)dec.dec_raw(32);
            }
        }

        X.assign(n, 0); Y.assign(n, 0); Z.assign(n, 0);
        if (fast_mode) process<RangeDec, false, true>(dec, nullptr, nullptr, nullptr, X, Y, Z, n, aux, is_orig, use_bp, no_slope);
        else           process<RangeDec, false, false>(dec, nullptr, nullptr, nullptr, X, Y, Z, n, aux, is_orig, use_bp, no_slope);

        if (rot.active) {
            for (size_t i = 0; i < n; ++i) rot.inv(X[i], Y[i], Z[i]);
        }
        if (has_gcd) {
            for (size_t i = 0; i < n; ++i) {
                X[i] = x0 + X[i] * gx;
                Y[i] = y0 + Y[i] * gy;
                Z[i] = z0 + Z[i] * gz;
            }
        }
        return true;
    }

private:
    static std::vector<uint8_t> encode_single(const int64_t* X, const int64_t* Y, const int64_t* Z,
                                              size_t n, GeomAux aux, bool is_orig, bool use_bp, bool no_slope,
                                              const IntRot3& rot, bool has_gcd,
                                              int64_t x0, int64_t y0, int64_t z0,
                                              int64_t gx, int64_t gy, int64_t gz) {
        if (aux.cell_shift_x <= 0) aux.cell_shift_x = choose_axis_shift(X, n);
        if (aux.cell_shift_y <= 0) aux.cell_shift_y = choose_axis_shift(Y, n);

        RangeEnc enc;
        uint8_t flags = (is_orig ? 1u : 0u) | (use_bp ? 2u : 0u) | (rot.active ? 4u : 0u)
                      | (has_gcd ? 8u : 0u) | (no_slope ? 16u : 0u) | (aux.fast_mode ? 32u : 0u);
        enc.enc_raw(MAGIC, 8);
        enc.enc_raw(flags, 8);
        enc.enc_raw((uint64_t)(aux.cell_shift_x & 0xFF), 8);
        enc.enc_raw((uint64_t)(aux.cell_shift_y & 0xFF), 8);
        if (has_gcd) {
            enc.enc_raw((uint64_t)x0, 64); enc.enc_raw((uint64_t)y0, 64); enc.enc_raw((uint64_t)z0, 64);
            enc.enc_raw((uint64_t)gx, 64); enc.enc_raw((uint64_t)gy, 64); enc.enc_raw((uint64_t)gz, 64);
        }
        if (rot.active) {
            for (int k = 0; k < 3; ++k) {
                enc.enc_raw((uint32_t)rot.t2[k], 32);
                enc.enc_raw((uint32_t)rot.sn[k], 32);
            }
        }
        std::vector<int64_t> dummy;
        if (aux.fast_mode) process<RangeEnc, true, true>(enc, X, Y, Z, dummy, dummy, dummy, n, aux, is_orig, use_bp, no_slope);
        else               process<RangeEnc, true, false>(enc, X, Y, Z, dummy, dummy, dummy, n, aux, is_orig, use_bp, no_slope);
        return enc.finish();
    }

    template <typename Coder, bool IS_ENC, bool FAST = false>
    static void process(Coder& rc,
                        const int64_t* Xin, const int64_t* Yin, const int64_t* Zin,
                        std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout,
                        size_t n, const GeomAux& aux, bool is_orig, bool use_bp, bool no_slope) {
        if (n == 0) return;

        // Size-adaptive context width & k-tree (known to both sides via n, zero side info!)
        const bool tiny = (n < 3000);
        const int cw = tiny ? 4 : 16;
        using ResCod = typename std::conditional<FAST, FastResidualCoder, FactoredResidualCoder>::type;
        auto make_cod = [&]() {
            if constexpr (FAST) return FastResidualCoder(cw, cw, 16, cw);
            else                return FactoredResidualCoder(cw, cw, 16, cw, tiny);
        };
        ResCod codX = make_cod();
        ResCod codY = make_cod();
        ResCod codZ = make_cod();

        // Compact back-pointer coder (prev_bp context -> 1-bit is_zero + 4-bit tree for [1..15])
        std::array<BitEst, 16> bp_nz{};
        std::array<std::array<BitEst, 16>, 16> bp_tree{};
        int prev_bp = 0;

        SpatialSurfaceHash dsm_fine(aux.cell_shift_x, aux.cell_shift_y);
        SpatialSurfaceHash dsm_coarse(aux.cell_shift_x + 2, aux.cell_shift_y + 2);
        SpatialSurfaceHash dtm_fine(aux.cell_shift_x, aux.cell_shift_y);

        static constexpr int WIN = 32;
        int64_t wx[WIN]{}, wy[WIN]{}, wz[WIN]{};
        int w_len = 0, w_head = 0;

        int64_t px = 0, py = 0, pz = 0;
        int64_t dx_h[3]{0, 0, 0}, dy_h[3]{0, 0, 0}, dz_h[3]{0, 0, 0};
        uint64_t prim_cnt = 0;

        int64_t ema_x[7] = {1050, 1020, 950, 1020, 1050, 1050, 1050};
        int64_t ema_y[7] = {1050, 1020, 950, 1050, 1050, 1050, 1050};
        int64_t ema_z[3][7];
        for (int r = 0; r < 3; ++r) {
            for (int e = 0; e < 7; ++e) ema_z[r][e] = 1050;
            ema_z[r][1] = 950;
        }
        const int ema_sh = 4;
        const int ema_m  = 15;

        // Causal exponentially-decayed local scanline tangent RLS: dy ~ (s_xy / s_xx) * dx
        // Pure __int128 fixed-point, adapts continuously to rotating/oscillating sweeps!
        __int128 rls_sxx = 0, rls_sxy = 0, rls_sxz = 0, rls_syy = 0, rls_syz = 0;

        // Multi-return exact causal ray tracker
        int64_t ray_ux = 0, ray_uy = 0, ray_uz = 0;
        int64_t last_cont_z = 0, cont_dz_ema = 0;
        bool has_ray = false;

        // Origin-LiDAR (KITTI / TLS): 256 ring cones + 4096-bin previous-ring azimuth buffer!
        struct RingCone { int64_t slope_q16 = 0; int64_t off_z = 0; uint32_t cnt = 0; };
        std::array<RingCone, 256> ring_cones{};
        struct PrevRingPt { int64_t rho = 0, z = 0; uint8_t valid = 0; };
        std::vector<PrevRingPt> prev_ring(is_orig ? 4096 : 1);
        int cur_ring_bucket = 128;
        int64_t cos_dp = (1 << 20), sin_dp = 0;
        int64_t prev_rho = 0, drho_h[3]{0, 0, 0};

        int lx = 0, ly = 0, lz = 0;
        int sx_h = 0, sy_h = 0, sz_h = 0;
        int64_t prev_dx_nz = 0, prev_dy_nz = 0;
        int64_t prev_gps = 0, gps_step_ema = 0;

        auto get_pt = [&](size_t i, int64_t& x, int64_t& y, int64_t& z) {
            if constexpr (IS_ENC) { x = Xin[i]; y = Yin[i]; z = Zin[i]; }
        };
        auto set_pt = [&](size_t i, int64_t x, int64_t y, int64_t z) {
            if constexpr (!IS_ENC) { Xout[i] = x; Yout[i] = y; Zout[i] = z; }
        };

        for (size_t i = 0; i < n; ++i) {
            int64_t x = 0, y = 0, z = 0;
            get_pt(i, x, y, z);

            int rtype = 0;
            bool is_cont = false;
            if (aux.ret_num && aux.num_ret) {
                uint8_t rn = aux.ret_num[i], nr = aux.num_ret[i];
                if (nr <= 1) rtype = 0;
                else if (rn <= 1) rtype = 1;
                else if (rn >= nr) rtype = 3;
                else rtype = 2;
                if (rn > 1 && i > 0) {
                    bool same_t = (!aux.gps_time) || (aux.gps_time[i] == aux.gps_time[i - 1]);
                    if (same_t) is_cont = true;
                }
            }

            int gps_cat = 0;
            if (aux.gps_time && i > 0) {
                int64_t dt = aux.gps_time[i] - prev_gps;
                int64_t adt = dt < 0 ? -dt : dt;
                if (adt == 0) gps_cat = 1;
                else if (gps_step_ema > 0 && adt > gps_step_ema * 8) gps_cat = 3;
                else if (gps_step_ema > 0 && adt > gps_step_ema * 2) gps_cat = 2;
                if (adt > 0) {
                    if (gps_step_ema == 0) gps_step_ema = adt;
                    else if (adt < gps_step_ema * 4) gps_step_ema = (gps_step_ema * 15 + adt) >> 4;
                }
                prev_gps = aux.gps_time[i];
            } else if (aux.gps_time) {
                prev_gps = aux.gps_time[i];
            }

            if (i == 0) {
                int64_t ex = codX.template code_residual<Coder, IS_ENC>(rc, x, 0, 0, 0, 0);
                int64_t ey = codY.template code_residual<Coder, IS_ENC>(rc, y, 0, 0, 0, 0);
                int64_t ez = codZ.template code_residual<Coder, IS_ENC>(rc, z, 0, 0, 0, 0);
                if constexpr (!IS_ENC) { x = ex; y = ey; z = ez; }
                set_pt(0, x, y, z);
                px = x; py = y; pz = z;
                wx[0] = x; wy[0] = y; wz[0] = z; w_len = 1; w_head = 1;
                dsm_fine.insert(x, y, z); dsm_coarse.insert(x, y, z); dtm_fine.insert(x, y, z);
                if (is_orig) prev_rho = isqrt128((__int128)x * x + (__int128)y * y);
                continue;
            }

            // =================================================================
            // PATH 1: MULTI-RETURN CONTINUATION POINT (EXACT RAY-COUPLED RCCD)
            // =================================================================
            if (is_cont) {
                int64_t x_prev_pt = IS_ENC ? Xin[i - 1] : Xout[i - 1];
                int64_t y_prev_pt = IS_ENC ? Yin[i - 1] : Yout[i - 1];
                int64_t z_prev_pt = IS_ENC ? Zin[i - 1] : Zout[i - 1];

                int64_t pred_z = z_prev_pt + cont_dz_ema;
                int z_has_dtm = 0;
                if (rtype == 3) {
                    auto qdtm = dtm_fine.query(x_prev_pt, y_prev_pt);
                    if (qdtm.count > 0) {
                        pred_z = qdtm.has_plane ? qdtm.plane_z : qdtm.idw_z;
                        z_has_dtm = 1;
                    }
                } else if (last_cont_z != 0 && std::abs(last_cont_z - z_prev_pt) < 50000) {
                    pred_z = (z_prev_pt + last_cont_z) >> 1;
                }

                int c0_z = std::min(15, lz);
                int c1_z = (sz_h & 15);
                int c2_z = 8 + (rtype & 3) * 2 + z_has_dtm;
                int c3_z = std::min(15, ilog2_abs(cont_dz_ema));
                int64_t ez = codZ.template code_residual<Coder, IS_ENC>(rc, z - pred_z, c0_z, c1_z, c2_z, c3_z);
                if constexpr (!IS_ENC) z = pred_z + ez;

                int64_t dz_ray = z - z_prev_pt;
                int64_t pred_x = x_prev_pt, pred_y = y_prev_pt;
                if (has_ray && ray_uz != 0) {
                    pred_x = x_prev_pt + (int64_t)(((__int128)dz_ray * ray_ux) / ray_uz);
                    pred_y = y_prev_pt + (int64_t)(((__int128)dz_ray * ray_uy) / ray_uz);
                }

                int dz_b = ilog2_abs(dz_ray);
                int c0_x = std::min(15, dz_b);
                int c1_x = (sx_h & 15);
                int c2_x = 12 + (rtype & 3);
                int c3_x = std::min(15, lx);
                int64_t ex = codX.template code_residual<Coder, IS_ENC>(rc, x - pred_x, c0_x, c1_x, c2_x, c3_x);
                if constexpr (!IS_ENC) x = pred_x + ex;

                int ex_b = ilog2_abs(ex);
                int c0_y = std::min(15, ex_b);
                int c1_y = (sy_h & 15);
                int c2_y = 12 + (rtype & 3);
                int c3_y = std::min(15, dz_b);
                int64_t ey = codY.template code_residual<Coder, IS_ENC>(rc, y - pred_y, c0_y, c1_y, c2_y, c3_y);
                if constexpr (!IS_ENC) y = pred_y + ey;

                set_pt(i, x, y, z);

                int64_t rdx = x - x_prev_pt, rdy = y - y_prev_pt, rdz = z - z_prev_pt;
                if (std::abs(rdz) >= 50 && std::abs(rdx) < 200000 && std::abs(rdy) < 200000) {
                    int64_t nux = (int64_t)(((__int128)rdx << 16) / rdz);
                    int64_t nuy = (int64_t)(((__int128)rdy << 16) / rdz);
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

            // =================================================================
            // PATH 2: ORIGIN-CENTERED LIDAR (KITTI / TLS) — EXACT RAY-CONE +
            // PREVIOUS-RING 2D AZIMUTH BUFFER
            // =================================================================
            if (is_orig) {
                int64_t rx = (int64_t)(((__int128)px * cos_dp - (__int128)py * sin_dp) >> 20);
                int64_t ry = (int64_t)(((__int128)px * sin_dp + (__int128)py * cos_dp) >> 20);
                int64_t d_rho = (prim_cnt >= 3) ? med3_i64(drho_h[0], drho_h[1], drho_h[2]) : 0;

                // Query previous-ring & inter-frame 3D elevation-interpolated ray-surface at predicted azimuth!
                uint32_t pred_az = az_bin_4096(rx, ry);
                const PrevRingPt& pr_pt = prev_ring[pred_az];
                const RingCone& rc_pred = ring_cones[(size_t)cur_ring_bucket];
                int64_t cur_sl_q16 = (rc_pred.cnt >= 2) ? rc_pred.slope_q16
                                   : ((prev_rho > 100) ? (int64_t)(((__int128)pz << 16) / prev_rho) : 0);
                int64_t irho = aux.inter_grid ? aux.inter_grid->query_ray_rho(cur_sl_q16, pred_az) : 0;
                int64_t sx_rot = rx, sy_rot = ry;
                int64_t sx_pring = rx, sy_pring = ry;
                int64_t sx_inter = rx, sy_inter = ry;
                if (prev_rho > 100) {
                    if (std::abs(d_rho) < prev_rho) {
                        int64_t nr = prev_rho + (d_rho >> 1);
                        sx_rot = (int64_t)(((__int128)rx * nr) / prev_rho);
                        sy_rot = (int64_t)(((__int128)ry * nr) / prev_rho);
                    }
                    if (pr_pt.valid && pr_pt.rho > 100) {
                        sx_pring = (int64_t)(((__int128)rx * pr_pt.rho) / prev_rho);
                        sy_pring = (int64_t)(((__int128)ry * pr_pt.rho) / prev_rho);
                    }
                    if (irho > 100) {
                        sx_inter = (int64_t)(((__int128)rx * irho) / prev_rho);
                        sy_inter = (int64_t)(((__int128)ry * irho) / prev_rho);
                    }
                }

                int64_t mx = (prim_cnt >= 3) ? med3_i64(dx_h[0], dx_h[1], dx_h[2]) : (prim_cnt ? dx_h[(prim_cnt - 1) % 3] : 0);
                int64_t my = (prim_cnt >= 3) ? med3_i64(dy_h[0], dy_h[1], dy_h[2]) : (prim_cnt ? dy_h[(prim_cnt - 1) % 3] : 0);
                int64_t mz = (prim_cnt >= 3) ? med3_i64(dz_h[0], dz_h[1], dz_h[2]) : (prim_cnt ? dz_h[(prim_cnt - 1) % 3] : 0);

                bool lead_x = (std::abs(rx) >= std::abs(ry));
                int64_t pred0_c[7];
                if (lead_x) {
                    pred0_c[0] = px + mx; pred0_c[1] = px + (mx >> 1); pred0_c[2] = px;
                    pred0_c[3] = sx_rot; pred0_c[4] = sx_pring; pred0_c[5] = rx; pred0_c[6] = sx_inter;
                } else {
                    pred0_c[0] = py + my; pred0_c[1] = py + (my >> 1); pred0_c[2] = py;
                    pred0_c[3] = sy_rot; pred0_c[4] = sy_pring; pred0_c[5] = ry; pred0_c[6] = sy_inter;
                }
                bool has_inter = (irho > 100 && prev_rho > 100);
                // Clean unified EMA (zero fragmentation!) — inter expert competes on merit; jump-edge triggers inter directly!
                int best0 = 0;
                int nexp0 = has_inter ? 7 : 6;
                for (int e = 1; e < nexp0; ++e) {
                    if (e == 4 && !pr_pt.valid) continue;
                    if (ema_x[e] < ema_x[best0]) best0 = e;
                }
                int64_t p0 = pred0_c[best0];

                int64_t v0_in = lead_x ? x : y;
                int c0_0 = std::min(15, lx);
                int c1_0 = (sx_h & 15);
                int c2_0 = (lead_x ? 0 : 8) | best0;
                int c3_0 = std::min(15, ilog2_abs(pred0_c[0] - pred0_c[3]));
                int64_t e0 = codX.template code_residual<Coder, IS_ENC>(rc, v0_in - p0, c0_0, c1_0, c2_0, c3_0);
                int64_t v0 = IS_ENC ? v0_in : (p0 + e0);
                if (lead_x) x = v0; else y = v0;

                for (int e = 0; e < nexp0; ++e) {
                    if (e == 4 && !pr_pt.valid) continue;
                    ema_x[e] = (ema_x[e] * ema_m + bit_cost_q8(v0 - pred0_c[e])) >> ema_sh;
                }

                // Second horizontal axis v1: Ray-collinear prediction GIVEN decoded v0!
                int64_t pred1_ray = lead_x
                    ? ((std::abs(rx) > 10) ? (int64_t)(((__int128)v0 * ry) / rx) : py)
                    : ((std::abs(ry) > 10) ? (int64_t)(((__int128)v0 * rx) / ry) : px);
                int64_t dv0 = v0 - (lead_x ? px : py);
                int64_t pred1_dir = lead_x
                    ? ((std::abs(prev_dx_nz) > 4) ? (py + (int64_t)(((__int128)dv0 * prev_dy_nz) / prev_dx_nz)) : (py + my))
                    : ((std::abs(prev_dy_nz) > 4) ? (px + (int64_t)(((__int128)dv0 * prev_dx_nz) / prev_dy_nz)) : (px + mx));
                int64_t pred1_c[4];
                if (lead_x) {
                    pred1_c[0] = py + my; pred1_c[1] = sy_rot; pred1_c[2] = pred1_dir; pred1_c[3] = pred1_ray;
                } else {
                    pred1_c[0] = px + mx; pred1_c[1] = sx_rot; pred1_c[2] = pred1_dir; pred1_c[3] = pred1_ray;
                }
                int e0_b = ilog2_abs(e0);
                int best1 = 3;
                if (e0_b <= 8) {
                    best1 = 0;
                    for (int e = 1; e < 4; ++e) if (ema_y[e] < ema_y[best1]) best1 = e;
                } else {
                    best1 = (ema_y[3] <= ema_y[2] + 512) ? 3 : 2;
                }
                int64_t p1 = pred1_c[best1];
                int64_t v1_in = lead_x ? y : x;
                int c0_1 = std::min(15, e0_b);
                int c1_1 = (sy_h & 15);
                int c2_1 = (e0_b > 8 ? 8 : 0) | best1;
                int c3_1 = std::min(15, ilog2_abs(pred1_ray - pred1_c[0]));
                int64_t e1 = codY.template code_residual<Coder, IS_ENC>(rc, v1_in - p1, c0_1, c1_1, c2_1, c3_1);
                int64_t v1 = IS_ENC ? v1_in : (p1 + e1);
                if (lead_x) y = v1; else x = v1;

                for (int e = 0; e < 4; ++e) {
                    ema_y[e] = (ema_y[e] * ema_m + bit_cost_q8(v1 - pred1_c[e])) >> ema_sh;
                }

                // Third axis Z: EXACT rho = isqrt(x^2 + y^2) is NOW KNOWN!
                int64_t rho = isqrt128((__int128)x * x + (__int128)y * y);
                const RingCone& rc_cur = ring_cones[(size_t)cur_ring_bucket];
                int64_t pred_z_cone = (rc_cur.cnt >= 2 && rho > 0)
                    ? (int64_t)((((__int128)rc_cur.slope_q16 * rho) >> 16) + rc_cur.off_z)
                    : pz;
                auto qz = dsm_fine.query(x, y);
                int64_t pred_z_hash = (qz.count > 0) ? (qz.has_plane ? qz.plane_z : qz.idw_z) : pz;
                int64_t pred_z_inter = pz;
                bool has_z_inter = aux.inter_grid && aux.inter_grid->query_z(x, y, pred_z_inter);

                int zreg = (e0_b > 8) ? 2 : (qz.count > 0 ? 1 : 0);
                int64_t pz_c[5] = {pz + mz, pz, pred_z_cone, pred_z_hash, pred_z_inter};
                int best_z = 2;
                int nexp_z = has_z_inter ? 5 : 4;
                if (e0_b <= 8) {
                    best_z = 0;
                    for (int e = 1; e < nexp_z; ++e) {
                        if (e == 3 && qz.count == 0) continue;
                        if (ema_z[zreg][e] < ema_z[zreg][best_z]) best_z = e;
                    }
                } else if (rc_cur.cnt < 2) {
                    best_z = has_z_inter ? 4 : (qz.count > 0 ? 3 : 1);
                }
                int64_t pred_z = pz_c[best_z];
                int e1_b = ilog2_abs(e1);
                int c0_z = std::min(15, (e0_b + e1_b) >> 1);
                int c1_z = (sz_h & 15);
                int c2_z = (e0_b > 8 ? 8 : 0) | best_z;
                int c3_z = std::min(15, lz);
                int64_t ez = codZ.template code_residual<Coder, IS_ENC>(rc, z - pred_z, c0_z, c1_z, c2_z, c3_z);
                if constexpr (!IS_ENC) z = pred_z + ez;

                set_pt(i, x, y, z);

                for (int e = 0; e < nexp_z; ++e) {
                    if (e == 3 && qz.count == 0) continue;
                    ema_z[zreg][e] = (ema_z[zreg][e] * ema_m + bit_cost_q8(z - pz_c[e])) >> ema_sh;
                }

                if (rho > 500) {
                    uint32_t az = az_bin_4096(x, y);
                    prev_ring[az] = {rho, z, 1u};
                    int64_t sl = (int64_t)(((__int128)z << 16) / rho);
                    int bkt = (int)clamp_i64((sl >> 9) + 128, 0, 255);
                    cur_ring_bucket = bkt;
                    RingCone& rc_b = ring_cones[(size_t)bkt];
                    if (rc_b.cnt == 0) {
                        rc_b.slope_q16 = sl; rc_b.off_z = 0; rc_b.cnt = 1;
                    } else {
                        int64_t zhat = (int64_t)(((__int128)rc_b.slope_q16 * rho) >> 16) + rc_b.off_z;
                        int64_t err = z - zhat;
                        if (std::abs(err) < 2000) {
                            int64_t dsl = (int64_t)(((__int128)err << 14) / rho);
                            rc_b.slope_q16 += clamp_i64(dsl, -512, 512);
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
                            int64_t c_new = (int64_t)((dot << 20) / den);
                            int64_t s_new = (int64_t)((crs << 20) / den);
                            if (c_new > (1 << 19) && std::abs(s_new) < (1 << 16)) {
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
                if (ddx != 0 && ddy != 0 && std::abs(ddx) < 100000 && std::abs(ddy) < 100000) {
                    prev_dx_nz = ddx; prev_dy_nz = ddy;
                }
                px = x; py = y; pz = z; ++prim_cnt;
                dsm_fine.insert(x, y, z);
                lx = e0_b; ly = e1_b; lz = ilog2_abs(ez);
                sx_h = ((sx_h << 1) | (e0 < 0 ? 1 : 0)) & 15;
                sy_h = ((sy_h << 1) | (e1 < 0 ? 1 : 0)) & 15;
                sz_h = ((sz_h << 1) | (ez < 0 ? 1 : 0)) & 15;
                continue;
            }

            // =================================================================
            // PATH 3: GENERAL / ALS / OBJECT SCAN — RATE-OPTIMAL ANCHOR +
            // ONLINE MULTI-EXPERT + DUAL-LAYER DSM/DTM 2D SURFACE HASH
            // =================================================================
            int64_t mx = (prim_cnt >= 3) ? med3_i64(dx_h[0], dx_h[1], dx_h[2]) : (prim_cnt ? dx_h[(prim_cnt - 1) % 3] : 0);
            int64_t my = (prim_cnt >= 3) ? med3_i64(dy_h[0], dy_h[1], dy_h[2]) : (prim_cnt ? dy_h[(prim_cnt - 1) % 3] : 0);
            int64_t mz = (prim_cnt >= 3) ? med3_i64(dz_h[0], dz_h[1], dz_h[2]) : (prim_cnt ? dz_h[(prim_cnt - 1) % 3] : 0);

            int bp = 0;
            int64_t ax = px, ay = py, az_pt = pz;
            if (use_bp && w_len > 1) {
                int max_b = std::min(15, w_len - 1);
                if constexpr (IS_ENC) {
                    // Rate-optimal anchor selection: only switch away from back=0 if residual bits drop by > 3!
                    int64_t d0 = std::abs(x - px) + std::abs(y - py) + std::abs(z - pz);
                    int best_cost = ilog2_abs(std::abs(x - px)) + ilog2_abs(std::abs(y - py)) + ilog2_abs(std::abs(z - pz));
                    int best_b = 0;
                    for (int b = 1; b <= max_b; ++b) {
                        int idx = (w_head - 1 - b + WIN) & (WIN - 1);
                        int c = ilog2_abs(std::abs(x - wx[idx])) + ilog2_abs(std::abs(y - wy[idx])) + ilog2_abs(std::abs(z - wz[idx])) + 3;
                        if (c < best_cost) { best_cost = c; best_b = b; }
                    }
                    bp = best_b;
                    (void)d0;
                }
                // Code bp: 1-bit nz + 4-bit binary tree when nz == 1
                int is_nz = (bp > 0) ? 1 : 0;
                BitEst& bnz = bp_nz[(size_t)(prev_bp & 15)];
                if constexpr (IS_ENC) rc.enc_bit(bnz.prob12(), is_nz);
                else is_nz = rc.dec_bit(bnz.prob12());
                bnz.update(is_nz, 7);
                if (is_nz) {
                    auto& tr = bp_tree[(size_t)(prev_bp & 15)];
                    int node = 1;
                    int val = IS_ENC ? bp : 0;
                    for (int sh = 3; sh >= 0; --sh) {
                        int bit = IS_ENC ? ((val >> sh) & 1) : 0;
                        if constexpr (IS_ENC) rc.enc_bit(tr[(size_t)node].prob12(), bit);
                        else { bit = rc.dec_bit(tr[(size_t)node].prob12()); val = (val << 1) | bit; }
                        tr[(size_t)node].update(bit, 7);
                        node = (node << 1) | bit;
                    }
                    if constexpr (!IS_ENC) bp = std::min(val, max_b);
                } else {
                    bp = 0;
                }
                prev_bp = bp;
                if (bp > 0) {
                    int idx = (w_head - 1 - bp + WIN) & (WIN - 1);
                    ax = wx[idx]; ay = wy[idx]; az_pt = wz[idx];
                }
            }

            int64_t pred_x_c[4] = {ax + mx, ax + (mx >> 1), ax, ax + (mx >> 2)};
            int best_x = (bp > 0 || no_slope) ? 2 : 0;
            if (bp == 0 && !no_slope) {
                for (int e = 1; e < 4; ++e) if (ema_x[e] < ema_x[best_x]) best_x = e;
            }
            int64_t pred_x = pred_x_c[best_x];

            int c0_x = std::min(15, lx);
            int c1_x = (sx_h & 15);
            int c2_x = (rtype & 3) * 4 + (gps_cat & 3);
            int c3_x = std::min(15, ly);
            int64_t ex = codX.template code_residual<Coder, IS_ENC>(rc, x - pred_x, c0_x, c1_x, c2_x, c3_x);
            if constexpr (!IS_ENC) x = pred_x + ex;

            if (bp == 0 && !no_slope) {
                for (int e = 0; e < 4; ++e) {
                    ema_x[e] = (ema_x[e] * ema_m + bit_cost_q8(x - pred_x_c[e])) >> ema_sh;
                }
            }

            // Now X[i] IS KNOWN!
            int nn_idx = -1;
            int64_t best_xd = (1LL << 60);
            for (int j = 0; j < w_len; ++j) {
                int64_t d = std::abs(wx[j] - x);
                if (d < best_xd) { best_xd = d; nn_idx = j; }
            }
            int64_t dx_cur = x - ax;
            int64_t pred_y_rls = (rls_sxx > 64)
                ? (ay + (int64_t)(((__int128)dx_cur * rls_sxy) / rls_sxx))
                : (ay + my);
            int64_t pred_y_dir = (std::abs(prev_dx_nz) > 4)
                ? (ay + (int64_t)(((__int128)dx_cur * prev_dy_nz) / prev_dx_nz))
                : (ay + my);
            int64_t pred_y_nn = (nn_idx >= 0) ? wy[nn_idx] : ay;

            int64_t pred_y_c[7] = {ay + my, ay + (my >> 1), ay, pred_y_nn, pred_y_nn + (my >> 1), pred_y_dir, pred_y_rls};
            int best_y = (bp > 0 || no_slope) ? 2 : 0;
            if (bp == 0 && !no_slope) {
                for (int e = 1; e < 7; ++e) if (ema_y[e] < ema_y[best_y]) best_y = e;
            }
            int64_t pred_y = pred_y_c[best_y];

            int ex_b = ilog2_abs(ex);
            int c0_y = std::min(15, ex_b);
            int c1_y = (sy_h & 15);
            int c2_y = (rtype & 3) * 4 + (gps_cat & 3);
            int c3_y = std::min(15, ly);
            int64_t ey = codY.template code_residual<Coder, IS_ENC>(rc, y - pred_y, c0_y, c1_y, c2_y, c3_y);
            if constexpr (!IS_ENC) y = pred_y + ey;

            if (bp == 0 && !no_slope) {
                for (int e = 0; e < 7; ++e) {
                    ema_y[e] = (ema_y[e] * ema_m + bit_cost_q8(y - pred_y_c[e])) >> ema_sh;
                }
            }

            // Now BOTH X[i] and Y[i] ARE EXACTLY KNOWN!
            int nn2_idx = -1;
            unsigned __int128 best_d2 = ~((unsigned __int128)0);
            int norm_x = (aux.cell_shift_x > aux.cell_shift_y) ? (aux.cell_shift_x - aux.cell_shift_y) : 0;
            int norm_y = (aux.cell_shift_y > aux.cell_shift_x) ? (aux.cell_shift_y - aux.cell_shift_x) : 0;
            for (int j = 0; j < w_len; ++j) {
                int64_t ux = (wx[j] - x) >> norm_x, uy = (wy[j] - y) >> norm_y;
                unsigned __int128 d2 = (unsigned __int128)((__int128)ux * ux + (__int128)uy * uy);
                if (d2 < best_d2) { best_d2 = d2; nn2_idx = j; }
            }
            int64_t pred_z_wnn = (nn2_idx >= 0) ? wz[nn2_idx] : az_pt;

            int64_t dy_cur = y - ay;
            int64_t pred_z_rls = az_pt;
            {
                // Exact pure-integer 2-variable causal planar RLS: dz ~ a*dx + b*dy (Cramer's rule in __int128!)
                // Automatically falls back to 1-variable dominant-axis RLS when collinear (e.g. bun000 dx=const).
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
                    // Scale down if needed so num*d fits cleanly in __int128
                    auto abs128 = [](__int128 v) { return v < 0 ? -v : v; };
                    while (abs128(num_a) > ((__int128)1 << 80) || abs128(num_b) > ((__int128)1 << 80)) {
                        num_a >>= 4; num_b >>= 4; det >>= 4;
                    }
                    if (det > 0) {
                        __int128 dz_p = (num_a * (__int128)dx_cur + num_b * (__int128)dy_cur) / det;
                        pred_z_rls = az_pt + clamp_i64((int64_t)dz_p, -(1LL << 40), (1LL << 40));
                    }
                } else if (rls_sxx > rls_syy && rls_sxx > 64) {
                    pred_z_rls = az_pt + (int64_t)(((__int128)dx_cur * rls_sxz) / rls_sxx);
                } else if (rls_syy > 64) {
                    pred_z_rls = az_pt + (int64_t)(((__int128)dy_cur * rls_syz) / rls_syy);
                }
            }

            const SpatialSurfaceHash& primary_hash = (rtype == 3) ? dtm_fine : dsm_fine;
            auto qz = primary_hash.query(x, y);
            if (qz.count == 0) qz = dsm_coarse.query(x, y);

            int zreg = qz.has_plane ? 2 : (qz.count > 0 ? 1 : 0);
            int64_t pred_z_c[7] = {
                az_pt + mz,
                az_pt,
                pred_z_wnn,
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

            int ey_b = ilog2_abs(ey);
            // 2D joint (ex_b, ey_b) in c0_z ("十") when no_slope, else smooth avg; keep c2_z clean for mc!
            int c0_z = no_slope ? ((std::min(3, ex_b >> 2) << 2) | std::min(3, ey_b >> 2))
                                : std::min(15, (ex_b + ey_b) >> 1);
            int c1_z = (sz_h & 15);
            int c2_z = (rtype & 3) * 4 + (gps_cat & 3);
            int c3_z = std::min(15, lz);
            int64_t ez = codZ.template code_residual<Coder, IS_ENC>(rc, z - pred_z, c0_z, c1_z, c2_z, c3_z);
            if constexpr (!IS_ENC) z = pred_z + ez;

            set_pt(i, x, y, z);

            if (!no_slope) {
                for (int e = 0; e < 7; ++e) {
                    if ((e >= 3 && e <= 5) && qz.count == 0) continue;
                    if (e == 5 && !qz.has_plane) continue;
                    ema_z[zreg][e] = (ema_z[zreg][e] * ema_m + bit_cost_q8(z - pred_z_c[e])) >> ema_sh;
                }
            }

            int64_t ddx = x - ax, ddy = y - ay, ddz = z - az_pt;
            if (bp == 0) {
                dx_h[prim_cnt % 3] = ddx; dy_h[prim_cnt % 3] = ddy; dz_h[prim_cnt % 3] = ddz;
                if (ddx != 0 && ddy != 0 && ilog2_abs(ddx) <= ilog2_abs(mx) + 4) {
                    prev_dx_nz = ddx; prev_dy_nz = ddy;
                }
                int64_t adx = std::abs(ddx), ady = std::abs(ddy), adz = std::abs(ddz);
                if (adx < (1LL << 20) && ady < (1LL << 20) && adz < (1LL << 20)) {
                    rls_sxx = (rls_sxx * 31) / 32 + (__int128)ddx * ddx;
                    rls_sxy = (rls_sxy * 31) / 32 + (__int128)ddx * ddy;
                    rls_sxz = (rls_sxz * 31) / 32 + (__int128)ddx * ddz;
                    rls_syy = (rls_syy * 31) / 32 + (__int128)ddy * ddy;
                    rls_syz = (rls_syz * 31) / 32 + (__int128)ddy * ddz;
                    if (rls_sxx > ((__int128)1 << 56) || rls_syy > ((__int128)1 << 56)) {
                        rls_sxx >>= 2; rls_sxy >>= 2; rls_sxz >>= 2;
                        rls_syy >>= 2; rls_syz >>= 2;
                    }
                }
                ++prim_cnt;
            }
            px = x; py = y; pz = z;

            wx[w_head] = x; wy[w_head] = y; wz[w_head] = z;
            w_head = (w_head + 1) & (WIN - 1);
            if (w_len < WIN) ++w_len;

            if (rtype == 0 || rtype == 1) {
                dsm_fine.insert(x, y, z);
                dsm_coarse.insert(x, y, z);
            }
            if (rtype == 0 || rtype == 3) {
                dtm_fine.insert(x, y, z);
            }

            lx = ex_b; ly = ey_b; lz = ilog2_abs(ez);
            sx_h = ((sx_h << 1) | (ex < 0 ? 1 : 0)) & 15;
            sy_h = ((sy_h << 1) | (ey < 0 ? 1 : 0)) & 15;
            sz_h = ((sz_h << 1) | (ez < 0 ? 1 : 0)) & 15;
        }
    }
};

} // namespace pcc3
