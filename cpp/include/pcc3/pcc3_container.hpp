// PCC3 v4 — Bit-Exact Lossless, Order-Free, Bounded-Error & Out-of-Core Streaming Container
//
// Features:
//   1. Two Profiles:
//        - max  (--profile max):  Full LogisticMixer<6> + SSE (maximum compression)
//        - fast (--profile fast): Zero-mixer FastResidualCoder + FastSymbolCoder (10-13x faster decode)
//   2. Out-of-Core Streaming I/O & Spatial BBox Index (v4 Footer Architecture):
//        - 1-pass sliding-window parallel pack_stream_las / unpack_stream_las / verify_stream_las
//        - < 250 MB peak RSS even on 50M-point full ALS tiles (40x lower than v3 in-memory verify)
//        - Per-chunk 3D bounding box + file offset directory in footer enables O(1) metadata inspection
//          (`pcc3 info`) and selective BBox partial decoding (`pcc3 unpack --bbox ...`)
//        - Backward-compatible decoding of v3 streams
//   3. Deterministic Chunked Multi-Core Parallelism (--chunk N --threads T):
//        - 100% BYTE-IDENTICAL output regardless of --threads 1 vs 2 vs 4 vs 8
//   4. Order-Free Mode (--order-free):
//        - Geometry via PCC3-Octree-Mix + attributes permuted to exact octree decode order
//        - 100% bit-exact point+attribute multiset roundtrip
//   5. Guaranteed Bounded-Error Mode (--eps <meters>):
//        - Exact integer quantization step q_a = 2*floor(eps / (sqrt(3)*scale_a)) + 1
//        - Mathematically guarantees 3D Euclidean error <= eps on EVERY point (attributes 100% lossless)
//   6. Bijective IEEE-754 Order-Preserving Map for f32bits / f64bits non-grid clouds
#pragma once
#include "pcc/frame.hpp"
#include "pcc/las.hpp"
#include "pcc3/attr_pcc3.hpp"
#include "pcc3/gpu_t2_host.hpp"
#include "pcc3/geom_octree_mix.hpp"
#include "pcc3/geom_rccd.hpp"
#include "pcc3/geom_sensor_lattice.hpp"
#include "pcc3/geom_octree_pcc4.hpp"
#include "pcc3/attr_lod_pcc4.hpp"
#include "pcc3/gpu_octree_pcc4.hpp"
#include "pcc3/gpu_attr_lod_pcc4.hpp"
#include "pcc3/gpu_attr_lod_pcc7.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef PCC3_NO_ZSTD
#include <zstd.h>
#endif

namespace pcc3 {

struct ByteWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) {
        buf.push_back((uint8_t)(v & 0xFF));
        buf.push_back((uint8_t)((v >> 8) & 0xFF));
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)((v >> (i * 8)) & 0xFF));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)((v >> (i * 8)) & 0xFF));
    }
    void i64(int64_t v) { u64((uint64_t)v); }
    void f64(double v) {
        uint64_t u;
        std::memcpy(&u, &v, 8);
        u64(u);
    }
    void str(const std::string& s) {
        u32((uint32_t)s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void bytes(const std::vector<uint8_t>& v) {
        u32((uint32_t)v.size());
        buf.insert(buf.end(), v.begin(), v.end());
    }
};

struct ByteReader {
    const uint8_t* p;
    size_t n;
    size_t pos = 0;
    bool ok = true;

    ByteReader(const uint8_t* ptr, size_t len) : p(ptr), n(len) {}

    bool need(size_t k) {
        if (pos + k > n) { ok = false; return false; }
        return true;
    }
    uint8_t u8() { return need(1) ? p[pos++] : 0; }
    uint16_t u16() {
        if (!need(2)) return 0;
        uint16_t v = (uint16_t)p[pos] | ((uint16_t)p[pos + 1] << 8);
        pos += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= ((uint32_t)p[pos + i] << (i * 8));
        pos += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= ((uint64_t)p[pos + i] << (i * 8));
        pos += 8;
        return v;
    }
    int64_t i64() { return (int64_t)u64(); }
    double f64() {
        uint64_t u = u64();
        double d;
        std::memcpy(&d, &u, 8);
        return d;
    }
    std::string str() {
        uint32_t l = u32();
        if (!need(l)) return {};
        std::string s((const char*)(p + pos), l);
        pos += l;
        return s;
    }
    std::vector<uint8_t> bytes() {
        uint32_t l = u32();
        if (!need(l)) return {};
        std::vector<uint8_t> v(p + pos, p + pos + l);
        pos += l;
        return v;
    }
};

// Portable 64-bit file seek/tell helpers (Linux / macOS / Windows)
inline bool file_seek64(FILE* fp, uint64_t off, int origin = SEEK_SET) {
#ifdef _WIN32
    return _fseeki64(fp, (long long)off, origin) == 0;
#else
    return fseeko(fp, (off_t)off, origin) == 0;
#endif
}
inline int64_t file_tell64(FILE* fp) {
#ifdef _WIN32
    return (int64_t)_ftelli64(fp);
#else
    return (int64_t)ftello(fp);
#endif
}

// Bijective IEEE-754 order-preserving map (eliminates 2^31 discontinuity across 0.0; pure integer!)
inline int64_t f32bits_to_ord(int64_t v) {
    uint32_t u = (uint32_t)v;
    uint32_t m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return (int64_t)(uint32_t)(u ^ m) - (int64_t)0x80000000LL;
}
inline int64_t ord_to_f32bits(int64_t o) {
    uint32_t u = (uint32_t)((uint64_t)(o + (int64_t)0x80000000LL));
    uint32_t m = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return (int64_t)(uint32_t)(u ^ m);
}
inline int64_t f64bits_to_ord(int64_t v) {
    uint64_t u = (uint64_t)v;
    uint64_t m = (u & 0x8000000000000000ull) ? 0xFFFFFFFFFFFFFFFFull : 0x8000000000000000ull;
    uint64_t mapped = u ^ m;
    return (int64_t)(mapped ^ 0x8000000000000000ull);
}
inline int64_t ord_to_f64bits(int64_t o) {
    uint64_t mapped = ((uint64_t)o) ^ 0x8000000000000000ull;
    uint64_t m = (mapped & 0x8000000000000000ull) ? 0x8000000000000000ull : 0xFFFFFFFFFFFFFFFFull;
    return (int64_t)(mapped ^ m);
}

inline bool probe_ieee_ord_helpful(const int64_t* v, size_t n, bool is_f32) {
    if (n < 16) return false;
    size_t lim = std::min<size_t>(n, 8192);
    bool has_pos = false, has_neg = false;
    int64_t c_raw = 0, c_ord = 0;
    int64_t prev_raw = v[0];
    int64_t prev_ord = is_f32 ? f32bits_to_ord(v[0]) : f64bits_to_ord(v[0]);
    for (size_t i = 0; i < lim; ++i) {
        if (is_f32) {
            if ((uint32_t)v[i] & 0x80000000u) has_neg = true; else has_pos = true;
        } else {
            if ((uint64_t)v[i] & 0x8000000000000000ull) has_neg = true; else has_pos = true;
        }
        if (i > 0) {
            int64_t cur_ord = is_f32 ? f32bits_to_ord(v[i]) : f64bits_to_ord(v[i]);
            c_raw += bit_cost_q8((int64_t)((uint64_t)v[i] - (uint64_t)prev_raw));
            c_ord += bit_cost_q8((int64_t)((uint64_t)cur_ord - (uint64_t)prev_ord));
            prev_raw = v[i];
            prev_ord = cur_ord;
        }
    }
    return has_pos && has_neg && (c_ord * 100 < c_raw * 98);
}

enum ColMode : uint8_t {
    CM_CONST     = 0,
    CM_DUP       = 1,
    CM_DISCRETE  = 2,
    CM_GPSTIME   = 3,
    CM_SPATIAL   = 4,
    CM_RGB_GRP   = 5,
    CM_RAW_W     = 6,
    CM_SENSOR_2D = 7,
    CM_RGB_LOD_P4 = 8,
    CM_RGB_LOD_P5 = 9,
    CM_RGB_LOD_P6 = 10,
    CM_RGB_LOD_P7 = 11,
    CM_GPU_COL   = 21,
    CM_GPU_BYTE8 = 22,
    CM_GPU_RGB     = 23,
    CM_GPU_RGB_LOD = 24,
    CM_GPU_RGB_LOD_P7 = 25,
};

inline void write_t2_encoded(ByteWriter& bw, const pcc3_gpu::T2Encoded& enc) {
    bw.u32((uint32_t)enc.block_offsets.size());
    for (uint32_t o : enc.block_offsets) bw.u32(o);
    bw.bytes(enc.global_tbl);
    bw.bytes(enc.payload);
}

inline bool read_t2_encoded(ByteReader& rd, size_t n, pcc3_gpu::T2Encoded& out) {
    out.n = n;
    uint32_t nbo = rd.u32();
    if (!rd.ok) return false;
    out.block_offsets.resize(nbo);
    for (uint32_t i = 0; i < nbo; ++i) out.block_offsets[i] = rd.u32();
    out.global_tbl = rd.bytes();
    out.payload    = rd.bytes();
    return rd.ok;
}

struct BBox3D {
    double min_x = 0, min_y = 0, min_z = 0;
    double max_x = 0, max_y = 0, max_z = 0;
    bool active = false;
};

struct ChunkIndexEntry {
    uint32_t cnt = 0;
    uint64_t off = 0;
    uint32_t sz = 0;
    int64_t min_xyz[3] = {0, 0, 0};
    int64_t max_xyz[3] = {0, 0, 0};
};

struct ArchiveIndex {
    uint8_t version = 4;
    bool fast_profile = false;
    bool gpu_profile = false;
    bool is_lossy = false;
    bool order_free = false;
    uint64_t n = 0;
    double scale[3] = {1, 1, 1};
    double offset[3] = {0, 0, 0};
    std::string geom[3];
    std::string geom_repr;
    std::string source_kind;
    uint64_t source_bytes = 0;
    std::string plan;
    pcc::Fidelity fid;
    int64_t qstep[3] = {1, 1, 1};
    std::vector<uint8_t> envelope;
    std::map<std::string, std::pair<int64_t, int64_t>> coldiv;
    double coldiv_scale[3] = {1, 1, 1};
    double coldiv_offset[3] = {0, 0, 0};
    std::vector<pcc::ColSpec> schema;
    std::vector<ChunkIndexEntry> chunks;
    uint64_t file_bytes = 0;
};

struct PackOptions {
    bool fast_profile = false; // true = --profile fast
    bool gpu_profile = false;  // true = --profile gpu (Tier 2 Warp-Interleaved rANS)
    size_t chunk_size = 0;     // 0 = auto (single chunk <= 2.5M, else 500k/1M)
    int threads = 1;           // deterministic multi-core parallelism (>= 1)
    double eps = 0.0;          // > 0 = guaranteed bounded 3D Euclidean error [m]
    bool order_free = false;   // true = --order-free (Octree-Mix geometry + Morton-ordered attributes)
};

struct PackStats {
    size_t total_bytes = 0;
    size_t header_bytes = 0;
    size_t geom_bytes = 0;
    size_t attr_bytes = 0;
    size_t num_chunks = 1;
    double measured_max_err = 0.0;
    double measured_rms_err = 0.0;
    int64_t qstep[3] = {1, 1, 1};
    std::vector<std::pair<std::string, size_t>> breakdown;
};

inline bool cols_exact_equal(const int64_t* a, const int64_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

inline int find_best_ref_col(const int64_t* target, size_t n,
                             const std::vector<std::pair<std::string, const int64_t*>>& decoded_cols,
                             bool& out_is_dup) {
    out_is_dup = false;
    if (n == 0 || decoded_cols.empty()) return -1;
    for (size_t j = 0; j < decoded_cols.size(); ++j) {
        if (decoded_cols[j].second[0] == target[0] &&
            decoded_cols[j].second[n - 1] == target[n - 1] &&
            cols_exact_equal(decoded_cols[j].second, target, n)) {
            out_is_dup = true;
            return (int)j;
        }
    }
    size_t step = std::max<size_t>(1, n / 4096);
    int64_t base_cost = 0;
    for (size_t i = step; i < n; i += step) {
        base_cost += std::min(bit_cost_q8(target[i]), bit_cost_q8(target[i] - target[i - 1]));
    }
    if (base_cost == 0) return -1;
    int best_j = -1;
    int64_t best_cost = base_cost * 90 / 100;
    for (size_t j = 0; j < decoded_cols.size(); ++j) {
        const int64_t* ref = decoded_cols[j].second;
        int64_t c = 0;
        for (size_t i = step; i < n; i += step) {
            int64_t d_cur = target[i] - ref[i];
            int64_t d_prv = target[i - 1] - ref[i - 1];
            c += std::min(bit_cost_q8(d_cur), bit_cost_q8(d_cur - d_prv));
        }
        if (c < best_cost) {
            best_cost = c;
            best_j = (int)j;
        }
    }
    return best_j;
}

inline uint8_t natural_raw_width(const int64_t* v, size_t n, int64_t& out_mn) {
    if (n == 0) { out_mn = 0; return 1; }
    int64_t mn = v[0], mx = v[0];
    for (size_t i = 1; i < n; ++i) {
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    out_mn = mn;
    uint64_t rng = (uint64_t)mx - (uint64_t)mn;
    if (rng <= 0xFFull) return 1;
    if (rng <= 0xFFFFull) return 2;
    if (rng <= 0xFFFFFFFFull) return 4;
    out_mn = 0;
    return 8;
}

inline void write_raw_w(ByteWriter& bw, const int64_t* v, size_t n, int64_t mn, uint8_t w) {
    bw.u8(w);
    bw.i64(mn);
    size_t old_sz = bw.buf.size();
    bw.buf.resize(old_sz + n * (size_t)w);
    uint8_t* dst = bw.buf.data() + old_sz;
    if (w == 1) {
        for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t)((uint64_t)v[i] - (uint64_t)mn);
    } else if (w == 2) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t d = (uint16_t)((uint64_t)v[i] - (uint64_t)mn);
            std::memcpy(dst + i * 2, &d, 2);
        }
    } else if (w == 4) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t d = (uint32_t)((uint64_t)v[i] - (uint64_t)mn);
            std::memcpy(dst + i * 4, &d, 4);
        }
    } else {
        std::memcpy(dst, v, n * 8);
    }
}

inline bool read_raw_w(ByteReader& rd, size_t n, std::vector<int64_t>& out) {
    uint8_t w = rd.u8();
    int64_t mn = rd.i64();
    if (!rd.ok || (w != 1 && w != 2 && w != 4 && w != 8)) return false;
    if (!rd.need(n * (size_t)w)) return false;
    const uint8_t* src = rd.p + rd.pos;
    rd.pos += n * (size_t)w;
    out.resize(n);
    if (w == 1) {
        for (size_t i = 0; i < n; ++i) out[i] = (int64_t)((uint64_t)mn + (uint64_t)src[i]);
    } else if (w == 2) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t d; std::memcpy(&d, src + i * 2, 2);
            out[i] = (int64_t)((uint64_t)mn + (uint64_t)d);
        }
    } else if (w == 4) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t d; std::memcpy(&d, src + i * 4, 4);
            out[i] = (int64_t)((uint64_t)mn + (uint64_t)d);
        }
    } else {
        std::memcpy(out.data(), src, n * 8);
    }
    return true;
}

inline bool probe_spatial_helpful(const int64_t* target, const int64_t* ref,
                                  const int64_t* X, const int64_t* Y, const int64_t* Z,
                                  size_t n, int32_t sx, int32_t sy) {
    if (!X || !Y || !Z || n < 512) return false;
    size_t lim = std::min<size_t>(n, 8192);
    AttrSpatialHash sh(sx, sy);
    int64_t c_seq = 0, c_sp = 0;
    int hits = 0;
    int64_t prev = target[0] - (ref ? ref[0] : 0);
    sh.insert(X[0], Y[0], Z[0], prev);
    for (size_t i = 1; i < lim; ++i) {
        int64_t v = target[i] - (ref ? ref[i] : 0);
        auto q = sh.query(X[i], Y[i], Z[i]);
        if (q.count > 0) {
            c_seq += bit_cost_q8(v - prev);
            c_sp  += std::min(bit_cost_q8(v - q.nn_val), bit_cost_q8(v - q.idw_val));
            ++hits;
        }
        sh.insert(X[i], Y[i], Z[i], v);
        prev = v;
    }
    return hits > (int)(lim / 10) && (c_sp * 100 <= c_seq * 102);
}

inline int64_t round_div_pos(int64_t v, int64_t q) {
    if (q <= 1) return v;
    int64_t h = q >> 1;
    if (v >= 0) return (v + h) / q;
    return -(((-v) + h) / q);
}

inline bool bbox_intersects_chunk(const BBox3D& q, const ChunkIndexEntry& c,
                                  const double scale[3], const double offset[3]) {
    if (!q.active) return true;
    double cx0 = (double)c.min_xyz[0] * scale[0] + offset[0];
    double cx1 = (double)c.max_xyz[0] * scale[0] + offset[0];
    if (cx0 > cx1) std::swap(cx0, cx1);
    double cy0 = (double)c.min_xyz[1] * scale[1] + offset[1];
    double cy1 = (double)c.max_xyz[1] * scale[1] + offset[1];
    if (cy0 > cy1) std::swap(cy0, cy1);
    double cz0 = (double)c.min_xyz[2] * scale[2] + offset[2];
    double cz1 = (double)c.max_xyz[2] * scale[2] + offset[2];
    if (cz0 > cz1) std::swap(cz0, cz1);
    if (cx1 < q.min_x || cx0 > q.max_x) return false;
    if (cy1 < q.min_y || cy0 > q.max_y) return false;
    if (cz1 < q.min_z || cz0 > q.max_z) return false;
    return true;
}

inline void compute_qstep(double eps, const std::string& geom_repr, const double scale[3],
                          int64_t qstep[3], bool& is_lossy) {
    qstep[0] = qstep[1] = qstep[2] = 1;
    is_lossy = false;
    if (eps > 0.0 && geom_repr == "int") {
        const double axis_lim = eps / std::sqrt(3.0);
        for (int a = 0; a < 3; ++a) {
            double s = std::abs(scale[a]);
            if (s > 0.0) {
                int64_t half_q = (int64_t)std::floor(axis_lim / s);
                int64_t q = half_q * 2 + 1;
                if (q > 1) { qstep[a] = q; is_lossy = true; }
            }
        }
    }
}

class Pcc3Container {
public:
    static constexpr uint32_t MAGIC        = 0x33434350u; // "PCC3"
    static constexpr uint32_t FOOTER_MAGIC = 0x54463350u; // "P3FT"
    static constexpr uint8_t  VERSION_V3   = 3;
    static constexpr uint8_t  VERSION      = 4;
    static constexpr size_t   V4_HDR_SIZE  = 14;          // 4 + 1 + 1 + 8

    // Serialize v4 footer (metadata + Zstd envelope + schema + spatial chunk directory + footer trailer)
    static std::vector<uint8_t> build_footer(const ArchiveIndex& idx, uint64_t footer_off) {
        ByteWriter ft;
        ft.u64(idx.n);
        for (int i = 0; i < 3; ++i) ft.f64(idx.scale[i]);
        for (int i = 0; i < 3; ++i) ft.f64(idx.offset[i]);
        for (int i = 0; i < 3; ++i) ft.str(idx.geom[i]);
        ft.str(idx.geom_repr);
        ft.str(idx.source_kind);
        ft.u64(idx.source_bytes);
        ft.str(idx.plan);
        ft.u8(idx.fid.exact ? 1 : 0);
        ft.f64(idx.fid.declared_eps);
        ft.f64(idx.fid.measured_max);
        if (idx.is_lossy) {
            for (int a = 0; a < 3; ++a) ft.i64(idx.qstep[a]);
        }
#ifndef PCC3_NO_ZSTD
        if (idx.envelope.size() > 256) {
            size_t bound = ZSTD_compressBound(idx.envelope.size());
            std::vector<uint8_t> zbuf(bound);
            size_t zsz = ZSTD_compress(zbuf.data(), bound, idx.envelope.data(), idx.envelope.size(), 9);
            if (!ZSTD_isError(zsz) && zsz + 8 < idx.envelope.size()) {
                zbuf.resize(zsz);
                ft.u8(1);
                ft.u32((uint32_t)idx.envelope.size());
                ft.bytes(zbuf);
            } else {
                ft.u8(0);
                ft.bytes(idx.envelope);
            }
        } else {
            ft.u8(0);
            ft.bytes(idx.envelope);
        }
#else
        ft.u8(0);
        ft.bytes(idx.envelope);
#endif
        ft.u32((uint32_t)idx.coldiv.size());
        for (const auto& kv : idx.coldiv) {
            ft.str(kv.first);
            ft.i64(kv.second.first);
            ft.i64(kv.second.second);
        }
        for (int i = 0; i < 3; ++i) ft.f64(idx.coldiv_scale[i]);
        for (int i = 0; i < 3; ++i) ft.f64(idx.coldiv_offset[i]);
        ft.u32((uint32_t)idx.schema.size());
        for (const auto& sp : idx.schema) {
            ft.str(sp.name);
            ft.u8((uint8_t)sp.ftype);
            ft.u8((uint8_t)sp.role);
            ft.u8(sp.is_extra ? 1 : 0);
            ft.u8((uint8_t)sp.storage);
        }
        ft.u32((uint32_t)idx.chunks.size());
        for (const auto& c : idx.chunks) {
            ft.u32(c.cnt);
            ft.u64(c.off);
            ft.u32(c.sz);
            for (int a = 0; a < 3; ++a) ft.i64(c.min_xyz[a]);
            for (int a = 0; a < 3; ++a) ft.i64(c.max_xyz[a]);
        }
        ft.u64(footer_off);
        ft.u32(FOOTER_MAGIC);
        return ft.buf;
    }

    static bool parse_footer(const uint8_t* data, size_t len, uint8_t pflags,
                             ArchiveIndex& idx, std::string& err) {
        ByteReader rd(data, len);
        idx = ArchiveIndex{};
        idx.version = VERSION;
        idx.fast_profile = (pflags & 1u) != 0;
        idx.gpu_profile = (pflags & 8u) != 0;
        idx.is_lossy     = (pflags & 2u) != 0;
        idx.order_free   = (pflags & 4u) != 0;
        idx.n = rd.u64();
        for (int i = 0; i < 3; ++i) idx.scale[i] = rd.f64();
        for (int i = 0; i < 3; ++i) idx.offset[i] = rd.f64();
        for (int i = 0; i < 3; ++i) idx.geom[i] = rd.str();
        idx.geom_repr = rd.str();
        idx.source_kind = rd.str();
        idx.source_bytes = rd.u64();
        idx.plan = rd.str();
        idx.fid.exact = rd.u8() != 0;
        idx.fid.declared_eps = rd.f64();
        idx.fid.measured_max = rd.f64();
        if (idx.is_lossy) {
            for (int a = 0; a < 3; ++a) idx.qstep[a] = rd.i64();
        }
        uint8_t env_z = rd.u8();
        if (env_z == 1) {
#ifndef PCC3_NO_ZSTD
            uint32_t orig_sz = rd.u32();
            auto zbuf = rd.bytes();
            if (!rd.ok) { err = "PCC3: truncated zstd envelope"; return false; }
            idx.envelope.resize(orig_sz);
            size_t r = ZSTD_decompress(idx.envelope.data(), orig_sz, zbuf.data(), zbuf.size());
            if (ZSTD_isError(r) || r != orig_sz) { err = "PCC3: zstd envelope decompress failed"; return false; }
#else
            err = "PCC3: zstd-compressed envelope requires native CLI build (PCC3_NO_ZSTD)";
            return false;
#endif
        } else {
            idx.envelope = rd.bytes();
        }
        uint32_t n_cd = rd.u32();
        for (uint32_t i = 0; i < n_cd; ++i) {
            std::string k = rd.str();
            int64_t b = rd.i64(), s = rd.i64();
            idx.coldiv[k] = {b, s};
        }
        for (int i = 0; i < 3; ++i) idx.coldiv_scale[i] = rd.f64();
        for (int i = 0; i < 3; ++i) idx.coldiv_offset[i] = rd.f64();
        uint32_t n_sc = rd.u32();
        idx.schema.resize(n_sc);
        for (uint32_t i = 0; i < n_sc; ++i) {
            idx.schema[i].name = rd.str();
            idx.schema[i].ftype = (pcc::FType)rd.u8();
            idx.schema[i].role = (pcc::Role)rd.u8();
            idx.schema[i].is_extra = rd.u8() != 0;
            idx.schema[i].storage = (pcc::Storage)rd.u8();
        }
        uint32_t num_chunks = rd.u32();
        idx.chunks.resize(num_chunks);
        uint64_t sum_n = 0;
        for (uint32_t ci = 0; ci < num_chunks; ++ci) {
            auto& c = idx.chunks[ci];
            c.cnt = rd.u32();
            c.off = rd.u64();
            c.sz  = rd.u32();
            for (int a = 0; a < 3; ++a) c.min_xyz[a] = rd.i64();
            for (int a = 0; a < 3; ++a) c.max_xyz[a] = rd.i64();
            sum_n += c.cnt;
        }
        (void)rd.u64(); // footer_off
        uint32_t fmagic = rd.u32();
        if (!rd.ok || fmagic != FOOTER_MAGIC || sum_n != idx.n) {
            err = "PCC3: corrupt v4 footer";
            return false;
        }
        return true;
    }

    // O(1) metadata & spatial index reader (reads only header + footer, never loads chunks!)
    static bool read_index_file(const std::string& path, ArchiveIndex& idx, std::string& err) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) { err = "PCC3: cannot open " + path; return false; }
        if (!file_seek64(fp, 0, SEEK_END)) { std::fclose(fp); err = "PCC3: seek failed"; return false; }
        int64_t fsz = file_tell64(fp);
        if (fsz < (int64_t)V4_HDR_SIZE) { std::fclose(fp); err = "PCC3: file too small"; return false; }
        if (!file_seek64(fp, 0, SEEK_SET)) { std::fclose(fp); err = "PCC3: seek failed"; return false; }
        uint8_t hdr[V4_HDR_SIZE];
        if (std::fread(hdr, 1, V4_HDR_SIZE, fp) != V4_HDR_SIZE) { std::fclose(fp); err = "PCC3: header read failed"; return false; }
        ByteReader hr(hdr, V4_HDR_SIZE);
        if (hr.u32() != MAGIC) { std::fclose(fp); err = "PCC3: bad magic"; return false; }
        uint8_t ver = hr.u8();
        uint8_t pflags = hr.u8();
        if (ver != VERSION) {
            std::fclose(fp);
            err = "PCC3: index inspection requires v4 archive (got v" + std::to_string(ver) + ")";
            return false;
        }
        uint64_t footer_off = hr.u64();
        if (footer_off < V4_HDR_SIZE || footer_off >= (uint64_t)fsz) {
            std::fclose(fp); err = "PCC3: invalid footer offset"; return false;
        }
        size_t ft_len = (size_t)((uint64_t)fsz - footer_off);
        std::vector<uint8_t> ft_buf(ft_len);
        if (!file_seek64(fp, footer_off, SEEK_SET) || std::fread(ft_buf.data(), 1, ft_len, fp) != ft_len) {
            std::fclose(fp); err = "PCC3: footer read failed"; return false;
        }
        std::fclose(fp);
        if (!parse_footer(ft_buf.data(), ft_buf.size(), pflags, idx, err)) return false;
        idx.file_bytes = (uint64_t)fsz;
        return true;
    }

    // In-memory pack (produces v4 format with spatial BBox index!)
    static std::vector<uint8_t> pack(const pcc::Frame& fr, PackStats* stats = nullptr,
                                     const PackOptions& opts = PackOptions{}) {
        const size_t N = (size_t)fr.n;
        int64_t qstep[3] = {1, 1, 1};
        bool is_lossy = false;
        compute_qstep(opts.eps, fr.geom_repr, fr.scale, qstep, is_lossy);

        size_t chunk_sz = opts.chunk_size;
        if (chunk_sz == 0 && N > 2500000) chunk_sz = 1000000;
        if (chunk_sz == 0 || chunk_sz >= N) chunk_sz = std::max<size_t>(1, N);
        size_t num_chunks = (N == 0) ? 0 : ((N + chunk_sz - 1) / chunk_sz);

        struct ChunkResult {
            std::vector<uint8_t> blob;
            size_t geom_bytes = 0;
            size_t attr_bytes = 0;
            double max_err2 = 0.0;
            double sum_err2 = 0.0;
            int64_t min_xyz[3] = {0, 0, 0};
            int64_t max_xyz[3] = {0, 0, 0};
            std::vector<std::pair<std::string, size_t>> breakdown;
        };
        std::vector<ChunkResult> chunks(num_chunks);

        int n_threads = std::max(1, opts.threads);
        if ((size_t)n_threads > num_chunks) n_threads = (int)std::max<size_t>(1, num_chunks);

        std::atomic<size_t> next_chunk{0};
        auto worker = [&]() {
            while (true) {
                size_t ci = next_chunk.fetch_add(1);
                if (ci >= num_chunks) break;
                size_t beg = ci * chunk_sz;
                size_t end = std::min(N, beg + chunk_sz);
                ChunkResult res;
                if (opts.gpu_profile) {
                    res.blob = pack_chunk<2>(fr, beg, end, qstep, is_lossy, opts.order_free,
                                             res.geom_bytes, res.attr_bytes,
                                             res.max_err2, res.sum_err2,
                                             res.min_xyz, res.max_xyz,
                                             (stats && num_chunks == 1) ? &res.breakdown : nullptr);
                } else if (opts.fast_profile) {
                    res.blob = pack_chunk<1>(fr, beg, end, qstep, is_lossy, opts.order_free,
                                             res.geom_bytes, res.attr_bytes,
                                             res.max_err2, res.sum_err2,
                                             res.min_xyz, res.max_xyz,
                                             (stats && num_chunks == 1) ? &res.breakdown : nullptr);
                } else {
                    res.blob = pack_chunk<0>(fr, beg, end, qstep, is_lossy, opts.order_free,
                                             res.geom_bytes, res.attr_bytes,
                                             res.max_err2, res.sum_err2,
                                             res.min_xyz, res.max_xyz,
                                             (stats && num_chunks == 1) ? &res.breakdown : nullptr);
                }
                chunks[ci] = std::move(res);
            }
        };

#ifdef PCC3_SINGLE_THREAD
        worker();
#else
        if (n_threads <= 1 || num_chunks <= 1) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)n_threads);
            for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
        }
#endif

        double max_err2 = 0.0, sum_err2 = 0.0;
        for (const auto& c : chunks) {
            if (c.max_err2 > max_err2) max_err2 = c.max_err2;
            sum_err2 += c.sum_err2;
        }
        double measured_max = std::sqrt(max_err2);
        double measured_rms = (N > 0) ? std::sqrt(sum_err2 / (double)N) : 0.0;

        ArchiveIndex idx;
        idx.version = VERSION;
        idx.fast_profile = opts.fast_profile;
        idx.gpu_profile = opts.gpu_profile;
        idx.is_lossy = is_lossy;
        idx.order_free = opts.order_free;
        idx.n = fr.n;
        for (int i = 0; i < 3; ++i) {
            idx.scale[i] = fr.scale[i];
            idx.offset[i] = fr.offset[i];
            idx.geom[i] = fr.geom[i];
            idx.coldiv_scale[i] = fr.coldiv_scale[i];
            idx.coldiv_offset[i] = fr.coldiv_offset[i];
            idx.qstep[i] = qstep[i];
        }
        idx.geom_repr = fr.geom_repr;
        idx.source_kind = fr.source_kind;
        idx.source_bytes = fr.source_bytes;
        idx.plan = fr.plan;
        idx.fid.exact = is_lossy ? false : fr.fid.exact;
        idx.fid.declared_eps = is_lossy ? opts.eps : fr.fid.declared_eps;
        idx.fid.measured_max = is_lossy ? measured_max : fr.fid.measured_max;
        idx.envelope = fr.envelope;
        idx.coldiv = fr.coldiv;
        idx.schema = fr.schema;

        uint64_t cur_off = V4_HDR_SIZE;
        idx.chunks.resize(num_chunks);
        for (size_t ci = 0; ci < num_chunks; ++ci) {
            size_t beg = ci * chunk_sz;
            size_t cnt = std::min(N, beg + chunk_sz) - beg;
            auto& ce = idx.chunks[ci];
            ce.cnt = (uint32_t)cnt;
            ce.off = cur_off;
            ce.sz = (uint32_t)chunks[ci].blob.size();
            for (int a = 0; a < 3; ++a) { ce.min_xyz[a] = chunks[ci].min_xyz[a]; ce.max_xyz[a] = chunks[ci].max_xyz[a]; }
            cur_off += ce.sz;
        }
        uint64_t footer_off = cur_off;
        auto ft = build_footer(idx, footer_off);

        ByteWriter hdr;
        hdr.u32(MAGIC);
        hdr.u8(VERSION);
        uint8_t pflags = (opts.fast_profile ? 1u : 0u) | (is_lossy ? 2u : 0u) | (opts.order_free ? 4u : 0u) | (opts.gpu_profile ? 8u : 0u);
        hdr.u8(pflags);
        hdr.u64(footer_off);

        std::vector<uint8_t> out;
        out.reserve((size_t)footer_off + ft.size());
        out.insert(out.end(), hdr.buf.begin(), hdr.buf.end());
        for (const auto& c : chunks) out.insert(out.end(), c.blob.begin(), c.blob.end());
        out.insert(out.end(), ft.begin(), ft.end());

        if (stats) {
            *stats = PackStats{};
            stats->total_bytes = out.size();
            stats->header_bytes = V4_HDR_SIZE + ft.size();
            stats->num_chunks = num_chunks;
            stats->measured_max_err = measured_max;
            stats->measured_rms_err = measured_rms;
            for (int a = 0; a < 3; ++a) stats->qstep[a] = qstep[a];
            for (const auto& c : chunks) {
                stats->geom_bytes += c.geom_bytes;
                stats->attr_bytes += c.attr_bytes;
            }
            if (num_chunks == 1) stats->breakdown = std::move(chunks[0].breakdown);
        }
        return out;
    }

#ifndef PCC3_NO_LAS_STREAM
    // Out-of-core 1-pass streaming LAS/LAZ packer (bounded RSS < 250 MB even at 50M+ points!)
    static bool pack_stream_las(const std::string& in_path, const std::string& out_path,
                                PackStats* stats, const PackOptions& opts, std::string& err,
                                size_t max_points = 0) {
        pcc::LasChunkReader reader;
        pcc::PointCloud meta;
        uint64_t total_n = 0;
        if (!reader.open(in_path, meta, total_n, err, max_points)) return false;

        int64_t qstep[3] = {1, 1, 1};
        bool is_lossy = false;
        compute_qstep(opts.eps, "int", meta.scale, qstep, is_lossy);

        size_t chunk_sz = opts.chunk_size;
        if (chunk_sz == 0) chunk_sz = (total_n > 2500000) ? 500000 : std::max<size_t>(1, (size_t)total_n);
        int n_threads = std::max(1, opts.threads);
        // Cap concurrent in-flight chunks to bound RSS tightly while keeping cores busy!
        size_t batch_cap = (size_t)std::max(1, std::min(n_threads, 8));

        FILE* fp = std::fopen(out_path.c_str(), "wb");
        if (!fp) { err = "PCC3: cannot open output " + out_path; return false; }

        uint8_t pflags = (opts.fast_profile ? 1u : 0u) | (is_lossy ? 2u : 0u) | (opts.order_free ? 4u : 0u) | (opts.gpu_profile ? 8u : 0u);
        {
            ByteWriter hdr;
            hdr.u32(MAGIC); hdr.u8(VERSION); hdr.u8(pflags); hdr.u64(0);
            if (std::fwrite(hdr.buf.data(), 1, hdr.buf.size(), fp) != hdr.buf.size()) {
                std::fclose(fp); err = "PCC3: header write failed"; return false;
            }
        }

        ArchiveIndex idx;
        idx.version = VERSION;
        idx.fast_profile = opts.fast_profile;
        idx.gpu_profile = opts.gpu_profile;
        idx.is_lossy = is_lossy;
        idx.order_free = opts.order_free;
        idx.n = total_n;
        for (int i = 0; i < 3; ++i) {
            idx.scale[i] = meta.scale[i];
            idx.offset[i] = meta.offset[i];
            idx.coldiv_scale[i] = meta.scale[i];
            idx.coldiv_offset[i] = meta.offset[i];
            idx.geom[i] = (i == 0 ? "X" : (i == 1 ? "Y" : "Z"));
            idx.qstep[i] = qstep[i];
        }
        idx.geom_repr = "int";
        idx.source_kind = "las";
        idx.source_bytes = meta.src_bytes;

        uint64_t cur_off = V4_HDR_SIZE;
        double max_err2 = 0.0, sum_err2 = 0.0;
        size_t total_geom = 0, total_attr = 0;
        bool schema_set = false;

        struct BatchItem {
            pcc::Frame fr;
            std::vector<uint8_t> blob;
            size_t geom_bytes = 0, attr_bytes = 0;
            double max_err2 = 0.0, sum_err2 = 0.0;
            int64_t min_xyz[3] = {0, 0, 0}, max_xyz[3] = {0, 0, 0};
        };

        while (true) {
            std::vector<BatchItem> batch;
            batch.reserve(batch_cap);
            for (size_t bi = 0; bi < batch_cap; ++bi) {
                pcc::PointCloud cpc;
                if (!reader.read_chunk(chunk_sz, cpc, err)) { std::fclose(fp); return false; }
                if (cpc.n == 0) break;
                BatchItem item;
                if (!pcc::frame_from_las_no_grid(cpc, item.fr, err)) { std::fclose(fp); return false; }
                if (!schema_set) { idx.schema = item.fr.schema; schema_set = true; }
                batch.push_back(std::move(item));
            }
            if (batch.empty()) break;

            // Parallel encode batch chunks
            int bt = std::min(n_threads, (int)batch.size());
            std::atomic<size_t> next_b{0};
            auto worker = [&]() {
                while (true) {
                    size_t bi = next_b.fetch_add(1);
                    if (bi >= batch.size()) break;
                    auto& it = batch[bi];
                    if (opts.gpu_profile) {
                        it.blob = pack_chunk<2>(it.fr, 0, (size_t)it.fr.n, qstep, is_lossy, opts.order_free,
                                                it.geom_bytes, it.attr_bytes, it.max_err2, it.sum_err2,
                                                it.min_xyz, it.max_xyz, nullptr);
                    } else if (opts.fast_profile) {
                        it.blob = pack_chunk<1>(it.fr, 0, (size_t)it.fr.n, qstep, is_lossy, opts.order_free,
                                                it.geom_bytes, it.attr_bytes, it.max_err2, it.sum_err2,
                                                it.min_xyz, it.max_xyz, nullptr);
                    } else {
                        it.blob = pack_chunk<0>(it.fr, 0, (size_t)it.fr.n, qstep, is_lossy, opts.order_free,
                                                it.geom_bytes, it.attr_bytes, it.max_err2, it.sum_err2,
                                                it.min_xyz, it.max_xyz, nullptr);
                    }
                    it.fr.col.clear(); // immediately free decoded chunk columns!
                }
            };
            if (bt <= 1) {
                worker();
            } else {
                std::vector<std::thread> pool;
                pool.reserve((size_t)bt);
                for (int t = 0; t < bt; ++t) pool.emplace_back(worker);
                for (auto& th : pool) th.join();
            }

            // Flush batch in strict deterministic order
            for (auto& it : batch) {
                if (!it.blob.empty() && std::fwrite(it.blob.data(), 1, it.blob.size(), fp) != it.blob.size()) {
                    std::fclose(fp); err = "PCC3: chunk write failed"; return false;
                }
                ChunkIndexEntry ce;
                ce.cnt = (uint32_t)it.fr.n;
                ce.off = cur_off;
                ce.sz = (uint32_t)it.blob.size();
                for (int a = 0; a < 3; ++a) { ce.min_xyz[a] = it.min_xyz[a]; ce.max_xyz[a] = it.max_xyz[a]; }
                idx.chunks.push_back(ce);
                cur_off += ce.sz;
                total_geom += it.geom_bytes;
                total_attr += it.attr_bytes;
                if (it.max_err2 > max_err2) max_err2 = it.max_err2;
                sum_err2 += it.sum_err2;
            }
        }

        // Handle 0-point LAS cleanly
        if (!schema_set) {
            pcc::Frame empty_fr;
            pcc::frame_from_las_no_grid(meta, empty_fr, err);
            idx.schema = empty_fr.schema;
        }
        reader.finish_meta(meta);
        reader.close();
        pcc::frame_las_envelope(meta, idx.envelope);

        double measured_max = std::sqrt(max_err2);
        double measured_rms = (total_n > 0) ? std::sqrt(sum_err2 / (double)total_n) : 0.0;
        idx.fid.exact = !is_lossy;
        idx.fid.declared_eps = is_lossy ? opts.eps : 0.0;
        idx.fid.measured_max = is_lossy ? measured_max : 0.0;

        uint64_t footer_off = cur_off;
        auto ft = build_footer(idx, footer_off);
        if (std::fwrite(ft.data(), 1, ft.size(), fp) != ft.size()) {
            std::fclose(fp); err = "PCC3: footer write failed"; return false;
        }
        // Patch footer_off at byte 6
        if (!file_seek64(fp, 6, SEEK_SET)) { std::fclose(fp); err = "PCC3: seek header failed"; return false; }
        ByteWriter fo; fo.u64(footer_off);
        if (std::fwrite(fo.buf.data(), 1, 8, fp) != 8) { std::fclose(fp); err = "PCC3: patch footer_off failed"; return false; }
        if (std::fclose(fp) != 0) { err = "PCC3: close output failed"; return false; }

        if (stats) {
            *stats = PackStats{};
            stats->total_bytes = (size_t)footer_off + ft.size();
            stats->header_bytes = V4_HDR_SIZE + ft.size();
            stats->geom_bytes = total_geom;
            stats->attr_bytes = total_attr;
            stats->num_chunks = idx.chunks.size();
            stats->measured_max_err = measured_max;
            stats->measured_rms_err = measured_rms;
            for (int a = 0; a < 3; ++a) stats->qstep[a] = qstep[a];
        }
        return true;
    }

    // Out-of-core streaming LAS/LAZ unpacker with optional 3D BBox spatial partial decoding!
    static bool unpack_stream_las(const std::string& in_path, const std::string& out_path,
                                  int threads, const BBox3D& bbox, std::string& err,
                                  uint64_t* out_written_pts = nullptr,
                                  size_t* out_chunks_decoded = nullptr,
                                  size_t* out_chunks_total = nullptr) {
        ArchiveIndex idx;
        if (!read_index_file(in_path, idx, err)) return false;
        if (idx.source_kind != "las") { err = "PCC3: unpack_stream_las requires LAS archive"; return false; }

        pcc::PointCloud meta;
        if (!pcc::frame_las_meta_from_envelope(idx.envelope, idx.scale, idx.offset, idx.n, meta, err)) return false;

        // Select chunks intersecting BBox
        std::vector<size_t> sel;
        for (size_t ci = 0; ci < idx.chunks.size(); ++ci) {
            if (bbox_intersects_chunk(bbox, idx.chunks[ci], idx.scale, idx.offset)) sel.push_back(ci);
        }
        if (out_chunks_total) *out_chunks_total = idx.chunks.size();
        if (out_chunks_decoded) *out_chunks_decoded = sel.size();

        bool preserve_hdr = (!bbox.active && !idx.is_lossy);
        pcc::LasChunkWriter writer;
        if (!writer.open(out_path, meta, bbox.active ? 0 : idx.n, preserve_hdr, err)) return false;

        FILE* fp = std::fopen(in_path.c_str(), "rb");
        if (!fp) { err = "PCC3: cannot reopen " + in_path; return false; }

        int n_threads = std::max(1, threads);
        size_t batch_cap = (size_t)std::max(1, std::min(n_threads, 8));
        uint64_t total_written = 0;

        for (size_t s0 = 0; s0 < sel.size(); s0 += batch_cap) {
            size_t bsz = std::min(batch_cap, sel.size() - s0);
            std::vector<std::vector<uint8_t>> raw_blobs(bsz);
            std::vector<size_t> cnts(bsz);
            for (size_t bi = 0; bi < bsz; ++bi) {
                const auto& ce = idx.chunks[sel[s0 + bi]];
                cnts[bi] = ce.cnt;
                raw_blobs[bi].resize(ce.sz);
                if (ce.sz > 0 && (!file_seek64(fp, ce.off, SEEK_SET) ||
                    std::fread(raw_blobs[bi].data(), 1, ce.sz, fp) != ce.sz)) {
                    std::fclose(fp); err = "PCC3: chunk read failed"; return false;
                }
            }

            std::vector<pcc::PointCloud> dec_pcs(bsz);
            std::atomic<size_t> next_b{0};
            std::atomic<bool> any_fail{false};
            std::mutex err_mu;
            int bt = std::min(n_threads, (int)bsz);
            auto worker = [&]() {
                while (!any_fail.load()) {
                    size_t bi = next_b.fetch_add(1);
                    if (bi >= bsz) break;
                    std::string lerr;
                    std::unordered_map<std::string, std::vector<int64_t>> cols;
                    bool ok = idx.gpu_profile
                        ? unpack_chunk<2>(raw_blobs[bi].data(), raw_blobs[bi].size(), cnts[bi],
                                          idx.geom, idx.geom_repr, idx.source_kind, idx.qstep,
                                          idx.is_lossy, idx.order_free, cols, lerr)
                        : (idx.fast_profile
                            ? unpack_chunk<1>(raw_blobs[bi].data(), raw_blobs[bi].size(), cnts[bi],
                                              idx.geom, idx.geom_repr, idx.source_kind, idx.qstep,
                                              idx.is_lossy, idx.order_free, cols, lerr)
                            : unpack_chunk<0>(raw_blobs[bi].data(), raw_blobs[bi].size(), cnts[bi],
                                              idx.geom, idx.geom_repr, idx.source_kind, idx.qstep,
                                              idx.is_lossy, idx.order_free, cols, lerr));
                    std::vector<uint8_t>().swap(raw_blobs[bi]);
                    if (!ok) {
                        any_fail.store(true);
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (err.empty()) err = lerr;
                        break;
                    }
                    pcc::Frame cfr;
                    cfr.n = cnts[bi];
                    cfr.source_kind = "las";
                    cfr.geom_repr = idx.geom_repr;
                    for (int a = 0; a < 3; ++a) {
                        cfr.scale[a] = idx.scale[a]; cfr.offset[a] = idx.offset[a];
                        cfr.coldiv_scale[a] = idx.coldiv_scale[a]; cfr.coldiv_offset[a] = idx.coldiv_offset[a];
                        cfr.geom[a] = idx.geom[a];
                    }
                    cfr.coldiv = idx.coldiv;
                    cfr.schema = idx.schema;
                    for (auto& kv : cols) {
                        pcc::Col c; c.from(kv.second);
                        cfr.col[kv.first] = std::move(c);
                    }
                    cols.clear();
                    pcc::PointCloud full_pc;
                    if (!pcc::frame_to_las_chunk(cfr, full_pc, lerr)) {
                        any_fail.store(true);
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (err.empty()) err = lerr;
                        break;
                    }
                    if (!bbox.active) {
                        dec_pcs[bi] = std::move(full_pc);
                    } else {
                        // Exact per-point BBox filtering
                        std::vector<size_t> keep_idx;
                        keep_idx.reserve(full_pc.n);
                        for (size_t i = 0; i < full_pc.n; ++i) {
                            double wx = (double)full_pc.X[i] * full_pc.scale[0] + full_pc.offset[0];
                            double wy = (double)full_pc.Y[i] * full_pc.scale[1] + full_pc.offset[1];
                            double wz = (double)full_pc.Z[i] * full_pc.scale[2] + full_pc.offset[2];
                            if (wx >= bbox.min_x && wx <= bbox.max_x &&
                                wy >= bbox.min_y && wy <= bbox.max_y &&
                                wz >= bbox.min_z && wz <= bbox.max_z) {
                                keep_idx.push_back(i);
                            }
                        }
                        pcc::PointCloud sub;
                        sub.n = keep_idx.size();
                        for (int a = 0; a < 3; ++a) { sub.scale[a] = full_pc.scale[a]; sub.offset[a] = full_pc.offset[a]; }
                        sub.order = full_pc.order;
                        sub.X.resize(sub.n); sub.Y.resize(sub.n); sub.Z.resize(sub.n);
                        for (size_t k = 0; k < sub.n; ++k) {
                            size_t i = keep_idx[k];
                            sub.X[k] = full_pc.X[i]; sub.Y[k] = full_pc.Y[i]; sub.Z[k] = full_pc.Z[i];
                        }
                        for (const auto& nm : full_pc.order) {
                            const auto& sf = full_pc.fields.at(nm);
                            pcc::Field df; df.ftype = sf.ftype; df.is_extra = sf.is_extra;
                            if (sf.is_const) { df.is_const = true; df.cval = sf.cval; }
                            else {
                                df.v.resize(sub.n);
                                for (size_t k = 0; k < sub.n; ++k) df.v[k] = sf.at(keep_idx[k]);
                            }
                            sub.fields[nm] = std::move(df);
                        }
                        dec_pcs[bi] = std::move(sub);
                    }
                }
            };
            if (bt <= 1) {
                worker();
            } else {
                std::vector<std::thread> pool;
                pool.reserve((size_t)bt);
                for (int t = 0; t < bt; ++t) pool.emplace_back(worker);
                for (auto& th : pool) th.join();
            }
            if (any_fail.load()) { std::fclose(fp); return false; }
            for (auto& pc : dec_pcs) {
                if (pc.n > 0) {
                    if (!writer.write_chunk(pc, err)) { std::fclose(fp); return false; }
                    total_written += pc.n;
                }
            }
        }

        std::fclose(fp);
        if (!writer.close(err)) return false;
        if (out_written_pts) *out_written_pts = total_written;
        return true;
    }

    // Out-of-core chunk-by-chunk verification against source LAS/LAZ (< 250 MB RSS at 50M+ points!)
    static bool verify_stream_las(const std::string& orig_las_path, const std::string& pcc3_path,
                                  double eps, int threads, std::string& err, double* out_max_err = nullptr,
                                  size_t max_points = 0) {
        ArchiveIndex idx;
        if (!read_index_file(pcc3_path, idx, err)) return false;
        pcc::LasChunkReader reader;
        pcc::PointCloud orig_meta;
        uint64_t total_n = 0;
        if (!reader.open(orig_las_path, orig_meta, total_n, err, max_points)) return false;
        if (total_n != idx.n) { err = "verify_stream: point count mismatch"; return false; }

        FILE* fp = std::fopen(pcc3_path.c_str(), "rb");
        if (!fp) { err = "verify_stream: cannot open " + pcc3_path; return false; }

        int n_threads = std::max(1, threads);
        size_t batch_cap = (size_t)std::max(1, std::min(n_threads, 8));
        double global_max_err = 0.0;

        for (size_t c0 = 0; c0 < idx.chunks.size(); c0 += batch_cap) {
            size_t bsz = std::min(batch_cap, idx.chunks.size() - c0);
            std::vector<pcc::Frame> orig_frs(bsz);
            std::vector<std::vector<uint8_t>> blobs(bsz);
            for (size_t bi = 0; bi < bsz; ++bi) {
                const auto& ce = idx.chunks[c0 + bi];
                pcc::PointCloud opc;
                if (!reader.read_chunk(ce.cnt, opc, err)) { std::fclose(fp); return false; }
                if (opc.n != ce.cnt) { std::fclose(fp); err = "verify_stream: chunk size mismatch"; return false; }
                if (!pcc::frame_from_las_no_grid(opc, orig_frs[bi], err)) { std::fclose(fp); return false; }
                blobs[bi].resize(ce.sz);
                if (ce.sz > 0 && (!file_seek64(fp, ce.off, SEEK_SET) ||
                    std::fread(blobs[bi].data(), 1, ce.sz, fp) != ce.sz)) {
                    std::fclose(fp); err = "verify_stream: read chunk failed"; return false;
                }
            }

            std::atomic<size_t> next_b{0};
            std::atomic<bool> any_fail{false};
            std::mutex mu;
            int bt = std::min(n_threads, (int)bsz);
            auto worker = [&]() {
                while (!any_fail.load()) {
                    size_t bi = next_b.fetch_add(1);
                    if (bi >= bsz) break;
                    const auto& ce = idx.chunks[c0 + bi];
                    std::string lerr;
                    std::unordered_map<std::string, std::vector<int64_t>> cols;
                    bool ok = idx.gpu_profile
                        ? unpack_chunk<2>(blobs[bi].data(), blobs[bi].size(), ce.cnt,
                                          idx.geom, idx.geom_repr, idx.source_kind, idx.qstep,
                                          idx.is_lossy, idx.order_free, cols, lerr)
                        : (idx.fast_profile
                            ? unpack_chunk<1>(blobs[bi].data(), blobs[bi].size(), ce.cnt,
                                              idx.geom, idx.geom_repr, idx.source_kind, idx.qstep,
                                              idx.is_lossy, idx.order_free, cols, lerr)
                            : unpack_chunk<0>(blobs[bi].data(), blobs[bi].size(), ce.cnt,
                                              idx.geom, idx.geom_repr, idx.source_kind, idx.qstep,
                                              idx.is_lossy, idx.order_free, cols, lerr));
                    if (!ok) {
                        any_fail.store(true);
                        std::lock_guard<std::mutex> lk(mu);
                        if (err.empty()) err = lerr;
                        break;
                    }
                    pcc::Frame dfr;
                    dfr.n = ce.cnt;
                    dfr.source_kind = "las";
                    dfr.geom_repr = idx.geom_repr;
                    for (int a = 0; a < 3; ++a) {
                        dfr.scale[a] = idx.scale[a]; dfr.offset[a] = idx.offset[a];
                        dfr.coldiv_scale[a] = idx.coldiv_scale[a]; dfr.coldiv_offset[a] = idx.coldiv_offset[a];
                        dfr.geom[a] = idx.geom[a];
                    }
                    dfr.coldiv = idx.coldiv;
                    dfr.schema = idx.schema;
                    for (auto& kv : cols) {
                        pcc::Col c; c.from(kv.second);
                        dfr.col[kv.first] = std::move(c);
                    }
                    if (!dfr.coldiv.empty()) pcc::restore_column_grid(dfr);

                    if (idx.order_free) {
                        if (!frames_multiset_equal(orig_frs[bi], dfr, eps, lerr)) {
                            any_fail.store(true);
                            std::lock_guard<std::mutex> lk(mu);
                            if (err.empty()) err = lerr;
                            break;
                        }
                    } else if (eps > 0.0) {
                        double lmax = 0.0;
                        if (!verify_chunk_bounded(orig_frs[bi], dfr, eps, lmax, lerr)) {
                            any_fail.store(true);
                            std::lock_guard<std::mutex> lk(mu);
                            if (err.empty()) err = lerr;
                            break;
                        }
                        std::lock_guard<std::mutex> lk(mu);
                        if (lmax > global_max_err) global_max_err = lmax;
                    } else {
                        if (!pcc::frames_equal(orig_frs[bi], dfr, lerr)) {
                            any_fail.store(true);
                            std::lock_guard<std::mutex> lk(mu);
                            if (err.empty()) err = lerr;
                            break;
                        }
                    }
                }
            };
            if (bt <= 1) worker();
            else {
                std::vector<std::thread> pool;
                pool.reserve((size_t)bt);
                for (int t = 0; t < bt; ++t) pool.emplace_back(worker);
                for (auto& th : pool) th.join();
            }
            if (any_fail.load()) { std::fclose(fp); return false; }
        }
        std::fclose(fp);
        reader.finish_meta(orig_meta);
        reader.close();

        // Also verify LAS envelope / header metadata equality!
        std::vector<uint8_t> orig_env;
        pcc::frame_las_envelope(orig_meta, orig_env);
        if (orig_env != idx.envelope) {
            err = "verify_stream: LAS envelope metadata mismatch";
            return false;
        }
        if (out_max_err) *out_max_err = global_max_err;
        return true;
    }

#endif // !PCC3_NO_LAS_STREAM

    // Strict multiset verification for --order-free (checks every point + ALL attributes!)
    static bool frames_multiset_equal(const pcc::Frame& a, const pcc::Frame& b, double eps, std::string& diff) {
        if (a.n != b.n) { diff = "multiset: point count mismatch"; return false; }
        if (a.schema.size() != b.schema.size()) { diff = "multiset: schema size mismatch"; return false; }
        const size_t n = (size_t)a.n;
        if (n == 0) return true;
        if (eps > 0.0) {
            // For lossy order-free, sort by non-geometry attributes and verify exact attr match + 3D err <= eps
            std::vector<std::string> attr_cols;
            for (const auto& sp : a.schema) if (sp.role != pcc::Role::Geometry) attr_cols.push_back(sp.name);
            auto make_ord = [&](const pcc::Frame& f) {
                std::vector<uint32_t> ord(n);
                for (size_t i = 0; i < n; ++i) ord[i] = (uint32_t)i;
                std::vector<const pcc::Col*> ac;
                for (const auto& nm : attr_cols) ac.push_back(f.get(nm));
                const pcc::Col* gx = f.get(f.geom[0]);
                const pcc::Col* gy = f.get(f.geom[1]);
                const pcc::Col* gz = f.get(f.geom[2]);
                std::sort(ord.begin(), ord.end(), [&](uint32_t i, uint32_t j) {
                    for (const auto* c : ac) { int64_t vi = (*c)[i], vj = (*c)[j]; if (vi != vj) return vi < vj; }
                    if ((*gx)[i] != (*gx)[j]) return (*gx)[i] < (*gx)[j];
                    if ((*gy)[i] != (*gy)[j]) return (*gy)[i] < (*gy)[j];
                    return (*gz)[i] < (*gz)[j];
                });
                return ord;
            };
            auto oa = make_ord(a), ob = make_ord(b);
            for (const auto& nm : attr_cols) {
                const auto* ca = a.get(nm); const auto* cb = b.get(nm);
                for (size_t k = 0; k < n; ++k) if ((*ca)[oa[k]] != (*cb)[ob[k]]) { diff = "multiset attr mismatch: " + nm; return false; }
            }
            const auto* ax = a.get(a.geom[0]); const auto* ay = a.get(a.geom[1]); const auto* az = a.get(a.geom[2]);
            const auto* bx = b.get(b.geom[0]); const auto* by = b.get(b.geom[1]); const auto* bz = b.get(b.geom[2]);
            for (size_t k = 0; k < n; ++k) {
                double ex = (double)((*bx)[ob[k]] - (*ax)[oa[k]]) * a.scale[0];
                double ey = (double)((*by)[ob[k]] - (*ay)[oa[k]]) * a.scale[1];
                double ez = (double)((*bz)[ob[k]] - (*az)[oa[k]]) * a.scale[2];
                if (std::sqrt(ex*ex + ey*ey + ez*ez) > eps + 1e-12) { diff = "multiset lossy eps exceeded"; return false; }
            }
            return true;
        }
        // Exact lossless multiset check: sort indices lexicographically across ALL columns!
        std::vector<const pcc::Col*> ca, cb;
        for (const auto& sp : a.schema) {
            const auto* x = a.get(sp.name);
            const auto* y = b.get(sp.name);
            if (!x || !y) { diff = "multiset: missing col " + sp.name; return false; }
            ca.push_back(x); cb.push_back(y);
        }
        std::vector<uint32_t> oa(n), ob(n);
        for (size_t i = 0; i < n; ++i) { oa[i] = (uint32_t)i; ob[i] = (uint32_t)i; }
        auto cmp = [](const std::vector<const pcc::Col*>& cols) {
            return [&cols](uint32_t i, uint32_t j) {
                for (const auto* c : cols) {
                    int64_t vi = (*c)[i], vj = (*c)[j];
                    if (vi != vj) return vi < vj;
                }
                return false;
            };
        };
        std::sort(oa.begin(), oa.end(), cmp(ca));
        std::sort(ob.begin(), ob.end(), cmp(cb));
        for (size_t k = 0; k < n; ++k) {
            for (size_t c = 0; c < ca.size(); ++c) {
                if ((*ca[c])[oa[k]] != (*cb[c])[ob[k]]) {
                    diff = "multiset mismatch at sorted idx " + std::to_string(k) + " col " + a.schema[c].name;
                    return false;
                }
            }
        }
        return true;
    }

    static bool verify_chunk_bounded(const pcc::Frame& orig, const pcc::Frame& dec, double eps,
                                     double& out_max, std::string& diff) {
        if (orig.n != dec.n) { diff = "point count mismatch"; return false; }
        out_max = 0.0;
        const auto* oX = orig.get(orig.geom[0]); const auto* oY = orig.get(orig.geom[1]); const auto* oZ = orig.get(orig.geom[2]);
        const auto* dX = dec.get(dec.geom[0]);   const auto* dY = dec.get(dec.geom[1]);   const auto* dZ = dec.get(dec.geom[2]);
        for (size_t i = 0; i < (size_t)orig.n; ++i) {
            double ex = (double)((*dX)[i] - (*oX)[i]) * orig.scale[0];
            double ey = (double)((*dY)[i] - (*oY)[i]) * orig.scale[1];
            double ez = (double)((*dZ)[i] - (*oZ)[i]) * orig.scale[2];
            double e = std::sqrt(ex * ex + ey * ey + ez * ez);
            if (e > out_max) out_max = e;
            if (e > eps + 1e-12) { diff = "3D error exceeded eps"; return false; }
        }
        for (const auto& sp : orig.schema) {
            if (sp.role == pcc::Role::Geometry) continue;
            const auto* a = orig.get(sp.name); const auto* b = dec.get(sp.name);
            if (!a || !b || a->size() != b->size()) { diff = "attr missing: " + sp.name; return false; }
            for (size_t i = 0; i < a->size(); ++i) {
                if ((*a)[i] != (*b)[i]) { diff = "attr mismatch in " + sp.name; return false; }
            }
        }
        return true;
    }

    // In-memory unpack (supports BOTH v4 and backward-compatible v3 archives!)
    static bool unpack(const uint8_t* data, size_t len, pcc::Frame& fr, std::string& err, int threads = 1) {
        ByteReader rd(data, len);
        if (rd.u32() != MAGIC) { err = "PCC3: bad magic"; return false; }
        uint8_t ver = rd.u8();
        uint8_t pflags = rd.u8();

        ArchiveIndex idx;
        if (ver == VERSION) {
            uint64_t footer_off = rd.u64();
            if (!rd.ok || footer_off < V4_HDR_SIZE || footer_off >= len) {
                err = "PCC3: invalid v4 footer_off";
                return false;
            }
            if (!parse_footer(data + footer_off, len - (size_t)footer_off, pflags, idx, err)) return false;
        } else if (ver == VERSION_V3) {
            idx.version = VERSION_V3;
            idx.fast_profile = (pflags & 1u) != 0;
        idx.gpu_profile = (pflags & 8u) != 0;
            idx.is_lossy     = (pflags & 2u) != 0;
            idx.order_free   = false;
            idx.n = rd.u64();
            for (int i = 0; i < 3; ++i) idx.scale[i] = rd.f64();
            for (int i = 0; i < 3; ++i) idx.offset[i] = rd.f64();
            for (int i = 0; i < 3; ++i) idx.geom[i] = rd.str();
            idx.geom_repr = rd.str();
            idx.source_kind = rd.str();
            idx.source_bytes = rd.u64();
            idx.plan = rd.str();
            idx.fid.exact = rd.u8() != 0;
            idx.fid.declared_eps = rd.f64();
            idx.fid.measured_max = rd.f64();
            if (idx.is_lossy) for (int a = 0; a < 3; ++a) idx.qstep[a] = rd.i64();
            uint8_t env_z = rd.u8();
            if (env_z == 1) {
#ifndef PCC3_NO_ZSTD
                uint32_t orig_sz = rd.u32();
                auto zbuf = rd.bytes();
                if (!rd.ok) { err = "PCC3: truncated zstd envelope"; return false; }
                idx.envelope.resize(orig_sz);
                size_t r = ZSTD_decompress(idx.envelope.data(), orig_sz, zbuf.data(), zbuf.size());
                if (ZSTD_isError(r) || r != orig_sz) { err = "PCC3: zstd envelope decompress failed"; return false; }
#else
                err = "PCC3: zstd-compressed envelope requires native CLI build (PCC3_NO_ZSTD)";
                return false;
#endif
            } else {
                idx.envelope = rd.bytes();
            }
            uint32_t n_cd = rd.u32();
            for (uint32_t i = 0; i < n_cd; ++i) {
                std::string k = rd.str();
                int64_t b = rd.i64(), s = rd.i64();
                idx.coldiv[k] = {b, s};
            }
            for (int i = 0; i < 3; ++i) idx.coldiv_scale[i] = rd.f64();
            for (int i = 0; i < 3; ++i) idx.coldiv_offset[i] = rd.f64();
            uint32_t n_sc = rd.u32();
            idx.schema.resize(n_sc);
            for (uint32_t i = 0; i < n_sc; ++i) {
                idx.schema[i].name = rd.str();
                idx.schema[i].ftype = (pcc::FType)rd.u8();
                idx.schema[i].role = (pcc::Role)rd.u8();
                idx.schema[i].is_extra = rd.u8() != 0;
                idx.schema[i].storage = (pcc::Storage)rd.u8();
            }
            uint32_t num_chunks = rd.u32();
            idx.chunks.resize(num_chunks);
            uint64_t run_pt = 0;
            for (uint32_t ci = 0; ci < num_chunks; ++ci) {
                idx.chunks[ci].cnt = rd.u32();
                idx.chunks[ci].sz  = rd.u32();
                run_pt += idx.chunks[ci].cnt;
            }
            if (!rd.ok || run_pt != idx.n) { err = "PCC3: bad v3 chunk directory"; return false; }
            uint64_t cur_off = rd.pos;
            for (uint32_t ci = 0; ci < num_chunks; ++ci) {
                idx.chunks[ci].off = cur_off;
                cur_off += idx.chunks[ci].sz;
            }
        } else {
            err = "PCC3: unsupported version " + std::to_string(ver);
            return false;
        }

        const size_t N = (size_t)idx.n;
        fr = pcc::Frame{};
        fr.n = idx.n;
        for (int i = 0; i < 3; ++i) {
            fr.scale[i] = idx.scale[i];
            fr.offset[i] = idx.offset[i];
            fr.geom[i] = idx.geom[i];
            fr.coldiv_scale[i] = idx.coldiv_scale[i];
            fr.coldiv_offset[i] = idx.coldiv_offset[i];
        }
        fr.geom_repr = idx.geom_repr;
        fr.source_kind = idx.source_kind;
        fr.source_bytes = idx.source_bytes;
        fr.plan = idx.plan;
        fr.fid = idx.fid;
        fr.envelope = std::move(idx.envelope);
        fr.coldiv = std::move(idx.coldiv);
        fr.schema = std::move(idx.schema);

        const size_t num_chunks = idx.chunks.size();
        for (const auto& ce : idx.chunks) {
            if (ce.off + ce.sz > len) { err = "PCC3: truncated chunk payload"; return false; }
        }
        if (num_chunks == 0) return true;

        if (num_chunks == 1) {
            std::unordered_map<std::string, std::vector<int64_t>> cols_out;
            bool ok = idx.gpu_profile
                ? unpack_chunk<2>(data + idx.chunks[0].off, idx.chunks[0].sz, N, fr.geom, fr.geom_repr,
                                  fr.source_kind, idx.qstep, idx.is_lossy, idx.order_free, cols_out, err)
                : (idx.fast_profile
                    ? unpack_chunk<1>(data + idx.chunks[0].off, idx.chunks[0].sz, N, fr.geom, fr.geom_repr,
                                      fr.source_kind, idx.qstep, idx.is_lossy, idx.order_free, cols_out, err)
                    : unpack_chunk<0>(data + idx.chunks[0].off, idx.chunks[0].sz, N, fr.geom, fr.geom_repr,
                                      fr.source_kind, idx.qstep, idx.is_lossy, idx.order_free, cols_out, err));
            if (!ok) return false;
            for (auto& kv : cols_out) {
                pcc::Col c; c.from(kv.second);
                fr.col[kv.first] = std::move(c);
            }
            return true;
        }

        std::vector<std::unordered_map<std::string, std::vector<int64_t>>> chunk_cols(num_chunks);
        std::atomic<size_t> next_c{0};
        std::atomic<bool> any_fail{false};
        std::mutex err_mu;
        int n_threads = std::max(1, threads);
        if ((size_t)n_threads > num_chunks) n_threads = (int)num_chunks;

        auto worker = [&]() {
            while (!any_fail.load()) {
                size_t ci = next_c.fetch_add(1);
                if (ci >= num_chunks) break;
                std::string lerr;
                bool ok = idx.gpu_profile
                    ? unpack_chunk<2>(data + idx.chunks[ci].off, idx.chunks[ci].sz, idx.chunks[ci].cnt,
                                      fr.geom, fr.geom_repr, fr.source_kind, idx.qstep,
                                      idx.is_lossy, idx.order_free, chunk_cols[ci], lerr)
                    : (idx.fast_profile
                        ? unpack_chunk<1>(data + idx.chunks[ci].off, idx.chunks[ci].sz, idx.chunks[ci].cnt,
                                          fr.geom, fr.geom_repr, fr.source_kind, idx.qstep,
                                          idx.is_lossy, idx.order_free, chunk_cols[ci], lerr)
                        : unpack_chunk<0>(data + idx.chunks[ci].off, idx.chunks[ci].sz, idx.chunks[ci].cnt,
                                          fr.geom, fr.geom_repr, fr.source_kind, idx.qstep,
                                          idx.is_lossy, idx.order_free, chunk_cols[ci], lerr));
                if (!ok) {
                    any_fail.store(true);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (err.empty()) err = lerr;
                }
            }
        };
#ifdef PCC3_SINGLE_THREAD
        worker();
#else
        if (n_threads <= 1) worker();
        else {
            std::vector<std::thread> pool;
            pool.reserve((size_t)n_threads);
            for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
        }
#endif
        if (any_fail.load()) return false;

        std::vector<size_t> begs(num_chunks, 0);
        for (size_t ci = 1; ci < num_chunks; ++ci) begs[ci] = begs[ci - 1] + idx.chunks[ci - 1].cnt;
        std::vector<std::string> col_names;
        for (const auto& kv : chunk_cols[0]) col_names.push_back(kv.first);
        for (const auto& nm : col_names) {
            std::vector<int64_t> full(N);
            for (size_t ci = 0; ci < num_chunks; ++ci) {
                auto it = chunk_cols[ci].find(nm);
                if (it == chunk_cols[ci].end() || it->second.size() != idx.chunks[ci].cnt) {
                    err = "PCC3: missing chunk column " + nm;
                    return false;
                }
                std::memcpy(full.data() + begs[ci], it->second.data(), idx.chunks[ci].cnt * sizeof(int64_t));
                std::vector<int64_t>().swap(it->second);
            }
            pcc::Col c; c.from(full);
            fr.col[nm] = std::move(c);
        }
        return true;
    }

private:
    static bool fits_octree32(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
        if (n == 0) return true;
        int64_t x0 = X[0], x1 = X[0], y0 = Y[0], y1 = Y[0], z0 = Z[0], z1 = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < x0) x0 = X[i];
            if (X[i] > x1) x1 = X[i];
            if (Y[i] < y0) y0 = Y[i];
            if (Y[i] > y1) y1 = Y[i];
            if (Z[i] < z0) z0 = Z[i];
            if (Z[i] > z1) z1 = Z[i];
        }
        return ((uint64_t)(x1 - x0) <= 0xFFFFFFFFull) &&
               ((uint64_t)(y1 - y0) <= 0xFFFFFFFFull) &&
               ((uint64_t)(z1 - z0) <= 0xFFFFFFFFull);
    }

    template <int PROF>
    static std::vector<uint8_t> pack_chunk(const pcc::Frame& fr, size_t beg, size_t end,
                                           const int64_t qstep[3], bool is_lossy, bool order_free,
                                           size_t& out_geom_bytes, size_t& out_attr_bytes,
                                           double& out_max_err2, double& out_sum_err2,
                                           int64_t out_min_xyz[3], int64_t out_max_xyz[3],
                                           std::vector<std::pair<std::string, size_t>>* breakdown) {
        constexpr bool FAST = (PROF == 1);
        constexpr bool GPU  = (PROF == 2);
        const size_t n = end - beg;
        ByteWriter body;
        out_geom_bytes = 0; out_attr_bytes = 0;
        out_max_err2 = 0.0; out_sum_err2 = 0.0;
        for (int a = 0; a < 3; ++a) { out_min_xyz[a] = 0; out_max_xyz[a] = 0; }

        auto has_col = [&](const std::string& nm) { return fr.col.find(nm) != fr.col.end(); };
        const bool has_geom = has_col(fr.geom[0]) && has_col(fr.geom[1]) && has_col(fr.geom[2]);
        const bool use_f32_ord = (fr.geom_repr == "f32bits");
        const bool use_f64_ord = (fr.geom_repr == "f64bits");

        std::unordered_map<std::string, std::vector<int64_t>> col_data;
        std::vector<uint32_t> perm; // non-empty in order_free mode after geometry is encoded!

        auto get_slice_raw = [&](const std::string& nm) -> const std::vector<int64_t>& {
            auto it = col_data.find(nm);
            if (it != col_data.end()) return it->second;
            const pcc::Col& c = fr.col.at(nm);
            auto& v = col_data[nm];
            v.resize(n);
            if (!perm.empty()) {
                for (size_t i = 0; i < n; ++i) v[i] = c[beg + perm[i]];
            } else {
                for (size_t i = 0; i < n; ++i) v[i] = c[beg + i];
            }
            return v;
        };

        std::unordered_set<std::string> done;
        std::vector<std::string> stage1_order = {"point_source_id", "bit_fields", "gps_time", "scan_angle", "scan_angle_rank"};
        std::vector<std::string> stage3_priority = {"classification", "intensity", "user_data"};

        std::vector<std::pair<std::string, const int64_t*>> decoded_cont;
        std::vector<uint8_t> ret_num, num_ret, bf_hash, class_id;
        const int64_t* gps_ptr = nullptr;
        const int64_t* X_ptr = nullptr;
        const int64_t* Y_ptr = nullptr;
        const int64_t* Z_ptr = nullptr;
        int32_t sx = 8, sy = 8;
        SensorGridMap sensor_grid;
        bool has_sensor_grid = false;

        auto emit_single_col = [&](const std::string& nm, bool after_geom) {
            if (!has_col(nm) || done.count(nm)) return;
            done.insert(nm);
            size_t before = body.buf.size();
            body.str(nm);

            const pcc::Col& raw_c = fr.col.at(nm);
            bool is_c = (raw_c.w == 0);
            int64_t cv = is_c ? raw_c.base : 0;
            if (!is_c && n > 0) {
                const auto& v = get_slice_raw(nm);
                bool all_same = true;
                for (size_t i = 1; i < n; ++i) if (v[i] != v[0]) { all_same = false; break; }
                if (all_same) { is_c = true; cv = v[0]; }
            }
            if (is_c) {
                body.u8(CM_CONST);
                body.i64(cv);
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) breakdown->push_back({nm, sz});
                return;
            }

            const auto& vec = get_slice_raw(nm);
            int64_t raw_mn = 0;
            uint8_t raw_w = natural_raw_width(vec.data(), n, raw_mn);
            size_t raw_limit = 9 + n * (size_t)raw_w;

            bool is_meta = (nm == "bit_fields" || nm == "gps_time" || nm == "classification" || nm == "point_source_id");
            int ref_idx = -1;
            bool is_dup = false;
            if (!is_meta && !decoded_cont.empty()) {
                ref_idx = find_best_ref_col(vec.data(), n, decoded_cont, is_dup);
            }
            if (is_dup && ref_idx >= 0) {
                body.u8(CM_DUP);
                body.u16((uint16_t)ref_idx);
                decoded_cont.push_back({nm, vec.data()});
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) breakdown->push_back({nm + "(dup)", sz});
                return;
            }

            auto register_meta = [&]() {
                if (nm == "bit_fields") {
                    ret_num.resize(n); num_ret.resize(n); bf_hash.resize(n);
                    for (size_t i = 0; i < n; ++i) {
                        uint64_t v = (uint64_t)vec[i];
                        ret_num[i] = (uint8_t)(v & 0xFu);
                        num_ret[i] = (uint8_t)((v >> 4) & 0xFu);
                        bf_hash[i] = (uint8_t)(v & 31u);
                    }
                } else if (nm == "classification") {
                    class_id.resize(n);
                    for (size_t i = 0; i < n; ++i) class_id[i] = (uint8_t)(vec[i] & 31u);
                } else if (nm == "gps_time") {
                    gps_ptr = vec.data();
                }
                if (!is_meta) decoded_cont.push_back({nm, vec.data()});
            };

            if constexpr (GPU) {
                bool is_byte_col = (raw_w == 1) && (nm == "classification" || nm == "bit_fields" ||
                    nm == "user_data" || nm == "scan_dir" || nm == "edge" || nm == "scanner_channel" ||
                    nm == "class_flags" || nm == "point_source_id");
                if (is_byte_col) {
                    std::vector<uint8_t> vb(n);
                    for (size_t i = 0; i < n; ++i) vb[i] = (uint8_t)(vec[i] - raw_mn);
                    auto enc = pcc3_gpu::t2_byte8_encode_auto(vb.data(), n);
                    ByteWriter gw;
                    gw.i64(raw_mn);
                    write_t2_encoded(gw, enc);
                    if (gw.buf.size() < raw_limit) {
                        body.u8(CM_GPU_BYTE8);
                        body.bytes(gw.buf);
                    } else {
                        body.u8(CM_RAW_W);
                        write_raw_w(body, vec.data(), n, raw_mn, raw_w);
                    }
                } else {
                    uint8_t pmode = 1u;
                    const uint8_t* col_aux = nullptr;
                    if (nm == "gps_time") {
                        pmode = 3u;
                        col_aux = ret_num.empty() ? nullptr : ret_num.data();
                    } else if (ref_idx < 0 && nm == "intensity" && !class_id.empty()) {
                        pmode = 4u;
                        col_aux = class_id.data();
                    }
                    std::vector<int64_t> diff_v;
                    const int64_t* src_ptr = vec.data();
                    if (ref_idx >= 0) {
                        diff_v.resize(n);
                        const int64_t* rv = decoded_cont[(size_t)ref_idx].second;
                        for (size_t i = 0; i < n; ++i) diff_v[i] = vec[i] - rv[i];
                        src_ptr = diff_v.data();
                    }
                    auto enc = pcc3_gpu::t2_col_encode_auto(src_ptr, n, pmode, col_aux);
                    ByteWriter gw;
                    gw.u8(pmode);
                    gw.u8(ref_idx >= 0 ? 1u : 0u);
                    if (ref_idx >= 0) gw.u16((uint16_t)ref_idx);
                    write_t2_encoded(gw, enc);
                    if (gw.buf.size() < raw_limit) {
                        body.u8(CM_GPU_COL);
                        body.bytes(gw.buf);
                    } else {
                        body.u8(CM_RAW_W);
                        write_raw_w(body, vec.data(), n, raw_mn, raw_w);
                    }
                }
                register_meta();
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) breakdown->push_back({nm + "(gpu)", sz});
                return;
            }

            if (nm == "gps_time") {
                // Candidate A: standard PLL / 2-level Near-MTF
                bool use_mtf = probe_gps_mtf(vec.data(), n);
                RangeEnc enc;
                std::vector<int64_t> dummy;
                code_gps_time<RangeEnc, true, FAST>(enc, vec.data(), dummy, n,
                                                    ret_num.empty() ? nullptr : ret_num.data(),
                                                    num_ret.empty() ? nullptr : num_ret.data(),
                                                    use_mtf);
                auto bs_gps = enc.finish();
                size_t best_sz = bs_gps.size() + 6;
                int best_kind = 0; // 0=gps_pll/mtf, 1=diff-discrete(gmode=2), 2=spatial(order-free), 3=raw
                if (raw_limit < best_sz) { best_sz = raw_limit; best_kind = 3; }

                // Candidate B: 1st-diff discrete symbol coder when unique deltas <= 256 (crushes plane.laz!)
                std::vector<int64_t> dg_alph;
                std::vector<uint8_t> bs_dd;
                int64_t dd_amn = 0; uint8_t dd_aw = 1;
                if (n >= 32) {
                    std::vector<int64_t> dgs(n - 1);
                    for (size_t i = 1; i < n; ++i) dgs[i - 1] = (int64_t)((uint64_t)vec[i] - (uint64_t)vec[i - 1]);
                    if (collect_small_alphabet(dgs.data(), dgs.size(), dg_alph, 256) &&
                        dg_alph.size() * 8 < n) {
                        DiscreteAux daux;
                        if (!ret_num.empty()) { daux.ret_num = ret_num.data(); daux.num_ret = num_ret.data(); }
                        RangeEnc enc_dd;
                        code_discrete_col<RangeEnc, true, FAST>(enc_dd, dgs.data(), dummy, dgs.size(), dg_alph, daux);
                        bs_dd = enc_dd.finish();
                        dd_aw = natural_raw_width(dg_alph.data(), dg_alph.size(), dd_amn);
                        size_t dd_sz = 1 + 1 + 8 + 2 + 9 + dg_alph.size() * (size_t)dd_aw + 4 + bs_dd.size();
                        if (dd_sz < best_sz) { best_sz = dd_sz; best_kind = 1; }
                    }
                }

                // Candidate C: in --order-free (Morton order), spatial 3D hash predicts flightline gps_time!
                std::vector<uint8_t> bs_sp;
                uint8_t sp_flags = 0;
                if (order_free && after_geom && X_ptr) {
                    SpatialAttrAux saux;
                    saux.use_spatial = true;
                    saux.X = X_ptr; saux.Y = Y_ptr; saux.Z = Z_ptr; saux.sx = sx; saux.sy = sy;
                    if (!ret_num.empty()) { saux.ret_num = ret_num.data(); saux.num_ret = num_ret.data(); }
                    sp_flags = 1u;
                    RangeEnc enc_sp;
                    code_spatial_attr<RangeEnc, true, FAST>(enc_sp, vec.data(), dummy, n, saux);
                    bs_sp = enc_sp.finish();
                    size_t sp_sz = 1 + 1 + 4 + bs_sp.size();
                    if (sp_sz < best_sz) { best_sz = sp_sz; best_kind = 2; }
                }

                if (best_kind == 0) {
                    body.u8(CM_GPSTIME);
                    body.u8(use_mtf ? 1u : 0u);
                    body.bytes(bs_gps);
                } else if (best_kind == 1) {
                    body.u8(CM_GPSTIME);
                    body.u8(2u);
                    body.i64(vec[0]);
                    body.u16((uint16_t)dg_alph.size());
                    write_raw_w(body, dg_alph.data(), dg_alph.size(), dd_amn, dd_aw);
                    body.bytes(bs_dd);
                } else if (best_kind == 2) {
                    body.u8(CM_SPATIAL);
                    body.u8(sp_flags);
                    body.bytes(bs_sp);
                } else {
                    body.u8(CM_RAW_W);
                    write_raw_w(body, vec.data(), n, raw_mn, raw_w);
                }
                register_meta();
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) breakdown->push_back({nm, sz});
                return;
            }

            size_t disc_cap = (nm == "bit_fields" || nm == "classification" || nm == "point_source_id" ||
                               nm == "user_data" || nm == "scan_angle" || nm == "scan_angle_rank" ||
                               nm == "Deviation" || nm == "return_number" || nm == "number_of_returns")
                              ? 256 : 64;
            std::vector<int64_t> alph;
            bool try_disc = (ref_idx < 0) && (nm != "intensity") && collect_small_alphabet(vec.data(), n, alph, disc_cap);
            if (try_disc && alph.size() > 64 && alph.size() * 8 > n) try_disc = false;
            if (try_disc && nm.rfind("wave_packet#", 0) == 0 && alph.size() > 64) try_disc = false;

            if (try_disc) {
                uint8_t dflags = 0;
                if (nm == "bit_fields") dflags |= 1u;
                bool want_sp = !FAST && after_geom && X_ptr && (nm == "classification" || nm == "user_data" ||
                               probe_spatial_helpful(vec.data(), nullptr, X_ptr, Y_ptr, Z_ptr, n, sx, sy));
                if (FAST && after_geom && X_ptr && nm == "classification") want_sp = true;
                if (want_sp) dflags |= 2u;
                if (!class_id.empty() && nm != "classification") dflags |= 4u;
                if (!bf_hash.empty() && nm != "bit_fields") dflags |= 8u;

                DiscreteAux daux;
                daux.is_bit_fields = (dflags & 1u) != 0;
                daux.use_spatial = (dflags & 2u) != 0;
                if (daux.use_spatial) { daux.X = X_ptr; daux.Y = Y_ptr; daux.Z = Z_ptr; daux.sx = sx; daux.sy = sy; }
                if (!ret_num.empty()) { daux.ret_num = ret_num.data(); daux.num_ret = num_ret.data(); }
                if (dflags & 4u) daux.class_id = class_id.data();
                if (dflags & 8u) daux.bf_hash = bf_hash.data();

                RangeEnc enc;
                std::vector<int64_t> dummy;
                code_discrete_col<RangeEnc, true, FAST>(enc, vec.data(), dummy, n, alph, daux);
                auto bs = enc.finish();
                int64_t amn = 0;
                uint8_t aw = natural_raw_width(alph.data(), alph.size(), amn);
                size_t disc_total = 3 + 9 + alph.size() * (size_t)aw + 4 + bs.size();
                if (disc_total < raw_limit) {
                    body.u8(CM_DISCRETE);
                    body.u16((uint16_t)alph.size());
                    write_raw_w(body, alph.data(), alph.size(), amn, aw);
                    body.u8(dflags);
                    body.bytes(bs);
                } else {
                    body.u8(CM_RAW_W);
                    write_raw_w(body, vec.data(), n, raw_mn, raw_w);
                }
                register_meta();
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) breakdown->push_back({nm, sz});
                return;
            }

            const int64_t* ref_ptr = (ref_idx >= 0) ? decoded_cont[(size_t)ref_idx].second : nullptr;
            std::vector<int64_t> ord_vec;
            const int64_t* enc_ptr = vec.data();
            uint8_t ord_flags = 0;
            if (ref_idx < 0 && fr.coldiv.find(nm) == fr.coldiv.end()) {
                const pcc::ColSpec* spc = fr.spec(nm);
                if (spc && (spc->ftype == pcc::FType::F32 || spc->ftype == pcc::FType::F64)) {
                    bool is_f32 = (spc->ftype == pcc::FType::F32);
                    if (probe_ieee_ord_helpful(vec.data(), n, is_f32)) {
                        ord_vec.resize(n);
                        for (size_t i = 0; i < n; ++i)
                            ord_vec[i] = is_f32 ? f32bits_to_ord(vec[i]) : f64bits_to_ord(vec[i]);
                        enc_ptr = ord_vec.data();
                        ord_flags = is_f32 ? 8u : 16u;
                    }
                }
            }
            if (has_sensor_grid && after_geom && !GPU && ref_idx < 0 && ord_flags == 0 && nm == "intensity") {
                auto sblob = SensorGridAttrCheckerboardCodec::encode(sensor_grid, enc_ptr);
                if (4 + sblob.size() < raw_limit) {
                    body.u8(CM_SENSOR_2D);
                    body.bytes(sblob);
                    register_meta();
                    size_t sz = body.buf.size() - before;
                    out_attr_bytes += sz;
                    if (breakdown) breakdown->push_back({nm + "(PCC4-2D)", sz});
                    return;
                }
            }
            bool use_sp = !FAST && after_geom && X_ptr &&
                          probe_spatial_helpful(enc_ptr, ref_ptr, X_ptr, Y_ptr, Z_ptr, n, sx, sy);
            uint8_t sflags = (use_sp ? 1u : 0u) | ord_flags;
            if (ref_idx >= 0) sflags |= 2u;
            if (!class_id.empty()) sflags |= 4u;

            SpatialAttrAux saux;
            saux.use_spatial = use_sp;
            if (use_sp) { saux.X = X_ptr; saux.Y = Y_ptr; saux.Z = Z_ptr; saux.sx = sx; saux.sy = sy; }
            if (!ret_num.empty()) { saux.ret_num = ret_num.data(); saux.num_ret = num_ret.data(); }
            if (sflags & 4u) saux.class_id = class_id.data();
            saux.ref_col = ref_ptr;

            RangeEnc enc;
            std::vector<int64_t> dummy;
            code_spatial_attr<RangeEnc, true, FAST>(enc, enc_ptr, dummy, n, saux);
            auto bs = enc.finish();
            size_t sp_total = 1 + (ref_idx >= 0 ? 2 : 0) + 4 + bs.size();
            if (sp_total < raw_limit) {
                body.u8(CM_SPATIAL);
                body.u8(sflags);
                if (ref_idx >= 0) body.u16((uint16_t)ref_idx);
                body.bytes(bs);
            } else {
                body.u8(CM_RAW_W);
                write_raw_w(body, vec.data(), n, raw_mn, raw_w);
            }
            register_meta();
            size_t sz = body.buf.size() - before;
            out_attr_bytes += sz;
            if (breakdown) breakdown->push_back({nm + (sp_total >= raw_limit ? "(raw)" : (ref_idx >= 0 ? "(ref)" : "")), sz});
        };

        auto emit_geometry = [&]() {
            body.u8(has_geom ? 1 : 0);
            if (!has_geom) return;
            const auto& vX = get_slice_raw(fr.geom[0]);
            const auto& vY = get_slice_raw(fr.geom[1]);
            const auto& vZ = get_slice_raw(fr.geom[2]);
            done.insert(fr.geom[0]); done.insert(fr.geom[1]); done.insert(fr.geom[2]);

            std::vector<int64_t> qX, qY, qZ;
            const int64_t *eX = vX.data(), *eY = vY.data(), *eZ = vZ.data();
            if (is_lossy) {
                qX.resize(n); qY.resize(n); qZ.resize(n);
                auto& rX = col_data["__rec_X__"]; rX.resize(n);
                auto& rY = col_data["__rec_Y__"]; rY.resize(n);
                auto& rZ = col_data["__rec_Z__"]; rZ.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    qX[i] = round_div_pos(vX[i], qstep[0]);
                    qY[i] = round_div_pos(vY[i], qstep[1]);
                    qZ[i] = round_div_pos(vZ[i], qstep[2]);
                    rX[i] = qX[i] * qstep[0]; rY[i] = qY[i] * qstep[1]; rZ[i] = qZ[i] * qstep[2];
                    double ex = (double)(rX[i] - vX[i]) * fr.scale[0];
                    double ey = (double)(rY[i] - vY[i]) * fr.scale[1];
                    double ez = (double)(rZ[i] - vZ[i]) * fr.scale[2];
                    double e2 = ex * ex + ey * ey + ez * ez;
                    if (e2 > out_max_err2) out_max_err2 = e2;
                    out_sum_err2 += e2;
                }
                eX = qX.data(); eY = qY.data(); eZ = qZ.data();
                X_ptr = rX.data(); Y_ptr = rY.data(); Z_ptr = rZ.data();
            } else {
                X_ptr = vX.data(); Y_ptr = vY.data(); Z_ptr = vZ.data();
            }
            uint8_t geom_ord_mask = 0;
            if (!is_lossy && (use_f32_ord || use_f64_ord)) {
                bool mx = probe_ieee_ord_helpful(vX.data(), n, use_f32_ord);
                bool my = probe_ieee_ord_helpful(vY.data(), n, use_f32_ord);
                bool mz = probe_ieee_ord_helpful(vZ.data(), n, use_f32_ord);
                geom_ord_mask = (mx ? 1u : 0u) | (my ? 2u : 0u) | (mz ? 4u : 0u);
                if (geom_ord_mask) {
                    if (mx) { qX.resize(n); for (size_t i = 0; i < n; ++i) qX[i] = use_f32_ord ? f32bits_to_ord(vX[i]) : f64bits_to_ord(vX[i]); eX = qX.data(); }
                    if (my) { qY.resize(n); for (size_t i = 0; i < n; ++i) qY[i] = use_f32_ord ? f32bits_to_ord(vY[i]) : f64bits_to_ord(vY[i]); eY = qY.data(); }
                    if (mz) { qZ.resize(n); for (size_t i = 0; i < n; ++i) qZ[i] = use_f32_ord ? f32bits_to_ord(vZ[i]) : f64bits_to_ord(vZ[i]); eZ = qZ.data(); }
                }
            }

            // Compute exact chunk bounding box on reconstructed integer coordinates!
            if (n > 0) {
                out_min_xyz[0] = out_max_xyz[0] = X_ptr[0];
                out_min_xyz[1] = out_max_xyz[1] = Y_ptr[0];
                out_min_xyz[2] = out_max_xyz[2] = Z_ptr[0];
                for (size_t i = 1; i < n; ++i) {
                    if (X_ptr[i] < out_min_xyz[0]) out_min_xyz[0] = X_ptr[i];
                    if (X_ptr[i] > out_max_xyz[0]) out_max_xyz[0] = X_ptr[i];
                    if (Y_ptr[i] < out_min_xyz[1]) out_min_xyz[1] = Y_ptr[i];
                    if (Y_ptr[i] > out_max_xyz[1]) out_max_xyz[1] = Y_ptr[i];
                    if (Z_ptr[i] < out_min_xyz[2]) out_min_xyz[2] = Z_ptr[i];
                    if (Z_ptr[i] > out_max_xyz[2]) out_max_xyz[2] = Z_ptr[i];
                }
            }

            sx = choose_axis_shift(X_ptr, n);
            sy = choose_axis_shift(Y_ptr, n);
            body.u8((uint8_t)(sx & 0xFF));
            body.u8((uint8_t)(sy & 0xFF));
            if (use_f32_ord || use_f64_ord) body.u8(geom_ord_mask);

            if (order_free) {
                bool use_oct = fits_octree32(eX, eY, eZ, n);
                body.u8(use_oct ? 1u : 0u);
                if (use_oct) {
                    std::vector<uint8_t> gblob;
                    if constexpr (GPU) {
                        if (pcc4_gpu::OctGpuPcc4::fits_u21_after_gcd(eX, eY, eZ, n)) {
#ifdef PCC3_USE_CUDA
                            auto raw_oct = pcc3_gpu::cuda_oct_gpu_encode(eX, eY, eZ, n, &perm);
#else
                            auto raw_oct = pcc4_gpu::OctGpuPcc4::encode(eX, eY, eZ, n, &perm);
#endif
                            gblob.reserve(4 + raw_oct.size());
                            gblob.push_back('O'); gblob.push_back('G'); gblob.push_back('4'); gblob.push_back(1u);
                            gblob.insert(gblob.end(), raw_oct.begin(), raw_oct.end());
                            if (breakdown) breakdown->push_back({"GEOM(PCC4-OctGPU)", gblob.size()});
                        } else {
                            gblob = OctreeMixCodec::encode_set(eX, eY, eZ, n, &perm);
                            if (breakdown) breakdown->push_back({"GEOM(Octree-Mix)", gblob.size()});
                        }
                    } else if constexpr (!FAST) {
                        auto raw_oct = pcc4::OctreeCheckerboardV6::encode_set(eX, eY, eZ, n, &perm, true);
                        gblob.reserve(4 + raw_oct.size());
                        gblob.push_back('O'); gblob.push_back('C'); gblob.push_back('6'); gblob.push_back(1u);
                        gblob.insert(gblob.end(), raw_oct.begin(), raw_oct.end());
                        if (breakdown) breakdown->push_back({"GEOM(PCC6-OctRG)", gblob.size()});
                    } else {
                        gblob = OctreeMixCodec::encode_set(eX, eY, eZ, n, &perm);
                        if (breakdown) breakdown->push_back({"GEOM(Octree-Mix)", gblob.size()});
                    }
                    body.bytes(gblob);
                    out_geom_bytes = gblob.size() + 8;
                    // Permute X_ptr, Y_ptr, Z_ptr to exact octree decode order for downstream spatial attributes!
                    auto& pX = col_data["__perm_X__"]; pX.resize(n);
                    auto& pY = col_data["__perm_Y__"]; pY.resize(n);
                    auto& pZ = col_data["__perm_Z__"]; pZ.resize(n);
                    for (size_t i = 0; i < n; ++i) {
                        pX[i] = X_ptr[perm[i]]; pY[i] = Y_ptr[perm[i]]; pZ[i] = Z_ptr[perm[i]];
                    }
                    X_ptr = pX.data(); Y_ptr = pY.data(); Z_ptr = pZ.data();
                    return;
                }
            }

            if constexpr (GPU) {
                if (!is_lossy && geom_ord_mask == 0) {
                    std::vector<uint8_t> slg;
                    if (slgpu::SensorLatticeGpuCodec::encode(eX, eY, eZ, n, slg, 2)) {
                        ByteWriter gw;
                        gw.u8(2u); // PCC4-SensorLattice-GPU 2-Wave 128-stream rANS!
                        gw.bytes(slg);
                        body.bytes(gw.buf);
                        out_geom_bytes = gw.buf.size() + 7;
                        if (breakdown) breakdown->push_back({"GEOM(PCC4-GPU)", gw.buf.size()});
                        return;
                    }
                }
                pcc3_gpu::T2GeomAux gaux;
                if (!ret_num.empty()) { gaux.ret_num = ret_num.data(); gaux.num_ret = num_ret.data(); }
                gaux.gps_time = gps_ptr;
                bool is_orig = (fr.source_kind == "kitti") || detect_origin_lidar(eX, eY, eZ, n);
                gaux.is_orig = is_orig ? 1u : 0u;
                auto enc = pcc3_gpu::t2_geom_encode_auto(eX, eY, eZ, n, gaux);
                ByteWriter gw;
                gw.u8(is_orig ? 1u : 0u);
                write_t2_encoded(gw, enc);
                body.bytes(gw.buf);
                out_geom_bytes = gw.buf.size() + 7;
                if (breakdown) breakdown->push_back({"GEOM(GPU-rANS)", gw.buf.size()});
                return;
            }

            if (!is_lossy && geom_ord_mask == 0) {
                std::vector<uint8_t> sl_blob;
                if (SensorLatticeCheckerboardCodec::encode<FAST>(eX, eY, eZ, n, sl_blob, &sensor_grid)) {
                    std::vector<uint8_t> gblob;
                    gblob.reserve(4 + sl_blob.size());
                    gblob.push_back('S'); gblob.push_back('L'); gblob.push_back('4'); gblob.push_back(1u);
                    gblob.insert(gblob.end(), sl_blob.begin(), sl_blob.end());
                    has_sensor_grid = true;
                    body.bytes(gblob);
                    out_geom_bytes = gblob.size() + 7;
                    if (breakdown) breakdown->push_back({"GEOM(PCC4-SL)", gblob.size()});
                    return;
                }
            }

            GeomAux gaux;
            if (!ret_num.empty()) { gaux.ret_num = ret_num.data(); gaux.num_ret = num_ret.data(); }
            gaux.gps_time = gps_ptr;
            gaux.cell_shift_x = choose_axis_shift(eX, n);
            gaux.cell_shift_y = choose_axis_shift(eY, n);
            gaux.fast_mode = FAST;
            if (fr.source_kind == "kitti") gaux.origin_lidar = true;

            auto gblob = GeomRccdCodec::encode(eX, eY, eZ, n, gaux);
            body.bytes(gblob);
            out_geom_bytes = gblob.size() + 7;
            if (breakdown) breakdown->push_back({"GEOM(X,Y,Z)", gblob.size()});
        };

        if (order_free) {
            // Order-free DAG: Geometry FIRST (Octree-Mix -> Morton/BFS order perm), then ALL attributes!
            emit_geometry();
            uint32_t s1_pos = (uint32_t)body.buf.size();
            body.u32(0);
            uint32_t s1_cnt = 0;
            for (const auto& nm : stage1_order) {
                if (has_col(nm) && !done.count(nm)) { emit_single_col(nm, true); ++s1_cnt; }
            }
            for (int i = 0; i < 4; ++i) body.buf[s1_pos + i] = (uint8_t)((s1_cnt >> (i * 8)) & 0xFF);
        } else {
            // Order-preserving Physical DAG: Stage 1 (scan metadata) -> Stage 2 (Geometry) -> Stage 3 (spatial attrs)
            uint32_t s1_pos = (uint32_t)body.buf.size();
            body.u32(0);
            uint32_t s1_cnt = 0;
            for (const auto& nm : stage1_order) {
                if (has_col(nm) && !done.count(nm)) { emit_single_col(nm, false); ++s1_cnt; }
            }
            for (int i = 0; i < 4; ++i) body.buf[s1_pos + i] = (uint8_t)((s1_cnt >> (i * 8)) & 0xFF);
            emit_geometry();
        }

        // Stage 3
        uint32_t s3_pos = (uint32_t)body.buf.size();
        body.u32(0);
        uint32_t s3_cnt = 0;
        for (const auto& nm : stage3_priority) {
            if (has_col(nm) && !done.count(nm)) { emit_single_col(nm, true); ++s3_cnt; }
        }

        if (has_col("red") && has_col("green") && has_col("blue") &&
            !done.count("red") && !done.count("green") && !done.count("blue") &&
            fr.col.at("red").w != 0 && fr.col.at("green").w != 0 && fr.col.at("blue").w != 0) {
            done.insert("red"); done.insert("green"); done.insert("blue");
            const auto& vR = get_slice_raw("red");
            const auto& vG = get_slice_raw("green");
            const auto& vB = get_slice_raw("blue");
            size_t before = body.buf.size();
            if constexpr (GPU) {
                if (order_free && X_ptr != nullptr && n >= 256 &&
                    pcc4_gpu::RgbLodGpuPcc4::is_u8_rgb(vR.data(), vG.data(), vB.data(), n) &&
                    pcc4_gpu::RgbLodGpuPcc4::fits_u21(X_ptr, Y_ptr, Z_ptr, n)) {
                    std::vector<int64_t> chY;
                    int cp_probe = pcc4::LodCheckerboardRgbV4::probe_copy_mode(
                        X_ptr, Y_ptr, Z_ptr, vR.data(), vG.data(), vB.data(), n);
                    auto rblob = pcc4_gpu::RgbLodGpuPcc7::encode(
                        X_ptr, Y_ptr, Z_ptr, vR.data(), vG.data(), vB.data(), chY, n, cp_probe);
                    body.str("RGB");
                    body.u8(CM_GPU_RGB_LOD_P7);
                    body.bytes(rblob);
                    col_data["__luma_Y__"] = std::move(chY);
                    decoded_cont.push_back({"__luma_Y__", col_data["__luma_Y__"].data()});
                    decoded_cont.push_back({"red", vR.data()});
                    decoded_cont.push_back({"green", vG.data()});
                    decoded_cont.push_back({"blue", vB.data()});
                    ++s3_cnt;
                    size_t sz = body.buf.size() - before;
                    out_attr_bytes += sz;
                    if (breakdown) breakdown->push_back({"RGB(PCC7-LoD-GPU)", sz});
                } else {
                    std::vector<int64_t> chY(n), chCo(n), chCg(n);
                    for (size_t i = 0; i < n; ++i) {
                        int64_t r = vR[i], g = vG[i], b = vB[i];
                        int64_t co = r - b, t = b + (co >> 1), cg = g - t, y = t + (cg >> 1);
                        chY[i] = y; chCo[i] = co; chCg[i] = cg;
                    }
                    auto sY  = pcc3_gpu::t2_col_encode_auto(chY.data(),  n, 1, nullptr);
                    auto sCo = pcc3_gpu::t2_col_encode_auto(chCo.data(), n, 1, nullptr);
                    auto sCg = pcc3_gpu::t2_col_encode_auto(chCg.data(), n, 1, nullptr);
                    ByteWriter gw;
                    write_t2_encoded(gw, sY);
                    write_t2_encoded(gw, sCo);
                    write_t2_encoded(gw, sCg);
                    body.str("RGB");
                    body.u8(CM_GPU_RGB);
                    body.bytes(gw.buf);
                    col_data["__luma_Y__"] = std::move(chY);
                    decoded_cont.push_back({"__luma_Y__", col_data["__luma_Y__"].data()});
                    decoded_cont.push_back({"red", vR.data()});
                    decoded_cont.push_back({"green", vG.data()});
                    decoded_cont.push_back({"blue", vB.data()});
                    ++s3_cnt;
                    size_t sz = body.buf.size() - before;
                    out_attr_bytes += sz;
                    if (breakdown) breakdown->push_back({"RGB(GPU-YCoCg)", sz});
                }
            } else {
            bool use_p4_lod = (!FAST && order_free && X_ptr != nullptr && n >= 256 &&
                               pcc4::LodCheckerboardRgbV3::is_u8_rgb(vR.data(), vG.data(), vB.data(), n));
            if (use_p4_lod) {
                int cp_probe = pcc4::LodCheckerboardRgbV4::probe_copy_mode(
                    X_ptr, Y_ptr, Z_ptr, vR.data(), vG.data(), vB.data(), n);
                bool use_copy = false;
                std::vector<uint8_t> bs;
                std::vector<int64_t> dR, dG, dB, chY;
                auto run_enc = [&](RangeEnc& e, std::vector<int64_t>& y_out, bool cp) {
                    pcc4::LodCheckerboardRgbV5::process<RangeEnc, true>(
                        e, X_ptr, Y_ptr, Z_ptr, vR.data(), vG.data(), vB.data(),
                        dR, dG, dB, y_out, n, cp);
                };
                if (cp_probe >= 0) {
                    use_copy = (cp_probe == 1);
                    RangeEnc enc;
                    run_enc(enc, chY, use_copy);
                    bs = enc.finish();
                } else {
                    RangeEnc enc0, enc1;
                    std::vector<int64_t> chY0, chY1;
                    run_enc(enc0, chY0, false);
                    auto bs0 = enc0.finish();
                    run_enc(enc1, chY1, true);
                    auto bs1 = enc1.finish();
                    if (bs1.size() < bs0.size()) {
                        use_copy = true; bs = std::move(bs1); chY = std::move(chY1);
                    } else {
                        use_copy = false; bs = std::move(bs0); chY = std::move(chY0);
                    }
                }
                body.str("RGB");
                body.u8(CM_RGB_LOD_P7);
                body.u8(use_copy ? 1u : 0u);
                body.bytes(bs);
                col_data["__luma_Y__"] = std::move(chY);
                decoded_cont.push_back({"__luma_Y__", col_data["__luma_Y__"].data()});
                decoded_cont.push_back({"red", vR.data()});
                decoded_cont.push_back({"green", vG.data()});
                decoded_cont.push_back({"blue", vB.data()});
                ++s3_cnt;
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) {
                    const char* lbl = use_copy ? "RGB(PCC7-ARMA+3DLZ)" : "RGB(PCC7-ARMA)";
                    breakdown->push_back({lbl, sz});
                }
            } else {
                bool rgb_sp = !FAST && (X_ptr != nullptr) &&
                              probe_spatial_helpful(vG.data(), nullptr, X_ptr, Y_ptr, Z_ptr, n, sx, sy);
                body.str("RGB");
                body.u8(CM_RGB_GRP);
                body.u8(rgb_sp ? 1u : 0u);
                RangeEnc enc;
                std::vector<int64_t> dR, dG, dB, chY;
                code_rgb_ycocg_joint<RangeEnc, true, FAST>(enc, vR.data(), vG.data(), vB.data(),
                                                           dR, dG, dB, chY, n,
                                                           X_ptr, Y_ptr, Z_ptr,
                                                           ret_num.empty() ? nullptr : ret_num.data(),
                                                           num_ret.empty() ? nullptr : num_ret.data(),
                                                           sx, sy, rgb_sp);
                auto bs = enc.finish();
                body.bytes(bs);
                col_data["__luma_Y__"] = std::move(chY);
                decoded_cont.push_back({"__luma_Y__", col_data["__luma_Y__"].data()});
                decoded_cont.push_back({"red", vR.data()});
                decoded_cont.push_back({"green", vG.data()});
                decoded_cont.push_back({"blue", vB.data()});
                ++s3_cnt;
                size_t sz = body.buf.size() - before;
                out_attr_bytes += sz;
                if (breakdown) breakdown->push_back({"RGB(YCoCg-R)", sz});
            }
            }
        }

        for (const auto& sp : fr.schema) {
            if (has_col(sp.name) && !done.count(sp.name)) { emit_single_col(sp.name, true); ++s3_cnt; }
        }
        for (const auto& kv : fr.col) {
            if (!done.count(kv.first)) { emit_single_col(kv.first, true); ++s3_cnt; }
        }
        for (int i = 0; i < 4; ++i) body.buf[s3_pos + i] = (uint8_t)((s3_cnt >> (i * 8)) & 0xFF);
        return body.buf;
    }

    template <int PROF>
    static bool unpack_chunk(const uint8_t* data, size_t len, size_t n,
                             const std::string geom[3], const std::string& geom_repr,
                             const std::string& source_kind,
                             const int64_t qstep[3], bool is_lossy, bool order_free,
                             std::unordered_map<std::string, std::vector<int64_t>>& col_vecs,
                             std::string& err) {
        constexpr bool FAST = (PROF == 1);
        constexpr bool GPU  = (PROF == 2);
        ByteReader rd(data, len);
        const bool use_f32_ord = (geom_repr == "f32bits");
        const bool use_f64_ord = (geom_repr == "f64bits");
        std::vector<std::pair<std::string, const int64_t*>> decoded_cont;
        std::vector<uint8_t> ret_num, num_ret, bf_hash, class_id;
        std::vector<int64_t> luma_y_keep;
        const int64_t* gps_ptr = nullptr;
        const int64_t* X_ptr = nullptr;
        const int64_t* Y_ptr = nullptr;
        const int64_t* Z_ptr = nullptr;
        int32_t sx = 8, sy = 8;
        SensorGridMap sensor_grid;
        bool has_sensor_grid = false;

        auto register_meta_dec = [&](const std::string& nm) {
            bool is_meta = (nm == "bit_fields" || nm == "gps_time" || nm == "classification" || nm == "point_source_id");
            const auto& bv = col_vecs[nm];
            if (nm == "bit_fields") {
                ret_num.resize(n); num_ret.resize(n); bf_hash.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    uint64_t v = (uint64_t)bv[i];
                    ret_num[i] = (uint8_t)(v & 0xFu);
                    num_ret[i] = (uint8_t)((v >> 4) & 0xFu);
                    bf_hash[i] = (uint8_t)(v & 31u);
                }
            } else if (nm == "classification") {
                class_id.resize(n);
                for (size_t i = 0; i < n; ++i) class_id[i] = (uint8_t)(bv[i] & 31u);
            } else if (nm == "gps_time") {
                gps_ptr = bv.data();
            }
            if (!is_meta) decoded_cont.push_back({nm, bv.data()});
        };

        auto decode_item = [&]() -> bool {
            std::string nm = rd.str();
            uint8_t mode = rd.u8();
            if (!rd.ok) return false;

            if (mode == CM_CONST) {
                int64_t cv = rd.i64();
                col_vecs[nm].assign(n, cv);
                return rd.ok;
            }
            if (mode == CM_DUP) {
                uint16_t ridx = rd.u16();
                if (!rd.ok || ridx >= decoded_cont.size()) return false;
                const int64_t* src = decoded_cont[ridx].second;
                col_vecs[nm].assign(src, src + n);
                decoded_cont.push_back({nm, col_vecs[nm].data()});
                return true;
            }
            if (mode == CM_RAW_W) {
                std::vector<int64_t> vec;
                if (!read_raw_w(rd, n, vec)) return false;
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_GPSTIME) {
                uint8_t gmode = rd.u8();
                if (gmode == 2u) {
                    int64_t v0 = rd.i64();
                    uint16_t asz = rd.u16();
                    std::vector<int64_t> alph;
                    if (!read_raw_w(rd, asz, alph)) return false;
                    auto bs = rd.bytes();
                    if (!rd.ok) return false;
                    std::vector<int64_t> vec(n);
                    if (n > 0) vec[0] = v0;
                    if (n > 1) {
                        DiscreteAux daux;
                        if (!ret_num.empty()) { daux.ret_num = ret_num.data(); daux.num_ret = num_ret.data(); }
                        RangeDec dec(bs.data(), bs.size());
                        std::vector<int64_t> dgs;
                        code_discrete_col<RangeDec, false, FAST>(dec, nullptr, dgs, n - 1, alph, daux);
                        for (size_t i = 1; i < n; ++i) vec[i] = (int64_t)((uint64_t)vec[i - 1] + (uint64_t)dgs[i - 1]);
                    }
                    col_vecs[nm] = std::move(vec);
                    register_meta_dec(nm);
                    return true;
                }
                auto bs = rd.bytes();
                if (!rd.ok) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vec;
                code_gps_time<RangeDec, false, FAST>(dec, nullptr, vec, n,
                                                     ret_num.empty() ? nullptr : ret_num.data(),
                                                     num_ret.empty() ? nullptr : num_ret.data(),
                                                     gmode != 0);
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_DISCRETE) {
                uint16_t asz = rd.u16();
                std::vector<int64_t> alph;
                if (!read_raw_w(rd, asz, alph)) return false;
                uint8_t dflags = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok) return false;

                DiscreteAux daux;
                daux.is_bit_fields = (dflags & 1u) != 0;
                daux.use_spatial = (dflags & 2u) != 0;
                if (daux.use_spatial) { daux.X = X_ptr; daux.Y = Y_ptr; daux.Z = Z_ptr; daux.sx = sx; daux.sy = sy; }
                if (!ret_num.empty()) { daux.ret_num = ret_num.data(); daux.num_ret = num_ret.data(); }
                if (dflags & 4u) daux.class_id = class_id.data();
                if (dflags & 8u) daux.bf_hash = bf_hash.data();

                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vec;
                code_discrete_col<RangeDec, false, FAST>(dec, nullptr, vec, n, alph, daux);
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_SPATIAL) {
                uint8_t sflags = rd.u8();
                int ref_idx = -1;
                if (sflags & 2u) ref_idx = (int)rd.u16();
                auto bs = rd.bytes();
                if (!rd.ok || ref_idx >= (int)decoded_cont.size()) return false;

                SpatialAttrAux saux;
                saux.use_spatial = (sflags & 1u) != 0;
                if (saux.use_spatial) { saux.X = X_ptr; saux.Y = Y_ptr; saux.Z = Z_ptr; saux.sx = sx; saux.sy = sy; }
                if (!ret_num.empty()) { saux.ret_num = ret_num.data(); saux.num_ret = num_ret.data(); }
                if (sflags & 4u) saux.class_id = class_id.data();
                if (ref_idx >= 0) saux.ref_col = decoded_cont[(size_t)ref_idx].second;

                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vec;
                code_spatial_attr<RangeDec, false, FAST>(dec, nullptr, vec, n, saux);
                if (sflags & 8u) {
                    for (size_t i = 0; i < n; ++i) vec[i] = ord_to_f32bits(vec[i]);
                } else if (sflags & 16u) {
                    for (size_t i = 0; i < n; ++i) vec[i] = ord_to_f64bits(vec[i]);
                }
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_SENSOR_2D) {
                auto bs = rd.bytes();
                if (!rd.ok || !has_sensor_grid) return false;
                std::vector<int64_t> vec;
                SensorGridAttrCheckerboardCodec::decode(bs.data(), bs.size(), sensor_grid, vec);
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_RGB_LOD_P4) {
                auto bs = rd.bytes();
                if (!rd.ok || X_ptr == nullptr) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vR, vG, vB;
                pcc4::LodCheckerboardRgbV3::process<RangeDec, false>(
                    dec, X_ptr, Y_ptr, Z_ptr, nullptr, nullptr, nullptr,
                    vR, vG, vB, luma_y_keep, n);
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_RGB_LOD_P5) {
                uint8_t p5_flags = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok || X_ptr == nullptr) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vR, vG, vB;
                pcc4::LodCheckerboardRgbV4::process<RangeDec, false>(
                    dec, X_ptr, Y_ptr, Z_ptr, nullptr, nullptr, nullptr,
                    vR, vG, vB, luma_y_keep, n, (p5_flags & 1u) != 0);
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_RGB_LOD_P6) {
                uint8_t p6_flags = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok || X_ptr == nullptr) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vR, vG, vB;
                pcc4::LodCheckerboardRgbV4::process<RangeDec, false, true>(
                    dec, X_ptr, Y_ptr, Z_ptr, nullptr, nullptr, nullptr,
                    vR, vG, vB, luma_y_keep, n, (p6_flags & 1u) != 0);
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_RGB_LOD_P7) {
                uint8_t p7_flags = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok || X_ptr == nullptr) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vR, vG, vB;
                pcc4::LodCheckerboardRgbV5::process<RangeDec, false>(
                    dec, X_ptr, Y_ptr, Z_ptr, nullptr, nullptr, nullptr,
                    vR, vG, vB, luma_y_keep, n, (p7_flags & 1u) != 0);
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_RGB_GRP) {
                uint8_t rgb_sp = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vR, vG, vB;
                code_rgb_ycocg_joint<RangeDec, false, FAST>(dec, nullptr, nullptr, nullptr,
                                                            vR, vG, vB, luma_y_keep, n,
                                                            X_ptr, Y_ptr, Z_ptr,
                                                            ret_num.empty() ? nullptr : ret_num.data(),
                                                            num_ret.empty() ? nullptr : num_ret.data(),
                                                            sx, sy, rgb_sp != 0);
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_GPU_BYTE8) {
                auto gb = rd.bytes();
                if (!rd.ok) return false;
                ByteReader gr(gb.data(), gb.size());
                int64_t mn = gr.i64();
                pcc3_gpu::T2Encoded enc;
                if (!read_t2_encoded(gr, n, enc)) return false;
                std::vector<uint8_t> ob;
                pcc3_gpu::t2_byte8_decode_auto(enc, ob);
                std::vector<int64_t> vec(n);
                for (size_t i = 0; i < n; ++i) vec[i] = mn + (int64_t)ob[i];
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_GPU_COL) {
                auto gb = rd.bytes();
                if (!rd.ok) return false;
                ByteReader gr(gb.data(), gb.size());
                uint8_t pmode = gr.u8();
                uint8_t has_ref = gr.u8();
                int ref_idx = -1;
                if (has_ref) {
                    ref_idx = (int)gr.u16();
                    if (!gr.ok || ref_idx >= (int)decoded_cont.size()) return false;
                }
                pcc3_gpu::T2Encoded enc;
                if (!read_t2_encoded(gr, n, enc)) return false;
                const uint8_t* col_aux = nullptr;
                if (pmode == 3u) col_aux = ret_num.empty() ? nullptr : ret_num.data();
                else if (pmode == 4u) col_aux = class_id.empty() ? nullptr : class_id.data();
                std::vector<int64_t> vec;
                pcc3_gpu::t2_col_decode_auto(enc, pmode, col_aux, vec);
                if (ref_idx >= 0) {
                    const int64_t* rv = decoded_cont[(size_t)ref_idx].second;
                    for (size_t i = 0; i < n; ++i) vec[i] += rv[i];
                }
                col_vecs[nm] = std::move(vec);
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_GPU_RGB_LOD) {
                auto bs = rd.bytes();
                if (!rd.ok || X_ptr == nullptr) return false;
                std::vector<int64_t> vR, vG, vB;
#ifdef PCC3_USE_CUDA
                bool ok_rgb = pcc3_gpu::cuda_rgb_lod_gpu_decode(
                    bs.data(), bs.size(), X_ptr, Y_ptr, Z_ptr, n, vR, vG, vB, luma_y_keep);
#else
                bool ok_rgb = pcc4_gpu::RgbLodGpuPcc4::decode_cpu(
                    bs.data(), bs.size(), X_ptr, Y_ptr, Z_ptr, n, vR, vG, vB, luma_y_keep);
#endif
                if (!ok_rgb) return false;
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_GPU_RGB_LOD_P7) {
                auto bs = rd.bytes();
                if (!rd.ok || X_ptr == nullptr) return false;
                std::vector<int64_t> vR, vG, vB;
#ifdef PCC3_USE_CUDA
                bool ok_rgb = pcc3_gpu::cuda_rgb_lod_p7_gpu_decode(
                    bs.data(), bs.size(), X_ptr, Y_ptr, Z_ptr, n, vR, vG, vB, luma_y_keep);
#else
                bool ok_rgb = pcc4_gpu::RgbLodGpuPcc7::decode_cpu(
                    bs.data(), bs.size(), X_ptr, Y_ptr, Z_ptr, n, vR, vG, vB, luma_y_keep);
#endif
                if (!ok_rgb) return false;
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            if (mode == CM_GPU_RGB) {
                auto gb = rd.bytes();
                if (!rd.ok) return false;
                ByteReader gr(gb.data(), gb.size());
                pcc3_gpu::T2Encoded sY, sCo, sCg;
                if (!read_t2_encoded(gr, n, sY) || !read_t2_encoded(gr, n, sCo) || !read_t2_encoded(gr, n, sCg)) return false;
                std::vector<int64_t> chCo, chCg;
                pcc3_gpu::t2_col_decode_auto(sY,  1, nullptr, luma_y_keep);
                pcc3_gpu::t2_col_decode_auto(sCo, 1, nullptr, chCo);
                pcc3_gpu::t2_col_decode_auto(sCg, 1, nullptr, chCg);
                std::vector<int64_t> vR(n), vG(n), vB(n);
                for (size_t i = 0; i < n; ++i) {
                    int64_t y = luma_y_keep[i], co = chCo[i], cg = chCg[i];
                    int64_t t = y - (cg >> 1), g = cg + t, b = t - (co >> 1), r = b + co;
                    vR[i] = r; vG[i] = g; vB[i] = b;
                }
                decoded_cont.push_back({"__luma_Y__", luma_y_keep.data()});
                col_vecs["red"] = std::move(vR);
                col_vecs["green"] = std::move(vG);
                col_vecs["blue"] = std::move(vB);
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            return false;
        };

        auto decode_geometry = [&]() -> bool {
            uint8_t has_geom = rd.u8();
            if (!rd.ok) { err = "PCC3: truncated geom flag"; return false; }
            if (!has_geom) return true;
            sx = (int32_t)rd.u8();
            sy = (int32_t)rd.u8();
            uint8_t geom_ord_mask = (use_f32_ord || use_f64_ord) ? rd.u8() : 0u;
            bool use_oct = false;
            if (order_free) use_oct = (rd.u8() != 0);
            auto gblob = rd.bytes();
            if (!rd.ok) { err = "PCC3: truncated geom"; return false; }

            std::vector<int64_t> dX, dY, dZ;
            if (use_oct) {
                bool is_p4_oct_gpu = (gblob.size() >= 4 && gblob[0] == 'O' && gblob[1] == 'G' && gblob[2] == '4' && gblob[3] == 1u);
                bool is_p4_oct = (gblob.size() >= 4 && gblob[0] == 'O' && gblob[1] == 'C' && (gblob[2] == '4' || gblob[2] == '6') && gblob[3] == 1u);
                bool ok_oct = false;
                if (is_p4_oct_gpu) {
#ifdef PCC3_USE_CUDA
                    ok_oct = pcc3_gpu::cuda_oct_gpu_decode(gblob.data() + 4, gblob.size() - 4, dX, dY, dZ);
#else
                    ok_oct = pcc4_gpu::OctGpuPcc4::decode_cpu(gblob.data() + 4, gblob.size() - 4, dX, dY, dZ);
#endif
                } else if (is_p4_oct) {
                    ok_oct = pcc4::OctreeCheckerboardV6::decode_set(gblob.data() + 4, gblob.size() - 4, dX, dY, dZ);
                } else {
                    ok_oct = OctreeMixCodec::decode_set(gblob.data(), gblob.size(), dX, dY, dZ);
                }
                if (!ok_oct || dX.size() != n) {
                    err = "PCC3: octree geom decode failed";
                    return false;
                }
            } else if constexpr (GPU) {
                ByteReader gr(gblob.data(), gblob.size());
                uint8_t is_orig = gr.u8();
                if (is_orig == 2u) {
                    auto slg = gr.bytes();
                    if (!gr.ok) { err = "PCC3: truncated pcc4 gpu geom"; return false; }
#ifdef PCC3_USE_CUDA
                    if (!pcc3_gpu::cuda_sl_gpu_decode(slg.data(), slg.size(), n, dX, dY, dZ)) {
#else
                    if (!slgpu::SensorLatticeGpuCodec::decode_cpu(slg.data(), slg.size(), n, dX, dY, dZ)) {
#endif
                        err = "PCC3: pcc4 gpu geom decode failed";
                        return false;
                    }
                } else {
                    pcc3_gpu::T2Encoded enc;
                    if (!read_t2_encoded(gr, n, enc)) { err = "PCC3: truncated gpu geom"; return false; }
                    pcc3_gpu::T2GeomAux gaux;
                    if (!ret_num.empty()) { gaux.ret_num = ret_num.data(); gaux.num_ret = num_ret.data(); }
                    gaux.gps_time = gps_ptr;
                    gaux.is_orig  = is_orig;
                    pcc3_gpu::t2_geom_decode_auto(enc, gaux, dX, dY, dZ);
                }
            } else {
                if (gblob.size() >= 4 && gblob[0] == 'S' && gblob[1] == 'L' && gblob[2] == '4' && gblob[3] == 1u) {
                    SensorLatticeCheckerboardCodec::decode(gblob.data() + 4, gblob.size() - 4, n, dX, dY, dZ, &sensor_grid);
                    has_sensor_grid = true;
                } else {
                    GeomAux gaux;
                    if (!ret_num.empty()) { gaux.ret_num = ret_num.data(); gaux.num_ret = num_ret.data(); }
                    gaux.gps_time = gps_ptr;
                    if (source_kind == "kitti") gaux.origin_lidar = true;
                    if (!GeomRccdCodec::decode(gblob.data(), gblob.size(), n, dX, dY, dZ, gaux)) {
                        err = "PCC3: geom decode failed";
                        return false;
                    }
                }
            }
            if (is_lossy) {
                for (size_t i = 0; i < n; ++i) {
                    dX[i] *= qstep[0]; dY[i] *= qstep[1]; dZ[i] *= qstep[2];
                }
            } else if (geom_ord_mask) {
                if (geom_ord_mask & 1u) for (size_t i = 0; i < n; ++i) dX[i] = use_f32_ord ? ord_to_f32bits(dX[i]) : ord_to_f64bits(dX[i]);
                if (geom_ord_mask & 2u) for (size_t i = 0; i < n; ++i) dY[i] = use_f32_ord ? ord_to_f32bits(dY[i]) : ord_to_f64bits(dY[i]);
                if (geom_ord_mask & 4u) for (size_t i = 0; i < n; ++i) dZ[i] = use_f32_ord ? ord_to_f32bits(dZ[i]) : ord_to_f64bits(dZ[i]);
            }
            col_vecs[geom[0]] = std::move(dX);
            col_vecs[geom[1]] = std::move(dY);
            col_vecs[geom[2]] = std::move(dZ);
            X_ptr = col_vecs[geom[0]].data();
            Y_ptr = col_vecs[geom[1]].data();
            Z_ptr = col_vecs[geom[2]].data();
            return true;
        };

        if (order_free) {
            if (!decode_geometry()) return false;
            uint32_t s1_cnt = rd.u32();
            for (uint32_t i = 0; i < s1_cnt; ++i) {
                if (!decode_item()) { err = "PCC3: stage 1 decode error"; return false; }
            }
        } else {
            uint32_t s1_cnt = rd.u32();
            for (uint32_t i = 0; i < s1_cnt; ++i) {
                if (!decode_item()) { err = "PCC3: stage 1 decode error"; return false; }
            }
            if (!decode_geometry()) return false;
        }

        uint32_t s3_cnt = rd.u32();
        for (uint32_t i = 0; i < s3_cnt; ++i) {
            if (!decode_item()) { err = "PCC3: stage 3 decode error"; return false; }
        }
        return true;
    }
};

} // namespace pcc3
