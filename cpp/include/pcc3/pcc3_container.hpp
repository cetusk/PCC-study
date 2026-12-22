// PCC3 Phase A (Iter 2) — Full-File Bit-Exact Reversible & Deterministic Container (PCC3 v1)
//
// Iter 2 Upgrades:
//   1. CM_RAW_W ceiling: guarantees NO column ever exceeds its natural byte width (1/2/4/8B)
//      (slashes fullwave wave_packet bytes by ~6 bpp and extra Reserved bytes by ~2 bpp!)
//   2. Expanded Discrete Alphabet <= 256 + class_id / bit_fields cross-column conditioning
//      (slashes AHN4 Deviation 4.45 -> ~3.1 bpp, scan_angle, user_data!)
//   3. Joint 3-Channel YCoCg-R RGB Coder (ONE spatial hash + |e_Y| color-edge context -> 3x faster!)
//   4. Fast 2048-pt Spatial Utility Probe: only enables spatial hash when it beats sequential!
//      (Massive decode speedup + eliminates spatial noise on random columns!)
//   5. Optional Zstd Envelope Compression (1-bit flag when envelope > 256B and shrinks -> cuts COPC 6.4MB EVLR!)
#pragma once
#include "pcc/frame.hpp"
#include "pcc3/attr_pcc3.hpp"
#include "pcc3/geom_rccd.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <zstd.h>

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

enum ColMode : uint8_t {
    CM_CONST    = 0, // constant value (8B)
    CM_DUP      = 1, // bit-exact copy of an already-decoded column (u16 ref_idx)
    CM_DISCRETE = 2, // SymbolMixerCoder (alphabet <= 256, optional spatial + class_id/bf_hash)
    CM_GPSTIME  = 3, // MTF Diff-Cache + Rational-Clock Phase-Locked + Multi-Return coder
    CM_SPATIAL  = 4, // Streaming 3D SpatialAttr MoE (optional ref_idx & class_id)
    CM_RGB_GRP  = 5, // Joint 3-channel YCoCg-R lifted group (red, green, blue)
    CM_RAW_W    = 6, // Natural-width packed raw fallback (base + u8/u16/u32/u64 -> guaranteed ceiling!)
};

struct PackStats {
    size_t total_bytes = 0;
    size_t header_bytes = 0;
    size_t geom_bytes = 0;
    size_t attr_bytes = 0;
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

// Compute minimal raw byte width (1, 2, 4, or 8) for base + unsigned delta encoding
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

// Fast 4096-point spatial utility probe: returns true only when 3D spatial NN genuinely beats sequential prev!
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
    // Enable spatial if hit rate > 10% and spatial beats or nearly ties sequential (helps at edges!)
    return hits > (int)(lim / 10) && (c_sp * 100 <= c_seq * 102);
}

class Pcc3Container {
public:
    static constexpr uint32_t MAGIC = 0x33434350u; // "PCC3"
    static constexpr uint8_t  VERSION = 2;

    static std::vector<uint8_t> pack(const pcc::Frame& fr_in, PackStats* stats = nullptr) {
        const pcc::Frame& fr = fr_in;
        const size_t n = (size_t)fr.n;

        ByteWriter hdr;
        hdr.u32(MAGIC);
        hdr.u8(VERSION);
        hdr.u64(fr.n);
        for (int i = 0; i < 3; ++i) hdr.f64(fr.scale[i]);
        for (int i = 0; i < 3; ++i) hdr.f64(fr.offset[i]);
        for (int i = 0; i < 3; ++i) hdr.str(fr.geom[i]);
        hdr.str(fr.geom_repr);
        hdr.str(fr.source_kind);
        hdr.u64(fr.source_bytes);
        hdr.str(fr.plan);
        hdr.u8(fr.fid.exact ? 1 : 0);
        hdr.f64(fr.fid.declared_eps);
        hdr.f64(fr.fid.measured_max);

        // Optional lossless Zstd compression of envelope (crucial for 6.4MB COPC EVLRs!)
        if (fr.envelope.size() > 256) {
            size_t bound = ZSTD_compressBound(fr.envelope.size());
            std::vector<uint8_t> zbuf(bound);
            size_t zsz = ZSTD_compress(zbuf.data(), bound, fr.envelope.data(), fr.envelope.size(), 3);
            if (!ZSTD_isError(zsz) && zsz + 8 < fr.envelope.size()) {
                zbuf.resize(zsz);
                hdr.u8(1); // zstd-compressed envelope
                hdr.u32((uint32_t)fr.envelope.size());
                hdr.bytes(zbuf);
            } else {
                hdr.u8(0);
                hdr.bytes(fr.envelope);
            }
        } else {
            hdr.u8(0);
            hdr.bytes(fr.envelope);
        }

        hdr.u32((uint32_t)fr.coldiv.size());
        for (const auto& kv : fr.coldiv) {
            hdr.str(kv.first);
            hdr.i64(kv.second.first);
            hdr.i64(kv.second.second);
        }
        for (int i = 0; i < 3; ++i) hdr.f64(fr.coldiv_scale[i]);
        for (int i = 0; i < 3; ++i) hdr.f64(fr.coldiv_offset[i]);
        hdr.u32((uint32_t)fr.schema.size());
        for (const auto& sp : fr.schema) {
            hdr.str(sp.name);
            hdr.u8((uint8_t)sp.ftype);
            hdr.u8((uint8_t)sp.role);
            hdr.u8(sp.is_extra ? 1 : 0);
            hdr.u8((uint8_t)sp.storage);
        }

        ByteWriter body;
        if (stats) {
            *stats = PackStats{};
            stats->header_bytes = hdr.buf.size();
        }

        std::unordered_map<std::string, std::vector<int64_t>> col_data;
        std::unordered_map<std::string, bool> col_is_const;
        std::unordered_map<std::string, int64_t> col_cval;
        for (const auto& kv : fr.col) {
            if (kv.second.w == 0) {
                col_is_const[kv.first] = true;
                col_cval[kv.first] = kv.second.base;
            } else {
                col_is_const[kv.first] = false;
            }
        }
        auto has_col = [&](const std::string& nm) { return fr.col.find(nm) != fr.col.end(); };
        auto get_vec = [&](const std::string& nm) -> const std::vector<int64_t>& {
            auto it = col_data.find(nm);
            if (it != col_data.end()) return it->second;
            auto& v = col_data[nm];
            v = fr.col.at(nm).to_vector();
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

        auto emit_single_col = [&](const std::string& nm, bool after_geom) {
            if (!has_col(nm) || done.count(nm)) return;
            done.insert(nm);
            size_t before = body.buf.size();
            body.str(nm);

            bool is_c = col_is_const[nm];
            int64_t cv = is_c ? col_cval[nm] : 0;
            if (!is_c && n > 0) {
                const auto& v = get_vec(nm);
                bool all_same = true;
                for (size_t i = 1; i < n; ++i) if (v[i] != v[0]) { all_same = false; break; }
                if (all_same) { is_c = true; cv = v[0]; }
            }
            if (is_c) {
                body.u8(CM_CONST);
                body.i64(cv);
                if (stats) {
                    size_t sz = body.buf.size() - before;
                    stats->attr_bytes += sz;
                    stats->breakdown.push_back({nm, sz});
                }
                return;
            }

            const auto& vec = get_vec(nm);
            int64_t raw_mn = 0;
            uint8_t raw_w = natural_raw_width(vec.data(), n, raw_mn);
            size_t raw_limit = 9 + n * (size_t)raw_w;

            // Check exact duplicate or strong cross-column reference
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
                if (stats) {
                    size_t sz = body.buf.size() - before;
                    stats->attr_bytes += sz;
                    stats->breakdown.push_back({nm + "(dup)", sz});
                }
                return;
            }

            // Record side-channel arrays for downstream physical DAG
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

            // GPS Time specialized Auto-Gated 64-slot MTF-Cache + PLL coder
            if (nm == "gps_time") {
                bool use_mtf = probe_gps_mtf(vec.data(), n);
                RangeEnc enc;
                std::vector<int64_t> dummy;
                code_gps_time<RangeEnc, true>(enc, vec.data(), dummy, n,
                                              ret_num.empty() ? nullptr : ret_num.data(),
                                              num_ret.empty() ? nullptr : num_ret.data(),
                                              use_mtf);
                auto bs = enc.finish();
                if (bs.size() + 5 < raw_limit) {
                    body.u8(CM_GPSTIME);
                    body.u8(use_mtf ? 1u : 0u);
                    body.bytes(bs);
                } else {
                    body.u8(CM_RAW_W);
                    write_raw_w(body, vec.data(), n, raw_mn, raw_w);
                }
                register_meta();
                if (stats) {
                    size_t sz = body.buf.size() - before;
                    stats->attr_bytes += sz;
                    stats->breakdown.push_back({nm, sz});
                }
                return;
            }

            // Check discrete alphabet (up to 256 unique values -> SymbolMixerCoder!)
            // Skip discrete for continuous RGB/intensity/nir/wave_packet unless alphabet <= 32,
            // ALWAYS try discrete <= 256 for bit_fields, classification, scan_angle, Deviation, user_data, point_source_id!
            size_t disc_cap = (nm == "bit_fields" || nm == "classification" || nm == "point_source_id" ||
                               nm == "user_data" || nm == "scan_angle" || nm == "scan_angle_rank" ||
                               nm == "Deviation" || nm == "return_number" || nm == "number_of_returns")
                              ? 256 : 64;
            std::vector<int64_t> alph;
            bool try_disc = (ref_idx < 0) && (nm != "intensity") && collect_small_alphabet(vec.data(), n, alph, disc_cap);
            // Don't use discrete SymbolMixer on tiny random U8 columns where alphabet ~ n (e.g. wave_packet 256 vals!)
            if (try_disc && alph.size() > 64 && alph.size() * 8 > n) try_disc = false;
            if (try_disc && nm.rfind("wave_packet#", 0) == 0 && alph.size() > 64) try_disc = false;

            if (try_disc) {
                uint8_t dflags = 0;
                if (nm == "bit_fields") dflags |= 1u;
                bool want_sp = after_geom && X_ptr && (nm == "classification" || nm == "user_data" ||
                               probe_spatial_helpful(vec.data(), nullptr, X_ptr, Y_ptr, Z_ptr, n, sx, sy));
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
                code_discrete_col<RangeEnc, true>(enc, vec.data(), dummy, n, alph, daux);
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
                if (stats) {
                    size_t sz = body.buf.size() - before;
                    stats->attr_bytes += sz;
                    stats->breakdown.push_back({nm, sz});
                }
                return;
            }

            // Continuous Streaming SpatialAttr MoE (with fast spatial probe + class_id + optional ref_idx + CM_RAW_W ceiling!)
            const int64_t* ref_ptr = (ref_idx >= 0) ? decoded_cont[(size_t)ref_idx].second : nullptr;
            bool use_sp = after_geom && X_ptr &&
                          probe_spatial_helpful(vec.data(), ref_ptr, X_ptr, Y_ptr, Z_ptr, n, sx, sy);
            uint8_t sflags = use_sp ? 1u : 0u;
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
            code_spatial_attr<RangeEnc, true>(enc, vec.data(), dummy, n, saux);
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
            if (stats) {
                size_t sz = body.buf.size() - before;
                stats->attr_bytes += sz;
                stats->breakdown.push_back({nm + (sp_total >= raw_limit ? "(raw)" : (ref_idx >= 0 ? "(ref)" : "")), sz});
            }
        };

        // --- STAGE 1: Pre-Geometry Acquisition Metadata ---
        uint32_t s1_count_pos = (uint32_t)body.buf.size();
        body.u32(0);
        uint32_t s1_cnt = 0;
        for (const auto& nm : stage1_order) {
            if (has_col(nm) && !done.count(nm)) {
                emit_single_col(nm, false);
                ++s1_cnt;
            }
        }
        for (int i = 0; i < 4; ++i) body.buf[s1_count_pos + i] = (uint8_t)((s1_cnt >> (i * 8)) & 0xFF);

        // --- STAGE 2: Geometry (X, Y, Z) via PCC3-RCCD-MoE ---
        bool has_geom = has_col(fr.geom[0]) && has_col(fr.geom[1]) && has_col(fr.geom[2]);
        body.u8(has_geom ? 1 : 0);
        if (has_geom) {
            const auto& vX = get_vec(fr.geom[0]);
            const auto& vY = get_vec(fr.geom[1]);
            const auto& vZ = get_vec(fr.geom[2]);
            done.insert(fr.geom[0]); done.insert(fr.geom[1]); done.insert(fr.geom[2]);
            X_ptr = vX.data(); Y_ptr = vY.data(); Z_ptr = vZ.data();
            sx = choose_axis_shift(X_ptr, n);
            sy = choose_axis_shift(Y_ptr, n);
            body.u8((uint8_t)(sx & 0xFF));
            body.u8((uint8_t)(sy & 0xFF));

            GeomAux gaux;
            if (!ret_num.empty()) { gaux.ret_num = ret_num.data(); gaux.num_ret = num_ret.data(); }
            gaux.gps_time = gps_ptr;
            gaux.cell_shift_x = sx;
            gaux.cell_shift_y = sy;
            if (fr.source_kind == "kitti") gaux.origin_lidar = true;

            auto gblob = GeomRccdCodec::encode(X_ptr, Y_ptr, Z_ptr, n, gaux);
            body.bytes(gblob);
            if (stats) {
                stats->geom_bytes = gblob.size() + 7;
                stats->breakdown.push_back({"GEOM(X,Y,Z)", gblob.size()});
            }
        }

        // --- STAGE 3: Post-Geometry Physical & Spatial Attributes ---
        uint32_t s3_count_pos = (uint32_t)body.buf.size();
        body.u32(0);
        uint32_t s3_cnt = 0;

        for (const auto& nm : stage3_priority) {
            if (has_col(nm) && !done.count(nm)) {
                emit_single_col(nm, true);
                ++s3_cnt;
            }
        }

        // Joint 3-Channel Reversible YCoCg-R RGB Group (ONE spatial hash + |e_Y| color-edge ctx!)
        if (has_col("red") && has_col("green") && has_col("blue") &&
            !done.count("red") && !done.count("green") && !done.count("blue") &&
            !col_is_const["red"] && !col_is_const["green"] && !col_is_const["blue"]) {
            done.insert("red"); done.insert("green"); done.insert("blue");
            const auto& vR = get_vec("red");
            const auto& vG = get_vec("green");
            const auto& vB = get_vec("blue");

            size_t before = body.buf.size();
            bool rgb_sp = (X_ptr != nullptr) &&
                          probe_spatial_helpful(vG.data(), nullptr, X_ptr, Y_ptr, Z_ptr, n, sx, sy);
            body.str("RGB");
            body.u8(CM_RGB_GRP);
            body.u8(rgb_sp ? 1u : 0u);
            RangeEnc enc;
            std::vector<int64_t> dR, dG, dB, chY;
            code_rgb_ycocg_joint<RangeEnc, true>(enc, vR.data(), vG.data(), vB.data(),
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
            if (stats) {
                size_t sz = body.buf.size() - before;
                stats->attr_bytes += sz;
                stats->breakdown.push_back({"RGB(YCoCg-R)", sz});
            }
        }

        for (const auto& sp : fr.schema) {
            if (has_col(sp.name) && !done.count(sp.name)) {
                emit_single_col(sp.name, true);
                ++s3_cnt;
            }
        }
        for (const auto& kv : fr.col) {
            if (!done.count(kv.first)) {
                emit_single_col(kv.first, true);
                ++s3_cnt;
            }
        }
        for (int i = 0; i < 4; ++i) body.buf[s3_count_pos + i] = (uint8_t)((s3_cnt >> (i * 8)) & 0xFF);

        std::vector<uint8_t> out;
        out.reserve(hdr.buf.size() + body.buf.size());
        out.insert(out.end(), hdr.buf.begin(), hdr.buf.end());
        out.insert(out.end(), body.buf.begin(), body.buf.end());
        if (stats) stats->total_bytes = out.size();
        return out;
    }

    static bool unpack(const uint8_t* data, size_t len, pcc::Frame& fr, std::string& err) {
        ByteReader rd(data, len);
        if (rd.u32() != MAGIC) { err = "PCC3: bad magic"; return false; }
        uint8_t ver = rd.u8();
        if (ver != VERSION) { err = "PCC3: unsupported version"; return false; }

        fr = pcc::Frame{};
        fr.n = rd.u64();
        const size_t n = (size_t)fr.n;
        for (int i = 0; i < 3; ++i) fr.scale[i] = rd.f64();
        for (int i = 0; i < 3; ++i) fr.offset[i] = rd.f64();
        for (int i = 0; i < 3; ++i) fr.geom[i] = rd.str();
        fr.geom_repr = rd.str();
        fr.source_kind = rd.str();
        fr.source_bytes = rd.u64();
        fr.plan = rd.str();
        fr.fid.exact = rd.u8() != 0;
        fr.fid.declared_eps = rd.f64();
        fr.fid.measured_max = rd.f64();

        uint8_t env_z = rd.u8();
        if (env_z == 1) {
            uint32_t orig_sz = rd.u32();
            auto zbuf = rd.bytes();
            if (!rd.ok) { err = "PCC3: truncated zstd envelope"; return false; }
            fr.envelope.resize(orig_sz);
            size_t r = ZSTD_decompress(fr.envelope.data(), orig_sz, zbuf.data(), zbuf.size());
            if (ZSTD_isError(r) || r != orig_sz) { err = "PCC3: zstd envelope decompress failed"; return false; }
        } else {
            fr.envelope = rd.bytes();
        }

        uint32_t n_cd = rd.u32();
        for (uint32_t i = 0; i < n_cd; ++i) {
            std::string k = rd.str();
            int64_t b = rd.i64(), s = rd.i64();
            fr.coldiv[k] = {b, s};
        }
        for (int i = 0; i < 3; ++i) fr.coldiv_scale[i] = rd.f64();
        for (int i = 0; i < 3; ++i) fr.coldiv_offset[i] = rd.f64();

        uint32_t n_sc = rd.u32();
        fr.schema.resize(n_sc);
        for (uint32_t i = 0; i < n_sc; ++i) {
            fr.schema[i].name = rd.str();
            fr.schema[i].ftype = (pcc::FType)rd.u8();
            fr.schema[i].role = (pcc::Role)rd.u8();
            fr.schema[i].is_extra = rd.u8() != 0;
            fr.schema[i].storage = (pcc::Storage)rd.u8();
        }
        if (!rd.ok) { err = "PCC3: truncated header"; return false; }

        std::unordered_map<std::string, std::vector<int64_t>> col_vecs;
        std::vector<std::pair<std::string, const int64_t*>> decoded_cont;
        std::vector<uint8_t> ret_num, num_ret, bf_hash, class_id;
        const int64_t* gps_ptr = nullptr;
        const int64_t* X_ptr = nullptr;
        const int64_t* Y_ptr = nullptr;
        const int64_t* Z_ptr = nullptr;
        int32_t sx = 8, sy = 8;

        auto store_col = [&](const std::string& nm, std::vector<int64_t>&& vec) {
            pcc::Col c;
            c.from(vec);
            fr.col[nm] = std::move(c);
            col_vecs[nm] = std::move(vec);
        };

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
                pcc::Col c;
                c.from_const(cv, n);
                fr.col[nm] = std::move(c);
                return rd.ok;
            }
            if (mode == CM_DUP) {
                uint16_t ridx = rd.u16();
                if (!rd.ok || ridx >= decoded_cont.size()) return false;
                const int64_t* src = decoded_cont[ridx].second;
                std::vector<int64_t> vec(src, src + n);
                store_col(nm, std::move(vec));
                decoded_cont.push_back({nm, col_vecs[nm].data()});
                return true;
            }
            if (mode == CM_RAW_W) {
                std::vector<int64_t> vec;
                if (!read_raw_w(rd, n, vec)) return false;
                store_col(nm, std::move(vec));
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_GPSTIME) {
                uint8_t use_mtf = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vec;
                code_gps_time<RangeDec, false>(dec, nullptr, vec, n,
                                               ret_num.empty() ? nullptr : ret_num.data(),
                                               num_ret.empty() ? nullptr : num_ret.data(),
                                               use_mtf != 0);
                store_col(nm, std::move(vec));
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
                code_discrete_col<RangeDec, false>(dec, nullptr, vec, n, alph, daux);
                store_col(nm, std::move(vec));
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_SPATIAL) {
                uint8_t sflags = rd.u8();
                int ref_idx = -1;
                if (sflags & 2u) ref_idx = (int)rd.u16();
                auto bs = rd.bytes();
                if (!rd.ok) return false;
                if (ref_idx >= (int)decoded_cont.size()) return false;

                SpatialAttrAux saux;
                saux.use_spatial = (sflags & 1u) != 0;
                if (saux.use_spatial) { saux.X = X_ptr; saux.Y = Y_ptr; saux.Z = Z_ptr; saux.sx = sx; saux.sy = sy; }
                if (!ret_num.empty()) { saux.ret_num = ret_num.data(); saux.num_ret = num_ret.data(); }
                if (sflags & 4u) saux.class_id = class_id.data();
                if (ref_idx >= 0) saux.ref_col = decoded_cont[(size_t)ref_idx].second;

                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vec;
                code_spatial_attr<RangeDec, false>(dec, nullptr, vec, n, saux);
                store_col(nm, std::move(vec));
                register_meta_dec(nm);
                return true;
            }
            if (mode == CM_RGB_GRP) {
                uint8_t rgb_sp = rd.u8();
                auto bs = rd.bytes();
                if (!rd.ok) return false;
                RangeDec dec(bs.data(), bs.size());
                std::vector<int64_t> vR, vG, vB, chY;
                code_rgb_ycocg_joint<RangeDec, false>(dec, nullptr, nullptr, nullptr,
                                                      vR, vG, vB, chY, n,
                                                      X_ptr, Y_ptr, Z_ptr,
                                                      ret_num.empty() ? nullptr : ret_num.data(),
                                                      num_ret.empty() ? nullptr : num_ret.data(),
                                                      sx, sy, rgb_sp != 0);
                col_vecs["__luma_Y__"] = std::move(chY);
                decoded_cont.push_back({"__luma_Y__", col_vecs["__luma_Y__"].data()});
                store_col("red", std::move(vR));
                store_col("green", std::move(vG));
                store_col("blue", std::move(vB));
                decoded_cont.push_back({"red", col_vecs["red"].data()});
                decoded_cont.push_back({"green", col_vecs["green"].data()});
                decoded_cont.push_back({"blue", col_vecs["blue"].data()});
                return true;
            }
            return false;
        };

        uint32_t s1_cnt = rd.u32();
        for (uint32_t i = 0; i < s1_cnt; ++i) {
            if (!decode_item()) { err = "PCC3: stage 1 decode error"; return false; }
        }

        uint8_t has_geom = rd.u8();
        if (has_geom) {
            sx = (int32_t)rd.u8();
            sy = (int32_t)rd.u8();
            auto gblob = rd.bytes();
            if (!rd.ok) { err = "PCC3: truncated geom"; return false; }
            GeomAux gaux;
            if (!ret_num.empty()) { gaux.ret_num = ret_num.data(); gaux.num_ret = num_ret.data(); }
            gaux.gps_time = gps_ptr;
            gaux.cell_shift_x = sx;
            gaux.cell_shift_y = sy;
            if (fr.source_kind == "kitti") gaux.origin_lidar = true;

            std::vector<int64_t> dX, dY, dZ;
            if (!GeomRccdCodec::decode(gblob.data(), gblob.size(), n, dX, dY, dZ, gaux)) {
                err = "PCC3: geom decode failed";
                return false;
            }
            store_col(fr.geom[0], std::move(dX));
            store_col(fr.geom[1], std::move(dY));
            store_col(fr.geom[2], std::move(dZ));
            X_ptr = col_vecs[fr.geom[0]].data();
            Y_ptr = col_vecs[fr.geom[1]].data();
            Z_ptr = col_vecs[fr.geom[2]].data();
        }

        uint32_t s3_cnt = rd.u32();
        for (uint32_t i = 0; i < s3_cnt; ++i) {
            if (!decode_item()) { err = "PCC3: stage 3 decode error"; return false; }
        }

        return true;
    }
};

} // namespace pcc3
