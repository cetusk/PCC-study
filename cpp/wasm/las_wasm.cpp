// Pure C++17 uncompressed LAS 1.0-1.4 (Point Formats 0-10) & PLY helper for WASM builds.
// Implements the exact pcc::las.hpp interface without LASzip so frame.cpp / grid.cpp /
// normalize.cpp / pcc3_container.hpp compile cleanly to WebAssembly with zero native deps.
#include "pcc/las.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>

namespace pcc {

int ftype_size(FType t) {
    switch (t) {
        case FType::U8: case FType::I8: return 1;
        case FType::U16: case FType::I16: return 2;
        case FType::U32: case FType::I32: case FType::F32: return 4;
        default: return 8;
    }
}

static int64_t read_raw_val(const uint8_t* p, FType t) {
    switch (t) {
        case FType::U8:  { uint8_t  v; std::memcpy(&v, p, 1); return v; }
        case FType::I8:  { int8_t   v; std::memcpy(&v, p, 1); return v; }
        case FType::U16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
        case FType::I16: { int16_t  v; std::memcpy(&v, p, 2); return v; }
        case FType::U32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
        case FType::I32: { int32_t  v; std::memcpy(&v, p, 4); return v; }
        case FType::F32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
        case FType::U64: { uint64_t v; std::memcpy(&v, p, 8); return (int64_t)v; }
        case FType::I64: { int64_t  v; std::memcpy(&v, p, 8); return v; }
        case FType::F64: { uint64_t v; std::memcpy(&v, p, 8); return (int64_t)v; }
    }
    return 0;
}

static void write_raw_val(uint8_t* p, FType t, int64_t v) {
    switch (t) {
        case FType::U8:  { uint8_t  x = (uint8_t)v;  std::memcpy(p, &x, 1); break; }
        case FType::I8:  { int8_t   x = (int8_t)v;   std::memcpy(p, &x, 1); break; }
        case FType::U16: { uint16_t x = (uint16_t)v; std::memcpy(p, &x, 2); break; }
        case FType::I16: { int16_t  x = (int16_t)v;  std::memcpy(p, &x, 2); break; }
        case FType::U32: { uint32_t x = (uint32_t)v; std::memcpy(p, &x, 4); break; }
        case FType::I32: { int32_t  x = (int32_t)v;  std::memcpy(p, &x, 4); break; }
        case FType::F32: { uint32_t x = (uint32_t)v; std::memcpy(p, &x, 4); break; }
        default:         { uint64_t x = (uint64_t)v; std::memcpy(p, &x, 8); break; }
    }
}

static int eb_type_size(uint8_t dt) {
    static const int base[11] = {0, 1, 1, 2, 2, 4, 4, 8, 8, 4, 8};
    if (dt <= 10) return base[dt];
    if (dt <= 20) return base[dt - 10] * 2;
    if (dt <= 30) return base[dt - 20] * 3;
    return 0;
}

static void parse_extra_vlr(const uint8_t* data, size_t len, std::vector<ExtraDim>& out) {
    const size_t REC = 192;
    int off = 0;
    for (size_t i = 0; i + REC <= len; i += REC) {
        const uint8_t* r = data + i;
        ExtraDim e;
        uint8_t dt = r[2], opts = r[3];
        if (dt < 1 || dt > 10) {
            int sz = (dt == 0) ? (int)r[3] : eb_type_size(dt);
            e.type = FType::U8; e.nbytes = sz; e.raw_dt = dt; e.raw_opts = opts;
            char nm0[33] = {0}; std::memcpy(nm0, r + 4, 32); e.name = nm0;
            char ds0[33] = {0}; std::memcpy(ds0, r + 4 + 32 + 4 + 24 * 5, 32); e.description = ds0;
            e.byte_offset = off; off += sz;
            out.push_back(e);
            continue;
        }
        e.type = static_cast<FType>(dt);
        char nm[33] = {0}; std::memcpy(nm, r + 4, 32); e.name = nm;
        e.has_scale  = (opts & 0x08) != 0;
        e.has_offset = (opts & 0x10) != 0;
        std::memcpy(e.scale,  r + 4 + 32 + 4 + 24 * 3, 24);
        std::memcpy(e.offset, r + 4 + 32 + 4 + 24 * 4, 24);
        char ds[33] = {0}; std::memcpy(ds, r + 4 + 32 + 4 + 24 * 5, 32); e.description = ds;
        e.byte_offset = off; off += ftype_size(e.type);
        out.push_back(e);
    }
}

void assign_extra_cols(PointCloud& pc) {
    std::set<std::string> used = {
        "X", "Y", "Z", "intensity", "bit_fields", "classification",
        "user_data", "scan_angle", "point_source_id", "gps_time",
        "red", "green", "blue", "nir"
    };
    for (int k = 0; k < 29; ++k) used.insert("wave#" + std::to_string(k));
    for (size_t i = 0; i < pc.extra.size(); ++i) {
        std::string cand = pc.extra[i].name;
        if (cand.empty() || used.count(cand)) {
            int s = 1;
            do { cand = (pc.extra[i].name.empty() ? "extra" : pc.extra[i].name) + "#" + std::to_string(s++); }
            while (used.count(cand));
        }
        pc.extra[i].col = cand;
        used.insert(cand);
    }
}

void recount_header(const PointCloud& pc, double mm[6], uint32_t& legacy_n,
                    uint32_t by_ret[5], uint64_t ext_by_ret[15], uint64_t& ext_n) {
    for (int k = 0; k < 5; ++k) by_ret[k] = 0;
    for (int k = 0; k < 15; ++k) ext_by_ret[k] = 0;
    for (int k = 0; k < 6; ++k) mm[k] = 0;
    const size_t n = pc.n;
    if (n && pc.X.size() >= n && pc.Y.size() >= n && pc.Z.size() >= n) {
        int32_t lo[3] = {pc.X[0], pc.Y[0], pc.Z[0]}, hi[3] = {pc.X[0], pc.Y[0], pc.Z[0]};
        for (size_t i = 1; i < n; ++i) {
            const int32_t v[3] = {pc.X[i], pc.Y[i], pc.Z[i]};
            for (int c = 0; c < 3; ++c) { if (v[c] < lo[c]) lo[c] = v[c]; if (v[c] > hi[c]) hi[c] = v[c]; }
        }
        for (int c = 0; c < 3; ++c) {
            mm[c * 2 + 0] = (double)hi[c] * pc.scale[c] + pc.offset[c];
            mm[c * 2 + 1] = (double)lo[c] * pc.scale[c] + pc.offset[c];
        }
    }
    const bool ext = (pc.point_format & 0x3F) >= 6;
    auto it = pc.fields.find("bit_fields");
    if (it != pc.fields.end()) {
        for (size_t i = 0; i < n; ++i) {
            const uint64_t bf = (uint64_t)it->second.at(i);
            const int rn = ext ? (int)(bf & 15) : (int)(bf & 7);
            if (rn >= 1 && rn <= 5) ++by_ret[rn - 1];
            if (rn >= 1 && rn <= 15) ++ext_by_ret[rn - 1];
        }
    }
    legacy_n = (ext || (uint64_t)n >= (1ull << 32)) ? 0 : (uint32_t)n;
    if (ext) for (int k = 0; k < 5; ++k) by_ret[k] = 0;
    ext_n = pc.version_minor >= 4 ? (uint64_t)n : 0;
}

void decide_header_mask(PointCloud& pc) {
    pc.hdr_mask = 0;
    if (!pc.hdr_known) return;
    const bool full = (pc.hdr_n == (uint64_t)pc.n);
    if (full) {
        double mm[6]; uint32_t ln = 0, br[5]; uint64_t eb[15], en = 0;
        recount_header(pc, mm, ln, br, eb, en);
        for (int k = 0; k < 6; ++k)
            if (std::memcmp(&mm[k], &pc.hdr_minmax[k], sizeof(double)) != 0) pc.hdr_mask |= (uint16_t)(1u << k);
        if (ln != pc.hdr_legacy_n) pc.hdr_mask |= 1u << 6;
        if (std::memcmp(br, pc.hdr_by_ret, sizeof br) != 0) pc.hdr_mask |= 1u << 7;
        if (pc.version_minor >= 4 && std::memcmp(eb, pc.hdr_ext_by_ret, sizeof eb) != 0)
            pc.hdr_mask |= 1u << 8;
        if (pc.version_minor >= 4 && en != pc.hdr_ext_n) pc.hdr_mask |= 1u << 11;
    }
    static const uint8_t zero16[16] = {0};
    if (std::memcmp(pc.hdr_guid, zero16, 16) != 0) pc.hdr_mask |= 1u << 9;
    if (pc.version_minor >= 3 && pc.hdr_waveform_start != 0) pc.hdr_mask |= 1u << 10;
}

static int base_record_len(uint8_t fmt) {
    switch (fmt) {
        case 0: return 20; case 1: return 28; case 2: return 26; case 3: return 34;
        case 4: return 57; case 5: return 63; case 6: return 30; case 7: return 36;
        case 8: return 38; case 9: return 59; case 10: return 67;
        default: return -1;
    }
}

template<typename T>
static T rd_le(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }
template<typename T>
static void wr_le(uint8_t* p, T v) { std::memcpy(p, &v, sizeof(T)); }

bool read_las(const std::string& path, PointCloud& pc, std::string& err, size_t max_points) {
    pc = PointCloud{};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "LAS: cannot open " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    long fsz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsz < 227) { std::fclose(f); err = "LAS: file too small"; return false; }
    std::vector<uint8_t> buf((size_t)fsz);
    if (std::fread(buf.data(), 1, (size_t)fsz, f) != (size_t)fsz) { std::fclose(f); err = "LAS: read error"; return false; }
    std::fclose(f);

    const uint8_t* h = buf.data();
    if (std::memcmp(h, "LASF", 4) != 0) { err = "LAS: invalid LASF magic"; return false; }
    uint8_t vmaj = h[24], vmin = h[25];
    if (vmaj != 1 || vmin > 4) { err = "LAS: unsupported version"; return false; }

    uint8_t raw_fmt = h[104];
    if (raw_fmt & 0x80) {
        err = "LAZ (LASzip compressed) is not supported in browser WASM; please upload uncompressed .las, .ply, KITTI .bin, or .pcc3.";
        return false;
    }
    uint8_t fmt = raw_fmt & 0x3F;
    int base_len = base_record_len(fmt);
    if (base_len < 0) { err = "LAS: unsupported point format " + std::to_string(fmt); return false; }

    uint16_t hdr_size = rd_le<uint16_t>(h + 94);
    uint32_t off_pts  = rd_le<uint32_t>(h + 96);
    uint32_t num_vlrs = rd_le<uint32_t>(h + 100);
    uint16_t rec_len  = rd_le<uint16_t>(h + 105);
    uint32_t leg_n    = rd_le<uint32_t>(h + 107);
    if (rec_len < base_len) { err = "LAS: invalid point_record_len"; return false; }

    uint64_t ext_n = 0;
    if (vmin >= 4 && hdr_size >= 375 && (size_t)fsz >= 375) {
        ext_n = rd_le<uint64_t>(h + 247);
    }
    uint64_t total = ext_n ? ext_n : leg_n;
    size_t n = (max_points && max_points < total) ? max_points : (size_t)total;
    if ((uint64_t)off_pts + (uint64_t)n * rec_len > (uint64_t)fsz) {
        err = "LAS: truncated point data";
        return false;
    }

    pc.n = n;
    pc.version_minor = vmin;
    pc.point_format = fmt;
    pc.point_record_len = rec_len;
    pc.file_source_id = rd_le<uint16_t>(h + 4);
    pc.global_encoding = rd_le<uint16_t>(h + 6);
    std::memcpy(pc.hdr_guid, h + 8, 16);
    pc.system_identifier.assign((const char*)h + 26, strnlen((const char*)h + 26, 32));
    pc.generating_software.assign((const char*)h + 58, strnlen((const char*)h + 58, 32));
    pc.creation_day = rd_le<uint16_t>(h + 90);
    pc.creation_year = rd_le<uint16_t>(h + 92);
    for (int i = 0; i < 3; ++i) {
        pc.scale[i]  = rd_le<double>(h + 131 + i * 8);
        pc.offset[i] = rd_le<double>(h + 155 + i * 8);
    }
    for (int k = 0; k < 6; ++k) pc.hdr_minmax[k] = rd_le<double>(h + 179 + k * 8);
    pc.hdr_known = true;
    pc.hdr_n = total;
    pc.hdr_legacy_n = leg_n;
    pc.hdr_ext_n = ext_n;
    for (int k = 0; k < 5; ++k) pc.hdr_by_ret[k] = rd_le<uint32_t>(h + 111 + k * 4);
    if (vmin >= 3 && hdr_size >= 235 && (size_t)fsz >= 235)
        pc.hdr_waveform_start = rd_le<uint64_t>(h + 227);
    if (vmin >= 4 && hdr_size >= 375 && (size_t)fsz >= 375)
        for (int k = 0; k < 15; ++k) pc.hdr_ext_by_ret[k] = rd_le<uint64_t>(h + 255 + k * 8);

    // Parse VLRs
    size_t vp = hdr_size;
    for (uint32_t vi = 0; vi < num_vlrs && vp + 54 <= off_pts && vp + 54 <= (size_t)fsz; ++vi) {
        char uid_s[17] = {0}; std::memcpy(uid_s, buf.data() + vp + 2, 16);
        uint16_t rid = rd_le<uint16_t>(buf.data() + vp + 18);
        uint16_t dlen = rd_le<uint16_t>(buf.data() + vp + 20);
        char desc_s[33] = {0}; std::memcpy(desc_s, buf.data() + vp + 22, 32);
        vp += 54;
        if (vp + dlen > (size_t)fsz) break;
        std::string uid = uid_s;
        bool eb_vlr = (uid == "LASF_Spec" && rid == 4 && dlen > 0 && dlen % 192 == 0 && pc.extra_vlr.empty());
        if (eb_vlr) {
            parse_extra_vlr(buf.data() + vp, dlen, pc.extra);
            pc.extra_vlr.assign(buf.data() + vp, buf.data() + vp + dlen);
            pc.extra_vlr_desc = desc_s;
            pc.extra_vlr_pos = (uint32_t)pc.vlrs.size();
        } else if (uid != "laszip encoded") {
            PointCloud::RawVlr rv;
            rv.user_id = uid; rv.record_id = rid; rv.description = desc_s;
            rv.data.assign(buf.data() + vp, buf.data() + vp + dlen);
            pc.vlrs.push_back(std::move(rv));
        }
        vp += dlen;
    }

    int num_eb = (int)rec_len - base_len;
    int covered = 0;
    for (const auto& e : pc.extra) {
        int end = e.byte_offset + (e.nbytes > 0 ? e.nbytes : ftype_size(e.type));
        if (end > covered) covered = end;
    }
    if (num_eb > covered) {
        ExtraDim u; u.name = "undoc"; u.type = FType::U8;
        u.nbytes = num_eb - covered; u.byte_offset = covered; u.undocumented = true;
        pc.extra.push_back(u);
    }
    assign_extra_cols(pc);

    bool has_gps = (fmt == 1 || fmt >= 3);
    bool has_rgb = (fmt == 2 || fmt == 3 || fmt == 5 || fmt == 7 || fmt == 8 || fmt == 10);
    bool has_nir = (fmt == 8 || fmt == 10);
    bool has_wave = (fmt == 4 || fmt == 5 || fmt == 9 || fmt == 10);

    auto add_field = [&](const std::string& nm, FType t, bool ex) -> std::vector<int64_t>& {
        pc.order.push_back(nm);
        Field& fl = pc.fields[nm];
        fl.ftype = t; fl.is_extra = ex; fl.v.resize(n);
        return fl.v;
    };

    pc.X.resize(n); pc.Y.resize(n); pc.Z.resize(n);
    auto& v_int = add_field("intensity", FType::U16, false);
    auto& v_bf  = add_field("bit_fields", FType::U16, false);
    auto& v_cls = add_field("classification", FType::U8, false);
    auto& v_ud  = add_field("user_data", FType::U8, false);
    auto& v_sa  = add_field("scan_angle", FType::I16, false);
    auto& v_psi = add_field("point_source_id", FType::U16, false);
    std::vector<int64_t>* v_gps = has_gps ? &add_field("gps_time", FType::F64, false) : nullptr;
    std::vector<int64_t>* v_r = nullptr, *v_g = nullptr, *v_b = nullptr;
    if (has_rgb) {
        v_r = &add_field("red", FType::U16, false);
        v_g = &add_field("green", FType::U16, false);
        v_b = &add_field("blue", FType::U16, false);
    }
    std::vector<int64_t>* v_nir = has_nir ? &add_field("nir", FType::U16, false) : nullptr;
    std::vector<std::vector<int64_t>*> v_wv;
    if (has_wave) for (int k = 0; k < 29; ++k) v_wv.push_back(&add_field("wave#" + std::to_string(k), FType::U8, false));

    std::vector<std::vector<std::vector<int64_t>*>> v_ex(pc.extra.size());
    for (size_t k = 0; k < pc.extra.size(); ++k) {
        const auto& e = pc.extra[k];
        if (e.nbytes > 0) {
            for (int q = 0; q < e.nbytes; ++q)
                v_ex[k].push_back(&add_field(e.col + "#" + std::to_string(q), FType::U8, true));
        } else {
            v_ex[k].push_back(&add_field(e.col, e.type, true));
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = buf.data() + off_pts + i * rec_len;
        pc.X[i] = rd_le<int32_t>(p + 0);
        pc.Y[i] = rd_le<int32_t>(p + 4);
        pc.Z[i] = rd_le<int32_t>(p + 8);
        v_int[i] = rd_le<uint16_t>(p + 12);
        if (fmt < 6) {
            uint8_t b14 = p[14];
            uint8_t c15 = p[15];
            uint16_t bf = (uint16_t)((b14 & 0x07) | (((b14 >> 3) & 0x07) << 4)
                                     | (((b14 >> 6) & 1) << 8) | (((b14 >> 7) & 1) << 9)
                                     | (((c15 >> 5) & 0x07) << 10));
            v_bf[i]  = bf;
            v_cls[i] = c15 & 0x1F;
            v_sa[i]  = (int8_t)p[16];
            v_ud[i]  = p[17];
            v_psi[i] = rd_le<uint16_t>(p + 18);
            size_t off = 20;
            if (has_gps) { (*v_gps)[i] = (int64_t)rd_le<uint64_t>(p + off); off += 8; }
            if (has_rgb) {
                (*v_r)[i] = rd_le<uint16_t>(p + off);
                (*v_g)[i] = rd_le<uint16_t>(p + off + 2);
                (*v_b)[i] = rd_le<uint16_t>(p + off + 4);
                off += 6;
            }
            if (has_wave) {
                for (int k = 0; k < 29; ++k) (*v_wv[k])[i] = p[off + k];
                off += 29;
            }
        } else {
            uint8_t b14 = p[14], b15 = p[15];
            uint16_t bf = (uint16_t)((b14 & 0x0F) | (((b14 >> 4) & 0x0F) << 4)
                                     | (((b15 >> 6) & 1) << 8) | (((b15 >> 7) & 1) << 9)
                                     | ((b15 & 0x0F) << 10) | (((b15 >> 4) & 0x03) << 14));
            v_bf[i]  = bf;
            v_cls[i] = p[16];
            v_ud[i]  = p[17];
            v_sa[i]  = rd_le<int16_t>(p + 18);
            v_psi[i] = rd_le<uint16_t>(p + 20);
            (*v_gps)[i] = (int64_t)rd_le<uint64_t>(p + 22);
            size_t off = 30;
            if (has_rgb) {
                (*v_r)[i] = rd_le<uint16_t>(p + off);
                (*v_g)[i] = rd_le<uint16_t>(p + off + 2);
                (*v_b)[i] = rd_le<uint16_t>(p + off + 4);
                off += 6;
            }
            if (has_nir) { (*v_nir)[i] = rd_le<uint16_t>(p + off); off += 2; }
            if (has_wave) {
                for (int k = 0; k < 29; ++k) (*v_wv[k])[i] = p[off + k];
                off += 29;
            }
        }
        const uint8_t* eb = p + base_len;
        for (size_t k = 0; k < pc.extra.size(); ++k) {
            const auto& e = pc.extra[k];
            int need = e.nbytes > 0 ? e.nbytes : ftype_size(e.type);
            if (e.byte_offset + need <= num_eb) {
                if (e.nbytes > 0)
                    for (int q = 0; q < e.nbytes; ++q) (*v_ex[k][q])[i] = eb[e.byte_offset + q];
                else
                    (*v_ex[k][0])[i] = read_raw_val(eb + e.byte_offset, e.type);
            }
        }
    }
    return true;
}

bool write_las(const std::string& path, const PointCloud& pc,
               const std::vector<std::string>& /*keep*/, std::string& err,
               const std::vector<int32_t>* /*Xq*/,
               const std::vector<int32_t>* /*Yq*/,
               const std::vector<int32_t>* /*Zq*/,
               const double* /*scale_override*/) {
    const uint8_t fmt = pc.point_format & 0x3F;
    const int base_len = base_record_len(fmt);
    if (base_len < 0) { err = "LAS write: unsupported format"; return false; }
    const uint16_t rec_len = std::max<uint16_t>((uint16_t)base_len, pc.point_record_len);
    const uint8_t vmin = std::max<uint8_t>(pc.version_minor, fmt >= 6 ? 4 : 2);
    const uint16_t hdr_size = (vmin >= 4) ? 375 : ((vmin == 3) ? 235 : 227);

    // Collect VLRs
    std::vector<PointCloud::RawVlr> all_vlrs;
    for (size_t i = 0; i < pc.vlrs.size(); ++i) {
        if (!pc.extra_vlr.empty() && i == pc.extra_vlr_pos) {
            all_vlrs.push_back({"LASF_Spec", pc.extra_vlr_desc, 4, pc.extra_vlr});
        }
        all_vlrs.push_back(pc.vlrs[i]);
    }
    if (!pc.extra_vlr.empty() && pc.extra_vlr_pos >= pc.vlrs.size()) {
        all_vlrs.push_back({"LASF_Spec", pc.extra_vlr_desc, 4, pc.extra_vlr});
    }

    uint32_t off_pts = hdr_size;
    for (const auto& v : all_vlrs) off_pts += 54 + (uint32_t)v.data.size();

    double mm[6]; uint32_t leg_n = 0, by_ret[5]; uint64_t ext_by_ret[15], ext_n = 0;
    recount_header(pc, mm, leg_n, by_ret, ext_by_ret, ext_n);
    for (int k = 0; k < 6; ++k) if (pc.hdr_mask & (1u << k)) mm[k] = pc.hdr_minmax[k];
    if (pc.hdr_mask & (1u << 6)) leg_n = pc.hdr_legacy_n;
    if (pc.hdr_mask & (1u << 7)) std::memcpy(by_ret, pc.hdr_by_ret, sizeof by_ret);
    if (pc.hdr_mask & (1u << 8)) std::memcpy(ext_by_ret, pc.hdr_ext_by_ret, sizeof ext_by_ret);
    if (pc.hdr_mask & (1u << 11)) ext_n = pc.hdr_ext_n;

    std::vector<uint8_t> hdr(hdr_size, 0);
    std::memcpy(hdr.data(), "LASF", 4);
    wr_le<uint16_t>(hdr.data() + 4, pc.file_source_id);
    wr_le<uint16_t>(hdr.data() + 6, pc.global_encoding);
    if (pc.hdr_mask & (1u << 9)) std::memcpy(hdr.data() + 8, pc.hdr_guid, 16);
    hdr[24] = 1; hdr[25] = vmin;
    std::memcpy(hdr.data() + 26, pc.system_identifier.c_str(), std::min<size_t>(32, pc.system_identifier.size()));
    std::memcpy(hdr.data() + 58, pc.generating_software.c_str(), std::min<size_t>(32, pc.generating_software.size()));
    wr_le<uint16_t>(hdr.data() + 90, pc.creation_day);
    wr_le<uint16_t>(hdr.data() + 92, pc.creation_year);
    wr_le<uint16_t>(hdr.data() + 94, hdr_size);
    wr_le<uint32_t>(hdr.data() + 96, off_pts);
    wr_le<uint32_t>(hdr.data() + 100, (uint32_t)all_vlrs.size());
    hdr[104] = fmt;
    wr_le<uint16_t>(hdr.data() + 105, rec_len);
    wr_le<uint32_t>(hdr.data() + 107, leg_n);
    for (int k = 0; k < 5; ++k) wr_le<uint32_t>(hdr.data() + 111 + k * 4, by_ret[k]);
    for (int i = 0; i < 3; ++i) {
        wr_le<double>(hdr.data() + 131 + i * 8, pc.scale[i]);
        wr_le<double>(hdr.data() + 155 + i * 8, pc.offset[i]);
    }
    for (int k = 0; k < 6; ++k) wr_le<double>(hdr.data() + 179 + k * 8, mm[k]);
    if (vmin >= 3) wr_le<uint64_t>(hdr.data() + 227, (pc.hdr_mask & (1u << 10)) ? pc.hdr_waveform_start : 0);
    if (vmin >= 4) {
        wr_le<uint64_t>(hdr.data() + 247, ext_n);
        for (int k = 0; k < 15; ++k) wr_le<uint64_t>(hdr.data() + 255 + k * 8, ext_by_ret[k]);
    }

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "LAS write: cannot open " + path; return false; }
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    for (const auto& v : all_vlrs) {
        uint8_t vh[54] = {0};
        std::memcpy(vh + 2, v.user_id.c_str(), std::min<size_t>(16, v.user_id.size()));
        wr_le<uint16_t>(vh + 18, v.record_id);
        wr_le<uint16_t>(vh + 20, (uint16_t)v.data.size());
        std::memcpy(vh + 22, v.description.c_str(), std::min<size_t>(32, v.description.size()));
        std::fwrite(vh, 1, 54, f);
        if (!v.data.empty()) std::fwrite(v.data.data(), 1, v.data.size(), f);
    }

    auto fptr = [&](const std::string& nm) -> const Field* {
        auto it = pc.fields.find(nm);
        return (it == pc.fields.end()) ? nullptr : &it->second;
    };
    const Field* f_int = fptr("intensity");
    const Field* f_bf  = fptr("bit_fields");
    const Field* f_cls = fptr("classification");
    const Field* f_ud  = fptr("user_data");
    const Field* f_sa  = fptr("scan_angle");
    const Field* f_psi = fptr("point_source_id");
    const Field* f_gps = fptr("gps_time");
    const Field* f_r   = fptr("red");
    const Field* f_g   = fptr("green");
    const Field* f_b   = fptr("blue");
    const Field* f_nir = fptr("nir");
    bool has_gps = (fmt == 1 || fmt >= 3);
    bool has_rgb = (fmt == 2 || fmt == 3 || fmt == 5 || fmt == 7 || fmt == 8 || fmt == 10);
    bool has_nir = (fmt == 8 || fmt == 10);
    bool has_wave = (fmt == 4 || fmt == 5 || fmt == 9 || fmt == 10);
    std::vector<const Field*> f_wv(29, nullptr);
    if (has_wave) for (int k = 0; k < 29; ++k) f_wv[k] = fptr("wave#" + std::to_string(k));

    std::vector<uint8_t> rec(rec_len, 0);
    for (size_t i = 0; i < pc.n; ++i) {
        std::fill(rec.begin(), rec.end(), 0);
        wr_le<int32_t>(rec.data() + 0, pc.X[i]);
        wr_le<int32_t>(rec.data() + 4, pc.Y[i]);
        wr_le<int32_t>(rec.data() + 8, pc.Z[i]);
        if (f_int) wr_le<uint16_t>(rec.data() + 12, (uint16_t)f_int->at(i));
        uint16_t bf = f_bf ? (uint16_t)f_bf->at(i) : 0;
        uint8_t cls = f_cls ? (uint8_t)f_cls->at(i) : 0;
        if (fmt < 6) {
            rec[14] = (uint8_t)((bf & 7) | (((bf >> 4) & 7) << 3) | (((bf >> 8) & 1) << 6) | (((bf >> 9) & 1) << 7));
            rec[15] = (uint8_t)((cls & 0x1F) | (((bf >> 10) & 7) << 5));
            rec[16] = f_sa ? (uint8_t)(int8_t)f_sa->at(i) : 0;
            rec[17] = f_ud ? (uint8_t)f_ud->at(i) : 0;
            if (f_psi) wr_le<uint16_t>(rec.data() + 18, (uint16_t)f_psi->at(i));
            size_t off = 20;
            if (has_gps) { wr_le<uint64_t>(rec.data() + off, f_gps ? (uint64_t)f_gps->at(i) : 0); off += 8; }
            if (has_rgb) {
                wr_le<uint16_t>(rec.data() + off, f_r ? (uint16_t)f_r->at(i) : 0);
                wr_le<uint16_t>(rec.data() + off + 2, f_g ? (uint16_t)f_g->at(i) : 0);
                wr_le<uint16_t>(rec.data() + off + 4, f_b ? (uint16_t)f_b->at(i) : 0);
                off += 6;
            }
            if (has_wave) { for (int k = 0; k < 29; ++k) rec[off + k] = f_wv[k] ? (uint8_t)f_wv[k]->at(i) : 0; }
        } else {
            rec[14] = (uint8_t)((bf & 0x0F) | (((bf >> 4) & 0x0F) << 4));
            rec[15] = (uint8_t)(((bf >> 10) & 0x0F) | (((bf >> 14) & 0x03) << 4)
                                | (((bf >> 8) & 1) << 6) | (((bf >> 9) & 1) << 7));
            rec[16] = cls;
            rec[17] = f_ud ? (uint8_t)f_ud->at(i) : 0;
            if (f_sa) wr_le<int16_t>(rec.data() + 18, (int16_t)f_sa->at(i));
            if (f_psi) wr_le<uint16_t>(rec.data() + 20, (uint16_t)f_psi->at(i));
            wr_le<uint64_t>(rec.data() + 22, f_gps ? (uint64_t)f_gps->at(i) : 0);
            size_t off = 30;
            if (has_rgb) {
                wr_le<uint16_t>(rec.data() + off, f_r ? (uint16_t)f_r->at(i) : 0);
                wr_le<uint16_t>(rec.data() + off + 2, f_g ? (uint16_t)f_g->at(i) : 0);
                wr_le<uint16_t>(rec.data() + off + 4, f_b ? (uint16_t)f_b->at(i) : 0);
                off += 6;
            }
            if (has_nir) { wr_le<uint16_t>(rec.data() + off, f_nir ? (uint16_t)f_nir->at(i) : 0); off += 2; }
            if (has_wave) { for (int k = 0; k < 29; ++k) rec[off + k] = f_wv[k] ? (uint8_t)f_wv[k]->at(i) : 0; }
        }
        int num_eb = (int)rec_len - base_len;
        for (const auto& e : pc.extra) {
            int need = e.nbytes > 0 ? e.nbytes : ftype_size(e.type);
            if (e.byte_offset + need <= num_eb) {
                if (e.nbytes > 0) {
                    for (int q = 0; q < e.nbytes; ++q) {
                        const Field* ef = fptr(e.col + "#" + std::to_string(q));
                        if (ef) rec[base_len + e.byte_offset + q] = (uint8_t)ef->at(i);
                    }
                } else {
                    const Field* ef = fptr(e.col);
                    if (ef) write_raw_val(rec.data() + base_len + e.byte_offset, e.type, ef->at(i));
                }
            }
        }
        std::fwrite(rec.data(), 1, rec_len, f);
    }
    std::fclose(f);
    return true;
}

bool read_points_any(const std::string& path, std::vector<double>& xyz, size_t& n,
                     std::string& err, size_t max_points, int float_bytes[3]) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "PLY: cannot open " + path; return false; }
    std::string line;
    char buf[512];
    bool binary = false, in_vtx = false;
    size_t vcount = 0;
    struct Prop { std::string type, name; int sz; };
    std::vector<Prop> props;
    auto type_sz = [](const std::string& t) -> int {
        if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
        if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
        if (t == "int" || t == "uint" || t == "int32" || t == "uint32" || t == "float" || t == "float32") return 4;
        if (t == "double" || t == "float64") return 8;
        return 0;
    };
    while (std::fgets(buf, sizeof buf, f)) {
        std::istringstream ss(buf);
        std::string tok; ss >> tok;
        if (tok == "format") { std::string fmt; ss >> fmt; binary = (fmt == "binary_little_endian"); }
        else if (tok == "element") { std::string el; size_t c = 0; ss >> el >> c; in_vtx = (el == "vertex"); if (in_vtx) vcount = c; }
        else if (tok == "property" && in_vtx) {
            std::string pt, pn; ss >> pt >> pn;
            if (pt != "list") props.push_back({pt, pn, type_sz(pt)});
        } else if (tok == "end_header") break;
    }
    int ix = -1, iy = -1, iz = -1, stride = 0;
    std::vector<int> offs(props.size(), 0);
    for (size_t i = 0; i < props.size(); ++i) {
        offs[i] = stride; stride += props[i].sz;
        if (props[i].name == "x") ix = (int)i;
        else if (props[i].name == "y") iy = (int)i;
        else if (props[i].name == "z") iz = (int)i;
    }
    if (ix < 0 || iy < 0 || iz < 0) { std::fclose(f); err = "PLY: missing x/y/z"; return false; }
    if (float_bytes) {
        int idxs[3] = {ix, iy, iz};
        for (int c = 0; c < 3; ++c)
            float_bytes[c] = (props[idxs[c]].type == "float" || props[idxs[c]].type == "float32") ? 4 : 8;
    }
    n = (max_points && max_points < vcount) ? max_points : vcount;
    xyz.resize(n * 3);
    if (binary) {
        std::vector<uint8_t> raw(n * (size_t)stride);
        if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) { std::fclose(f); err = "PLY: truncated"; return false; }
        auto read_d = [&](const uint8_t* p, const std::string& t) -> double {
            if (t == "float" || t == "float32") return (double)rd_le<float>(p);
            if (t == "double" || t == "float64") return rd_le<double>(p);
            if (t == "int" || t == "int32") return (double)rd_le<int32_t>(p);
            if (t == "uint" || t == "uint32") return (double)rd_le<uint32_t>(p);
            if (t == "short" || t == "int16") return (double)rd_le<int16_t>(p);
            if (t == "ushort" || t == "uint16") return (double)rd_le<uint16_t>(p);
            if (t == "char" || t == "int8") return (double)(int8_t)p[0];
            return (double)p[0];
        };
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* r = raw.data() + i * (size_t)stride;
            xyz[i * 3 + 0] = read_d(r + offs[ix], props[ix].type);
            xyz[i * 3 + 1] = read_d(r + offs[iy], props[iy].type);
            xyz[i * 3 + 2] = read_d(r + offs[iz], props[iz].type);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (!std::fgets(buf, sizeof buf, f)) { std::fclose(f); err = "PLY: truncated ascii"; return false; }
            const char* p = buf;
            for (size_t j = 0; j < props.size(); ++j) {
                char* endp = nullptr;
                double v = std::strtod(p, &endp);
                p = endp;
                if ((int)j == ix) xyz[i * 3 + 0] = v;
                else if ((int)j == iy) xyz[i * 3 + 1] = v;
                else if ((int)j == iz) xyz[i * 3 + 2] = v;
            }
        }
    }
    std::fclose(f);
    return true;
}

bool pointclouds_equal(const PointCloud& a, const PointCloud& b, bool counts,
                       std::string& diff) {
    char m[256];
    auto bits_eq = [](double x, double y) { return std::memcmp(&x, &y, sizeof x) == 0; };
    if (a.n != b.n) { std::snprintf(m, sizeof m, "count %zu != %zu", a.n, b.n); diff = m; return false; }
    for (int c = 0; c < 3; ++c)
        if (!bits_eq(a.scale[c], b.scale[c]) || !bits_eq(a.offset[c], b.offset[c]))
            { diff = "scale / offset"; return false; }
    const std::vector<int32_t>* ga[3] = {&a.X, &a.Y, &a.Z};
    const std::vector<int32_t>* gb[3] = {&b.X, &b.Y, &b.Z};
    for (int c = 0; c < 3; ++c)
        for (size_t i = 0; i < a.n; ++i)
            if ((*ga[c])[i] != (*gb[c])[i]) {
                std::snprintf(m, sizeof m, "%c[%zu] %d != %d", "XYZ"[c], i, (*ga[c])[i], (*gb[c])[i]);
                diff = m; return false;
            }
    if (a.point_format != b.point_format || a.point_record_len != b.point_record_len ||
        a.version_minor != b.version_minor) { diff = "point format / record len / version"; return false; }
    if (a.fields.size() != b.fields.size()) { diff = "field count"; return false; }
    for (const auto& kv : a.fields) {
        auto it = b.fields.find(kv.first);
        if (it == b.fields.end()) { diff = "missing field: " + kv.first; return false; }
        for (size_t i = 0; i < a.n; ++i)
            if (kv.second.at(i) != it->second.at(i)) {
                std::snprintf(m, sizeof m, "%s[%zu] %lld != %lld", kv.first.c_str(), i,
                              (long long)kv.second.at(i), (long long)it->second.at(i));
                diff = m; return false;
            }
    }
    if (a.extra.size() != b.extra.size()) { diff = "ExtraBytes dim count"; return false; }
    for (size_t k = 0; k < a.extra.size(); ++k) {
        const ExtraDim& x = a.extra[k]; const ExtraDim& y = b.extra[k];
        if (x.name != y.name || x.col != y.col || x.type != y.type || x.nbytes != y.nbytes ||
            x.raw_dt != y.raw_dt || x.raw_opts != y.raw_opts || x.byte_offset != y.byte_offset ||
            x.undocumented != y.undocumented || x.description != y.description)
            { diff = "ExtraBytes dim: " + x.name; return false; }
    }
    auto vlr_eq = [](const std::vector<PointCloud::RawVlr>& x,
                     const std::vector<PointCloud::RawVlr>& y) {
        if (x.size() != y.size()) return false;
        for (size_t k = 0; k < x.size(); ++k)
            if (x[k].user_id != y[k].user_id || x[k].record_id != y[k].record_id ||
                x[k].description != y[k].description || x[k].data != y[k].data) return false;
        return true;
    };
    if (!vlr_eq(a.vlrs, b.vlrs)) { diff = "VLR"; return false; }
    if (!vlr_eq(a.evlrs, b.evlrs)) { diff = "EVLR"; return false; }
    if (a.extra_vlr != b.extra_vlr || a.extra_vlr_desc != b.extra_vlr_desc ||
        a.extra_vlr_pos != b.extra_vlr_pos) { diff = "ExtraBytes VLR"; return false; }
    if (a.file_source_id != b.file_source_id || a.global_encoding != b.global_encoding ||
        a.creation_day != b.creation_day || a.creation_year != b.creation_year ||
        a.system_identifier != b.system_identifier ||
        a.generating_software != b.generating_software) { diff = "header fields"; return false; }
    if (a.user_in_header != b.user_in_header || a.user_after_header != b.user_after_header)
        { diff = "user data"; return false; }
    if (std::memcmp(a.hdr_guid, b.hdr_guid, 16) != 0) { diff = "GUID"; return false; }
    if (counts) {
        for (int k = 0; k < 6; ++k)
            if (!bits_eq(a.hdr_minmax[k], b.hdr_minmax[k])) { diff = "header minmax"; return false; }
        if (a.hdr_legacy_n != b.hdr_legacy_n || a.hdr_ext_n != b.hdr_ext_n ||
            std::memcmp(a.hdr_by_ret, b.hdr_by_ret, sizeof a.hdr_by_ret) != 0 ||
            std::memcmp(a.hdr_ext_by_ret, b.hdr_ext_by_ret, sizeof a.hdr_ext_by_ret) != 0)
            { diff = "header point counts"; return false; }
    }
    return true;
}

} // namespace pcc
