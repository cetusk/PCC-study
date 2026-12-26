// PCC3 / PCC4 WebAssembly Engine (Pure C++17, Deterministic, Zero External Native Deps)
// Compiles with: em++ -O3 -std=c++17 -fwrapv -ffp-contract=off -DPCC3_NO_ZSTD -DPCC3_NO_LAS_STREAM -DPCC3_SINGLE_THREAD
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define WASM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define WASM_EXPORT extern "C"
#endif

#include "pcc/frame.hpp"
#include "pcc/grid.hpp"
#include "pcc/las.hpp"
#include "pcc3/pcc3_container.hpp"

namespace {

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static std::string json_esc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o.push_back((char)c);
    }
    return o;
}

static std::string ftype_name(pcc::FType t) {
    switch (t) {
        case pcc::FType::U8:  return "u8";
        case pcc::FType::I8:  return "i8";
        case pcc::FType::U16: return "u16";
        case pcc::FType::I16: return "i16";
        case pcc::FType::U32: return "u32";
        case pcc::FType::I32: return "i32";
        case pcc::FType::U64: return "u64";
        case pcc::FType::I64: return "i64";
        case pcc::FType::F32: return "f32";
        case pcc::FType::F64: return "f64";
    }
    return "i64";
}

static std::string lower_ext(const std::string& fn) {
    auto pos = fn.rfind('.');
    if (pos == std::string::npos) return "";
    std::string e = fn.substr(pos);
    for (char& c : e) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return e;
}

static bool write_all(const std::string& path, const uint8_t* data, size_t len) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (len == 0) || (std::fwrite(data, 1, len, f) == len);
    std::fclose(f);
    return ok;
}

static bool read_all(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0) { std::fclose(f); return false; }
    out.resize((size_t)sz);
    bool ok = (sz == 0) || (std::fread(out.data(), 1, (size_t)sz, f) == (size_t)sz);
    std::fclose(f);
    return ok;
}

// Write exact FGRD grid envelope matching frame.cpp
struct WasmGridCol {
    std::string name;
    double step = 0;
    int32_t dec_exp = -1;
    std::vector<uint64_t> neg_zero;
};

template<typename T>
static void put_pod(std::vector<uint8_t>& e, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    e.insert(e.end(), p, p + sizeof(T));
}

static void put_fgrd(const std::vector<WasmGridCol>& gc, pcc::Frame& f) {
    f.envelope.clear();
    if (gc.empty()) return;
    const char m[4] = {'F', 'G', 'R', 'D'};
    f.envelope.insert(f.envelope.end(), m, m + 4);
    put_pod<uint8_t>(f.envelope, (uint8_t)gc.size());
    for (const auto& c : gc) {
        uint16_t nl = (uint16_t)c.name.size();
        put_pod<uint16_t>(f.envelope, nl);
        f.envelope.insert(f.envelope.end(), c.name.begin(), c.name.end());
        put_pod<double>(f.envelope, c.step);
        put_pod<int32_t>(f.envelope, c.dec_exp);
        put_pod<uint32_t>(f.envelope, (uint32_t)c.neg_zero.size());
        for (uint64_t idx : c.neg_zero) put_pod<uint64_t>(f.envelope, idx);
    }
}

// Multi-property PLY loader (handles x,y,z + red,green,blue + arbitrary scalar properties).
// Falls back to pcc::load_frame() for XYZ-only PLY to guarantee 100% SHA-256 identity with CLI!
static bool load_ply_full(const std::string& path, pcc::Frame& f, std::string& err) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "PLY: cannot open " + path; return false; }
    char line[512];
    bool binary = false, in_vtx = false;
    size_t vcount = 0;
    struct Prop { std::string type, name; int sz; pcc::FType ft; };
    std::vector<Prop> props;
    auto parse_t = [](const std::string& t, int& sz, pcc::FType& ft) -> bool {
        if (t == "uchar" || t == "uint8")  { sz = 1; ft = pcc::FType::U8;  return true; }
        if (t == "char"  || t == "int8")   { sz = 1; ft = pcc::FType::I8;  return true; }
        if (t == "ushort"|| t == "uint16") { sz = 2; ft = pcc::FType::U16; return true; }
        if (t == "short" || t == "int16")  { sz = 2; ft = pcc::FType::I16; return true; }
        if (t == "uint"  || t == "uint32") { sz = 4; ft = pcc::FType::U32; return true; }
        if (t == "int"   || t == "int32")  { sz = 4; ft = pcc::FType::I32; return true; }
        if (t == "float" || t == "float32"){ sz = 4; ft = pcc::FType::F32; return true; }
        if (t == "double"|| t == "float64"){ sz = 8; ft = pcc::FType::F64; return true; }
        return false;
    };
    while (std::fgets(line, sizeof line, fp)) {
        std::istringstream ss(line);
        std::string tok; ss >> tok;
        if (tok == "format") {
            std::string fmt; ss >> fmt;
            if (fmt == "binary_big_endian") { std::fclose(fp); err = "PLY: big-endian binary not supported"; return false; }
            binary = (fmt == "binary_little_endian");
        } else if (tok == "element") {
            std::string el; size_t c = 0; ss >> el >> c;
            in_vtx = (el == "vertex");
            if (in_vtx) vcount = c;
        } else if (tok == "property" && in_vtx) {
            std::string pt, pn; ss >> pt >> pn;
            if (pt == "list") { continue; }
            int sz = 0; pcc::FType ft = pcc::FType::F32;
            if (!parse_t(pt, sz, ft)) { std::fclose(fp); err = "PLY: unknown property type " + pt; return false; }
            props.push_back({pt, pn, sz, ft});
        } else if (tok == "end_header") {
            break;
        }
    }

    int ix = -1, iy = -1, iz = -1;
    for (size_t i = 0; i < props.size(); ++i) {
        if (props[i].name == "x" || props[i].name == "X") ix = (int)i;
        else if (props[i].name == "y" || props[i].name == "Y") iy = (int)i;
        else if (props[i].name == "z" || props[i].name == "Z") iz = (int)i;
    }
    if (ix < 0 || iy < 0 || iz < 0) { std::fclose(fp); err = "PLY: missing x/y/z vertex properties"; return false; }

    // If XYZ-only, delegate directly to pcc::load_frame for 100% CLI byte parity!
    if (props.size() == 3) {
        std::fclose(fp);
        return pcc::load_frame(path, f, err);
    }

    const size_t n = vcount;
    std::vector<int> offs(props.size(), 0);
    int stride = 0;
    for (size_t i = 0; i < props.size(); ++i) { offs[i] = stride; stride += props[i].sz; }

    std::vector<std::vector<double>> gcols(3, std::vector<double>(n));
    struct AttrCol { std::string name; pcc::FType ft; int idx; std::vector<int64_t> v; };
    std::vector<AttrCol> attrs;
    for (size_t i = 0; i < props.size(); ++i) {
        if ((int)i == ix || (int)i == iy || (int)i == iz) continue;
        std::string nm = props[i].name;
        if (nm == "r" || nm == "R" || nm == "diffuse_red") nm = "red";
        else if (nm == "g" || nm == "G" || nm == "diffuse_green") nm = "green";
        else if (nm == "b" || nm == "B" || nm == "diffuse_blue") nm = "blue";
        attrs.push_back({nm, props[i].ft, (int)i, std::vector<int64_t>(n)});
    }

    auto rd_dbl = [](const uint8_t* p, pcc::FType ft) -> double {
        switch (ft) {
            case pcc::FType::F32: { float v; std::memcpy(&v, p, 4); return (double)v; }
            case pcc::FType::F64: { double v; std::memcpy(&v, p, 8); return v; }
            case pcc::FType::I32: { int32_t v; std::memcpy(&v, p, 4); return (double)v; }
            case pcc::FType::U32: { uint32_t v; std::memcpy(&v, p, 4); return (double)v; }
            case pcc::FType::I16: { int16_t v; std::memcpy(&v, p, 2); return (double)v; }
            case pcc::FType::U16: { uint16_t v; std::memcpy(&v, p, 2); return (double)v; }
            case pcc::FType::I8:  return (double)(int8_t)p[0];
            default:              return (double)p[0];
        }
    };
    auto rd_i64 = [](const uint8_t* p, pcc::FType ft) -> int64_t {
        switch (ft) {
            case pcc::FType::U8:  return (int64_t)p[0];
            case pcc::FType::I8:  return (int64_t)(int8_t)p[0];
            case pcc::FType::U16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
            case pcc::FType::I16: { int16_t v; std::memcpy(&v, p, 2); return v; }
            case pcc::FType::U32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
            case pcc::FType::I32: { int32_t v; std::memcpy(&v, p, 4); return v; }
            case pcc::FType::F32: { uint32_t v; std::memcpy(&v, p, 4); return (int64_t)v; }
            default:              { uint64_t v; std::memcpy(&v, p, 8); return (int64_t)v; }
        }
    };

    if (binary) {
        std::vector<uint8_t> raw(n * (size_t)stride);
        if (std::fread(raw.data(), 1, raw.size(), fp) != raw.size()) {
            std::fclose(fp); err = "PLY: truncated binary vertex payload"; return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* r = raw.data() + i * (size_t)stride;
            gcols[0][i] = rd_dbl(r + offs[ix], props[ix].ft);
            gcols[1][i] = rd_dbl(r + offs[iy], props[iy].ft);
            gcols[2][i] = rd_dbl(r + offs[iz], props[iz].ft);
            for (auto& a : attrs) a.v[i] = rd_i64(r + offs[a.idx], a.ft);
        }
    } else {
        std::vector<double> row(props.size(), 0.0);
        for (size_t i = 0; i < n; ++i) {
            if (!std::fgets(line, sizeof line, fp)) { std::fclose(fp); err = "PLY: truncated ascii payload"; return false; }
            const char* p = line;
            for (size_t j = 0; j < props.size(); ++j) {
                char* ep = nullptr;
                row[j] = std::strtod(p, &ep);
                p = ep;
            }
            gcols[0][i] = row[ix];
            gcols[1][i] = row[iy];
            gcols[2][i] = row[iz];
            for (auto& a : attrs) {
                double dv = row[a.idx];
                if (a.ft == pcc::FType::F32) {
                    float fv = (float)dv; uint32_t b; std::memcpy(&b, &fv, 4); a.v[i] = (int64_t)b;
                } else if (a.ft == pcc::FType::F64) {
                    uint64_t b; std::memcpy(&b, &dv, 8); a.v[i] = (int64_t)b;
                } else {
                    a.v[i] = (int64_t)std::llround(dv);
                }
            }
        }
    }
    std::fclose(fp);

    f = pcc::Frame{};
    f.n = n;
    f.source_kind = "ply";
    f.source_bytes = (uint64_t)n * (uint64_t)stride;
    int idxs[3] = {ix, iy, iz};
    int rb[3] = {
        (binary && props[ix].ft == pcc::FType::F32) ? 4 : 8,
        (binary && props[iy].ft == pcc::FType::F32) ? 4 : 8,
        (binary && props[iz].ft == pcc::FType::F32) ? 4 : 8,
    };
    bool is_int_ply = (props[ix].ft != pcc::FType::F32 && props[ix].ft != pcc::FType::F64 &&
                       props[iy].ft != pcc::FType::F32 && props[iy].ft != pcc::FType::F64 &&
                       props[iz].ft != pcc::FType::F32 && props[iz].ft != pcc::FType::F64);
    const char* nm[3] = {"X", "Y", "Z"};
    std::vector<WasmGridCol> gc;

    if (is_int_ply) {
        f.geom_repr = "int";
        for (int c = 0; c < 3; ++c) {
            pcc::ColSpec sp; sp.name = nm[c]; sp.ftype = props[idxs[c]].ft; sp.role = pcc::Role::Geometry;
            f.schema.push_back(sp);
            f.scale[c] = 1.0; f.offset[c] = 0.0;
            std::vector<int64_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = (int64_t)std::llround(gcols[c][i]);
            f.col[nm[c]] = std::move(v);
        }
    } else {
        std::vector<pcc::GridFit> fit(3);
        for (int c = 0; c < 3; ++c) {
            if (rb[c] == 4) {
                std::vector<float> f32(n);
                for (size_t i = 0; i < n; ++i) f32[i] = (float)gcols[c][i];
                fit[c] = pcc::fit_grid_f32(f32.data(), n);
            } else {
                fit[c] = pcc::fit_grid_f64(gcols[c].data(), n);
            }
        }
        bool geom_int = fit[0].ok && fit[1].ok && fit[2].ok;
        bool all_f32 = (rb[0] == 4 && rb[1] == 4 && rb[2] == 4);
        f.geom_repr = geom_int ? "int" : (all_f32 ? "f32bits" : "f64bits");
        for (int c = 0; c < 3; ++c) {
            pcc::ColSpec sp; sp.name = nm[c];
            sp.ftype = (rb[c] == 4) ? pcc::FType::F32 : pcc::FType::F64;
            sp.role = pcc::Role::Geometry;
            f.schema.push_back(sp);
            std::vector<int64_t> v(n);
            if (geom_int) {
                const double st = fit[c].step;
                const double p10 = fit[c].dec_exp >= 0 ? pcc::exact_pow10(fit[c].dec_exp) : 0.0;
                for (size_t i = 0; i < n; ++i)
                    v[i] = (int64_t)std::llround(fit[c].dec_exp >= 0 ? gcols[c][i] * p10 : gcols[c][i] / st);
                f.scale[c] = st; f.offset[c] = 0.0;
                gc.push_back({nm[c], st, (int32_t)fit[c].dec_exp, fit[c].neg_zero});
            } else if (all_f32) {
                for (size_t i = 0; i < n; ++i) { float ff = (float)gcols[c][i]; uint32_t b; std::memcpy(&b, &ff, 4); v[i] = (int64_t)b; }
            } else {
                for (size_t i = 0; i < n; ++i) { uint64_t b; std::memcpy(&b, &gcols[c][i], 8); v[i] = (int64_t)b; }
            }
            f.col[nm[c]] = std::move(v);
        }
        put_fgrd(gc, f);
    }

    for (auto& a : attrs) {
        pcc::ColSpec sp; sp.name = a.name; sp.ftype = a.ft; sp.role = pcc::Role::Attribute;
        f.schema.push_back(sp);
        f.col[a.name] = std::move(a.v);
    }
    return true;
}

// Persistent output buffers for zero-copy JS HEAPU8 reads
static std::vector<uint8_t> g_pcc3_buf;
static std::vector<uint8_t> g_restored_buf;
static std::vector<uint8_t> g_sample_buf;
static std::vector<float>   g_preview_xyz;
static std::vector<uint8_t> g_preview_rgb;
static std::string          g_json_out;

static void colormap_turbo(double t, uint8_t& r, uint8_t& g, uint8_t& b) {
    t = std::max(0.0, std::min(1.0, t));
    // Smooth perceptual blue -> cyan -> emerald -> amber -> coral ramp
    double rr = std::max(0.0, std::min(1.0, 1.5 - std::fabs(4.0 * t - 3.0)));
    double gg = std::max(0.0, std::min(1.0, 1.5 - std::fabs(4.0 * t - 2.0)));
    double bb = std::max(0.0, std::min(1.0, 1.5 - std::fabs(4.0 * t - 1.0)));
    r = (uint8_t)std::lround(40.0 + 210.0 * rr);
    g = (uint8_t)std::lround(45.0 + 200.0 * gg);
    b = (uint8_t)std::lround(55.0 + 195.0 * bb);
}

static void extract_preview(const pcc::Frame& fr, double bbox_out[6]) {
    g_preview_xyz.clear();
    g_preview_rgb.clear();
    for (int i = 0; i < 6; ++i) bbox_out[i] = 0.0;
    const size_t n = (size_t)fr.n;
    if (n == 0) return;

    std::vector<double> world;
    pcc::frame_world(fr, world);
    double lo[3] = {world[0], world[1], world[2]};
    double hi[3] = {world[0], world[1], world[2]};
    for (size_t i = 1; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            double v = world[i * 3 + c];
            if (v < lo[c]) lo[c] = v;
            if (v > hi[c]) hi[c] = v;
        }
    }
    bbox_out[0] = lo[0]; bbox_out[1] = lo[1]; bbox_out[2] = lo[2];
    bbox_out[3] = hi[0]; bbox_out[4] = hi[1]; bbox_out[5] = hi[2];

    const size_t MAX_PREVIEW = 120000;
    const size_t step = (n > MAX_PREVIEW) ? ((n + MAX_PREVIEW - 1) / MAX_PREVIEW) : 1;
    const size_t m = (n + step - 1) / step;
    g_preview_xyz.resize(m * 3);
    g_preview_rgb.resize(m * 3);

    const pcc::Col* cR = fr.get("red");
    const pcc::Col* cG = fr.get("green");
    const pcc::Col* cB = fr.get("blue");
    bool has_rgb = (cR && cG && cB);
    int rgb_shift = 0;
    if (has_rgb) {
        int64_t mx = 0;
        for (size_t i = 0; i < n; i += step) {
            mx = std::max(mx, std::max((*cR)[i], std::max((*cG)[i], (*cB)[i])));
        }
        if (mx > 255) rgb_shift = 8; // 16-bit LAS RGB -> 8-bit preview
    }
    const pcc::Col* cInt = fr.get("intensity");
    double int_lo = 0.0, int_hi = 1.0;
    bool int_is_f32 = false;
    if (!has_rgb && cInt) {
        const auto* sp = fr.spec("intensity");
        int_is_f32 = (sp && sp->ftype == pcc::FType::F32 && fr.envelope.empty());
        double mn = 1e30, mx = -1e30;
        for (size_t i = 0; i < n; i += step) {
            double iv = (double)(*cInt)[i];
            if (int_is_f32) { uint32_t u = (uint32_t)(*cInt)[i]; float fv; std::memcpy(&fv, &u, 4); iv = fv; }
            if (iv < mn) mn = iv;
            if (iv > mx) mx = iv;
        }
        int_lo = mn; int_hi = (mx > mn) ? mx : (mn + 1.0);
    }

    double cx = 0.5 * (lo[0] + hi[0]);
    double cy = 0.5 * (lo[1] + hi[1]);
    double cz = 0.5 * (lo[2] + hi[2]);
    double span = std::max(1e-9, std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2])));
    double inv_s = 2.0 / span;
    double zspan = std::max(1e-9, hi[2] - lo[2]);

    size_t k = 0;
    for (size_t i = 0; i < n && k < m; i += step, ++k) {
        g_preview_xyz[k * 3 + 0] = (float)((world[i * 3 + 0] - cx) * inv_s);
        g_preview_xyz[k * 3 + 1] = (float)((world[i * 3 + 1] - cy) * inv_s);
        g_preview_xyz[k * 3 + 2] = (float)((world[i * 3 + 2] - cz) * inv_s);
        if (has_rgb) {
            g_preview_rgb[k * 3 + 0] = (uint8_t)std::max<int64_t>(0, std::min<int64_t>(255, (*cR)[i] >> rgb_shift));
            g_preview_rgb[k * 3 + 1] = (uint8_t)std::max<int64_t>(0, std::min<int64_t>(255, (*cG)[i] >> rgb_shift));
            g_preview_rgb[k * 3 + 2] = (uint8_t)std::max<int64_t>(0, std::min<int64_t>(255, (*cB)[i] >> rgb_shift));
        } else {
            double tz = (world[i * 3 + 2] - lo[2]) / zspan;
            if (cInt) {
                double iv = (double)(*cInt)[i];
                if (int_is_f32) { uint32_t u = (uint32_t)(*cInt)[i]; float fv; std::memcpy(&fv, &u, 4); iv = fv; }
                double ti = std::max(0.0, std::min(1.0, (iv - int_lo) / (int_hi - int_lo)));
                colormap_turbo(0.65 * tz + 0.35 * ti, g_preview_rgb[k * 3 + 0], g_preview_rgb[k * 3 + 1], g_preview_rgb[k * 3 + 2]);
            } else {
                colormap_turbo(tz, g_preview_rgb[k * 3 + 0], g_preview_rgb[k * 3 + 1], g_preview_rgb[k * 3 + 2]);
            }
        }
    }
}

static bool write_restored_frame(const pcc::Frame& fr, const std::string& ext,
                                 std::vector<uint8_t>& out, std::string& err) {
    std::string p = "/tmp/pcc4_out" + ext;
    if (ext == ".bin") {
        if (!pcc::frame_to_kitti_bin(fr, p, err)) return false;
    } else if (ext == ".las") {
        pcc::PointCloud pc;
        if (!pcc::frame_to_las(fr, pc, err)) return false;
        if (!pcc::write_las(p, pc, pc.order, err)) return false;
    } else {
        if (!pcc::frame_to_ply(fr, p, err)) return false;
    }
    if (!read_all(p, out)) { err = "Failed to read restored output buffer"; return false; }
    std::remove(p.c_str());
    return true;
}

static std::string detect_engine_label(const pcc::Frame& fr, const pcc3::PackOptions& opts) {
    if (opts.order_free) {
        if (opts.gpu_profile) return "PCC7 Track C GPU (OctGPU S3 + RgbLodGPU-P7 3D-LZ+ARMA+Ridge)";
        if (opts.fast_profile) return "PCC3 v4 Fast (Octree-Mix + Morton)";
        return "PCC7 (OctRG 48-way O_h + 3-Ring ARMA + Joint-Coons + 3D-LZ)";
    }
    if (fr.source_kind == "kitti") {
        if (opts.gpu_profile) return "PCC4 Track A GPU (SensorLattice 2-Wave rANS)";
        if (opts.fast_profile) return "PCC3 v4 Fast (RCCD Fast)";
        return "PCC4 Track A (SensorLattice 2-Wave Checkerboard)";
    }
    if (opts.gpu_profile) return "PCC3 GPU Tier 2 (128-Lane Warp-rANS)";
    if (opts.fast_profile) return "PCC3 v4 Fast (RCCD + Linear Blend)";
    return "PCC3 v4 Max (RCCD-MoE + LogisticMixer<6>)";
}

} // namespace

WASM_EXPORT const uint8_t* pcc4_get_pcc3_ptr()     { return g_pcc3_buf.data(); }
WASM_EXPORT uint32_t       pcc4_get_pcc3_len()     { return (uint32_t)g_pcc3_buf.size(); }
WASM_EXPORT const uint8_t* pcc4_get_restored_ptr() { return g_restored_buf.data(); }
WASM_EXPORT uint32_t       pcc4_get_restored_len() { return (uint32_t)g_restored_buf.size(); }
WASM_EXPORT const uint8_t* pcc4_get_sample_ptr()   { return g_sample_buf.data(); }
WASM_EXPORT uint32_t       pcc4_get_sample_len()   { return (uint32_t)g_sample_buf.size(); }
WASM_EXPORT const float*   pcc4_get_preview_xyz()  { return g_preview_xyz.data(); }
WASM_EXPORT const uint8_t* pcc4_get_preview_rgb()  { return g_preview_rgb.data(); }
WASM_EXPORT uint32_t       pcc4_get_preview_cnt()  { return (uint32_t)(g_preview_xyz.size() / 3); }
WASM_EXPORT const char*    pcc4_get_json_ptr()     { return g_json_out.c_str(); }

WASM_EXPORT uint8_t* pcc4_alloc(uint32_t sz) { return (uint8_t*)std::malloc(sz ? sz : 1); }
WASM_EXPORT void     pcc4_free(uint8_t* p)   { std::free(p); }

// Compress + immediate round-trip decode + exact verification
// profile_id: 0=max, 1=fast, 2=gpu
WASM_EXPORT int pcc4_compress(const uint8_t* data, uint32_t len, const char* filename,
                              int profile_id, int order_free, double eps_m) {
    g_pcc3_buf.clear();
    g_restored_buf.clear();
    g_preview_xyz.clear();
    g_preview_rgb.clear();

    auto fail = [&](const std::string& msg) -> int {
        g_json_out = "{\"ok\":false,\"error\":\"" + json_esc(msg) + "\"}";
        return 0;
    };

    if (!data || len == 0) return fail("Empty input buffer");
    std::string fn = filename ? filename : "input.ply";
    std::string ext = lower_ext(fn);
    if (ext != ".ply" && ext != ".bin" && ext != ".las" && ext != ".laz") {
        return fail("Unsupported file extension '" + ext + "'. Supported: .ply, .bin (KITTI), .las, .pcc3");
    }

    std::string in_path = "/tmp/pcc4_in" + ext;
    if (!write_all(in_path, data, len)) return fail("Failed to stage input in MEMFS");

    pcc::Frame fr;
    std::string err;
    bool loaded = (ext == ".ply") ? load_ply_full(in_path, fr, err) : pcc::load_frame(in_path, fr, err);
    std::remove(in_path.c_str());
    if (!loaded) return fail(err);
    if (fr.n == 0) return fail("Input point cloud has 0 points");

    pcc3::PackOptions opts;
    opts.fast_profile = (profile_id == 1);
    opts.gpu_profile  = (profile_id == 2);
    opts.order_free   = (order_free != 0);
    opts.eps          = (eps_m > 0.0) ? eps_m : 0.0;
    opts.threads      = 1;

    pcc3::PackStats stats;
    auto t0 = Clock::now();
    g_pcc3_buf = pcc3::Pcc3Container::pack(fr, &stats, opts);
    double enc_ms = ms_since(t0);

    // Immediate deterministic round-trip decode & verification
    pcc::Frame dec;
    auto t1 = Clock::now();
    if (!pcc3::Pcc3Container::unpack(g_pcc3_buf.data(), g_pcc3_buf.size(), dec, err, 1)) {
        return fail("Round-trip unpack failed: " + err);
    }
    double dec_ms = ms_since(t1);

    bool verified = false;
    std::string verify_mode, verify_note;
    if (opts.order_free) {
        verify_mode = (opts.eps > 0.0) ? "multiset-bounded" : "multiset-bit-exact";
        std::string diff;
        verified = pcc3::Pcc3Container::frames_multiset_equal(fr, dec, opts.eps, diff);
        verify_note = verified ? "All points & attributes match as an exact 3D multiset" : ("Mismatch: " + diff);
    } else if (opts.eps > 0.0) {
        verify_mode = "bounded-eps";
        double mmax = 0.0;
        std::string diff;
        verified = pcc3::Pcc3Container::verify_chunk_bounded(fr, dec, opts.eps, mmax, diff);
        std::ostringstream os; os << std::fixed << std::setprecision(5) << "max 3D error = " << mmax << " m <= " << opts.eps << " m (attributes 100% lossless)";
        verify_note = verified ? os.str() : ("Exceeded bound: " + diff);
    } else {
        verify_mode = "sequence-bit-exact";
        std::string diff;
        verified = pcc::frames_equal(fr, dec, diff);
        verify_note = verified ? "100% bit-exact sequence & all columns identical" : ("Mismatch: " + diff);
    }

    std::string out_ext = (fr.source_kind == "kitti") ? ".bin" : ((fr.source_kind == "las") ? ".las" : ".ply");
    if (!write_restored_frame(dec, out_ext, g_restored_buf, err)) {
        return fail("Restored serialization failed: " + err);
    }

    double bbox[6];
    extract_preview(dec, bbox);

    const double n_d = (double)fr.n;
    const double bpp = (double)g_pcc3_buf.size() * 8.0 / n_d;
    const double geom_bpp = (double)stats.geom_bytes * 8.0 / n_d;
    const double attr_bpp = (double)stats.attr_bytes * 8.0 / n_d;
    const double hdr_bpp  = (double)stats.header_bytes * 8.0 / n_d;
    const double ratio = g_pcc3_buf.empty() ? 0.0 : ((double)len / (double)g_pcc3_buf.size());
    const std::string prof_str = (profile_id == 2) ? "gpu" : ((profile_id == 1) ? "fast" : "max");

    std::string cli = "pcc3 pack " + fn + " out.pcc3 --profile " + prof_str;
    if (opts.order_free) cli += " --order-free";
    if (opts.eps > 0.0) {
        std::ostringstream es; es << opts.eps;
        cli += " --eps " + es.str();
    }
    cli += " --verify";

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{"
       << "\"ok\":true,"
       << "\"mode\":\"compress\","
       << "\"points\":" << fr.n << ","
       << "\"orig_bytes\":" << len << ","
       << "\"source_bytes\":" << fr.source_bytes << ","
       << "\"pcc3_bytes\":" << g_pcc3_buf.size() << ","
       << "\"restored_bytes\":" << g_restored_buf.size() << ","
       << "\"restored_ext\":\"" << out_ext << "\","
       << "\"bpp\":" << bpp << ","
       << "\"geom_bpp\":" << geom_bpp << ","
       << "\"attr_bpp\":" << attr_bpp << ","
       << "\"hdr_bpp\":" << hdr_bpp << ","
       << "\"ratio\":" << ratio << ","
       << "\"enc_ms\":" << enc_ms << ","
       << "\"dec_ms\":" << dec_ms << ","
       << "\"profile\":\"" << prof_str << "\","
       << "\"order_free\":" << (opts.order_free ? "true" : "false") << ","
       << "\"eps\":" << opts.eps << ","
       << "\"measured_max_err\":" << stats.measured_max_err << ","
       << "\"measured_rms_err\":" << stats.measured_rms_err << ","
       << "\"verified\":" << (verified ? "true" : "false") << ","
       << "\"verify_mode\":\"" << verify_mode << "\","
       << "\"verify_note\":\"" << json_esc(verify_note) << "\","
       << "\"source_kind\":\"" << json_esc(fr.source_kind) << "\","
       << "\"geom_repr\":\"" << json_esc(fr.geom_repr) << "\","
       << "\"engine\":\"" << json_esc(detect_engine_label(fr, opts)) << "\","
       << "\"chunks\":" << stats.num_chunks << ","
       << "\"cli_cmd\":\"" << json_esc(cli) << "\","
       << "\"preview_count\":" << (g_preview_xyz.size() / 3) << ","
       << "\"bbox\":[" << bbox[0] << "," << bbox[1] << "," << bbox[2] << "," << bbox[3] << "," << bbox[4] << "," << bbox[5] << "],"
       << "\"columns\":[";
    for (size_t i = 0; i < fr.schema.size(); ++i) {
        if (i) js << ",";
        const auto& sp = fr.schema[i];
        size_t cbytes = 0;
        for (const auto& kv : stats.breakdown) if (kv.first == sp.name) { cbytes = kv.second; break; }
        js << "{\"name\":\"" << json_esc(sp.name) << "\",\"ftype\":\"" << ftype_name(sp.ftype)
           << "\",\"role\":" << (int)sp.role << ",\"bytes\":" << cbytes << "}";
    }
    js << "]}";
    g_json_out = js.str();
    return 1;
}

// Decompress an uploaded .pcc3 archive back to .ply / .bin / .las + preview + metadata
WASM_EXPORT int pcc4_decompress(const uint8_t* data, uint32_t len) {
    g_pcc3_buf.clear();
    g_restored_buf.clear();
    g_preview_xyz.clear();
    g_preview_rgb.clear();

    auto fail = [&](const std::string& msg) -> int {
        g_json_out = "{\"ok\":false,\"error\":\"" + json_esc(msg) + "\"}";
        return 0;
    };
    if (!data || len < 14) return fail("Invalid or truncated .pcc3 archive");

    // Stage for O(1) footer index read
    std::string tmp_pcc = "/tmp/pcc4_dec.pcc3";
    if (!write_all(tmp_pcc, data, len)) return fail("Failed to stage .pcc3 in MEMFS");
    pcc3::ArchiveIndex idx;
    std::string err;
    bool has_idx = pcc3::Pcc3Container::read_index_file(tmp_pcc, idx, err);
    std::remove(tmp_pcc.c_str());

    pcc::Frame dec;
    auto t0 = Clock::now();
    if (!pcc3::Pcc3Container::unpack(data, len, dec, err, 1)) {
        return fail("PCC3 unpack failed: " + err);
    }
    double dec_ms = ms_since(t0);

    std::string out_ext = (dec.source_kind == "kitti") ? ".bin" : ((dec.source_kind == "las") ? ".las" : ".ply");
    if (!write_restored_frame(dec, out_ext, g_restored_buf, err)) {
        return fail("Serialization failed: " + err);
    }

    double bbox[6];
    extract_preview(dec, bbox);

    const double bpp = dec.n ? ((double)len * 8.0 / (double)dec.n) : 0.0;
    std::string prof = has_idx ? (idx.gpu_profile ? "gpu" : (idx.fast_profile ? "fast" : "max")) : "v3";

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{"
       << "\"ok\":true,"
       << "\"mode\":\"decompress\","
       << "\"points\":" << dec.n << ","
       << "\"pcc3_bytes\":" << len << ","
       << "\"restored_bytes\":" << g_restored_buf.size() << ","
       << "\"restored_ext\":\"" << out_ext << "\","
       << "\"bpp\":" << bpp << ","
       << "\"dec_ms\":" << dec_ms << ","
       << "\"version\":" << (has_idx ? (int)idx.version : 3) << ","
       << "\"profile\":\"" << prof << "\","
       << "\"order_free\":" << ((has_idx && idx.order_free) ? "true" : "false") << ","
       << "\"exact\":" << (dec.fid.exact ? "true" : "false") << ","
       << "\"source_kind\":\"" << json_esc(dec.source_kind) << "\","
       << "\"geom_repr\":\"" << json_esc(dec.geom_repr) << "\","
       << "\"chunks\":" << (has_idx ? idx.chunks.size() : 1) << ","
       << "\"preview_count\":" << (g_preview_xyz.size() / 3) << ","
       << "\"bbox\":[" << bbox[0] << "," << bbox[1] << "," << bbox[2] << "," << bbox[3] << "," << bbox[4] << "," << bbox[5] << "],"
       << "\"columns\":[";
    for (size_t i = 0; i < dec.schema.size(); ++i) {
        if (i) js << ",";
        js << "{\"name\":\"" << json_esc(dec.schema[i].name) << "\",\"ftype\":\"" << ftype_name(dec.schema[i].ftype)
           << "\",\"role\":" << (int)dec.schema[i].role << "}";
    }
    js << "]}";
    g_json_out = js.str();
    return 1;
}

// Generate deterministic built-in benchmark point clouds (zero external binary assets needed!)
// sample_id:
//   0 = torus_rgb_vox10.ply (10-bit voxelized textured 3D torus knot, ~40k pts, Track B/C)
//   1 = kitti_sim_64ch.bin  (64-ring Velodyne rotating LiDAR street scene, ~58k pts, Track A)
//   2 = airborne_als_tile.las (LAS 1.4 PF6 airborne LiDAR terrain+buildings+trees, ~40k pts, PCC3 v4)
WASM_EXPORT int pcc4_generate_sample(int sample_id) {
    g_sample_buf.clear();
    if (sample_id == 0) {
        // 10-bit integer voxelized 3D torus with smooth multi-harmonic RGB texture
        struct Vtx { float x, y, z; uint8_t r, g, b; };
        std::vector<Vtx> pts;
        std::unordered_set<uint64_t> seen;
        const int NU = 360, NV = 140;
        const double PI = 3.14159265358979323846;
        pts.reserve(45000);
        seen.reserve(65536);
        for (int iu = 0; iu < NU; ++iu) {
            double u = 2.0 * PI * iu / NU;
            double cu = std::cos(u), su = std::sin(u);
            double r_mod = 1.0 + 0.18 * std::cos(3.0 * u);
            for (int iv = 0; iv < NV; ++iv) {
                double v = 2.0 * PI * iv / NV;
                double cv = std::cos(v), sv = std::sin(v);
                double rad = (240.0 + 92.0 * r_mod * cv);
                double px = 512.0 + rad * cu;
                double py = 512.0 + rad * su;
                double pz = 512.0 + 92.0 * r_mod * sv + 48.0 * std::sin(3.0 * u);
                int ix = (int)std::lround(px);
                int iy = (int)std::lround(py);
                int iz = (int)std::lround(pz);
                if (ix < 0 || ix > 1023 || iy < 0 || iy > 1023 || iz < 0 || iz > 1023) continue;
                uint64_t key = ((uint64_t)ix << 20) | ((uint64_t)iy << 10) | (uint64_t)iz;
                if (!seen.insert(key).second) continue;
                // Smooth textured RGB (banded + subtle spatial ripple)
                double band = 0.5 + 0.5 * std::sin(4.0 * u + 2.0 * v);
                double hi = 0.5 + 0.5 * std::cos(2.0 * u - 3.0 * v);
                uint8_t r = (uint8_t)std::lround(55.0 + 175.0 * band + 18.0 * std::sin(0.08 * ix));
                uint8_t g = (uint8_t)std::lround(75.0 + 145.0 * hi   + 16.0 * std::cos(0.08 * iy));
                uint8_t b = (uint8_t)std::lround(115.0 + 120.0 * (1.0 - band) + 12.0 * std::sin(0.07 * iz));
                pts.push_back({(float)ix, (float)iy, (float)iz, r, g, b});
            }
        }
        std::ostringstream hdr;
        hdr << "ply\nformat binary_little_endian 1.0\n"
            << "element vertex " << pts.size() << "\n"
            << "property float x\nproperty float y\nproperty float z\n"
            << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            << "end_header\n";
        std::string hs = hdr.str();
        g_sample_buf.reserve(hs.size() + pts.size() * 15);
        g_sample_buf.insert(g_sample_buf.end(), hs.begin(), hs.end());
        for (const auto& q : pts) {
            uint8_t rec[15];
            std::memcpy(rec + 0, &q.x, 4);
            std::memcpy(rec + 4, &q.y, 4);
            std::memcpy(rec + 8, &q.z, 4);
            rec[12] = q.r; rec[13] = q.g; rec[14] = q.b;
            g_sample_buf.insert(g_sample_buf.end(), rec, rec + 15);
        }
        g_json_out = "{\"ok\":true,\"filename\":\"torus_rgb_vox10.ply\",\"points\":" + std::to_string(pts.size()) +
                     ",\"bytes\":" + std::to_string(g_sample_buf.size()) +
                     ",\"recommended_profile\":\"max\",\"recommended_order_free\":true}";
        return 1;
    }

    if (sample_id == 1) {
        // Realistic 64-ring Velodyne HDL-64E street sweep (1mm quantized float32 XYZ + 0.01 intensity)
        const int RINGS = 64;
        const int TICKS = 960;
        const double PI = 3.14159265358979323846;
        std::vector<float> buf;
        buf.reserve((size_t)RINGS * TICKS * 4);
        uint32_t rng = 0x13579BDFu;
        auto next_u32 = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

        for (int b = 0; b < RINGS; ++b) {
            // HDL-64E upper block (0..31: +2..-8.33 deg) + lower block (32..63: -8.83..-24.33 deg)
            double elev_deg = (b < 32) ? (2.0 - b * (10.33 / 31.0)) : (-8.83 - (b - 32) * (15.50 / 31.0));
            double elev = elev_deg * PI / 180.0;
            double ce = std::cos(elev), se = std::sin(elev);
            double cb = (b < 32) ? 0.209 : 0.120;
            double hb = 0.036;
            for (int t = 0; t < TICKS; ++t) {
                double az = PI - (2.0 * PI * t / TICKS);
                double ca = std::cos(az), sa = std::sin(az);
                // Ray-scene intersection: flat road at z = -1.73m + building facades at |y| = 14m + cars
                double r = 48.0;
                double refl = 0.28;
                if (se < -1e-4) {
                    double rg = (-1.73 - cb) / se;
                    if (rg > 1.5 && rg < r) {
                        r = rg;
                        double gy = rg * ce * sa;
                        refl = (std::fabs(gy) < 3.6) ? 0.18 : 0.34;
                        if (std::fabs(std::fabs(gy) - 3.6) < 0.25) refl = 0.72; // road lane marking
                    }
                }
                if (std::fabs(sa) > 0.05) {
                    double rw = 14.0 / (ce * std::fabs(sa));
                    if (rw > 2.0 && rw < r) {
                        double wz = cb + rw * se;
                        if (wz < 9.5) {
                            r = rw;
                            double wx = rw * ce * ca;
                            bool win = (std::fmod(std::fabs(wx) + 100.0, 3.0) < 1.2) && (wz > 0.5 && wz < 2.2);
                            refl = win ? 0.08 : 0.46;
                        }
                    }
                }
                // Ahead vehicle box around x in [11, 15.5], y in [-1.0, 1.0], z in [-1.7, -0.1]
                if (ca > 0.4) {
                    double rc = 11.0 / (ce * ca);
                    double cy = rc * ce * sa, cz = cb + rc * se;
                    if (rc < r && std::fabs(cy) < 1.0 && cz > -1.7 && cz < -0.1) {
                        r = rc; refl = 0.62;
                    }
                }
                if (r > 46.0) continue; // sky miss
                // Add tiny realistic 4mm laser shot jitter
                double jitter = ((int)(next_u32() & 15) - 7) * 0.0006;
                r += jitter;
                double x = std::round((r * ce * ca - hb * sa) * 1000.0) / 1000.0;
                double y = std::round((r * ce * sa + hb * ca) * 1000.0) / 1000.0;
                double z = std::round((r * se + cb) * 1000.0) / 1000.0;
                double inten = std::round(std::max(0.0, std::min(0.99, refl + ((int)(next_u32() & 7) - 3) * 0.01)) * 100.0) / 100.0;
                buf.push_back((float)x);
                buf.push_back((float)y);
                buf.push_back((float)z);
                buf.push_back((float)inten);
            }
        }
        size_t npts = buf.size() / 4;
        g_sample_buf.resize(buf.size() * 4);
        std::memcpy(g_sample_buf.data(), buf.data(), g_sample_buf.size());
        g_json_out = "{\"ok\":true,\"filename\":\"kitti_sim_64ch.bin\",\"points\":" + std::to_string(npts) +
                     ",\"bytes\":" + std::to_string(g_sample_buf.size()) +
                     ",\"recommended_profile\":\"max\",\"recommended_order_free\":false}";
        return 1;
    }

    // sample_id == 2: LAS 1.4 PF6 airborne LiDAR tile (terrain + gabled roofs + trees)
    pcc::PointCloud pc;
    const int NX = 200, NY = 200;
    const size_t N = (size_t)NX * NY;
    pc.n = N;
    pc.version_minor = 4;
    pc.point_format = 6;
    pc.point_record_len = 30;
    pc.scale[0] = pc.scale[1] = pc.scale[2] = 0.001;
    pc.offset[0] = 100000.0; pc.offset[1] = 400000.0; pc.offset[2] = 0.0;
    pc.system_identifier = "PCC4-WASM-SIM";
    pc.generating_software = "PCC-study";
    pc.X.resize(N); pc.Y.resize(N); pc.Z.resize(N);

    auto mk = [&](const std::string& nm, pcc::FType t) -> std::vector<int64_t>& {
        pc.order.push_back(nm);
        auto& fl = pc.fields[nm]; fl.ftype = t; fl.v.resize(N); return fl.v;
    };
    auto& v_int = mk("intensity", pcc::FType::U16);
    auto& v_bf  = mk("bit_fields", pcc::FType::U16);
    auto& v_cls = mk("classification", pcc::FType::U8);
    auto& v_ud  = mk("user_data", pcc::FType::U8);
    auto& v_sa  = mk("scan_angle", pcc::FType::I16);
    auto& v_psi = mk("point_source_id", pcc::FType::U16);
    auto& v_gps = mk("gps_time", pcc::FType::F64);

    size_t idx = 0;
    for (int iy = 0; iy < NY; ++iy) {
        bool rev = (iy & 1) != 0;
        for (int j = 0; j < NX; ++j) {
            int ix = rev ? (NX - 1 - j) : j;
            double xm = ix * 0.25, ym = iy * 0.25;
            double zm = 12.0 + 1.8 * std::sin(xm * 0.09) * std::cos(ym * 0.08);
            uint8_t cls = 2; // ground
            uint16_t inten = (uint16_t)(1800 + (int)(300 * std::sin(xm * 0.3 + ym * 0.2)));
            uint16_t ret = 1, nret = 1;
            // Gabled building
            if (xm > 12.0 && xm < 26.0 && ym > 14.0 && ym < 28.0) {
                double ridge = 1.0 - std::fabs(ym - 21.0) / 7.0;
                zm += 7.5 + 3.2 * ridge;
                cls = 6; inten = 2600;
            }
            // Second flat building
            if (xm > 31.0 && xm < 42.0 && ym > 25.0 && ym < 39.0) {
                zm += 11.2; cls = 6; inten = 2350;
            }
            // Tree crown with multi-return
            double dx = xm - 34.0, dy = ym - 12.0;
            double r2 = dx * dx + dy * dy;
            if (r2 < 32.0) {
                double dome = std::sqrt(std::max(0.0, 32.0 - r2));
                if ((idx & 3) != 0) { zm += 3.5 + 1.4 * dome; cls = 5; ret = 1; nret = 2; inten = 950; }
                else { cls = 2; ret = 2; nret = 2; inten = 650; }
            }
            pc.X[idx] = (int32_t)std::lround(xm * 1000.0);
            pc.Y[idx] = (int32_t)std::lround(ym * 1000.0);
            pc.Z[idx] = (int32_t)std::lround(zm * 1000.0);
            v_int[idx] = inten;
            v_bf[idx]  = (uint16_t)(ret | (nret << 4) | ((rev ? 1 : 0) << 8));
            v_cls[idx] = cls;
            v_ud[idx]  = 0;
            v_sa[idx]  = (int16_t)((ix - 100) * 18);
            v_psi[idx] = 101;
            double gt = 345600.0 + idx * 0.000012;
            uint64_t gb; std::memcpy(&gb, &gt, 8);
            v_gps[idx] = (int64_t)gb;
            ++idx;
        }
    }
    std::string tmp_las = "/tmp/pcc4_sample.las";
    std::string err;
    if (!pcc::write_las(tmp_las, pc, pc.order, err) || !read_all(tmp_las, g_sample_buf)) {
        g_json_out = "{\"ok\":false,\"error\":\"" + json_esc(err) + "\"}";
        return 0;
    }
    std::remove(tmp_las.c_str());
    g_json_out = "{\"ok\":true,\"filename\":\"airborne_als_tile.las\",\"points\":" + std::to_string(N) +
                 ",\"bytes\":" + std::to_string(g_sample_buf.size()) +
                 ",\"recommended_profile\":\"max\",\"recommended_order_free\":false}";
    return 1;
}
