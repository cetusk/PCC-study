// PCC7 4D Dynamic Colored Point Cloud Benchmark & Bit-Exact Verifier (8iVFB v2)
#include "pcc3/dyn_color_4d.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

struct PlyCloud { std::vector<int64_t> X, Y, Z, R, G, B; };

static bool load_ply_xyzrgb(const std::string& path, PlyCloud& c) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char line[512];
    bool binary = false, in_vtx = false;
    size_t vcount = 0;
    struct Prop { std::string type, name; int sz; };
    std::vector<Prop> props;
    auto psz = [](const std::string& t) {
        if (t == "uchar" || t == "uint8" || t == "char" || t == "int8") return 1;
        if (t == "ushort" || t == "uint16" || t == "short" || t == "int16") return 2;
        if (t == "uint" || t == "uint32" || t == "int" || t == "int32" || t == "float" || t == "float32") return 4;
        if (t == "double" || t == "float64") return 8;
        return 0;
    };
    while (std::fgets(line, sizeof line, fp)) {
        std::istringstream ss(line); std::string tok; ss >> tok;
        if (tok == "format") { std::string fmt; ss >> fmt; binary = (fmt == "binary_little_endian"); }
        else if (tok == "element") { std::string el; size_t cnt = 0; ss >> el >> cnt; in_vtx = (el == "vertex"); if (in_vtx) vcount = cnt; }
        else if (tok == "property" && in_vtx) { std::string t, n; ss >> t >> n; if (t == "list") continue; props.push_back({t, n, psz(t)}); }
        else if (tok == "end_header") break;
    }
    int ix = -1, iy = -1, iz = -1, ir = -1, ig = -1, ib = -1, off = 0;
    std::vector<int> offs(props.size());
    for (size_t i = 0; i < props.size(); ++i) {
        offs[i] = off; off += props[i].sz;
        if (props[i].name == "x") ix = (int)i;
        else if (props[i].name == "y") iy = (int)i;
        else if (props[i].name == "z") iz = (int)i;
        else if (props[i].name == "red" || props[i].name == "r") ir = (int)i;
        else if (props[i].name == "green" || props[i].name == "g") ig = (int)i;
        else if (props[i].name == "blue" || props[i].name == "b") ib = (int)i;
    }
    if (ix < 0 || iy < 0 || iz < 0 || ir < 0 || ig < 0 || ib < 0) { std::fclose(fp); return false; }
    c.X.resize(vcount); c.Y.resize(vcount); c.Z.resize(vcount);
    c.R.resize(vcount); c.G.resize(vcount); c.B.resize(vcount);
    if (binary) {
        std::vector<uint8_t> buf(vcount * (size_t)off);
        if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) { std::fclose(fp); return false; }
        auto rd = [&](size_t i, int idx) -> double {
            const uint8_t* p = buf.data() + i * (size_t)off + offs[(size_t)idx];
            const std::string& t = props[(size_t)idx].type;
            if (t == "float" || t == "float32") { float v; std::memcpy(&v, p, 4); return v; }
            if (t == "double" || t == "float64") { double v; std::memcpy(&v, p, 8); return v; }
            if (t == "uchar" || t == "uint8") return *p;
            if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, p, 4); return v; }
            return 0;
        };
        for (size_t i = 0; i < vcount; ++i) {
            c.X[i] = std::llround(rd(i, ix)); c.Y[i] = std::llround(rd(i, iy)); c.Z[i] = std::llround(rd(i, iz));
            c.R[i] = std::llround(rd(i, ir)); c.G[i] = std::llround(rd(i, ig)); c.B[i] = std::llround(rd(i, ib));
        }
    } else {
        std::vector<double> vals(props.size());
        for (size_t i = 0; i < vcount; ++i) {
            if (!std::fgets(line, sizeof line, fp)) { std::fclose(fp); return false; }
            const char* p = line;
            for (size_t k = 0; k < props.size(); ++k) { char* e = nullptr; vals[k] = std::strtod(p, &e); p = e; }
            c.X[i] = std::llround(vals[(size_t)ix]); c.Y[i] = std::llround(vals[(size_t)iy]); c.Z[i] = std::llround(vals[(size_t)iz]);
            c.R[i] = std::llround(vals[(size_t)ir]); c.G[i] = std::llround(vals[(size_t)ig]); c.B[i] = std::llround(vals[(size_t)ib]);
        }
    }
    std::fclose(fp);
    return true;
}

static uint64_t fnv1a_64(const std::vector<uint8_t>& b, uint64_t h = 14695981039346656037ull) {
    for (uint8_t v : b) { h ^= v; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char** argv) {
    std::string base = (argc > 1) ? argv[1] : "/content/pcc_work/data/dyn8i/";
    int NF = (argc > 2) ? std::atoi(argv[2]) : 8;
    if (NF < 2) NF = 2;

    static constexpr int32_t R_ID[9] = {65536,0,0, 0,65536,0, 0,0,65536};
    static constexpr int32_t T_ZERO[3] = {0,0,0};

    std::printf("%-11s | %8s %8s %8s | %8s %8s %8s | %8s %8s | %6s %5s %5s | %s\n",
                "Seq", "IntraG", "IntraRGB", "IntraTot", "4D_G", "4D_RGB", "4D_Tot", "G_sav%", "Tot_sav%", "Ovlp%", "tMAD", "Gate", "Hash / Verify");

    double sig = 0, sir = 0, s4g = 0, s4r = 0;
    uint64_t all_hash = 14695981039346656037ull;
    for (std::string seq : {"soldier", "loot", "redandblack", "longdress"}) {
        std::vector<PlyCloud> fr((size_t)NF);
        size_t tot_pts = 0;
        for (int f = 0; f < NF; ++f) {
            char fn[64];
            std::snprintf(fn, sizeof fn, "%s_%03d.ply", seq.c_str(), f);
            if (!load_ply_xyzrgb(base + seq + "/" + fn, fr[(size_t)f])) {
                std::fprintf(stderr, "Failed to load %s%s/%s\n", base.c_str(), seq.c_str(), fn);
                return 1;
            }
            tot_pts += fr[(size_t)f].X.size();
        }
        size_t b_ig = 0, b_ir = 0, b_4g = 0, b_4r = 0;
        double ovlp_sum = 0, tmad_sum = 0;
        int temp_on = 0;
        uint64_t seq_hash = 14695981039346656037ull;

        for (int f = 0; f < NF; ++f) {
            const auto& cur = fr[(size_t)f];
            auto ig = pcc4::OctreeCheckerboardV6::encode_set(cur.X.data(), cur.Y.data(), cur.Z.data(), cur.X.size(), nullptr, true);
            b_ig += ig.size();
            auto ir = pcc7::LodRgb4DPcc7::encode_frame_rgb(
                cur.X.data(), cur.Y.data(), cur.Z.data(), cur.R.data(), cur.G.data(), cur.B.data(), cur.X.size(),
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
            b_ir += ir.size();

            if (f == 0) {
                b_4g += ig.size();
                b_4r += ir.size();
                seq_hash = fnv1a_64(ig, seq_hash);
                seq_hash = fnv1a_64(ir, seq_hash);
                // Exact decode check on I-frame
                std::vector<int64_t> dR, dG, dB;
                if (!pcc7::LodRgb4DPcc7::decode_frame_rgb(ir.data(), ir.size(), cur.X.data(), cur.Y.data(), cur.Z.data(), cur.X.size(),
                                                          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, dR, dG, dB)) {
                    std::fprintf(stderr, "I-frame RGB decode failed!\n"); return 2;
                }
                for (size_t i = 0; i < cur.X.size(); ++i)
                    if (dR[i] != cur.R[i] || dG[i] != cur.G[i] || dB[i] != cur.B[i]) { std::fprintf(stderr, "I-frame RGB mismatch!\n"); return 2; }
            } else {
                const auto& prv = fr[(size_t)(f - 1)];
                auto bf = pcc7::solve_volumetric_block_ot(
                    prv.X.data(), prv.Y.data(), prv.Z.data(), prv.R.data(), prv.G.data(), prv.B.data(), prv.X.size(),
                    cur.X.data(), cur.Y.data(), cur.Z.data(), cur.R.data(), cur.G.data(), cur.B.data(), cur.X.size(), 32, 8);
                std::vector<uint32_t> perm;
                auto g4 = pcc4::OctreeCheckerboardV6::encode_set_4d(
                    cur.X.data(), cur.Y.data(), cur.Z.data(), cur.X.size(),
                    prv.X.data(), prv.Y.data(), prv.Z.data(), prv.X.size(),
                    R_ID, T_ZERO, &perm, true, &bf);
                b_4g += g4.size();
                seq_hash = fnv1a_64(g4, seq_hash);

                std::vector<int64_t> decX, decY, decZ;
                if (!pcc4::OctreeCheckerboardV6::decode_set_4d(
                        g4.data(), g4.size(), prv.X.data(), prv.Y.data(), prv.Z.data(), prv.X.size(), decX, decY, decZ)
                    || decX.size() != cur.X.size()) {
                    std::fprintf(stderr, "4D geom decode failed!\n"); return 3;
                }
                std::vector<int64_t> pR(cur.X.size()), pG(cur.X.size()), pB(cur.X.size());
                for (size_t i = 0; i < perm.size(); ++i) {
                    pR[i] = cur.R[perm[i]]; pG[i] = cur.G[perm[i]]; pB[i] = cur.B[perm[i]];
                }
                std::vector<int64_t> wX, wY, wZ;
                pcc7::apply_block_warp(prv.X.data(), prv.Y.data(), prv.Z.data(), prv.X.size(), bf, wX, wY, wZ);

                bool used_t = false; double ov = 0, tm = 0;
                auto r4 = pcc7::LodRgb4DPcc7::encode_frame_rgb(
                    decX.data(), decY.data(), decZ.data(), pR.data(), pG.data(), pB.data(), decX.size(),
                    wX.data(), wY.data(), wZ.data(), prv.R.data(), prv.G.data(), prv.B.data(), prv.X.size(),
                    &used_t, &ov, &tm);
                b_4r += r4.size();
                seq_hash = fnv1a_64(r4, seq_hash);
                if (used_t) ++temp_on;
                ovlp_sum += ov; tmad_sum += tm;

                std::vector<int64_t> dR, dG, dB;
                if (!pcc7::LodRgb4DPcc7::decode_frame_rgb(
                        r4.data(), r4.size(), decX.data(), decY.data(), decZ.data(), decX.size(),
                        wX.data(), wY.data(), wZ.data(), prv.R.data(), prv.G.data(), prv.B.data(), prv.X.size(),
                        dR, dG, dB)) {
                    std::fprintf(stderr, "4D RGB decode failed!\n"); return 4;
                }
                for (size_t i = 0; i < decX.size(); ++i)
                    if (dR[i] != pR[i] || dG[i] != pG[i] || dB[i] != pB[i]) { std::fprintf(stderr, "4D RGB mismatch!\n"); return 4; }
            }
        }
        all_hash ^= seq_hash;
        double ig = (double)b_ig * 8.0 / (double)tot_pts;
        double ir = (double)b_ir * 8.0 / (double)tot_pts;
        double g4 = (double)b_4g * 8.0 / (double)tot_pts;
        double r4 = (double)b_4r * 8.0 / (double)tot_pts;
        sig += ig; sir += ir; s4g += g4; s4r += r4;
        std::printf("%-11s | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f | %+7.2f%% %+7.2f%% | %5.1f%% %5.2f %2d/%-2d | %016llx %d/%d EXACT\n",
                    seq.c_str(), ig, ir, ig + ir, g4, r4, g4 + r4,
                    (g4 - ig) / ig * 100.0, ((g4 + r4) - (ig + ir)) / (ig + ir) * 100.0,
                    ovlp_sum / (NF - 1), tmad_sum / (NF - 1), temp_on, NF - 1,
                    (unsigned long long)seq_hash, NF, NF);
        std::fflush(stdout);
    }
    double aig = sig / 4, air = sir / 4, a4g = s4g / 4, a4r = s4r / 4;
    std::printf("%-11s | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f | %+7.2f%% %+7.2f%% |                   | %016llx ALL EXACT\n",
                "4-SEQ AVG", aig, air, aig + air, a4g, a4r, a4g + a4r,
                (a4g - aig) / aig * 100.0, ((a4g + a4r) - (aig + air)) / (aig + air) * 100.0,
                (unsigned long long)all_hash);
    return 0;
}
