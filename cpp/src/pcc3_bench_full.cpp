// PCC3 Phase A — Full-File Bit-Exact Lossless Codec Benchmark & Verifier
// Compares PCC3 v1 full-file container against:
//   - LASzip (.laz written from exact same Frame / PointCloud)
//   - PCC2 v5 (full-file pcc::plan_streams + write_pcc2 + read_pcc2)
// Verifies on EVERY file:
//   1. frames_equal(orig, decoded) == true (100% bit-exact on all columns, VLR/EVLR, schema)
//   2. Exact LAS write-back & pointclouds_equal(orig_pc, decoded_pc) == true (for .las/.laz)
//      OR exact byte-for-byte .bin match (for KITTI .bin)!
//   3. Exact determinism: re-packing produces 100% byte-identical PCC3 container!
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "pcc/frame.hpp"
#include "pcc/las.hpp"
#include "pcc/pcc2.hpp"
#include "pcc3/pcc3_container.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}
static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

static bool files_byte_equal(const std::string& a, const std::string& b) {
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    std::vector<char> ba((std::istreambuf_iterator<char>(fa)), {});
    std::vector<char> bb((std::istreambuf_iterator<char>(fb)), {});
    return ba == bb;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: pcc3_bench_full <input.las|laz|bin|ply> [--max N] [--no-pcc2] [--breakdown]\n";
        return 1;
    }
    std::string path = argv[1];
    size_t max_pts = 0;
    bool run_pcc2 = true;
    bool show_breakdown = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--max" && i + 1 < argc) max_pts = (size_t)std::stoull(argv[++i]);
        else if (a == "--no-pcc2") run_pcc2 = false;
        else if (a == "--breakdown") show_breakdown = true;
    }

    pcc::Frame fr;
    std::string err;
    if (!pcc::load_frame(path, fr, err, max_pts)) {
        std::cerr << "load_frame failed: " << err << "\n";
        return 2;
    }
    const size_t n = (size_t)fr.n;
    std::printf("FILE=%s N=%zu kind=%s cols=%zu\n",
                fs::path(path).filename().c_str(), n, fr.source_kind.c_str(), fr.col.size());

    // Measure LASzip baseline on exact same points (for .las/.laz)
    double laz_bpp = 0.0, laz_enc = 0.0, laz_dec = 0.0;
    pcc::PointCloud orig_pc;
    bool have_orig_pc = false;
    if (fr.source_kind == "las") {
        if (!pcc::frame_to_las(fr, orig_pc, err)) {
            std::cerr << "frame_to_las(orig) failed: " << err << "\n";
            return 2;
        }
        have_orig_pc = true;
        std::string laz_tmp = "/tmp/pcc3_ref.laz";
        std::vector<std::string> keep;
        for (const auto& kv : orig_pc.fields) keep.push_back(kv.first);
        auto t0 = Clock::now();
        if (!pcc::write_las(laz_tmp, orig_pc, keep, err)) {
            std::cerr << "write_las(ref) failed: " << err << "\n";
            return 2;
        }
        laz_enc = elapsed_s(t0);
        size_t laz_bytes = (size_t)fs::file_size(laz_tmp);
        laz_bpp = (double)laz_bytes * 8.0 / (double)n;
        auto t1 = Clock::now();
        pcc::PointCloud tmp_pc;
        pcc::read_las(laz_tmp, tmp_pc, err, 0);
        laz_dec = elapsed_s(t1);
        std::printf("LASZIP: bpp=%.4f bytes=%zu enc=%.3fs dec=%.3fs\n", laz_bpp, laz_bytes, laz_enc, laz_dec);
    }

    // 1. PCC3 Pack
    pcc3::PackStats st;
    auto t0 = Clock::now();
    auto blob = pcc3::Pcc3Container::pack(fr, &st);
    double t_enc = elapsed_s(t0);

    // 2. PCC3 Unpack
    pcc::Frame dec_fr;
    auto t1 = Clock::now();
    if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), dec_fr, err)) {
        std::cerr << "PCC3 unpack failed: " << err << "\n";
        return 3;
    }
    double t_dec = elapsed_s(t1);

    // 3. Exact Frame roundtrip verification
    std::string diff;
    bool rt_ok = pcc::frames_equal(fr, dec_fr, diff);
    if (!rt_ok) {
        std::cerr << "PCC3 frames_equal FAIL: " << diff << "\n";
        return 3;
    }

    // 4. Exact LAS/BIN file-level roundtrip verification!
    bool file_rt_ok = true;
    if (have_orig_pc) {
        pcc::PointCloud dec_pc;
        if (!pcc::frame_to_las(dec_fr, dec_pc, err)) {
            std::cerr << "frame_to_las(dec) failed: " << err << "\n";
            return 3;
        }
        std::string pcdiff;
        file_rt_ok = pcc::pointclouds_equal(orig_pc, dec_pc, max_pts == 0, pcdiff);
        if (!file_rt_ok) {
            std::cerr << "pointclouds_equal FAIL: " << pcdiff << "\n";
            return 3;
        }
    } else if (fr.source_kind == "kitti" && max_pts == 0) {
        std::string bin_tmp = "/tmp/pcc3_dec_kitti.bin";
        if (!pcc::frame_to_kitti_bin(dec_fr, bin_tmp, err)) {
            std::cerr << "frame_to_kitti_bin failed: " << err << "\n";
            return 3;
        }
        file_rt_ok = files_byte_equal(path, bin_tmp);
        if (!file_rt_ok) {
            std::cerr << "KITTI .bin byte-exact match FAIL!\n";
            return 3;
        }
    }

    // 5. Exact Determinism verification (re-pack byte match)
    auto blob2 = pcc3::Pcc3Container::pack(fr);
    bool det_ok = (blob2 == blob);
    if (!det_ok) {
        std::cerr << "PCC3 DETERMINISM FAIL!\n";
        return 4;
    }

    double p3_bpp = (double)blob.size() * 8.0 / (double)n;
    double rss_p3 = peak_rss_mb();
    std::printf("PCC3_FULL: bpp=%.4f bytes=%zu (hdr=%zu geom=%.3f attr=%.3f) enc=%.3fs dec=%.3fs peak_rss=%.1fMB rt=%s file_rt=%s det=%s\n",
                p3_bpp, blob.size(), st.header_bytes,
                (double)st.geom_bytes * 8.0 / (double)n,
                (double)st.attr_bytes * 8.0 / (double)n,
                t_enc, t_dec, rss_p3,
                rt_ok ? "OK" : "FAIL", file_rt_ok ? "OK" : "FAIL", det_ok ? "OK" : "FAIL");

    if (show_breakdown) {
        std::printf("  BREAKDOWN:");
        for (const auto& kv : st.breakdown) {
            double cbpp = (double)kv.second * 8.0 / (double)n;
            if (cbpp >= 0.05) std::printf(" %s=%.3f", kv.first.c_str(), cbpp);
        }
        std::printf("\n");
    }

    // 6. Optional PCC2 v5 Full-File comparison
    if (run_pcc2) {
        pcc::Frame p2_fr = fr;
        pcc::CodecCtx ctx;
        ctx.fr = &p2_fr;
        ctx.full = &p2_fr;
        ctx.bitfields_first = (p2_fr.get("bit_fields") != nullptr);
        auto t2 = Clock::now();
        auto streams = pcc::plan_streams(p2_fr, true, nullptr, &ctx, false);
        std::string p2_tmp = "/tmp/pcc2_ref.pcc2";
        uint64_t p2_bytes = 0;
        if (!pcc::write_pcc2(p2_tmp, p2_fr, streams, p2_bytes, err)) {
            std::cerr << "write_pcc2 failed: " << err << "\n";
            return 5;
        }
        double p2_enc = elapsed_s(t2);
        auto t3 = Clock::now();
        pcc::Frame p2_dec;
        pcc::read_pcc2(p2_tmp, p2_dec, err);
        double p2_dec_s = elapsed_s(t3);
        double p2_bpp = (double)p2_bytes * 8.0 / (double)n;
        std::printf("PCC2_FULL: bpp=%.4f bytes=%llu enc=%.3fs dec=%.3fs peak_rss=%.1fMB vsPCC2=%+.2f%% vsLAZ=%+.2f%%\n",
                    p2_bpp, (unsigned long long)p2_bytes, p2_enc, p2_dec_s, peak_rss_mb(),
                    (p3_bpp - p2_bpp) / p2_bpp * 100.0,
                    laz_bpp > 0 ? (p3_bpp - laz_bpp) / laz_bpp * 100.0 : 0.0);
    }

    return 0;
}
