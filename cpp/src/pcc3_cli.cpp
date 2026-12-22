// PCC3 CLI — Bit-Exact Lossless & Bounded-Error Point-Cloud Archiver (LAS/LAZ, KITTI .bin, PLY)
// Usage:
//   pcc3 pack   <in.las|laz|bin|ply> <out.pcc3> [--profile max|fast] [--chunk N] [--threads T] [--eps M] [--verify]
//   pcc3 unpack <in.pcc3> <out.las|laz|bin> [--threads T]
//   pcc3 verify <in.las|laz|bin|ply> [--max N] [--profile max|fast] [--chunk N] [--threads T] [--eps M]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "pcc/frame.hpp"
#include "pcc/las.hpp"
#include "pcc3/pcc3_container.hpp"

using Clock = std::chrono::steady_clock;
static double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}
static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

static bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& buf) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*)buf.data(), (std::streamsize)buf.size());
    return (bool)f;
}

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& buf) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    buf.resize((size_t)sz);
    f.seekg(0, std::ios::beg);
    return (bool)f.read((char*)buf.data(), sz);
}

static void parse_opts(int argc, char** argv, int start, pcc3::PackOptions& opts, size_t& max_pts, bool& do_verify) {
    for (int i = start; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--profile" && i + 1 < argc) {
            std::string v = argv[++i];
            opts.fast_profile = (v == "fast");
        } else if (a == "--chunk" && i + 1 < argc) {
            opts.chunk_size = (size_t)std::stoull(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            opts.threads = std::atoi(argv[++i]);
        } else if (a == "--eps" && i + 1 < argc) {
            opts.eps = std::atof(argv[++i]);
        } else if (a == "--max" && i + 1 < argc) {
            max_pts = (size_t)std::stoull(argv[++i]);
        } else if (a == "--verify") {
            do_verify = true;
        }
    }
}

static bool verify_bounded(const pcc::Frame& orig, const pcc::Frame& dec, double eps, double& out_max, std::string& diff) {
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
        if (e > eps + 1e-12) {
            diff = "3D error exceeded eps at pt " + std::to_string(i) + ": " + std::to_string(e);
            return false;
        }
    }
    // All non-geometry attributes must remain 100% bit-exact!
    for (const auto& sp : orig.schema) {
        if (sp.role == pcc::Role::Geometry) continue;
        const auto* a = orig.get(sp.name);
        const auto* b = dec.get(sp.name);
        if (!a || !b || a->size() != b->size()) { diff = "attr missing: " + sp.name; return false; }
        for (size_t i = 0; i < a->size(); ++i) {
            if ((*a)[i] != (*b)[i]) { diff = "attr mismatch in " + sp.name; return false; }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "PCC3 v3 — Bit-Exact Lossless & Bounded-Error Point-Cloud Archiver\n"
                  << "Usage:\n"
                  << "  pcc3 pack   <in.las|laz|bin|ply> <out.pcc3> [--profile max|fast] [--chunk N] [--threads T] [--eps M] [--verify]\n"
                  << "  pcc3 unpack <in.pcc3> <out.las|laz|bin> [--threads T]\n"
                  << "  pcc3 verify <in.las|laz|bin|ply> [--max N] [--profile max|fast] [--chunk N] [--threads T] [--eps M]\n";
        return 1;
    }
    std::string cmd = argv[1];
    std::string err;
    pcc3::PackOptions opts;
    size_t max_pts = 0;
    bool do_verify = false;

    if (cmd == "pack" && argc >= 4) {
        std::string in_path = argv[2], out_path = argv[3];
        parse_opts(argc, argv, 4, opts, max_pts, do_verify);

        pcc::Frame fr;
        if (!pcc::load_frame(in_path, fr, err, max_pts)) {
            std::cerr << "load_frame failed: " << err << "\n";
            return 2;
        }
        pcc3::PackStats st;
        auto t0 = Clock::now();
        auto blob = pcc3::Pcc3Container::pack(fr, &st, opts);
        double t_enc = elapsed_s(t0);

        if (do_verify) {
            pcc::Frame dec;
            if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), dec, err, opts.threads)) {
                std::cerr << "verify unpack failed: " << err << "\n";
                return 3;
            }
            std::string diff;
            if (opts.eps > 0.0) {
                double mmax = 0.0;
                if (!verify_bounded(fr, dec, opts.eps, mmax, diff)) {
                    std::cerr << "verify bounded failed: " << diff << "\n";
                    return 3;
                }
            } else if (!pcc::frames_equal(fr, dec, diff)) {
                std::cerr << "verify frames_equal failed: " << diff << "\n";
                return 3;
            }
        }
        if (!write_file_bytes(out_path, blob)) {
            std::cerr << "failed to write: " << out_path << "\n";
            return 2;
        }
        double bpp = fr.n ? (double)blob.size() * 8.0 / (double)fr.n : 0.0;
        std::printf("PCC3 packed %llu pts -> %zu bytes (%.4f bpp) chunks=%zu profile=%s threads=%d enc=%.3fs rss=%.1fMB%s\n",
                    (unsigned long long)fr.n, blob.size(), bpp, st.num_chunks,
                    opts.fast_profile ? "fast" : "max", opts.threads, t_enc, peak_rss_mb(),
                    do_verify ? " [verified OK]" : "");
        return 0;
    }

    if (cmd == "unpack" && argc >= 4) {
        std::string in_path = argv[2], out_path = argv[3];
        parse_opts(argc, argv, 4, opts, max_pts, do_verify);
        std::vector<uint8_t> blob;
        if (!read_file_bytes(in_path, blob)) {
            std::cerr << "failed to read: " << in_path << "\n";
            return 2;
        }
        pcc::Frame fr;
        auto t0 = Clock::now();
        if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), fr, err, opts.threads)) {
            std::cerr << "unpack failed: " << err << "\n";
            return 3;
        }
        double t_dec = elapsed_s(t0);
        if (fr.source_kind == "las") {
            pcc::PointCloud pc;
            if (!pcc::frame_to_las(fr, pc, err)) { std::cerr << "frame_to_las failed: " << err << "\n"; return 3; }
            std::vector<std::string> keep;
            for (const auto& kv : pc.fields) keep.push_back(kv.first);
            if (!pcc::write_las(out_path, pc, keep, err)) { std::cerr << "write_las failed: " << err << "\n"; return 3; }
        } else if (fr.source_kind == "kitti") {
            if (!pcc::frame_to_kitti_bin(fr, out_path, err)) { std::cerr << "frame_to_kitti_bin failed: " << err << "\n"; return 3; }
        } else {
            std::cerr << "unpack output writer not supported for source_kind=" << fr.source_kind << "\n";
            return 4;
        }
        std::printf("PCC3 unpacked %llu pts -> %s in %.3fs (threads=%d rss=%.1fMB)\n",
                    (unsigned long long)fr.n, out_path.c_str(), t_dec, opts.threads, peak_rss_mb());
        return 0;
    }

    if (cmd == "verify" && argc >= 3) {
        std::string in_path = argv[2];
        parse_opts(argc, argv, 3, opts, max_pts, do_verify);

        pcc::Frame fr;
        if (!pcc::load_frame(in_path, fr, err, max_pts)) {
            std::cerr << "load_frame failed: " << err << "\n";
            return 2;
        }
        pcc3::PackStats st;
        auto t0 = Clock::now();
        auto blob1 = pcc3::Pcc3Container::pack(fr, &st, opts);
        double t_enc = elapsed_s(t0);

        auto t1 = Clock::now();
        pcc::Frame dec;
        if (!pcc3::Pcc3Container::unpack(blob1.data(), blob1.size(), dec, err, opts.threads)) {
            std::cerr << "unpack failed: " << err << "\n";
            return 3;
        }
        double t_dec = elapsed_s(t1);

        std::string diff;
        double mmax = 0.0;
        if (opts.eps > 0.0) {
            if (!verify_bounded(fr, dec, opts.eps, mmax, diff)) {
                std::cerr << "verify_bounded FAIL: " << diff << "\n";
                return 3;
            }
        } else {
            if (!pcc::frames_equal(fr, dec, diff)) {
                std::cerr << "frames_equal FAIL: " << diff << "\n";
                return 3;
            }
            if (fr.source_kind == "las") {
                pcc::PointCloud p1, p2;
                if (!pcc::frame_to_las(fr, p1, err) || !pcc::frame_to_las(dec, p2, err)) {
                    std::cerr << "frame_to_las FAIL: " << err << "\n";
                    return 3;
                }
                if (!pcc::pointclouds_equal(p1, p2, max_pts == 0, diff)) {
                    std::cerr << "pointclouds_equal FAIL: " << diff << "\n";
                    return 3;
                }
            }
        }

        // Thread-count invariance determinism check (1 thread vs opts.threads)!
        pcc3::PackOptions opts1 = opts;
        opts1.threads = 1;
        auto blob2 = pcc3::Pcc3Container::pack(fr, nullptr, opts1);
        if (blob1 != blob2) {
            std::cerr << "determinism/thread-invariance FAIL!\n";
            return 4;
        }

        double bpp = fr.n ? (double)blob1.size() * 8.0 / (double)fr.n : 0.0;
        if (opts.eps > 0.0) {
            std::printf("VERIFY_LOSSY OK: %s N=%llu eps=%.4fm max_err=%.5fm rms=%.5fm q=(%lld,%lld,%lld) bpp=%.4f bytes=%zu chunks=%zu profile=%s threads=%d enc=%.3fs dec=%.3fs rss=%.1fMB det=OK\n",
                        in_path.c_str(), (unsigned long long)fr.n, opts.eps, mmax, st.measured_rms_err,
                        (long long)st.qstep[0], (long long)st.qstep[1], (long long)st.qstep[2],
                        bpp, blob1.size(), st.num_chunks, opts.fast_profile ? "fast" : "max",
                        opts.threads, t_enc, t_dec, peak_rss_mb());
        } else {
            std::printf("VERIFY OK: %s N=%llu bpp=%.4f bytes=%zu chunks=%zu profile=%s threads=%d enc=%.3fs dec=%.3fs rss=%.1fMB det=OK\n",
                        in_path.c_str(), (unsigned long long)fr.n, bpp, blob1.size(), st.num_chunks,
                        opts.fast_profile ? "fast" : "max", opts.threads, t_enc, t_dec, peak_rss_mb());
        }
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
