// PCC3 v4 CLI — Bit-Exact Lossless, Order-Free, Bounded-Error & Streaming Point-Cloud Archiver
// Usage:
//   pcc3 pack   <in.las|laz|bin|ply> <out.pcc3> [--profile max|fast|gpu] [--chunk N] [--threads T]
//               [--eps M] [--order-free] [--stream] [--max N] [--verify]
//   pcc3 unpack <in.pcc3> <out.las|laz|bin|ply> [--threads T] [--bbox xmin,ymin,zmin,xmax,ymax,zmax]
//   pcc3 info   <in.pcc3> [--chunks]
//   pcc3 verify <in.las|laz|bin|ply> [--max N] [--profile max|fast|gpu] [--chunk N] [--threads T]
//               [--eps M] [--order-free] [--stream]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include "pcc/frame.hpp"
#include "pcc/las.hpp"
#include "pcc3/pcc3_container.hpp"

using Clock = std::chrono::steady_clock;
static double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}
static double peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__APPLE__)
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

static bool ends_with_ci(const std::string& s, const char* suf) {
    size_t m = std::strlen(suf);
    if (s.size() < m) return false;
    for (size_t i = 0; i < m; ++i) {
        char a = s[s.size() - m + i];
        char b = suf[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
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

static bool parse_bbox(const std::string& s, pcc3::BBox3D& bb) {
    double v[6] = {};
    if (std::sscanf(s.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf",
                    &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) {
        return false;
    }
    bb.min_x = std::min(v[0], v[3]); bb.max_x = std::max(v[0], v[3]);
    bb.min_y = std::min(v[1], v[4]); bb.max_y = std::max(v[1], v[4]);
    bb.min_z = std::min(v[2], v[5]); bb.max_z = std::max(v[2], v[5]);
    bb.active = true;
    return true;
}

struct CliFlags {
    pcc3::PackOptions opts;
    size_t max_pts = 0;
    bool do_verify = false;
    bool force_stream = false;
    bool no_stream = false;
    bool show_chunks = false;
    pcc3::BBox3D bbox;
};

static bool parse_opts(int argc, char** argv, int start, CliFlags& cf) {
    for (int i = start; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--profile" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v != "max" && v != "fast" && v != "gpu") {
                std::fprintf(stderr, "Unknown --profile '%s' (expected max|fast|gpu)\n", v.c_str());
                std::exit(1);
            }
            cf.opts.fast_profile = (v == "fast");
            cf.opts.gpu_profile  = (v == "gpu");
        } else if (a == "--chunk" && i + 1 < argc) {
            cf.opts.chunk_size = (size_t)std::stoull(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            cf.opts.threads = std::atoi(argv[++i]);
        } else if (a == "--eps" && i + 1 < argc) {
            cf.opts.eps = std::atof(argv[++i]);
        } else if (a == "--max" && i + 1 < argc) {
            cf.max_pts = (size_t)std::stoull(argv[++i]);
        } else if (a == "--verify") {
            cf.do_verify = true;
        } else if (a == "--order-free") {
            cf.opts.order_free = true;
        } else if (a == "--stream") {
            cf.force_stream = true;
        } else if (a == "--no-stream") {
            cf.no_stream = true;
        } else if (a == "--chunks") {
            cf.show_chunks = true;
        } else if (a == "--bbox" && i + 1 < argc) {
            if (!parse_bbox(argv[++i], cf.bbox)) {
                std::cerr << "Invalid --bbox format (expected xmin,ymin,zmin,xmax,ymax,zmax)\n";
                return false;
            }
        }
    }
    return true;
}

static bool filter_frame_bbox(const pcc::Frame& in, const pcc3::BBox3D& bb, pcc::Frame& out) {
    if (!bb.active) { out = in; return true; }
    const auto* gx = in.get(in.geom[0]);
    const auto* gy = in.get(in.geom[1]);
    const auto* gz = in.get(in.geom[2]);
    if (!gx || !gy || !gz) return false;
    std::vector<size_t> keep;
    keep.reserve((size_t)in.n);
    for (size_t i = 0; i < (size_t)in.n; ++i) {
        double wx = (double)(*gx)[i] * in.scale[0] + in.offset[0];
        double wy = (double)(*gy)[i] * in.scale[1] + in.offset[1];
        double wz = (double)(*gz)[i] * in.scale[2] + in.offset[2];
        if (wx >= bb.min_x && wx <= bb.max_x &&
            wy >= bb.min_y && wy <= bb.max_y &&
            wz >= bb.min_z && wz <= bb.max_z) {
            keep.push_back(i);
        }
    }
    out = in;
    out.n = keep.size();
    out.col.clear();
    for (const auto& kv : in.col) {
        std::vector<int64_t> v(keep.size());
        for (size_t k = 0; k < keep.size(); ++k) v[k] = kv.second[keep[k]];
        pcc::Col c; c.from(v);
        out.col[kv.first] = std::move(c);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "PCC3 v4 — Bit-Exact Lossless, Order-Free, Bounded-Error & Streaming Point-Cloud Archiver\n"
                  << "Usage:\n"
                  << "  pcc3 pack   <in.las|laz|bin|ply> <out.pcc3> [--profile max|fast|gpu] [--chunk N] [--threads T] [--eps M] [--order-free] [--stream] [--max N] [--verify]\n"
                  << "  pcc3 unpack <in.pcc3> <out.las|laz|bin|ply> [--threads T] [--bbox xmin,ymin,zmin,xmax,ymax,zmax]\n"
                  << "  pcc3 info   <in.pcc3> [--chunks]\n"
                  << "  pcc3 verify <in.las|laz|bin|ply> [--max N] [--profile max|fast|gpu] [--chunk N] [--threads T] [--eps M] [--order-free] [--stream]\n";
        return 1;
    }
    std::string cmd = argv[1];
    std::string err;
    CliFlags cf;

    // -------------------------------------------------------------------------
    // INFO: O(1) header + footer inspection (zero chunk decoding!)
    // -------------------------------------------------------------------------
    if (cmd == "info" && argc >= 3) {
        std::string in_path = argv[2];
        if (!parse_opts(argc, argv, 3, cf)) return 1;
        pcc3::ArchiveIndex idx;
        if (!pcc3::Pcc3Container::read_index_file(in_path, idx, err)) {
            std::cerr << "info failed: " << err << "\n";
            return 2;
        }
        double bpp = idx.n ? (double)idx.file_bytes * 8.0 / (double)idx.n : 0.0;
        std::printf("PCC3 v%u archive: %s\n", (unsigned)idx.version, in_path.c_str());
        std::printf("  points=%llu  bytes=%llu (%.4f bpp)  chunks=%zu\n",
                    (unsigned long long)idx.n, (unsigned long long)idx.file_bytes, bpp, idx.chunks.size());
        std::printf("  source=%s  geom_repr=%s  profile=%s  order=%s  lossy=%s\n",
                    idx.source_kind.c_str(), idx.geom_repr.c_str(),
                    idx.gpu_profile ? "gpu" : (idx.fast_profile ? "fast" : "max"),
                    idx.order_free ? "order-free(Octree-Mix)" : "order-preserving(RCCD)",
                    idx.is_lossy ? "bounded-eps" : "bit-exact");
        if (idx.is_lossy) {
            std::printf("  eps=%.5fm  measured_max=%.5fm  qstep=(%lld,%lld,%lld)\n",
                        idx.fid.declared_eps, idx.fid.measured_max,
                        (long long)idx.qstep[0], (long long)idx.qstep[1], (long long)idx.qstep[2]);
        }
        if (!idx.chunks.empty()) {
            int64_t gx0 = idx.chunks[0].min_xyz[0], gx1 = idx.chunks[0].max_xyz[0];
            int64_t gy0 = idx.chunks[0].min_xyz[1], gy1 = idx.chunks[0].max_xyz[1];
            int64_t gz0 = idx.chunks[0].min_xyz[2], gz1 = idx.chunks[0].max_xyz[2];
            for (const auto& c : idx.chunks) {
                if (c.min_xyz[0] < gx0) gx0 = c.min_xyz[0];
                if (c.max_xyz[0] > gx1) gx1 = c.max_xyz[0];
                if (c.min_xyz[1] < gy0) gy0 = c.min_xyz[1];
                if (c.max_xyz[1] > gy1) gy1 = c.max_xyz[1];
                if (c.min_xyz[2] < gz0) gz0 = c.min_xyz[2];
                if (c.max_xyz[2] > gz1) gz1 = c.max_xyz[2];
            }
            std::printf("  world_bbox: X[%.3f, %.3f] Y[%.3f, %.3f] Z[%.3f, %.3f]\n",
                        gx0 * idx.scale[0] + idx.offset[0], gx1 * idx.scale[0] + idx.offset[0],
                        gy0 * idx.scale[1] + idx.offset[1], gy1 * idx.scale[1] + idx.offset[1],
                        gz0 * idx.scale[2] + idx.offset[2], gz1 * idx.scale[2] + idx.offset[2]);
        }
        if (cf.show_chunks) {
            for (size_t ci = 0; ci < idx.chunks.size(); ++ci) {
                const auto& c = idx.chunks[ci];
                std::printf("  chunk[%3zu]: pts=%7u off=%10llu sz=%8u  X[%.2f,%.2f] Y[%.2f,%.2f] Z[%.2f,%.2f]\n",
                            ci, c.cnt, (unsigned long long)c.off, c.sz,
                            c.min_xyz[0] * idx.scale[0] + idx.offset[0], c.max_xyz[0] * idx.scale[0] + idx.offset[0],
                            c.min_xyz[1] * idx.scale[1] + idx.offset[1], c.max_xyz[1] * idx.scale[1] + idx.offset[1],
                            c.min_xyz[2] * idx.scale[2] + idx.offset[2], c.max_xyz[2] * idx.scale[2] + idx.offset[2]);
            }
        }
        return 0;
    }

    // -------------------------------------------------------------------------
    // PACK
    // -------------------------------------------------------------------------
    if (cmd == "pack" && argc >= 4) {
        std::string in_path = argv[2], out_path = argv[3];
        if (!parse_opts(argc, argv, 4, cf)) return 1;

#ifndef PCC3_NO_LAS_STREAM
        const bool is_las = ends_with_ci(in_path, ".las") || ends_with_ci(in_path, ".laz");
        bool use_stream = false;
        if (is_las && !cf.no_stream) {
            if (cf.force_stream) {
                use_stream = true;
            } else {
                // Auto-enable out-of-core streaming for large LAS/LAZ (> 2M pts) or chunked multi-chunk LAS!
                pcc::LasChunkReader probe;
                pcc::PointCloud pmeta;
                uint64_t pn = 0;
                if (probe.open(in_path, pmeta, pn, err, cf.max_pts)) {
                    probe.close();
                    if (pn > 2000000 || (cf.opts.chunk_size > 0 && cf.opts.chunk_size < pn)) {
                        use_stream = true;
                    }
                }
            }
        }

        if (use_stream) {
            pcc3::PackStats st;
            auto t0 = Clock::now();
            if (!pcc3::Pcc3Container::pack_stream_las(in_path, out_path, &st, cf.opts, err, cf.max_pts)) {
                std::cerr << "pack_stream_las failed: " << err << "\n";
                return 2;
            }
            double t_enc = elapsed_s(t0);
            if (cf.do_verify) {
                double mmax = 0.0;
                if (!pcc3::Pcc3Container::verify_stream_las(in_path, out_path, cf.opts.eps, cf.opts.threads, err, &mmax, cf.max_pts)) {
                    std::cerr << "verify_stream_las failed: " << err << "\n";
                    return 3;
                }
            }
            pcc3::ArchiveIndex idx;
            pcc3::Pcc3Container::read_index_file(out_path, idx, err);
            double bpp = idx.n ? (double)st.total_bytes * 8.0 / (double)idx.n : 0.0;
            std::printf("PCC3 packed(stream) %llu pts -> %zu bytes (%.4f bpp) chunks=%zu profile=%s%s threads=%d enc=%.3fs rss=%.1fMB%s\n",
                        (unsigned long long)idx.n, st.total_bytes, bpp, st.num_chunks,
                        cf.opts.gpu_profile ? "gpu" : (cf.opts.fast_profile ? "fast" : "max"),
                        cf.opts.order_free ? "+order-free" : "",
                        cf.opts.threads, t_enc, peak_rss_mb(),
                        cf.do_verify ? " [verified OK]" : "");
            return 0;
        }
#endif

        pcc::Frame fr;
        if (!pcc::load_frame(in_path, fr, err, cf.max_pts)) {
            std::cerr << "load_frame failed: " << err << "\n";
            return 2;
        }
        pcc3::PackStats st;
        auto t0 = Clock::now();
        auto blob = pcc3::Pcc3Container::pack(fr, &st, cf.opts);
        double t_enc = elapsed_s(t0);

        if (cf.do_verify) {
            pcc::Frame dec;
            if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), dec, err, cf.opts.threads)) {
                std::cerr << "verify unpack failed: " << err << "\n";
                return 3;
            }
            std::string diff;
            if (cf.opts.order_free) {
                if (!pcc3::Pcc3Container::frames_multiset_equal(fr, dec, cf.opts.eps, diff)) {
                    std::cerr << "verify multiset failed: " << diff << "\n";
                    return 3;
                }
            } else if (cf.opts.eps > 0.0) {
                double mmax = 0.0;
                if (!pcc3::Pcc3Container::verify_chunk_bounded(fr, dec, cf.opts.eps, mmax, diff)) {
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
        std::printf("PCC3 packed %llu pts -> %zu bytes (%.4f bpp) chunks=%zu profile=%s%s threads=%d enc=%.3fs rss=%.1fMB%s\n",
                    (unsigned long long)fr.n, blob.size(), bpp, st.num_chunks,
                    cf.opts.gpu_profile ? "gpu" : (cf.opts.fast_profile ? "fast" : "max"),
                    cf.opts.order_free ? "+order-free" : "",
                    cf.opts.threads, t_enc, peak_rss_mb(),
                    cf.do_verify ? " [verified OK]" : "");
        return 0;
    }

    // -------------------------------------------------------------------------
    // UNPACK (with out-of-core streaming LAS/LAZ, --bbox partial decode & PLY!)
    // -------------------------------------------------------------------------
    if (cmd == "unpack" && argc >= 4) {
        std::string in_path = argv[2], out_path = argv[3];
        if (!parse_opts(argc, argv, 4, cf)) return 1;

#ifndef PCC3_NO_LAS_STREAM
        pcc3::ArchiveIndex idx;
        bool is_v4 = pcc3::Pcc3Container::read_index_file(in_path, idx, err);
        const bool out_las = ends_with_ci(out_path, ".las") || ends_with_ci(out_path, ".laz");
        const bool out_ply = ends_with_ci(out_path, ".ply");

        if (is_v4 && idx.source_kind == "las" && out_las && !cf.no_stream) {
            auto t0 = Clock::now();
            uint64_t written = 0;
            size_t c_dec = 0, c_tot = 0;
            if (!pcc3::Pcc3Container::unpack_stream_las(in_path, out_path, cf.opts.threads, cf.bbox, err,
                                                        &written, &c_dec, &c_tot)) {
                std::cerr << "unpack_stream_las failed: " << err << "\n";
                return 3;
            }
            double t_dec = elapsed_s(t0);
            if (cf.bbox.active) {
                std::printf("PCC3 unpacked(bbox) %llu/%llu pts (%zu/%zu chunks decoded) -> %s in %.3fs (threads=%d rss=%.1fMB)\n",
                            (unsigned long long)written, (unsigned long long)idx.n,
                            c_dec, c_tot, out_path.c_str(), t_dec, cf.opts.threads, peak_rss_mb());
            } else {
                std::printf("PCC3 unpacked(stream) %llu pts -> %s in %.3fs (threads=%d rss=%.1fMB)\n",
                            (unsigned long long)written, out_path.c_str(), t_dec, cf.opts.threads, peak_rss_mb());
            }
            return 0;
        }
#else
        const bool out_ply = ends_with_ci(out_path, ".ply");
#endif

        std::vector<uint8_t> blob;
        if (!read_file_bytes(in_path, blob)) {
            std::cerr << "failed to read: " << in_path << "\n";
            return 2;
        }
        pcc::Frame fr;
        auto t0 = Clock::now();
        if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), fr, err, cf.opts.threads)) {
            std::cerr << "unpack failed: " << err << "\n";
            return 3;
        }
        if (cf.bbox.active) {
            pcc::Frame sub;
            if (!filter_frame_bbox(fr, cf.bbox, sub)) { std::cerr << "bbox filter failed\n"; return 3; }
            fr = std::move(sub);
        }
        double t_dec = elapsed_s(t0);

        if (out_ply || fr.source_kind == "ply") {
            if (!pcc::frame_to_ply(fr, out_path, err)) { std::cerr << "frame_to_ply failed: " << err << "\n"; return 3; }
        } else if (fr.source_kind == "las") {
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
                    (unsigned long long)fr.n, out_path.c_str(), t_dec, cf.opts.threads, peak_rss_mb());
        return 0;
    }

    // -------------------------------------------------------------------------
    // VERIFY
    // -------------------------------------------------------------------------
    if (cmd == "verify" && argc >= 3) {
        std::string in_path = argv[2];
        if (!parse_opts(argc, argv, 3, cf)) return 1;

        pcc::Frame fr;
        if (!pcc::load_frame(in_path, fr, err, cf.max_pts)) {
            std::cerr << "load_frame failed: " << err << "\n";
            return 2;
        }
        pcc3::PackStats st;
        auto t0 = Clock::now();
        auto blob1 = pcc3::Pcc3Container::pack(fr, &st, cf.opts);
        double t_enc = elapsed_s(t0);

        auto t1 = Clock::now();
        pcc::Frame dec;
        if (!pcc3::Pcc3Container::unpack(blob1.data(), blob1.size(), dec, err, cf.opts.threads)) {
            std::cerr << "unpack failed: " << err << "\n";
            return 3;
        }
        double t_dec = elapsed_s(t1);

        std::string diff;
        double mmax = 0.0;
        if (cf.opts.order_free) {
            if (!pcc3::Pcc3Container::frames_multiset_equal(fr, dec, cf.opts.eps, diff)) {
                std::cerr << "verify multiset FAIL: " << diff << "\n";
                return 3;
            }
        } else if (cf.opts.eps > 0.0) {
            if (!pcc3::Pcc3Container::verify_chunk_bounded(fr, dec, cf.opts.eps, mmax, diff)) {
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
                if (!pcc::pointclouds_equal(p1, p2, cf.max_pts == 0, diff)) {
                    std::cerr << "pointclouds_equal FAIL: " << diff << "\n";
                    return 3;
                }
            }
        }

        // Thread-count invariance determinism check (1 thread vs opts.threads)
        pcc3::PackOptions opts1 = cf.opts;
        opts1.threads = 1;
        auto blob2 = pcc3::Pcc3Container::pack(fr, nullptr, opts1);
        if (blob1 != blob2) {
            std::cerr << "determinism/thread-invariance FAIL!\n";
            return 4;
        }

        double bpp = fr.n ? (double)blob1.size() * 8.0 / (double)fr.n : 0.0;
        if (cf.opts.eps > 0.0) {
            std::printf("VERIFY_LOSSY OK: %s N=%llu eps=%.4fm max_err=%.5fm rms=%.5fm q=(%lld,%lld,%lld) bpp=%.4f bytes=%zu chunks=%zu profile=%s%s threads=%d enc=%.3fs dec=%.3fs rss=%.1fMB det=OK\n",
                        in_path.c_str(), (unsigned long long)fr.n, cf.opts.eps, mmax, st.measured_rms_err,
                        (long long)st.qstep[0], (long long)st.qstep[1], (long long)st.qstep[2],
                        bpp, blob1.size(), st.num_chunks, cf.opts.gpu_profile ? "gpu" : (cf.opts.fast_profile ? "fast" : "max"),
                        cf.opts.order_free ? "+order-free" : "",
                        cf.opts.threads, t_enc, t_dec, peak_rss_mb());
        } else {
            std::printf("VERIFY%s OK: %s N=%llu bpp=%.4f bytes=%zu chunks=%zu profile=%s threads=%d enc=%.3fs dec=%.3fs rss=%.1fMB det=OK\n",
                        cf.opts.order_free ? "_ORDERFREE" : "",
                        in_path.c_str(), (unsigned long long)fr.n, bpp, blob1.size(), st.num_chunks,
                        cf.opts.gpu_profile ? "gpu" : (cf.opts.fast_profile ? "fast" : "max"),
                        cf.opts.threads, t_enc, t_dec, peak_rss_mb());
        }
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
