// PCC3 CLI — Bit-Exact Lossless Point-Cloud Archiver (LAS/LAZ, KITTI .bin, PLY)
// Usage:
//   pcc3 pack   <input.las|laz|bin|ply> <output.pcc3> [--verify]
//   pcc3 unpack <input.pcc3> <output.las|laz|bin>
//   pcc3 verify <input.las|laz|bin|ply> [--max N]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "pcc/frame.hpp"
#include "pcc/las.hpp"
#include "pcc3/pcc3_container.hpp"

using Clock = std::chrono::steady_clock;
static double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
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

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "PCC3 — Bit-Exact Lossless Point-Cloud Compressor\n"
                  << "Usage:\n"
                  << "  pcc3 pack   <in.las|laz|bin|ply> <out.pcc3> [--verify]\n"
                  << "  pcc3 unpack <in.pcc3> <out.las|laz|bin>\n"
                  << "  pcc3 verify <in.las|laz|bin|ply> [--max N]\n";
        return 1;
    }
    std::string cmd = argv[1];
    std::string err;

    if (cmd == "pack" && argc >= 4) {
        std::string in_path = argv[2], out_path = argv[3];
        bool do_verify = false;
        for (int i = 4; i < argc; ++i) if (std::string(argv[i]) == "--verify") do_verify = true;

        pcc::Frame fr;
        if (!pcc::load_frame(in_path, fr, err, 0)) {
            std::cerr << "load_frame failed: " << err << "\n";
            return 2;
        }
        pcc3::PackStats st;
        auto t0 = Clock::now();
        auto blob = pcc3::Pcc3Container::pack(fr, &st);
        double t_enc = elapsed_s(t0);

        if (do_verify) {
            pcc::Frame dec;
            if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), dec, err)) {
                std::cerr << "verify unpack failed: " << err << "\n";
                return 3;
            }
            std::string diff;
            if (!pcc::frames_equal(fr, dec, diff)) {
                std::cerr << "verify frames_equal failed: " << diff << "\n";
                return 3;
            }
        }
        if (!write_file_bytes(out_path, blob)) {
            std::cerr << "failed to write: " << out_path << "\n";
            return 2;
        }
        double bpp = fr.n ? (double)blob.size() * 8.0 / (double)fr.n : 0.0;
        std::printf("PCC3 packed %llu pts -> %zu bytes (%.4f bpp) in %.3fs%s\n",
                    (unsigned long long)fr.n, blob.size(), bpp, t_enc,
                    do_verify ? " [verified OK]" : "");
        return 0;
    }

    if (cmd == "unpack" && argc >= 4) {
        std::string in_path = argv[2], out_path = argv[3];
        std::vector<uint8_t> blob;
        if (!read_file_bytes(in_path, blob)) {
            std::cerr << "failed to read: " << in_path << "\n";
            return 2;
        }
        pcc::Frame fr;
        auto t0 = Clock::now();
        if (!pcc3::Pcc3Container::unpack(blob.data(), blob.size(), fr, err)) {
            std::cerr << "unpack failed: " << err << "\n";
            return 3;
        }
        double t_dec = elapsed_s(t0);
        if (fr.source_kind == "las") {
            pcc::PointCloud pc;
            if (!pcc::frame_to_las(fr, pc, err)) {
                std::cerr << "frame_to_las failed: " << err << "\n";
                return 3;
            }
            std::vector<std::string> keep;
            for (const auto& kv : pc.fields) keep.push_back(kv.first);
            if (!pcc::write_las(out_path, pc, keep, err)) {
                std::cerr << "write_las failed: " << err << "\n";
                return 3;
            }
        } else if (fr.source_kind == "kitti") {
            if (!pcc::frame_to_kitti_bin(fr, out_path, err)) {
                std::cerr << "frame_to_kitti_bin failed: " << err << "\n";
                return 3;
            }
        } else {
            std::cerr << "unpack output writer not supported for source_kind=" << fr.source_kind << "\n";
            return 4;
        }
        std::printf("PCC3 unpacked %llu pts -> %s in %.3fs\n",
                    (unsigned long long)fr.n, out_path.c_str(), t_dec);
        return 0;
    }

    if (cmd == "verify" && argc >= 3) {
        std::string in_path = argv[2];
        size_t max_pts = 0;
        for (int i = 3; i < argc; ++i) {
            if (std::string(argv[i]) == "--max" && i + 1 < argc) max_pts = (size_t)std::stoull(argv[++i]);
        }
        pcc::Frame fr;
        if (!pcc::load_frame(in_path, fr, err, max_pts)) {
            std::cerr << "load_frame failed: " << err << "\n";
            return 2;
        }
        auto t0 = Clock::now();
        auto blob1 = pcc3::Pcc3Container::pack(fr);
        double t_enc = elapsed_s(t0);
        auto t1 = Clock::now();
        pcc::Frame dec;
        if (!pcc3::Pcc3Container::unpack(blob1.data(), blob1.size(), dec, err)) {
            std::cerr << "unpack failed: " << err << "\n";
            return 3;
        }
        double t_dec = elapsed_s(t1);
        std::string diff;
        if (!pcc::frames_equal(fr, dec, diff)) {
            std::cerr << "frames_equal FAIL: " << diff << "\n";
            return 3;
        }
        auto blob2 = pcc3::Pcc3Container::pack(fr);
        if (blob1 != blob2) {
            std::cerr << "determinism FAIL!\n";
            return 4;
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
        double bpp = fr.n ? (double)blob1.size() * 8.0 / (double)fr.n : 0.0;
        std::printf("VERIFY OK: %s N=%llu bpp=%.4f bytes=%zu enc=%.3fs dec=%.3fs det=OK\n",
                    in_path.c_str(), (unsigned long long)fr.n, bpp, blob1.size(), t_enc, t_dec);
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
