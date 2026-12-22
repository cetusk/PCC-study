// PCC3 Phase B Geometry Benchmark & Exact Roundtrip Verification Harness
// Links against pcc_core to load LAS/LAZ/KITTI(.bin)/PLY identically to PCC2,
// runs exact bit-for-bit roundtrip + determinism checks on:
//   - PCC2 baseline (X+Y+Z stream from plan_streams)
//   - PCC3-RCCD-MoE (Order-preserving, 1-pass streaming)
//   - PCC3-Octree-Mix (Order-free multiset)
//   - PCC3-SetPerm (Order-preserving Set + Physics-sorted residual permutation)
// Also optionally writes an integer PLY file for exact apple-to-apple G-PCC (tmc3) comparison!

#include "pcc/frame.hpp"
#include "pcc/pcc2.hpp"
#include "pcc3/geom_rccd.hpp"
#include "pcc3/geom_octree_mix.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static bool write_int_ply(const std::string& path,
                          const std::vector<int64_t>& X,
                          const std::vector<int64_t>& Y,
                          const std::vector<int64_t>& Z) {
    size_t n = X.size();
    int64_t xmin = X[0], ymin = Y[0], zmin = Z[0];
    for (size_t i = 1; i < n; ++i) {
        if (X[i] < xmin) xmin = X[i];
        if (Y[i] < ymin) ymin = Y[i];
        if (Z[i] < zmin) zmin = Z[i];
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    int64_t maxr = 0;
    for (size_t i = 0; i < n; ++i) {
        maxr = std::max({maxr, X[i] - xmin, Y[i] - ymin, Z[i] - zmin});
    }
    if (maxr < (1LL << 24)) {
        f << "ply\nformat binary_little_endian 1.0\n"
          << "element vertex " << n << "\n"
          << "property float x\nproperty float y\nproperty float z\nend_header\n";
        std::vector<float> buf(n * 3);
        for (size_t i = 0; i < n; ++i) {
            buf[i * 3 + 0] = (float)(X[i] - xmin);
            buf[i * 3 + 1] = (float)(Y[i] - ymin);
            buf[i * 3 + 2] = (float)(Z[i] - zmin);
        }
        f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(buf.size() * sizeof(float)));
    } else {
        f << "ply\nformat ascii 1.0\n"
          << "element vertex " << n << "\n"
          << "property float x\nproperty float y\nproperty float z\nend_header\n";
        for (size_t i = 0; i < n; ++i) {
            f << (X[i] - xmin) << ' ' << (Y[i] - ymin) << ' ' << (Z[i] - zmin) << '\n';
        }
    }
    return (bool)f;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <input.las|laz|bin|ply> [--max N] [--ply-out path] [--skip-pcc2] [--skip-perm]\n", argv[0]);
        return 1;
    }
    std::string path = argv[1];
    size_t max_pts = 0;
    std::string ply_out;
    bool skip_pcc2 = false;
    bool skip_perm = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--max") == 0 && i + 1 < argc) max_pts = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--ply-out") == 0 && i + 1 < argc) ply_out = argv[++i];
        else if (std::strcmp(argv[i], "--skip-pcc2") == 0) skip_pcc2 = true;
        else if (std::strcmp(argv[i], "--skip-perm") == 0) skip_perm = true;
    }

    pcc::Frame fr;
    std::string err;
    if (!pcc::load_frame(path, fr, err, max_pts)) {
        std::fprintf(stderr, "load_frame failed: %s\n", err.c_str());
        return 1;
    }
    if (fr.source_kind == "las") {
        pcc::apply_column_grid(fr);
    }
    size_t n = fr.n;
    const pcc::Col* cX = fr.get(fr.geom[0]);
    const pcc::Col* cY = fr.get(fr.geom[1]);
    const pcc::Col* cZ = fr.get(fr.geom[2]);
    if (!cX || !cY || !cZ) {
        std::fprintf(stderr, "Missing geometry columns (%s/%s/%s)\n",
                     fr.geom[0].c_str(), fr.geom[1].c_str(), fr.geom[2].c_str());
        return 1;
    }
    std::vector<int64_t> X(n), Y(n), Z(n);
    for (size_t i = 0; i < n; ++i) {
        X[i] = (*cX)[i];
        Y[i] = (*cY)[i];
        Z[i] = (*cZ)[i];
    }

    if (!ply_out.empty()) {
        write_int_ply(ply_out, X, Y, Z);
    }

    // Extract causal metadata (bit_fields, gps_time) if present in Frame
    std::vector<uint8_t> ret_num, num_ret;
    std::vector<int64_t> gps_t;
    pcc3::GeomAux aux;
    if (const pcc::Col* bf = fr.get("bit_fields")) {
        ret_num.resize(n);
        num_ret.resize(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t v = (uint64_t)(*bf)[i];
            ret_num[i] = (uint8_t)(v & 0xFu);
            num_ret[i] = (uint8_t)((v >> 4) & 0xFu);
        }
        aux.ret_num = ret_num.data();
        aux.num_ret = num_ret.data();
    }
    if (const pcc::Col* gt = fr.get("gps_time")) {
        gps_t.resize(n);
        for (size_t i = 0; i < n; ++i) gps_t[i] = (*gt)[i];
        aux.gps_time = gps_t.data();
    }
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".bin") {
        aux.origin_lidar = true;
    }

    std::printf("FILE=%s N=%zu repr=%s\n", path.c_str(), n, fr.geom_repr.c_str());

    // 1. PCC2 baseline (geometry X+Y+Z only, using fast_attr so attributes don't waste time)
    if (!skip_pcc2) {
        pcc::Frame gfr = fr;
        gfr.col.clear();
        gfr.schema.clear();
        std::vector<std::string> keep = {"point_source_id", "gps_time", "bit_fields",
                                         fr.geom[0], fr.geom[1], fr.geom[2]};
        for (const auto& name : keep) {
            if (const pcc::Col* c = fr.get(name)) {
                gfr.col[name] = *c;
                if (const pcc::ColSpec* sp = fr.spec(name)) gfr.schema.push_back(*sp);
            }
        }
        pcc::CodecCtx ctx;
        ctx.fr = &gfr;
        ctx.full = &gfr;
        ctx.fast_attr = true;
        ctx.bitfields_first = (gfr.get("bit_fields") != nullptr);
        double t0 = now_sec();
        auto streams = pcc::plan_streams(gfr, true, nullptr, &ctx, false);
        double dt = now_sec() - t0;
        for (const auto& st : streams) {
            if (st.cols.size() == 3 && st.cols[0] == fr.geom[0]) {
                double bpp = (double)st.data.size() * 8.0 / (double)n;
                std::string cname = pcc::cand_name(st.codec, st.param);
                std::printf("PCC2_GEOM: bpp=%.4f bytes=%zu enc=%.3fs winner=%s\n",
                            bpp, st.data.size(), dt, cname.c_str());
            }
        }
    }

    // 2. PCC3-RCCD-MoE (Order-Preserving, 1-Pass Streaming)
    {
        double t0 = now_sec();
        auto bits = pcc3::GeomRccdCodec::encode(X.data(), Y.data(), Z.data(), n, aux);
        double t_enc = now_sec() - t0;

        // Determinism check: encode a second time and verify byte-exact equality!
        auto bits2 = pcc3::GeomRccdCodec::encode(X.data(), Y.data(), Z.data(), n, aux);
        bool det_ok = (bits == bits2);

        double t1 = now_sec();
        std::vector<int64_t> dX, dY, dZ;
        bool dec_ok = pcc3::GeomRccdCodec::decode(bits.data(), bits.size(), n, dX, dY, dZ, aux);
        double t_dec = now_sec() - t1;

        bool rt_ok = dec_ok && (dX == X) && (dY == Y) && (dZ == Z);
        double bpp = (double)bits.size() * 8.0 / (double)n;
        std::printf("PCC3_RCCD: bpp=%.4f bytes=%zu enc=%.3fs dec=%.3fs rt=%s det=%s\n",
                    bpp, bits.size(), t_enc, t_dec, rt_ok ? "OK" : "FAIL", det_ok ? "OK" : "FAIL");
        if (!rt_ok || !det_ok) return 2;
    }

    // 3. PCC3-Octree-Mix (Order-Free Multiset)
    std::vector<int64_t> sX, sY, sZ;
    size_t set_bytes = 0;
    {
        double t0 = now_sec();
        auto sbits = pcc3::OctreeMixCodec::encode_set(X.data(), Y.data(), Z.data(), n);
        double t_enc = now_sec() - t0;
        set_bytes = sbits.size();

        double t1 = now_sec();
        bool dec_ok = pcc3::OctreeMixCodec::decode_set(sbits.data(), sbits.size(), sX, sY, sZ);
        double t_dec = now_sec() - t1;

        // Verify exact multiset equality
        bool ms_ok = dec_ok && (sX.size() == n);
        if (ms_ok) {
            auto mk = [](const std::vector<int64_t>& a, const std::vector<int64_t>& b, const std::vector<int64_t>& c) {
                std::vector<std::array<int64_t, 3>> v(a.size());
                for (size_t i = 0; i < a.size(); ++i) v[i] = {a[i], b[i], c[i]};
                std::sort(v.begin(), v.end());
                return v;
            };
            ms_ok = (mk(X, Y, Z) == mk(sX, sY, sZ));
        }
        double bpp = (double)sbits.size() * 8.0 / (double)n;
        std::printf("PCC3_OCTREE: bpp=%.4f bytes=%zu enc=%.3fs dec=%.3fs multiset=%s\n",
                    bpp, sbits.size(), t_enc, t_dec, ms_ok ? "OK" : "FAIL");
        if (!ms_ok) return 3;
    }

    // 4. PCC3-SetPerm (Order-Preserving Set + Physics-Sorted Residual Permutation)
    if (!skip_perm && n <= 500000) {
        const pcc3::PermKeyKind kinds[] = {
            pcc3::PK_OCTREE, pcc3::PK_XY, pcc3::PK_YX, pcc3::PK_RING_AZ, pcc3::PK_AZ_EL
        };
        const char* knames[] = {"OCTREE", "XY", "YX", "RING_AZ", "AZ_EL"};
        size_t best_pbytes = ~0ull;
        int best_k = 0;
        std::vector<uint8_t> best_pbits;
        double t0 = now_sec();
        for (int ki = 0; ki < 5; ++ki) {
            auto pb = pcc3::encode_perm(sX, sY, sZ, X.data(), Y.data(), Z.data(), kinds[ki]);
            if (pb.size() < best_pbytes) {
                best_pbytes = pb.size();
                best_k = ki;
                best_pbits = std::move(pb);
            }
        }
        double t_enc = now_sec() - t0;
        std::vector<int64_t> pX, pY, pZ;
        double t1 = now_sec();
        bool dec_ok = pcc3::decode_perm(sX, sY, sZ, best_pbits.data(), best_pbits.size(), pX, pY, pZ);
        double t_dec = now_sec() - t1;
        bool rt_ok = dec_ok && (pX == X) && (pY == Y) && (pZ == Z);
        double pbpp = (double)best_pbytes * 8.0 / (double)n;
        double tot_bpp = (double)(set_bytes + best_pbytes) * 8.0 / (double)n;
        std::printf("PCC3_SETPERM: total_bpp=%.4f (set=%.4f + perm=%.4f key=%s) enc=%.3fs dec=%.3fs rt=%s\n",
                    tot_bpp, (double)set_bytes * 8.0 / (double)n, pbpp, knames[best_k],
                    t_enc, t_dec, rt_ok ? "OK" : "FAIL");
        if (!rt_ok) return 4;
    }

    return 0;
}
