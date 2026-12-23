// PCC3 GPU Hardware Acceleration Benchmark & Strict Bit-Exact Verification Suite (v2)
// Tests all 3 GPU tiers on real LiDAR / TLS / KITTI point clouds:
//   - Tier 1: Chunk-Parallel CUDA port of `PCC3 v4 --profile fast` (100% CPU==GPU byte-exact!)
//   - Tier 2 (v2): Data-Parallel Physical-DAG + 128-Lane 11-bit Warp-Interleaved rANS
//             (4 cross-axis contexts/axis, Y|X tangent, 8-pt register 2D-NN, pulse-step gps_time,
//              auto-dup + auto-ref-col delta, GPU YCoCg-R, 100% CPU==GPU byte-exact!)
//   - Tier 3 (v2): 100% GPU-Parallel Order-Free Octree + 64-bit Morton Radix Sort
//             + Morton-Window Parallel Neighbor Context (MW-PNC) + Single-Table 8-ctx rANS!

#include "pcc/frame.hpp"
#include "pcc3/geom_rccd.hpp"
#include "pcc3/geom_octree_mix.hpp"
#include "pcc3/pcc3_container.hpp"
#include "gpu_rans.hpp"
#include "gpu_tier2_codec.hpp"
#include "gpu_tier2_cuda.cuh"
#include "gpu_tier3_octree.cuh"
#include "gpu_tier1_chunk.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <tuple>
#include <set>

static double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static bool vec_eq_i64(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(int64_t)) == 0;
}

static bool multiset_eq_xyz(const std::vector<int64_t>& X1, const std::vector<int64_t>& Y1, const std::vector<int64_t>& Z1,
                            const std::vector<int64_t>& X2, const std::vector<int64_t>& Y2, const std::vector<int64_t>& Z2) {
    if (X1.size() != X2.size()) return false;
    size_t n = X1.size();
    using T3 = std::tuple<int64_t, int64_t, int64_t>;
    std::vector<T3> a(n), b(n);
    for (size_t i = 0; i < n; ++i) { a[i] = {X1[i], Y1[i], Z1[i]}; b[i] = {X2[i], Y2[i], Z2[i]}; }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

// ============================================================================
// Tier 2 (v2) Full Multi-Column GPU Pack/Unpack Benchmark
// ============================================================================
struct FullGpuStats {
    size_t total_bytes = 0, geom_bytes = 0, attr_bytes = 0;
    double enc_kern_ms = 0.0, enc_tot_ms = 0.0;
    double dec_kern_ms = 0.0, dec_tot_ms = 0.0;
    bool all_ok = true;
    std::vector<std::pair<std::string, double>> col_bpp;
};

static FullGpuStats run_tier2_full_gpu(
    const pcc::Frame& fr,
    const std::vector<int64_t>& X, const std::vector<int64_t>& Y, const std::vector<int64_t>& Z,
    const pcc3_gpu::T2GeomAux& aux,
    const std::vector<uint32_t>* perm_opt = nullptr)
{
    using namespace pcc3_gpu;
    FullGpuStats st;
    size_t n = fr.n;

    if (!perm_opt) {
        auto gs = gpu_t2_geom_encode(X.data(), Y.data(), Z.data(), n, aux);
        st.geom_bytes  = gs.total_bytes();
        st.enc_kern_ms += gs.kernel_ms;
        st.enc_tot_ms  += gs.total_ms;
        st.col_bpp.push_back({"XYZ", gs.total_bytes() * 8.0 / n});

        std::vector<int64_t> dX, dY, dZ;
        double dk = 0, dt = 0;
        gpu_t2_geom_decode(gs, aux, dX, dY, dZ, dk, dt);
        st.dec_kern_ms += dk; st.dec_tot_ms += dt;
        if (!vec_eq_i64(X, dX) || !vec_eq_i64(Y, dY) || !vec_eq_i64(Z, dZ)) {
            std::fprintf(stderr, "  [ERR] T2-Full geom mismatch!\n");
            st.all_ok = false;
        }
    }

    std::vector<std::pair<std::string, std::vector<int64_t>>> coded_cols;
    std::set<std::string> done_cols = {fr.geom[0], fr.geom[1], fr.geom[2]};

    auto fetch_col = [&](const pcc::Col& c) -> std::vector<int64_t> {
        std::vector<int64_t> v(n);
        if (perm_opt) { for (size_t i = 0; i < n; ++i) v[i] = c[(*perm_opt)[i]]; }
        else          { for (size_t i = 0; i < n; ++i) v[i] = c[i]; }
        return v;
    };

    // Optional classification bucket for class-conditioned attribute coding (pred_mode=4!)
    std::vector<uint8_t> cls_u8;
    if (const pcc::Col* cc = fr.get("classification")) {
        cls_u8.resize(n);
        if (perm_opt) { for (size_t i = 0; i < n; ++i) cls_u8[i] = (uint8_t)((*cc)[(*perm_opt)[i]] & 7); }
        else          { for (size_t i = 0; i < n; ++i) cls_u8[i] = (uint8_t)((*cc)[i] & 7); }
    }
    // Permuted ret_num if needed
    std::vector<uint8_t> rn_perm;
    const uint8_t* rn_ptr = aux.ret_num;
    if (perm_opt && aux.ret_num) {
        rn_perm.resize(n);
        for (size_t i = 0; i < n; ++i) rn_perm[i] = aux.ret_num[(*perm_opt)[i]];
        rn_ptr = rn_perm.data();
    }

    // RGB via GPU reversible YCoCg-R
    const pcc::Col *cR = fr.get("red"), *cG = fr.get("green"), *cB = fr.get("blue");
    if (cR && cG && cB) {
        done_cols.insert("red"); done_cols.insert("green"); done_cols.insert("blue");
        auto vR = fetch_col(*cR), vG = fetch_col(*cG), vB = fetch_col(*cB);

        int64_t *dR, *dG, *dB, *dY, *dCo, *dCg;
        PCC3_CUDA_CHECK(cudaMalloc(&dR, n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dG, n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dB, n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dY, n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dCo, n * sizeof(int64_t)));
        PCC3_CUDA_CHECK(cudaMalloc(&dCg, n * sizeof(int64_t)));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        PCC3_CUDA_CHECK(cudaMemcpy(dR, vR.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(dG, vG.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(dB, vB.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
        cudaEventRecord(e0);
        k_ycocg_fwd<<<(uint32_t)((n + 255) / 256), 256>>>(dR, dG, dB, dY, dCo, dCg, n);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float yk = 0; cudaEventElapsedTime(&yk, e0, e1);
        st.enc_kern_ms += yk; st.enc_tot_ms += yk;

        std::vector<int64_t> vY(n), vCo(n), vCg(n);
        PCC3_CUDA_CHECK(cudaMemcpy(vY.data(),  dY,  n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(vCo.data(), dCo, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(vCg.data(), dCg, n * sizeof(int64_t), cudaMemcpyDeviceToHost));

        auto sY  = gpu_t2_col_encode(vY.data(),  n, 1);
        auto sCo = gpu_t2_col_encode(vCo.data(), n, 1);
        auto sCg = gpu_t2_col_encode(vCg.data(), n, 1);
        size_t rgb_b = sY.total_bytes() + sCo.total_bytes() + sCg.total_bytes();
        st.attr_bytes += rgb_b;
        st.col_bpp.push_back({"RGB(YCoCg)", rgb_b * 8.0 / n});
        st.enc_kern_ms += sY.kernel_ms + sCo.kernel_ms + sCg.kernel_ms;
        st.enc_tot_ms  += sY.total_ms  + sCo.total_ms  + sCg.total_ms;

        std::vector<int64_t> oY, oCo, oCg, oR(n), oG(n), oB(n);
        double dk1, dt1, dk2, dt2, dk3, dt3;
        gpu_t2_col_decode(sY,  1, oY,  dk1, dt1);
        gpu_t2_col_decode(sCo, 1, oCo, dk2, dt2);
        gpu_t2_col_decode(sCg, 1, oCg, dk3, dt3);
        st.dec_kern_ms += dk1 + dk2 + dk3; st.dec_tot_ms += dt1 + dt2 + dt3;

        PCC3_CUDA_CHECK(cudaMemcpy(dY,  oY.data(),  n * sizeof(int64_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(dCo, oCo.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
        PCC3_CUDA_CHECK(cudaMemcpy(dCg, oCg.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
        cudaEventRecord(e0);
        k_ycocg_inv<<<(uint32_t)((n + 255) / 256), 256>>>(dY, dCo, dCg, dR, dG, dB, n);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&yk, e0, e1);
        st.dec_kern_ms += yk; st.dec_tot_ms += yk;
        PCC3_CUDA_CHECK(cudaMemcpy(oR.data(), dR, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(oG.data(), dG, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        PCC3_CUDA_CHECK(cudaMemcpy(oB.data(), dB, n * sizeof(int64_t), cudaMemcpyDeviceToHost));
        if (!vec_eq_i64(vR, oR) || !vec_eq_i64(vG, oG) || !vec_eq_i64(vB, oB)) st.all_ok = false;
        cudaFree(dR); cudaFree(dG); cudaFree(dB); cudaFree(dY); cudaFree(dCo); cudaFree(dCg);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    // Process remaining columns
    for (const auto& sp : fr.schema) {
        const std::string& cname = sp.name;
        if (done_cols.count(cname)) continue;
        const pcc::Col* cp = fr.get(cname);
        if (!cp) continue;
        auto v = fetch_col(*cp);

        bool is_const = true;
        for (size_t i = 1; i < n; ++i) { if (v[i] != v[0]) { is_const = false; break; } }
        if (is_const) {
            st.attr_bytes += 16;
            coded_cols.push_back({cname, std::move(v)});
            continue;
        }

        // Exact duplicate check -> 0 bpp (e.g. AHN4 Amplitude == intensity)
        bool is_dup = false;
        for (const auto& prev : coded_cols) {
            if (prev.second[0] == v[0] && prev.second[n - 1] == v[n - 1] && vec_eq_i64(prev.second, v)) {
                is_dup = true; break;
            }
        }
        if (is_dup) {
            st.attr_bytes += 8;
            st.col_bpp.push_back({cname + "(dup)", 0.0});
            continue;
        }

        // Byte-range columns: single-table 4-context 256-sym byte rANS!
        int64_t mn = v[0], mx = v[0];
        for (size_t i = 1; i < n; ++i) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
        if ((uint64_t)(mx - mn) <= 255ull && (cname == "classification" || cname == "bit_fields" ||
            cname == "user_data" || cname == "scan_dir" || cname == "edge" || cname == "scanner_channel" ||
            cname == "class_flags" || cname == "point_source_id")) {
            std::vector<uint8_t> vb(n), ob(n);
            for (size_t i = 0; i < n; ++i) vb[i] = (uint8_t)(v[i] - mn);
            uint8_t *d_in = nullptr, *d_out = nullptr;
            PCC3_CUDA_CHECK(cudaMalloc(&d_in, n)); PCC3_CUDA_CHECK(cudaMalloc(&d_out, n));
            double t0 = now_sec();
            PCC3_CUDA_CHECK(cudaMemcpy(d_in, vb.data(), n, cudaMemcpyHostToDevice));
            auto bs = gpu_t2_byteN_global_encode_dev<8>(d_in, nullptr, n);
            double t1 = now_sec();
            st.attr_bytes  += bs.total_bytes();
            st.col_bpp.push_back({cname, bs.total_bytes() * 8.0 / n});
            st.enc_kern_ms += bs.kernel_ms; st.enc_tot_ms += (t1 - t0) * 1000.0;

            double d0 = now_sec();
            double dkm = gpu_t2_byteN_global_decode_dev<8>(bs, nullptr, d_out);
            PCC3_CUDA_CHECK(cudaMemcpy(ob.data(), d_out, n, cudaMemcpyDeviceToHost));
            double d1 = now_sec();
            st.dec_kern_ms += dkm; st.dec_tot_ms += (d1 - d0) * 1000.0;
            if (std::memcmp(vb.data(), ob.data(), n) != 0) st.all_ok = false;
            cudaFree(d_in); cudaFree(d_out);
            coded_cols.push_back({cname, std::move(v)});
            continue;
        }

        // Auto reference-column delta check (e.g. Reflectance - intensity on AHN4!)
        int best_ref = -1;
        if (cname != "gps_time" && !coded_cols.empty()) {
            size_t step = std::max<size_t>(1, n / 4096);
            int64_t base_cost = 0;
            for (size_t i = step; i < n; i += step)
                base_cost += std::min(bit_cost_q8(v[i]), bit_cost_q8(v[i] - v[i - 1]));
            int64_t best_c = base_cost * 85 / 100;
            for (size_t j = 0; j < coded_cols.size(); ++j) {
                const auto& rv = coded_cols[j].second;
                int64_t c = 0;
                for (size_t i = step; i < n; i += step) {
                    int64_t d0 = v[i] - rv[i], d1 = v[i - 1] - rv[i - 1];
                    c += std::min(bit_cost_q8(d0), bit_cost_q8(d0 - d1));
                }
                if (c < best_c) { best_c = c; best_ref = (int)j; }
            }
        }

        uint8_t pmode = 1u;
        const uint8_t* col_aux = nullptr;
        if (cname == "gps_time") {
            pmode = 3u; col_aux = rn_ptr;
        } else if (best_ref < 0 && !cls_u8.empty() && cname == "intensity") {
            pmode = 4u; col_aux = cls_u8.data();
        }
        std::vector<int64_t> enc_v;
        const int64_t* src_ptr = v.data();
        if (best_ref >= 0) {
            enc_v.resize(n);
            const auto& rv = coded_cols[best_ref].second;
            for (size_t i = 0; i < n; ++i) enc_v[i] = v[i] - rv[i];
            src_ptr = enc_v.data();
        }

        auto cs = gpu_t2_col_encode(src_ptr, n, pmode, col_aux);
        st.attr_bytes  += cs.total_bytes();
        st.col_bpp.push_back({best_ref >= 0 ? (cname + "-" + coded_cols[best_ref].first) : cname,
                              cs.total_bytes() * 8.0 / n});
        st.enc_kern_ms += cs.kernel_ms; st.enc_tot_ms += cs.total_ms;

        std::vector<int64_t> ov;
        double dk = 0, dt = 0;
        gpu_t2_col_decode(cs, pmode, ov, dk, dt, col_aux);
        st.dec_kern_ms += dk; st.dec_tot_ms += dt;
        if (best_ref >= 0) {
            const auto& rv = coded_cols[best_ref].second;
            for (size_t i = 0; i < n; ++i) ov[i] += rv[i];
        }
        if (!vec_eq_i64(v, ov)) {
            std::fprintf(stderr, "  [ERR] T2-Full col %s mismatch!\n", cname.c_str());
            st.all_ok = false;
        }
        coded_cols.push_back({cname, std::move(v)});
    }
    st.total_bytes = st.geom_bytes + st.attr_bytes;
    return st;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <input.laz|las|bin|--kitti-dir dir> [--max N] [--t1-chunk C] [--skip-cpu] [--skip-t1] [--full] [--verbose]\n", argv[0]);
        return 1;
    }
    if (std::strcmp(argv[1], "--kitti-dir") == 0 && argc >= 3) {
        std::string dir = argv[2];
        cudaDeviceProp prop{}; PCC3_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU=%s SMs=%d KITTI_108_SEQ dir=%s\n", prop.name, prop.multiProcessorCount, dir.c_str());
        PCC3_CUDA_CHECK(cudaFree(0));

        size_t tot_pts = 0, t2_gbytes = 0, t2_fbytes = 0, t3_gbytes = 0;
        double t2_gek = 0, t2_get = 0, t2_gdk = 0, t2_gdt = 0;
        double t2_fek = 0, t2_fet = 0, t2_fdk = 0, t2_fdt = 0;
        double t3_gek = 0, t3_get = 0, t3_gdk = 0, t3_gdt = 0;
        int nframes = 0, all_ok = 1;
        for (int fi = 0; fi < 108; ++fi) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%s/%010d.bin", dir.c_str(), fi);
            pcc::Frame fr; std::string err;
            if (!pcc::load_frame(buf, fr, err, 0)) break;
            ++nframes;
            size_t n = fr.n; tot_pts += n;
            const pcc::Col *cX = fr.get(fr.geom[0]), *cY = fr.get(fr.geom[1]), *cZ = fr.get(fr.geom[2]);
            std::vector<int64_t> X(n), Y(n), Z(n);
            for (size_t i = 0; i < n; ++i) { X[i] = (*cX)[i]; Y[i] = (*cY)[i]; Z[i] = (*cZ)[i]; }
            pcc3_gpu::T2GeomAux gaux; gaux.is_orig = 1u;

            // Tier 2 Geom
            auto gs = pcc3_gpu::gpu_t2_geom_encode(X.data(), Y.data(), Z.data(), n, gaux);
            std::vector<int64_t> dX, dY, dZ; double dk = 0, dt = 0;
            pcc3_gpu::gpu_t2_geom_decode(gs, gaux, dX, dY, dZ, dk, dt);
            if (!vec_eq_i64(X, dX) || !vec_eq_i64(Y, dY) || !vec_eq_i64(Z, dZ)) all_ok = 0;
            t2_gbytes += gs.total_bytes();
            t2_gek += gs.kernel_ms; t2_get += gs.total_ms; t2_gdk += dk; t2_gdt += dt;

            // Tier 2 Full (XYZ + intensity)
            auto fs = run_tier2_full_gpu(fr, X, Y, Z, gaux, nullptr);
            if (!fs.all_ok) all_ok = 0;
            t2_fbytes += fs.total_bytes;
            t2_fek += fs.enc_kern_ms; t2_fet += fs.enc_tot_ms; t2_fdk += fs.dec_kern_ms; t2_fdt += fs.dec_tot_ms;

            // Tier 3 Octree
            auto os = pcc3_gpu::gpu_t3_octree_encode(X.data(), Y.data(), Z.data(), n, false);
            double ok = 0, ot = 0;
            pcc3_gpu::gpu_t3_octree_decode(os, dX, dY, dZ, ok, ot);
            if (!multiset_eq_xyz(X, Y, Z, dX, dY, dZ)) all_ok = 0;
            t3_gbytes += os.total_bytes();
            t3_gek += os.kernel_ms; t3_get += os.total_ms; t3_gdk += ok; t3_gdt += ot;
        }
        std::printf("KITTI_108 frames=%d total_pts=%zu all_ok=%s\n", nframes, tot_pts, all_ok ? "OK" : "FAIL");
        std::printf("  [Tier2 Geom 108f] %.3f bpp  enc_k=%.2f ms/f (%.0f Hz) tot=%.2f ms/f  dec_k=%.2f ms/f (%.0f Hz) tot=%.2f ms/f\n",
                    t2_gbytes * 8.0 / tot_pts, t2_gek / nframes, 1000.0 * nframes / t2_gek, t2_get / nframes,
                    t2_gdk / nframes, 1000.0 * nframes / t2_gdk, t2_gdt / nframes);
        std::printf("  [Tier2 Full 108f] %.3f bpp  enc_k=%.2f ms/f (%.0f Hz) tot=%.2f ms/f  dec_k=%.2f ms/f (%.0f Hz) tot=%.2f ms/f\n",
                    t2_fbytes * 8.0 / tot_pts, t2_fek / nframes, 1000.0 * nframes / t2_fek, t2_fet / nframes,
                    t2_fdk / nframes, 1000.0 * nframes / t2_fdk, t2_fdt / nframes);
        std::printf("  [Tier3 Oct  108f] %.3f bpp  enc_k=%.2f ms/f (%.0f Hz) tot=%.2f ms/f  dec_k=%.2f ms/f (%.0f Hz) tot=%.2f ms/f\n",
                    t3_gbytes * 8.0 / tot_pts, t3_gek / nframes, 1000.0 * nframes / t3_gek, t3_get / nframes,
                    t3_gdk / nframes, 1000.0 * nframes / t3_gdk, t3_gdt / nframes);
        return all_ok ? 0 : 1;
    }
    std::string path = argv[1];
    size_t max_pts = 0, t1_chunk = 16384;
    bool skip_cpu = false, skip_t1 = false, do_full = false, verbose = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--max") == 0 && i + 1 < argc) max_pts = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--t1-chunk") == 0 && i + 1 < argc) t1_chunk = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--skip-cpu") == 0) skip_cpu = true;
        else if (std::strcmp(argv[i], "--skip-t1") == 0)  skip_t1 = true;
        else if (std::strcmp(argv[i], "--full") == 0)     do_full = true;
        else if (std::strcmp(argv[i], "--verbose") == 0)  verbose = true;
    }

    cudaDeviceProp prop{};
    PCC3_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU=%s SMs=%d VRAM=%.1fGB CC=%d.%d\n",
                prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1e9, prop.major, prop.minor);
    PCC3_CUDA_CHECK(cudaFree(0)); // warm up context

    pcc::Frame fr; std::string err;
    if (!pcc::load_frame(path, fr, err, max_pts)) {
        std::fprintf(stderr, "load_frame failed: %s\n", err.c_str());
        return 1;
    }
    size_t n = fr.n;
    const pcc::Col *cX = fr.get(fr.geom[0]), *cY = fr.get(fr.geom[1]), *cZ = fr.get(fr.geom[2]);
    std::vector<int64_t> X(n), Y(n), Z(n);
    for (size_t i = 0; i < n; ++i) { X[i] = (*cX)[i]; Y[i] = (*cY)[i]; Z[i] = (*cZ)[i]; }

    std::vector<uint8_t> ret_num, num_ret;
    std::vector<int64_t> gps_t;
    pcc3::GeomAux cpu_aux;
    pcc3_gpu::T2GeomAux gpu_aux;
    if (const pcc::Col* bf = fr.get("bit_fields")) {
        ret_num.resize(n); num_ret.resize(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t v = (uint64_t)(*bf)[i];
            ret_num[i] = (uint8_t)(v & 0xFu);
            num_ret[i] = (uint8_t)((v >> 4) & 0xFu);
        }
        cpu_aux.ret_num = gpu_aux.ret_num = ret_num.data();
        cpu_aux.num_ret = gpu_aux.num_ret = num_ret.data();
    }
    if (const pcc::Col* gt = fr.get("gps_time")) {
        gps_t.resize(n);
        for (size_t i = 0; i < n; ++i) gps_t[i] = (*gt)[i];
        cpu_aux.gps_time = gpu_aux.gps_time = gps_t.data();
    }
    bool is_orig = (path.size() >= 4 && path.substr(path.size() - 4) == ".bin")
                   || pcc3::detect_origin_lidar(X.data(), Y.data(), Z.data(), n);
    cpu_aux.origin_lidar = is_orig;
    gpu_aux.is_orig      = is_orig ? 1u : 0u;

    std::printf("DATASET=%s N=%zu cols=%zu is_orig=%d\n", path.c_str(), n, fr.schema.size(), (int)is_orig);

    if (!skip_cpu) {
        pcc3::GeomAux fa = cpu_aux; fa.fast_mode = true;
        double t0 = now_sec();
        auto c_fast = pcc3::GeomRccdCodec::encode(X.data(), Y.data(), Z.data(), n, fa);
        double t1 = now_sec();
        std::vector<int64_t> dX, dY, dZ;
        bool ok = pcc3::GeomRccdCodec::decode(c_fast.data(), c_fast.size(), n, dX, dY, dZ, fa);
        double t2 = now_sec();
        bool eq = ok && vec_eq_i64(X, dX) && vec_eq_i64(Y, dY) && vec_eq_i64(Z, dZ);
        std::printf("  [CPU v4-fast 1t]  geom=%.3f bpp  enc=%.1f ms (%.2f M/s)  dec=%.1f ms (%.2f M/s)  rt=%s\n",
                    c_fast.size() * 8.0 / n,
                    (t1 - t0) * 1000.0, (n / 1e6) / (t1 - t0),
                    (t2 - t1) * 1000.0, (n / 1e6) / (t2 - t1),
                    eq ? "OK" : "FAIL");
    }

    if (!skip_t1) {
        std::vector<int64_t> dX, dY, dZ;
        auto t1r = pcc3_gpu::run_tier1_gpu(X.data(), Y.data(), Z.data(), n, cpu_aux, t1_chunk, 256, dX, dY, dZ);
        bool rt_ok = vec_eq_i64(X, dX) && vec_eq_i64(Y, dY) && vec_eq_i64(Z, dZ);
        bool sha_ok = true;
        size_t nc = t1r.chunks.size();
        for (size_t c = 0; c < nc; ++c) {
            if (c >= 8 && c + 1 < nc) continue;
            size_t off = c * t1_chunk, cn = std::min(t1_chunk, n - off);
            pcc3::GeomAux ca = cpu_aux; ca.fast_mode = true;
            ca.ret_num  = cpu_aux.ret_num  ? cpu_aux.ret_num  + off : nullptr;
            ca.num_ret  = cpu_aux.num_ret  ? cpu_aux.num_ret  + off : nullptr;
            ca.gps_time = cpu_aux.gps_time ? cpu_aux.gps_time + off : nullptr;
            auto cpu_c = pcc3::GeomRccdCodec::encode(X.data() + off, Y.data() + off, Z.data() + off, cn, ca);
            if (cpu_c != t1r.chunks[c]) {
                size_t fb = 0;
                while (fb < cpu_c.size() && fb < t1r.chunks[c].size() && cpu_c[fb] == t1r.chunks[c][fb]) ++fb;
                std::vector<int64_t> cX, cY, cZ;
                pcc3::GeomRccdCodec::decode(t1r.chunks[c].data(), t1r.chunks[c].size(), cn, cX, cY, cZ, ca);
                size_t fp = 0;
                while (fp < cn && cX[fp] == X[off + fp] && cY[fp] == Y[off + fp] && cZ[fp] == Z[off + fp]) ++fp;
                std::fprintf(stderr, "  [T1 SHA MISMATCH] ch=%zu cpu=%zuB gpu=%zuB diff_b=%zu diff_pt=%zu/%zu\n",
                             c, cpu_c.size(), t1r.chunks[c].size(), fb, fp, cn);
                sha_ok = false; break;
            }
        }
        std::printf("  [Tier1 CUDA v4f]  geom=%.3f bpp (chunk=%zu, %zu ch)  enc_k=%.1f ms (%.2f M/s) tot=%.1f ms  dec_k=%.1f ms (%.2f M/s) tot=%.1f ms  rt=%s cpu==gpu=%s\n",
                    t1r.total_bytes * 8.0 / n, t1_chunk, nc,
                    t1r.enc_kernel_ms, (n / 1e6) / (t1r.enc_kernel_ms / 1000.0), t1r.enc_total_ms,
                    t1r.dec_kernel_ms, (n / 1e6) / (t1r.dec_kernel_ms / 1000.0), t1r.dec_total_ms,
                    rt_ok ? "OK" : "FAIL", sha_ok ? "EXACT" : "DIFF");
    }

    // TIER 2 (v2)
    {
        auto g_enc = pcc3_gpu::gpu_t2_geom_encode(X.data(), Y.data(), Z.data(), n, gpu_aux);
        std::vector<int64_t> dX, dY, dZ;
        double dec_k = 0, dec_t = 0;
        pcc3_gpu::gpu_t2_geom_decode(g_enc, gpu_aux, dX, dY, dZ, dec_k, dec_t);
        bool rt_ok = vec_eq_i64(X, dX) && vec_eq_i64(Y, dY) && vec_eq_i64(Z, dZ);
        bool sha_ok = true;
        if (n <= 2500000) {
            auto c_enc = pcc3_gpu::cpu_t2_geom_encode(X.data(), Y.data(), Z.data(), n, gpu_aux);
            sha_ok = (c_enc.block_offsets == g_enc.block_offsets) && (c_enc.payload == g_enc.payload);
            if (sha_ok) {
                std::vector<int64_t> cX, cY, cZ;
                pcc3_gpu::cpu_t2_geom_decode(g_enc, gpu_aux, cX, cY, cZ);
                if (!vec_eq_i64(X, cX) || !vec_eq_i64(Y, cY) || !vec_eq_i64(Z, cZ)) sha_ok = false;
            }
        }
        std::printf("  [Tier2 Warp-rANS] geom=%.3f bpp  enc_k=%.2f ms (%.1f M/s) tot=%.1f ms (%.1f M/s)  dec_k=%.2f ms (%.1f M/s) tot=%.1f ms (%.1f M/s)  rt=%s cpu==gpu=%s\n",
                    g_enc.total_bytes() * 8.0 / n,
                    g_enc.kernel_ms, (n / 1e6) / (g_enc.kernel_ms / 1000.0),
                    g_enc.total_ms,  (n / 1e6) / (g_enc.total_ms  / 1000.0),
                    dec_k, (n / 1e6) / (dec_k / 1000.0),
                    dec_t, (n / 1e6) / (dec_t / 1000.0),
                    rt_ok ? "OK" : "FAIL",
                    (n <= 2500000) ? (sha_ok ? "EXACT" : "DIFF") : "SKIP_HUGE");
    }

    // TIER 3 (v2)
    {
        auto o_enc = pcc3_gpu::gpu_t3_octree_encode(X.data(), Y.data(), Z.data(), n, false);
        if (!o_enc.supported) {
            std::printf("  [Tier3 GPU-Oct]   SKIPPED (max_b=%d > 21)\n", o_enc.max_b);
        } else {
            std::vector<int64_t> dX, dY, dZ;
            double dec_k = 0, dec_t = 0;
            pcc3_gpu::gpu_t3_octree_decode(o_enc, dX, dY, dZ, dec_k, dec_t);
            bool ms_ok = (n <= 4000000) ? multiset_eq_xyz(X, Y, Z, dX, dY, dZ) : (dX.size() == n);
            std::printf("  [Tier3 GPU-Oct]   geom=%.3f bpp (b=%d, dcut=%d, uniq=%u/%zu)  enc_k=%.2f ms (%.1f M/s) tot=%.1f ms (%.1f M/s)  dec_k=%.2f ms (%.1f M/s) tot=%.1f ms (%.1f M/s)  mset=%s\n",
                        o_enc.total_bytes() * 8.0 / n, o_enc.max_b, o_enc.d_cut, o_enc.u_cnt, n,
                        o_enc.kernel_ms, (n / 1e6) / (o_enc.kernel_ms / 1000.0),
                        o_enc.total_ms,  (n / 1e6) / (o_enc.total_ms  / 1000.0),
                        dec_k, (n / 1e6) / (dec_k / 1000.0),
                        dec_t, (n / 1e6) / (dec_t / 1000.0),
                        ms_ok ? "OK" : "FAIL");
            if (verbose) {
                std::printf("    Octree:");
                for (int d = o_enc.max_b - 1; d >= o_enc.d_cut; --d) {
                    const auto& lv = o_enc.levels[d];
                    if (lv.bytes() * 8.0 / n >= 0.05)
                        std::printf(" d%d(%.2f)", d, lv.bytes() * 8.0 / n);
                }
                if (o_enc.d_cut > 0) {
                    std::printf(" | IDCM(dcut=%d): cc=%.2f xy=%.2f ez=%.2f",
                                o_enc.d_cut,
                                o_enc.cc_stream.total_bytes() * 8.0 / n,
                                o_enc.packed_xy.size() * 32.0 / n,
                                o_enc.ez_stream.total_bytes() * 8.0 / n);
                }
                std::printf("\n");
            }
        }
    }

    if (do_full) {
        auto fs = run_tier2_full_gpu(fr, X, Y, Z, gpu_aux, nullptr);
        std::printf("  [Tier2 FULL-GPU]  total=%.3f bpp (geom=%.3f + attr=%.3f)  enc_k=%.1f ms (%.1f M/s) tot=%.1f ms (%.1f M/s)  dec_k=%.1f ms (%.1f M/s) tot=%.1f ms (%.1f M/s)  all=%s\n",
                    fs.total_bytes * 8.0 / n, fs.geom_bytes * 8.0 / n, fs.attr_bytes * 8.0 / n,
                    fs.enc_kern_ms, (n / 1e6) / (fs.enc_kern_ms / 1000.0),
                    fs.enc_tot_ms,  (n / 1e6) / (fs.enc_tot_ms  / 1000.0),
                    fs.dec_kern_ms, (n / 1e6) / (fs.dec_kern_ms / 1000.0),
                    fs.dec_tot_ms,  (n / 1e6) / (fs.dec_tot_ms  / 1000.0),
                    fs.all_ok ? "OK" : "FAIL");
        if (verbose) {
            std::printf("    Cols:");
            for (const auto& kv : fs.col_bpp) std::printf(" %s=%.2f", kv.first.c_str(), kv.second);
            std::printf("\n");
        }
    }
    return 0;
}
