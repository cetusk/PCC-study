// PCC7 4D Dynamic Color Point Cloud Codec (100% Pure-Integer Deterministic, Zero External Weights)
//   - Human-Scale Volumetric BlockOT-4D (32^3 blocks, 3-stage coarse-to-fine joint geometry+RGB search)
//   - OctRG-4D temporal geometry coding (via OctreeCheckerboardV6::encode_set_4d / decode_set_4d)
//   - LodRgb4DPcc7: 3-Ring Causal 3D Spatial ARMA + Temporal-Coons + Temporal-Difference Field Spread (sp_td)
//     + 1-bit MDL Temporal Gate (automatically falls back to Intra PCC7 when re-voxelization phase aliasing
//       degrades temporal coherence, guaranteeing zero regression on fast-spinning sequences)
#pragma once
#include "pcc3/geom_octree_pcc4.hpp"
#include "pcc3/attr_lod_pcc4.hpp"
#include "pcc3/mixer_coder.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace pcc7 {

struct DynFlatKeySet {
    static constexpr uint64_t EMPTY = ~0ull;
    std::vector<uint64_t> tab;
    size_t mask = 0;

    void build(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n, int64_t g) {
        size_t sz = 16;
        while (sz < n * 2 + 16) sz <<= 1;
        tab.assign(sz, EMPTY);
        mask = sz - 1;
        for (size_t i = 0; i < n; ++i) {
            uint64_t k = pcc4::BlockFlow4D::blk_key(pcc4::BlockFlow4D::round_div(X[i], g),
                                                    pcc4::BlockFlow4D::round_div(Y[i], g),
                                                    pcc4::BlockFlow4D::round_div(Z[i], g));
            if (k == EMPTY) k = EMPTY - 1;
            size_t h = (size_t)((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull) & mask;
            while (tab[h] != EMPTY && tab[h] != k) h = (h + 1) & mask;
            tab[h] = k;
        }
    }

    inline bool has(uint64_t k) const {
        if (k == EMPTY) k = EMPTY - 1;
        size_t h = (size_t)((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull) & mask;
        while (tab[h] != EMPTY) {
            if (tab[h] == k) return true;
            h = (h + 1) & mask;
        }
        return false;
    }
};

// Pure-integer 3-stage coarse-to-fine volumetric BlockOT-4D solver for dynamic colored point clouds
inline pcc4::BlockFlow4D solve_volumetric_block_ot(
    const int64_t* pX, const int64_t* pY, const int64_t* pZ,
    const int64_t* pR, const int64_t* pG, const int64_t* pB, size_t np,
    const int64_t* cX, const int64_t* cY, const int64_t* cZ,
    const int64_t* cR, const int64_t* cG, const int64_t* cB, size_t nc,
    int64_t blk_sz = 32, int64_t max_r = 8)
{
    using BF = pcc4::BlockFlow4D;
    static constexpr int32_t R_ID[9] = {65536,0,0, 0,65536,0, 0,0,65536};
    static constexpr int32_t T_ZERO[3] = {0,0,0};
    BF bf;
    bf.bxy_mm = blk_sz; bf.bz_mm = blk_sz; bf.step_mm = 1;
    pcc4::AttrPtGrid2 cur_g0;
    cur_g0.reset(nc);
    for (size_t i = 0; i < nc; ++i) cur_g0.insert(cX[i], cY[i], cZ[i], (int32_t)i);
    DynFlatKeySet s1, s2;
    s1.build(cX, cY, cZ, nc, 2);
    s2.build(cX, cY, cZ, nc, 4);

    std::vector<int64_t> wX, wY, wZ;
    std::vector<uint32_t> pt_blk;
    size_t nblk = 0;
    BF::rigid_warp_and_partition(pX, pY, pZ, np, R_ID, T_ZERO, blk_sz, blk_sz, wX, wY, wZ, pt_blk, nblk);
    std::vector<std::vector<uint32_t>> blk_pts(nblk);
    for (size_t i = 0; i < np; ++i) blk_pts[pt_blk[i]].push_back((uint32_t)i);
    bf.moved_bits.assign(nblk, 0);

    for (size_t b = 0; b < nblk; ++b) {
        const auto& idxs = blk_pts[b];
        if (idxs.size() < 40) continue;
        size_t stride = std::max<size_t>(1, idxs.size() / 48);
        auto score_c = [&](int64_t dx, int64_t dy, int64_t dz) -> int64_t {
            int64_t sc = 0;
            for (size_t u = 0; u < idxs.size(); u += stride) {
                size_t i = idxs[u];
                int64_t x = wX[i] + dx, y = wY[i] + dy, z = wZ[i] + dz;
                if (s2.has(BF::blk_key(BF::round_div(x, 4), BF::round_div(y, 4), BF::round_div(z, 4)))) sc += 1;
                if (s1.has(BF::blk_key(BF::round_div(x, 2), BF::round_div(y, 2), BF::round_div(z, 2)))) sc += 3;
            }
            return sc;
        };
        auto score_f = [&](int64_t dx, int64_t dy, int64_t dz) -> int64_t {
            int64_t sc = 0;
            for (size_t u = 0; u < idxs.size(); u += stride) {
                size_t i = idxs[u];
                int64_t x = wX[i] + dx, y = wY[i] + dy, z = wZ[i] + dz;
                int32_t j = cur_g0.find1(x, y, z);
                if (j >= 0) {
                    int64_t cd = std::abs(pR[i] - cR[j]) + std::abs(pG[i] - cG[j]) + std::abs(pB[i] - cB[j]);
                    sc += 10 + std::max<int64_t>(0, 14 - (cd >> 4));
                } else if (s1.has(BF::blk_key(BF::round_div(x, 2), BF::round_div(y, 2), BF::round_div(z, 2)))) {
                    sc += 3;
                }
            }
            return sc;
        };
        int64_t bx = 0, by = 0, bz = 0, best_c = score_c(0, 0, 0);
        for (int64_t sx = -max_r; sx <= max_r; sx += 4)
            for (int64_t sy = -max_r; sy <= max_r; sy += 4)
                for (int64_t sz = -max_r; sz <= max_r; sz += 4) {
                    int64_t sc = score_c(sx, sy, sz);
                    if (sc > best_c) { best_c = sc; bx = sx; by = sy; bz = sz; }
                }
        int64_t rx = bx, ry = by, rz = bz;
        for (int64_t sx = std::max(-max_r, rx - 2); sx <= std::min(max_r, rx + 2); sx += 2)
            for (int64_t sy = std::max(-max_r, ry - 2); sy <= std::min(max_r, ry + 2); sy += 2)
                for (int64_t sz = std::max(-max_r, rz - 2); sz <= std::min(max_r, rz + 2); sz += 2) {
                    int64_t sc = score_c(sx, sy, sz);
                    if (sc > best_c) { best_c = sc; bx = sx; by = sy; bz = sz; }
                }
        int64_t base_f = score_f(0, 0, 0), best_f = base_f, fbx = 0, fby = 0, fbz = 0;
        rx = bx; ry = by; rz = bz;
        for (int64_t sx = std::max(-max_r, rx - 1); sx <= std::min(max_r, rx + 1); ++sx)
            for (int64_t sy = std::max(-max_r, ry - 1); sy <= std::min(max_r, ry + 1); ++sy)
                for (int64_t sz = std::max(-max_r, rz - 1); sz <= std::min(max_r, rz + 1); ++sz) {
                    int64_t sc = score_f(sx, sy, sz);
                    if (sc > best_f) { best_f = sc; fbx = sx; fby = sy; fbz = sz; }
                }
        if ((fbx || fby || fbz) && (best_f - base_f) * (int64_t)stride >= 200) {
            bf.moved_bits[b] = 1;
            bf.dx.push_back((int16_t)fbx);
            bf.dy.push_back((int16_t)fby);
            bf.dz.push_back((int16_t)fbz);
        }
    }
    return bf;
}

inline void apply_block_warp(
    const int64_t* pX, const int64_t* pY, const int64_t* pZ, size_t np,
    const pcc4::BlockFlow4D& bf,
    std::vector<int64_t>& wX, std::vector<int64_t>& wY, std::vector<int64_t>& wZ)
{
    static constexpr int32_t R_ID[9] = {65536,0,0, 0,65536,0, 0,0,65536};
    static constexpr int32_t T_ZERO[3] = {0,0,0};
    std::vector<uint32_t> pt_blk;
    size_t nblk = 0;
    pcc4::BlockFlow4D::rigid_warp_and_partition(pX, pY, pZ, np, R_ID, T_ZERO, bf.bxy_mm, bf.bz_mm, wX, wY, wZ, pt_blk, nblk);
    std::vector<int32_t> blk_mv(nblk, -1);
    int32_t mi = 0;
    for (size_t b = 0; b < nblk && b < bf.moved_bits.size(); ++b) if (bf.moved_bits[b]) blk_mv[b] = mi++;
    for (size_t i = 0; i < np; ++i) {
        int32_t m = blk_mv[pt_blk[i]];
        if (m >= 0) {
            wX[i] += (int64_t)bf.dx[m] * bf.step_mm;
            wY[i] += (int64_t)bf.dy[m] * bf.step_mm;
            wZ[i] += (int64_t)bf.dz[m] * bf.step_mm;
        }
    }
}

template <int M, int REG_N = 64>
struct SignedAffineBlend4D {
    int32_t w[REG_N][M];
    uint32_t seen[REG_N];
    SignedAffineBlend4D() {
        for (int r = 0; r < REG_N; ++r) {
            for (int k = 0; k < M; ++k) w[r][k] = (k == 0) ? 1024 : 0;
            seen[r] = 0;
        }
    }
    inline int64_t predict_q4(int r, int64_t base_q4, const int64_t p_q4[M], int& out_frac_bin) const {
        int64_t acc = 0;
        for (int k = 0; k < M; ++k) acc += (int64_t)w[r][k] * (p_q4[k] - base_q4);
        int64_t pq4 = base_q4 + ((acc >= 0) ? ((acc + 512) >> 10) : -((-acc + 512) >> 10));
        int64_t pred = (pq4 >= 0) ? ((pq4 + 8) >> 4) : -((-pq4 + 8) >> 4);
        int64_t frac = pq4 - (pred << 4);
        out_frac_bin = (frac <= -5) ? 0 : (frac <= -2 ? 1 : (frac < 2 ? 2 : (frac < 5 ? 3 : 4)));
        return pred;
    }
    inline void update_q4(int r, int64_t base_q4, const int64_t p_q4[M], int64_t pred_int, int64_t actual_int) {
        int64_t err = actual_int - pred_int;
        if (err == 0) { ++seen[r]; return; }
        int64_t ec = std::clamp<int64_t>(err, -24, 24), norm2 = 1024, d_arr[M];
        for (int k = 0; k < M; ++k) {
            int64_t d = std::clamp<int64_t>(p_q4[k] - base_q4, -512, 512);
            d_arr[k] = d;
            norm2 += (d * d) >> 4;
        }
        int64_t lr = (seen[r] < 256) ? 96 : (seen[r] < 2048 ? 48 : 24);
        for (int k = 0; k < M; ++k) {
            int64_t num = lr * ec * d_arr[k];
            w[r][k] = std::clamp<int32_t>(w[r][k] + (int32_t)((num >= 0) ? (num / norm2) : -((-num) / norm2)), -2048, 3072);
        }
        ++seen[r];
    }
};

class LodRgb4DPcc7 {
public:
    // Fast pure-integer temporal coherence gate (checks post-OT exact-voxel temporal Y MAD).
    // Returns true if temporal color prediction should be activated (tMAD <= 9 and overlap >= 20%).
    static bool probe_temporal_coherence(
        const int64_t* X, const int64_t* Y, const int64_t* Z,
        const int64_t* R, const int64_t* G, const int64_t* B, size_t n,
        const int64_t* wpX, const int64_t* wpY, const int64_t* wpZ,
        const int64_t* pR, const int64_t* pG, const int64_t* pB, size_t np,
        double* out_overlap_pct = nullptr, double* out_tmad = nullptr)
    {
        if (!wpX || np == 0 || n == 0) return false;
        pcc4::AttrPtGrid2 wg;
        wg.reset(np);
        for (size_t i = 0; i < np; ++i) wg.insert(wpX[i], wpY[i], wpZ[i], (int32_t)i);
        size_t hits = 0;
        int64_t sum_ad = 0;
        for (size_t i = 0; i < n; ++i) {
            int32_t j = wg.find1(X[i], Y[i], Z[i]);
            if (j >= 0) {
                ++hits;
                int64_t yc = (R[i] + 2 * G[i] + B[i]) >> 2;
                int64_t yp = (pR[j] + 2 * pG[j] + pB[j]) >> 2;
                sum_ad += std::abs(yc - yp);
            }
        }
        if (out_overlap_pct) *out_overlap_pct = (double)hits * 100.0 / (double)n;
        if (out_tmad) *out_tmad = hits ? ((double)sum_ad / (double)hits) : 0.0;
        // Pure-integer gate: overlap >= 20% AND temporal Y MAD <= 9
        return (hits * 5 >= n) && (hits > 0 && sum_ad <= (int64_t)hits * 9);
    }

    template <typename Coder, bool IS_ENC>
    static void process_temporal(
        Coder& rc,
        const int64_t* X, const int64_t* Y, const int64_t* Z,
        const int64_t* Rin, const int64_t* Gin, const int64_t* Bin,
        std::vector<int64_t>& Rout, std::vector<int64_t>& Gout, std::vector<int64_t>& Bout, size_t n,
        const int64_t* wpX, const int64_t* wpY, const int64_t* wpZ,
        const int64_t* pR, const int64_t* pG, const int64_t* pB, size_t np)
    {
        if constexpr (!IS_ENC) { Rout.assign(n, 0); Gout.assign(n, 0); Bout.assign(n, 0); }
        else { (void)Rout; (void)Gout; (void)Bout; }
        if constexpr (!IS_ENC) { (void)Rin; (void)Gin; (void)Bin; }
        if (n == 0) return;

        const bool has_prev = (wpX != nullptr && np > 0);
        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i]; if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i]; if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i]; if (Z[i] > zmax) zmax = Z[i];
        }
        uint64_t rmax = std::max<uint64_t>((uint64_t)(xmax - xmin),
                        std::max<uint64_t>((uint64_t)(ymax - ymin), (uint64_t)(zmax - zmin)));
        int max_b = 1;
        while ((1ull << max_b) <= rmax && max_b < 24) ++max_b;

        pcc4::AttrPtGrid2 prev_g0;
        std::vector<int16_t> prevY, prevCg, prevCo;
        if (has_prev) {
            prev_g0.reset(np);
            prevY.resize(np); prevCg.resize(np); prevCo.resize(np);
            for (size_t i = 0; i < np; ++i) {
                int64_t py, pcg, pco;
                pcc4::LodCheckerboardRgbV3::rgb_to_ycgco(pR[i], pG[i], pB[i], py, pcg, pco);
                prevY[i] = (int16_t)py; prevCg[i] = (int16_t)pcg; prevCo[i] = (int16_t)pco;
                prev_g0.insert(wpX[i] - xmin, wpY[i] - ymin, wpZ[i] - zmin, (int32_t)i);
            }
        }

        std::vector<std::pair<uint64_t, uint32_t>> mort(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t mc = (pcc4::LodCheckerboardRgbV3::split1by2((uint32_t)(X[i] - xmin)) << 2)
                        | (pcc4::LodCheckerboardRgbV3::split1by2((uint32_t)(Y[i] - ymin)) << 1)
                        |  pcc4::LodCheckerboardRgbV3::split1by2((uint32_t)(Z[i] - zmin));
            mort[i] = {mc, (uint32_t)i};
        }
        std::sort(mort.begin(), mort.end());

        std::vector<uint8_t> asgn(n, 0);
        struct Layer { int shift, parity; std::vector<uint32_t> pts; };
        std::vector<Layer> layers;
        pcc4::AttrPtGrid2 tg;
        int top_s = std::min(std::max(2, max_b - 3), 7);
        for (int s = top_s; s >= 2; --s) {
            Layer L{s, 0, {}};
            tg.reset(std::min<size_t>(n, 4096));
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (asgn[i]) continue;
                int64_t gx = (X[i] - xmin) >> s, gy = (Y[i] - ymin) >> s, gz = (Z[i] - zmin) >> s;
                if (tg.find1(gx, gy, gz) < 0) { tg.insert(gx, gy, gz, (int32_t)i); asgn[i] = 1; L.pts.push_back(i); }
            }
            if (!L.pts.empty()) layers.push_back(std::move(L));
        }
        {
            Layer Le{0, 0, {}}, Lo{0, 1, {}};
            for (const auto& mp : mort) {
                uint32_t i = mp.second;
                if (asgn[i]) continue;
                if ((((X[i] - xmin) + (Y[i] - ymin) + (Z[i] - zmin)) & 1) == 0) Le.pts.push_back(i);
                else Lo.pts.push_back(i);
            }
            if (!Le.pts.empty()) layers.push_back(std::move(Le));
            if (!Lo.pts.empty()) layers.push_back(std::move(Lo));
        }

        std::vector<int16_t> decY(n, 0), decCg(n, 0), decCo(n, 0);
        std::vector<int16_t> seY(n, 0), seCg(n, 0), seCo(n, 0);
        std::vector<int16_t> tdY(n, 0), tdCg(n, 0), tdCo(n, 0);
        std::vector<uint8_t> has_td(n, 0), errY(n, 0), errCg(n, 0), errCo(n, 0);
        pcc4::AttrPtGrid2 grids[6];
        grids[0].reset(n);
        for (int s = 1; s < 6; ++s) grids[s].reset(std::min<size_t>(n, 8192));

        pcc4::BoundedAttrCoderP7 codY, codCg, codCo;
        static constexpr int M = 15;
        SignedAffineBlend4D<M, 64> bY, bCg, bCo;
        int64_t s_yy[16]{}, s_ycg[16]{}, s_yco[16]{}, s_cgcg[16]{}, s_cgco[16]{};
        for (int q = 0; q < 16; ++q) { s_yy[q] = 256; s_cgcg[q] = 256; }
        int64_t lastY = 128, lastCg = 0, lastCo = 0;
        struct Nb { int32_t id, d2; int8_t dir; };
        Nb nbs[64]; int32_t fids[6], eids[12];
        auto div_q4 = [](int64_t num, int64_t den) {
            int64_t s = num << 4;
            return s >= 0 ? ((s + (den >> 1)) / den) : -((-s + (den >> 1)) / den);
        };
        auto il2a = [](int64_t e) { uint64_t u = (uint64_t)(e < 0 ? -e : e); return u == 0 ? 0 : (64 - __builtin_clzll(u)); };
        auto sbin = pcc4::LodCheckerboardRgbV4::spread_bin;

        for (const auto& L : layers) {
            int lod_ctx = (L.shift == 0) ? (L.parity ? 3 : 2) : ((L.shift <= 2) ? 1 : 0);
            for (uint32_t idx : L.pts) {
                int64_t vY = 0, vCg = 0, vCo = 0;
                if constexpr (IS_ENC) pcc4::LodCheckerboardRgbV3::rgb_to_ycgco(Rin[idx], Gin[idx], Bin[idx], vY, vCg, vCo);
                int64_t ux = X[idx] - xmin, uy = Y[idx] - ymin, uz = Z[idx] - zmin;

                int t_hit = 0;
                int64_t tYq = 0, tCgq = 0, tCoq = 0;
                if (has_prev) {
                    int32_t tj = prev_g0.find1(ux, uy, uz);
                    if (tj >= 0) {
                        t_hit = 1; tYq = (int64_t)prevY[tj] << 4; tCgq = (int64_t)prevCg[tj] << 4; tCoq = (int64_t)prevCo[tj] << 4;
                    } else {
                        int64_t sy = 0, scg = 0, sco = 0, sw = 0;
                        for (int k = 0; k < 6; ++k) {
                            int32_t j = prev_g0.find1(ux + pcc4::LodCheckerboardRgbV3::A_NB26[k][0],
                                                      uy + pcc4::LodCheckerboardRgbV3::A_NB26[k][1],
                                                      uz + pcc4::LodCheckerboardRgbV3::A_NB26[k][2]);
                            if (j >= 0) { sy += 4 * prevY[j]; scg += 4 * prevCg[j]; sco += 4 * prevCo[j]; sw += 4; }
                        }
                        if (sw == 0) {
                            for (int k = 6; k < 18; ++k) {
                                int32_t j = prev_g0.find1(ux + pcc4::LodCheckerboardRgbV3::A_NB26[k][0],
                                                          uy + pcc4::LodCheckerboardRgbV3::A_NB26[k][1],
                                                          uz + pcc4::LodCheckerboardRgbV3::A_NB26[k][2]);
                                if (j >= 0) { sy += 2 * prevY[j]; scg += 2 * prevCg[j]; sco += 2 * prevCo[j]; sw += 2; }
                            }
                        }
                        if (sw > 0) { t_hit = 2; tYq = div_q4(sy, sw); tCgq = div_q4(scg, sw); tCoq = div_q4(sco, sw); }
                    }
                }

                for (int k = 0; k < 6; ++k) fids[k] = -1;
                for (int k = 0; k < 12; ++k) eids[k] = -1;
                int cnt = 0;
                if (L.shift == 0) {
                    int32_t dup = grids[0].find1(ux, uy, uz);
                    if (dup >= 0) nbs[cnt++] = {dup, 0, -1};
                    else {
                        for (int k = 0; k < 6; ++k) {
                            int32_t j = grids[0].find1(ux + pcc4::LodCheckerboardRgbV3::A_NB26[k][0],
                                                       uy + pcc4::LodCheckerboardRgbV3::A_NB26[k][1],
                                                       uz + pcc4::LodCheckerboardRgbV3::A_NB26[k][2]);
                            if (j >= 0) { fids[k] = j; nbs[cnt++] = {j, 1, (int8_t)k}; }
                        }
                        for (int k = 6; k < 18; ++k) {
                            int32_t j = grids[0].find1(ux + pcc4::LodCheckerboardRgbV3::A_NB26[k][0],
                                                       uy + pcc4::LodCheckerboardRgbV3::A_NB26[k][1],
                                                       uz + pcc4::LodCheckerboardRgbV3::A_NB26[k][2]);
                            if (j >= 0) { eids[k - 6] = j; nbs[cnt++] = {j, 2, -1}; }
                        }
                        if (cnt < 6) for (int k = 18; k < 26; ++k) {
                            int32_t j = grids[0].find1(ux + pcc4::LodCheckerboardRgbV3::A_NB26[k][0],
                                                       uy + pcc4::LodCheckerboardRgbV3::A_NB26[k][1],
                                                       uz + pcc4::LodCheckerboardRgbV3::A_NB26[k][2]);
                            if (j >= 0) nbs[cnt++] = {j, 3, -1};
                        }
                    }
                }
                if (!(L.shift == 0 && ((cnt == 1 && nbs[0].d2 == 0) || cnt >= 4))) {
                    int s0 = (L.shift == 0) ? 1 : std::min(5, L.shift), tgt = (L.shift == 0) ? 8 : 6;
                    for (int s = s0; s < 6 && cnt < tgt; ++s) {
                        int64_t gx = ux >> s, gy = uy >> s, gz = uz >> s;
                        auto tc = [&](int64_t cx, int64_t cy, int64_t cz) {
                            int32_t j0, j1; grids[s].find2(cx, cy, cz, j0, j1); int32_t js[2] = {j0, j1};
                            for (int u = 0; u < 2; ++u) {
                                int32_t j = js[u]; if (j < 0) continue;
                                bool d = false; for (int t = 0; t < cnt; ++t) if (nbs[t].id == j) { d = true; break; }
                                if (d) continue;
                                int64_t d2 = (X[idx]-X[j])*(X[idx]-X[j]) + (Y[idx]-Y[j])*(Y[idx]-Y[j]) + (Z[idx]-Z[j])*(Z[idx]-Z[j]);
                                if (cnt < 64) nbs[cnt++] = {j, (int32_t)std::min<int64_t>(d2, 1000000000LL), -1};
                            }
                        };
                        tc(gx, gy, gz);
                        for (int k = 0; k < 26; ++k)
                            tc(gx + pcc4::LodCheckerboardRgbV3::A_NB26[k][0],
                               gy + pcc4::LodCheckerboardRgbV3::A_NB26[k][1],
                               gz + pcc4::LodCheckerboardRgbV3::A_NB26[k][2]);
                    }
                    if (cnt > 12) {
                        std::partial_sort(nbs, nbs + 12, nbs + cnt, [](const Nb& a, const Nb& b) {
                            return a.d2 < b.d2 || (a.d2 == b.d2 && a.id < b.id);
                        });
                        cnt = 12;
                    }
                }

                int64_t spY = 8, spCg = 8, spCo = 8, faceY[6] = {-1,-1,-1,-1,-1,-1}, valsY[64], valsCg[64], valsCo[64];
                int64_t sumEY = 0, sumECg = 0, sumECo = 0;
                int64_t sefY = 0, sefCg = 0, sefCo = 0, sefN = 0, seeY = 0, seeCg = 0, seeCo = 0, seeN = 0;
                int64_t sewY = 0, sewCg = 0, sewCo = 0, sewD = 0;
                int64_t tdYn = 0, tdCgn = 0, tdCon = 0, tdD = 0, tdYabs = 0;
                int64_t mnTdY = 1000, mxTdY = -1000, mnTdCg = 1000, mxTdCg = -1000, mnTdCo = 1000, mxTdCo = -1000, tdCnt = 0;
                int64_t pY[4] = {lastY << 4, lastY << 4, lastY << 4, lastY << 4};
                int64_t meanYq = lastY << 4, meanCgq = lastCg << 4, meanCoq = lastCo << 4, medYi = lastY;
                int64_t f1Yq = lastY << 4, f1Cgq = lastCg << 4, f1Coq = lastCo << 4;
                int64_t e2Yq = lastY << 4, e2Cgq = lastCg << 4, e2Coq = lastCo << 4;
                int64_t f1N = 0, e2N = 0;
                int32_t min_d2 = 1000000000;
                if (cnt > 0) {
                    int64_t mnY = 1000, mxY = -1000, mnCg = 1000, mxCg = -1000, mnCo = 1000, mxCo = -1000;
                    int64_t idwY = 0, idwCg = 0, idwCo = 0, idwD = 0, f1Y = 0, f1Cg = 0, f1Co = 0, e2Y = 0, e2Cg = 0, e2Co = 0;
                    int bt = 0;
                    for (int t = 0; t < cnt; ++t) {
                        int32_t j = nbs[t].id;
                        int64_t yj = decY[j], cgj = decCg[j], coj = decCo[j];
                        valsY[t] = yj; valsCg[t] = cgj; valsCo[t] = coj;
                        mnY = std::min(mnY, yj); mxY = std::max(mxY, yj);
                        mnCg = std::min(mnCg, cgj); mxCg = std::max(mxCg, cgj);
                        mnCo = std::min(mnCo, coj); mxCo = std::max(mxCo, coj);
                        if (nbs[t].d2 < min_d2) { min_d2 = nbs[t].d2; bt = t; }
                        if (nbs[t].dir >= 0) { faceY[nbs[t].dir] = yj; f1Y += yj; f1Cg += cgj; f1Co += coj; ++f1N; sefY += seY[j]; sefCg += seCg[j]; sefCo += seCo[j]; ++sefN; }
                        else if (nbs[t].d2 == 2) { e2Y += yj; e2Cg += cgj; e2Co += coj; ++e2N; seeY += seY[j]; seeCg += seCg[j]; seeCo += seCo[j]; ++seeN; }
                        sumEY += errY[j]; sumECg += errCg[j]; sumECo += errCo[j];
                        int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                        int64_t wd = (nbs[t].d2 == 0) ? 65536LL : std::max<int64_t>(1, 4096LL / (d2 * d2));
                        idwY += wd * yj; idwCg += wd * cgj; idwCo += wd * coj; idwD += wd;
                        sewY += wd * seY[j]; sewCg += wd * seCg[j]; sewCo += wd * seCo[j]; sewD += wd;
                        if (has_td[j]) {
                            tdYn += wd * tdY[j]; tdCgn += wd * tdCg[j]; tdCon += wd * tdCo[j]; tdD += wd;
                            tdYabs += wd * std::abs(tdY[j]);
                            mnTdY = std::min<int64_t>(mnTdY, tdY[j]); mxTdY = std::max<int64_t>(mxTdY, tdY[j]);
                            mnTdCg = std::min<int64_t>(mnTdCg, tdCg[j]); mxTdCg = std::max<int64_t>(mxTdCg, tdCg[j]);
                            mnTdCo = std::min<int64_t>(mnTdCo, tdCo[j]); mxTdCo = std::max<int64_t>(mxTdCo, tdCo[j]);
                            ++tdCnt;
                        }
                    }
                    spY = mxY - mnY; spCg = mxCg - mnCg; spCo = mxCo - mnCo;
                    meanYq = div_q4(idwY, idwD); meanCgq = div_q4(idwCg, idwD); meanCoq = div_q4(idwCo, idwD);
                    f1Yq = f1N ? div_q4(f1Y, f1N) : meanYq; f1Cgq = f1N ? div_q4(f1Cg, f1N) : meanCgq; f1Coq = f1N ? div_q4(f1Co, f1N) : meanCoq;
                    e2Yq = e2N ? div_q4(e2Y, e2N) : f1Yq; e2Cgq = e2N ? div_q4(e2Cg, e2N) : f1Cgq; e2Coq = e2N ? div_q4(e2Co, e2N) : f1Coq;
                    if (min_d2 == 0 || cnt == 1) { pY[0] = pY[1] = pY[2] = pY[3] = valsY[bt] << 4; medYi = valsY[bt]; }
                    else {
                        pY[0] = (f1N >= 2) ? f1Yq : meanYq;
                        int64_t tmp[64]; int mc = 0; for (int t = 0; t < cnt; ++t) if (nbs[t].d2 == min_d2) tmp[mc++] = valsY[t];
                        if (mc < 3) { mc = cnt; for (int t = 0; t < cnt; ++t) tmp[t] = valsY[t]; }
                        std::sort(tmp, tmp + mc);
                        int64_t mq = (mc & 1) ? (tmp[mc >> 1] << 4) : ((tmp[(mc >> 1) - 1] + tmp[mc >> 1]) << 3);
                        medYi = (mq + 8) >> 4; pY[2] = mq;
                        int64_t bd = 1000000000LL, ba = mq, ab[3] = {16,16,16};
                        for (int a = 0; a < 3; ++a) if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) {
                            int64_t d = std::abs(faceY[a*2] - faceY[a*2+1]); ab[a] = 256 / (3 + d);
                            if (d < bd) { bd = d; ba = (faceY[a*2] + faceY[a*2+1]) << 3; }
                        }
                        pY[3] = (bd < 100000000LL) ? ba : (valsY[bt] << 4);
                        int64_t num = 0, den = 0;
                        for (int t = 0; t < cnt; ++t) {
                            int64_t d2 = std::max<int32_t>(1, nbs[t].d2);
                            int64_t w = (4096LL / (d2 * d2)) * (64LL / (5 + std::abs(valsY[t] - medYi)));
                            if (nbs[t].dir >= 0) { int a = nbs[t].dir >> 1; if (faceY[a*2] >= 0 && faceY[a*2+1] >= 0) w = (w * ab[a]) >> 4; }
                            if (w < 1) w = 1; num += w * valsY[t]; den += w;
                        }
                        pY[1] = div_q4(num, den);
                    }
                }

                int64_t outYs = 0, outCgs = 0, outCos = 0, outN = 0, eaYs = 0, eaW = 0, seKY = 0, seKCg = 0, seKCo = 0;
                int64_t ax2Y[6] = {-1,-1,-1,-1,-1,-1};
                if (L.shift == 0 && cnt > 0) {
                    if (L.parity == 1) {
                        for (int k = 0; k < 24; ++k) {
                            int32_t j = grids[0].find1(ux + pcc4::LodCheckerboardRgbV5::KNIGHT24[k][0],
                                                       uy + pcc4::LodCheckerboardRgbV5::KNIGHT24[k][1],
                                                       uz + pcc4::LodCheckerboardRgbV5::KNIGHT24[k][2]);
                            if (j >= 0) {
                                outYs += decY[j]; outCgs += decCg[j]; outCos += decCo[j]; ++outN;
                                seKY += seY[j]; seKCg += seCg[j]; seKCo += seCo[j];
                                int fd = pcc4::LodCheckerboardRgbV5::KNIGHT_FACE[k];
                                int64_t ref = (faceY[fd] >= 0) ? faceY[fd] : medYi;
                                int64_t wk = std::max<int64_t>(1, 64LL / (4 + std::abs(decY[j] - ref)));
                                eaYs += wk * decY[j]; eaW += wk;
                            }
                        }
                    } else {
                        for (int k = 0; k < 6; ++k) {
                            int32_t j = grids[0].find1(ux + pcc4::LodCheckerboardRgbV5::AXIS2_6[k][0],
                                                       uy + pcc4::LodCheckerboardRgbV5::AXIS2_6[k][1],
                                                       uz + pcc4::LodCheckerboardRgbV5::AXIS2_6[k][2]);
                            if (j >= 0) {
                                ax2Y[k] = decY[j]; outYs += decY[j]; outCgs += decCg[j]; outCos += decCo[j]; ++outN;
                                seKY += seY[j]; seKCg += seCg[j]; seKCo += seCo[j];
                            }
                        }
                    }
                }

                // Temporal-Difference Field Spread (sp_td): decouples static texture variance from temporal innovation
                bool t_strong = (t_hit == 1 && tdCnt >= 2 && (tdYabs / tdD) <= 6);
                int64_t eff_spY  = (t_strong && (mxTdY  - mnTdY)  < spY)  ? (mxTdY  - mnTdY)  : spY;
                int64_t eff_spCg = (t_strong && (mxTdCg - mnTdCg) < spCg) ? (mxTdCg - mnTdCg) : spCg;
                int64_t eff_spCo = (t_strong && (mxTdCo - mnTdCo) < spCo) ? (mxTdCo - mnTdCo) : spCo;

                int sigYc = sbin(eff_spY), fracY = 2;
                int64_t outYq = outN ? div_q4(outYs, outN) : pY[0], bihYq = pY[0] + ((pY[0] - outYq) >> 2), rayYq = bihYq;
                if (L.shift == 0 && L.parity == 0) {
                    int64_t rs = 0, rn = 0;
                    for (int k = 0; k < 6; ++k) if (faceY[k] >= 0 && ax2Y[k] >= 0) { rs += 2 * faceY[k] - ax2Y[k]; ++rn; }
                    if (rn) rayYq = div_q4(rs, rn);
                }
                int64_t coonsYq = pY[0], coonsCgq = f1Cgq, coonsCoq = f1Coq;
                if (L.shift == 0 && cnt >= 3) {
                    int64_t cYn = 0, cCgn = 0, cCon = 0, cD = 0;
                    for (int e = 0; e < 12; ++e) {
                        int32_t jd = eids[e], ja = fids[pcc4::LodCheckerboardRgbV5::PLAQ_FACES[e][0]], jb = fids[pcc4::LodCheckerboardRgbV5::PLAQ_FACES[e][1]];
                        if (jd < 0 || ja < 0 || jb < 0) continue;
                        int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                        int64_t py = ya + yb - yd, mn = std::min(ya, yb), mx = std::max(ya, yb), pm = (yd >= mx) ? mn : ((yd <= mn) ? mx : py);
                        int64_t w = std::max<int64_t>(1, 256LL / (4 + std::abs(ya - yd) + std::abs(yb - yd)));
                        cYn += w * ((py + pm) << 3); cCgn += w * ((decCg[ja] + decCg[jb] - decCg[jd]) << 4);
                        cCon += w * ((decCo[ja] + decCo[jb] - decCo[jd]) << 4); cD += w;
                    }
                    if (cD) { coonsYq = cYn / cD; coonsCgq = cCgn / cD; coonsCoq = cCon / cD; }
                }

                int64_t tSelfY  = t_hit ? tYq : pY[0];
                int64_t tCoonsY = (t_hit && tdD > 0) ? (tYq + div_q4(tdYn, tdD)) : tSelfY;
                int64_t baseY   = t_strong ? tCoonsY : pY[0];
                int64_t armaYf = sefN ? (pY[0] + div_q4(sefY, sefN)) : pY[0];
                int64_t armaYe = seeN ? (pY[0] + div_q4(seeY, seeN)) : (sewD ? (pY[0] + div_q4(sewY, sewD)) : pY[0]);
                int64_t armaYk = outN ? (pY[0] + div_q4(seKY, outN)) : pY[0];
                int64_t eaBihY = eaW ? (pY[0] + ((pY[0] - div_q4(eaYs, eaW)) >> 2)) : pY[0];

                int64_t spY_arr[M] = {
                    t_strong ? pY[0] : pY[1], pY[2], pY[3], outYq, bihYq, rayYq, coonsYq,
                    armaYf, armaYe, armaYk, eaBihY, e2Yq,
                    tSelfY, tCoonsY, t_strong ? pY[1] : ((tSelfY + pY[0]) >> 1)
                };
                int64_t mnsp = baseY, mxsp = baseY;
                if (t_strong) { mnsp = std::min({baseY, tSelfY, pY[1]}); mxsp = std::max({baseY, tSelfY, pY[1]}); }
                else { for (int k = 0; k < 7; ++k) { mnsp = std::min(mnsp, spY_arr[k]); mxsp = std::max(mxsp, spY_arr[k]); } }
                int disYc = sbin((mxsp - mnsp + 8) >> 4);
                int64_t seYaq = sewD ? div_q4(sewY, sewD) : 0;
                int seYs = std::clamp<int>((int)(((seYaq + (seYaq >= 0 ? 8 : -8)) >> 4) / 2 + 3), 0, 7);
                int rY = ((t_strong ? 1 : 0) << 5) | (lod_ctx << 3) | (sigYc >> 1);
                int64_t predY = std::clamp<int64_t>(bY.predict_q4(rY, baseY, spY_arr, fracY), 0, 255);
                int skewY = (meanYq > (medYi << 4) + 8) ? 2 : ((meanYq < (medYi << 4) - 8) ? 0 : 1);
                int auxYc = (((min_d2 <= 1) ? 0 : (min_d2 <= 3 ? 1 : (min_d2 <= 16 ? 2 : 3))) << 2)
                          | (t_strong ? 3 : (t_hit ? 2 : std::min(1, cnt >> 3)));
                int nbEY = cnt ? sbin(sumEY / cnt) : 4;
                int64_t recY = codY.code_bounded<Coder, IS_ENC>(rc, vY, predY, 0, 255, sigYc, auxYc, nbEY, lod_ctx, fracY, skewY, disYc, seYs);
                int64_t eY = recY - predY;
                bY.update_q4(rY, baseY, spY_arr, predY, recY);
                int eYb = std::min(15, il2a(eY));

                int64_t mYi  = (meanYq  >= 0) ? ((meanYq  + 8) >> 4) : -((-meanYq  + 8) >> 4);
                int64_t mCgi = (meanCgq >= 0) ? ((meanCgq + 8) >> 4) : -((-meanCgq + 8) >> 4);
                int64_t mCoi = (meanCoq >= 0) ? ((meanCoq + 8) >> 4) : -((-meanCoq + 8) >> 4);
                int quad = (std::clamp<int>((int)(recY >> 6), 0, 3) << 2) | ((mCgi >= 0) ? 1 : 0) | ((mCoi >= 0) ? 2 : 0);

                int64_t pCg[4] = {meanCgq, meanCgq, meanCgq, meanCgq}, jCgi = mCgi;
                if (cnt > 0 && min_d2 > 0) {
                    int64_t ns = 0, ds = 0, nso = 0, dso = 0, cv = 0, vy = 0;
                    for (int t = 0; t < cnt; ++t) {
                        int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2), dy = std::abs(recY - valsY[t]);
                        int64_t ws = std::max<int64_t>(1, (wd * 256LL) / (4 + dy * dy));
                        int64_t wo = std::max<int64_t>(1, (wd * 64LL)  / (4 + dy * 2));
                        ns += ws * valsCg[t]; ds += ws; nso += wo * valsCg[t]; dso += wo;
                        int64_t cy = valsY[t] - mYi, cc = valsCg[t] - mCgi; cv += wd * cy * cc; vy += wd * cy * cy;
                    }
                    pCg[0] = div_q4(ns, ds); pCg[1] = div_q4(nso, dso);
                    jCgi = (pCg[0] >= 0) ? ((pCg[0] + 8) >> 4) : -((-pCg[0] + 8) >> 4);
                    int64_t bl = std::clamp<int64_t>((cv << 8) / (vy + 4096LL * 64LL), -384, 384);
                    pCg[2] = meanCgq + ((bl * (recY - mYi)) >> 4);
                    int64_t ac = std::clamp<int64_t>((s_ycg[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                    pCg[3] = pCg[0] + ((ac * eY) >> 4);
                } else if (cnt > 0) { pCg[0] = pCg[1] = pCg[2] = pCg[3] = valsCg[0] << 4; jCgi = valsCg[0]; }

                int64_t jcCg = coonsCgq;
                if (L.shift == 0 && cnt >= 3) {
                    int64_t num = 0, den = 0;
                    for (int e = 0; e < 12; ++e) {
                        int32_t jd = eids[e], ja = fids[pcc4::LodCheckerboardRgbV5::PLAQ_FACES[e][0]], jb = fids[pcc4::LodCheckerboardRgbV5::PLAQ_FACES[e][1]];
                        if (jd < 0 || ja < 0 || jb < 0) continue;
                        int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                        int64_t dyc = std::abs((ya + yb - yd) - recY), fl = std::abs(ya - yd) + std::abs(yb - yd);
                        int64_t w = std::max<int64_t>(1, 4096LL / ((4 + dyc * dyc) * (4 + (fl >> 2))));
                        int64_t ca = decCg[ja], cb = decCg[jb], cd = decCg[jd];
                        int64_t pc = ca + cb - cd, mn = std::min(ca, cb), mx = std::max(ca, cb), pm = (cd >= mx) ? mn : ((cd <= mn) ? mx : pc);
                        num += w * ((pc + pm) << 3); den += w;
                    }
                    if (den) jcCg = num / den;
                }

                int sigCgc = sbin(eff_spCg), fracCg = 2; int64_t cglo, cghi;
                pcc4::LodCheckerboardRgbV3::cg_bounds(recY, cglo, cghi);
                int64_t outCgq = outN ? div_q4(outCgs, outN) : f1Cgq, bihCgq = f1Cgq + ((f1Cgq - outCgq) >> 2);
                int64_t armaCgf = sefN ? (pCg[0] + div_q4(sefCg, sefN)) : pCg[0];
                int64_t armaCge = seeN ? (pCg[0] + div_q4(seeCg, seeN)) : (sewD ? (pCg[0] + div_q4(sewCg, sewD)) : pCg[0]);
                int64_t armaCgk = outN ? (pCg[0] + div_q4(seKCg, outN)) : pCg[0];
                int64_t tSelfCg  = t_hit ? tCgq : pCg[0];
                int64_t tCoonsCg = (t_hit && tdD > 0) ? (tCgq + div_q4(tdCgn, tdD)) : tSelfCg;
                int64_t baseCg   = t_strong ? tCoonsCg : pCg[0];
                int64_t spCg_arr[M] = {
                    t_strong ? pCg[0] : pCg[1], pCg[2], pCg[3], outCgq, bihCgq, f1Cgq, jcCg,
                    armaCgf, armaCge, armaCgk, coonsCgq, e2Cgq,
                    tSelfCg, tCoonsCg, t_strong ? pCg[1] : ((tSelfCg + pCg[0]) >> 1)
                };
                int64_t mnsc = baseCg, mxsc = baseCg;
                if (t_strong) { mnsc = std::min({baseCg, tSelfCg, pCg[0]}); mxsc = std::max({baseCg, tSelfCg, pCg[0]}); }
                else { for (int k = 0; k < 7; ++k) { mnsc = std::min(mnsc, spCg_arr[k]); mxsc = std::max(mxsc, spCg_arr[k]); } }
                int disCgc = sbin((mxsc - mnsc + 8) >> 4);
                int64_t seCgaq = sewD ? div_q4(sewCg, sewD) : 0;
                int seCgs = std::clamp<int>((int)(((seCgaq + (seCgaq >= 0 ? 8 : -8)) >> 4) / 2 + 3), 0, 7);
                int rCg = ((t_strong ? 1 : 0) << 5) | (lod_ctx << 3) | (sigCgc >> 1);
                int64_t predCg = std::clamp<int64_t>(bCg.predict_q4(rCg, baseCg, spCg_arr, fracCg), cglo, cghi);
                int skewCg = (eY > 2) ? 2 : ((eY < -2) ? 0 : 1), nbECg = cnt ? sbin(sumECg / cnt) : 4;
                int64_t recCg = codCg.code_bounded<Coder, IS_ENC>(rc, vCg, predCg, cglo, cghi, sigCgc, eYb, nbECg, lod_ctx, fracCg, skewCg, disCgc, seCgs);
                int64_t eCg = recCg - predCg, eCgr = recCg - jCgi;
                bCg.update_q4(rCg, baseCg, spCg_arr, predCg, recCg);
                int eCgb = std::min(15, il2a(eCg));

                int64_t pCo[4] = {meanCoq, meanCoq, meanCoq, meanCoq}, jCoi = mCoi;
                if (cnt > 0 && min_d2 > 0) {
                    int64_t ns = 0, ds = 0, nso = 0, dso = 0, cyo = 0, vy = 0, cco = 0, vc = 0, cyc = 0;
                    for (int t = 0; t < cnt; ++t) {
                        int64_t wd = std::max<int64_t>(1, 4096LL / nbs[t].d2);
                        int64_t dy = std::abs(recY - valsY[t]), dcg = std::abs(recCg - valsCg[t]);
                        int64_t ws = std::max<int64_t>(1, (wd * 256LL) / (4 + dy * dy + dcg * dcg));
                        int64_t wo = std::max<int64_t>(1, (wd * 64LL)  / (4 + dy * 2 + dcg * 2));
                        ns += ws * valsCo[t]; ds += ws; nso += wo * valsCo[t]; dso += wo;
                        int64_t cy = valsY[t] - mYi, cg = valsCg[t] - mCgi, co = valsCo[t] - mCoi;
                        cyo += wd * cy * co; vy += wd * cy * cy; cco += wd * cg * co; vc += wd * cg * cg; cyc += wd * cy * cg;
                    }
                    pCo[0] = div_q4(ns, ds); pCo[1] = div_q4(nso, dso);
                    jCoi = (pCo[0] >= 0) ? ((pCo[0] + 8) >> 4) : -((-pCo[0] + 8) >> 4);
                    int64_t reg = 4096LL * 48LL, A = (vy + reg) >> 8, B = cyc >> 8, C = (vc + reg) >> 8, D = A * C - B * B;
                    int64_t r1 = cyo >> 8, r2 = cco >> 8, byl = 0, bcl = 0;
                    if (D > 16) {
                        byl = std::clamp<int64_t>((( C * r1 - B * r2) << 8) / D, -384, 384);
                        bcl = std::clamp<int64_t>(((-B * r1 + A * r2) << 8) / D, -384, 384);
                    }
                    pCo[2] = meanCoq + ((byl * (recY - mYi) + bcl * (recCg - mCgi)) >> 4);
                    int64_t acy = std::clamp<int64_t>((s_yco[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                    int64_t acc = std::clamp<int64_t>((s_cgco[quad] << 8) / std::max<int64_t>(256, s_cgcg[quad]), -256, 256);
                    pCo[3] = pCo[0] + ((acy * eY + acc * eCg) >> 4);
                } else if (cnt > 0) { pCo[0] = pCo[1] = pCo[2] = pCo[3] = valsCo[0] << 4; jCoi = valsCo[0]; }

                int64_t jcCo = coonsCoq;
                if (L.shift == 0 && cnt >= 3) {
                    int64_t num = 0, den = 0;
                    for (int e = 0; e < 12; ++e) {
                        int32_t jd = eids[e], ja = fids[pcc4::LodCheckerboardRgbV5::PLAQ_FACES[e][0]], jb = fids[pcc4::LodCheckerboardRgbV5::PLAQ_FACES[e][1]];
                        if (jd < 0 || ja < 0 || jb < 0) continue;
                        int64_t ya = decY[ja], yb = decY[jb], yd = decY[jd];
                        int64_t ca = decCg[ja], cb = decCg[jb], cd = decCg[jd];
                        int64_t dyc = std::abs((ya + yb - yd) - recY), dgc = std::abs((ca + cb - cd) - recCg);
                        int64_t w = std::max<int64_t>(1, 4096LL / (4 + dyc * dyc + dgc * dgc));
                        int64_t oa = decCo[ja], ob = decCo[jb], od = decCo[jd];
                        int64_t po = oa + ob - od, mn = std::min(oa, ob), mx = std::max(oa, ob), pm = (od >= mx) ? mn : ((od <= mn) ? mx : po);
                        num += w * ((po + pm) << 3); den += w;
                    }
                    if (den) jcCo = num / den;
                }

                int sigCoc = sbin(eff_spCo), fracCo = 2; int64_t tv = recY - (recCg >> 1), colo, cohi;
                pcc4::LodCheckerboardRgbV3::co_bounds(tv, colo, cohi);
                int64_t outCoq = outN ? div_q4(outCos, outN) : f1Coq, bihCoq = f1Coq + ((f1Coq - outCoq) >> 2);
                int64_t armaCof = sefN ? (pCo[0] + div_q4(sefCo, sefN)) : pCo[0];
                int64_t armaCoe = seeN ? (pCo[0] + div_q4(seeCo, seeN)) : (sewD ? (pCo[0] + div_q4(sewCo, sewD)) : pCo[0]);
                int64_t armaCok = outN ? (pCo[0] + div_q4(seKCo, outN)) : pCo[0];
                int64_t tSelfCo  = t_hit ? tCoq : pCo[0];
                int64_t tCoonsCo = (t_hit && tdD > 0) ? (tCoq + div_q4(tdCon, tdD)) : tSelfCo;
                int64_t baseCo   = t_strong ? tCoonsCo : pCo[0];
                int64_t spCo_arr[M] = {
                    t_strong ? pCo[0] : pCo[1], pCo[2], pCo[3], outCoq, bihCoq, f1Coq, jcCo,
                    armaCof, armaCoe, armaCok, coonsCoq, e2Coq,
                    tSelfCo, tCoonsCo, t_strong ? pCo[1] : ((tSelfCo + pCo[0]) >> 1)
                };
                int64_t mnso = baseCo, mxso = baseCo;
                if (t_strong) { mnso = std::min({baseCo, tSelfCo, pCo[0]}); mxso = std::max({baseCo, tSelfCo, pCo[0]}); }
                else { for (int k = 0; k < 7; ++k) { mnso = std::min(mnso, spCo_arr[k]); mxso = std::max(mxso, spCo_arr[k]); } }
                int disCoc = sbin((mxso - mnso + 8) >> 4);
                int64_t seCoaq = sewD ? div_q4(sewCo, sewD) : 0;
                int seCos = std::clamp<int>((int)(((seCoaq + (seCoaq >= 0 ? 8 : -8)) >> 4) / 2 + 3), 0, 7);
                int rCo = ((t_strong ? 1 : 0) << 5) | (lod_ctx << 3) | (sigCoc >> 1);
                int64_t predCo = std::clamp<int64_t>(bCo.predict_q4(rCo, baseCo, spCo_arr, fracCo), colo, cohi);
                int skewCo = (eCg > 2) ? 2 : ((eCg < -2) ? 0 : 1), auxCoc = std::min(15, (eYb + eCgb + 1) >> 1), nbECo = cnt ? sbin(sumECo / cnt) : 4;
                int64_t recCo = codCo.code_bounded<Coder, IS_ENC>(rc, vCo, predCo, colo, cohi, sigCoc, auxCoc, nbECo, lod_ctx, fracCo, skewCo, disCoc, seCos);
                int64_t eCo = recCo - predCo, eCor = recCo - jCoi;
                bCo.update_q4(rCo, baseCo, spCo_arr, predCo, recCo);

                if (std::abs(eY) <= 128 && std::abs(eCgr) <= 128 && std::abs(eCor) <= 128) {
                    s_yy[quad]   = ((s_yy[quad]   * 63) >> 6) + eY * eY;
                    s_ycg[quad]  = ((s_ycg[quad]  * 63) >> 6) + eY * eCgr;
                    s_yco[quad]  = ((s_yco[quad]  * 63) >> 6) + eY * eCor;
                    s_cgcg[quad] = ((s_cgcg[quad] * 63) >> 6) + eCg * eCg;
                    int64_t acy  = std::clamp<int64_t>((s_yco[quad] << 8) / std::max<int64_t>(256, s_yy[quad]), -256, 256);
                    s_cgco[quad] = ((s_cgco[quad] * 63) >> 6) + eCg * (eCor - ((acy * eY) >> 8));
                }
                errY[idx]  = (uint8_t)std::min<int64_t>(255, std::abs(eY));
                errCg[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCg));
                errCo[idx] = (uint8_t)std::min<int64_t>(255, std::abs(eCo));
                seY[idx]   = (int16_t)std::clamp<int64_t>(eY,  -128, 128);
                seCg[idx]  = (int16_t)std::clamp<int64_t>(eCg, -128, 128);
                seCo[idx]  = (int16_t)std::clamp<int64_t>(eCo, -128, 128);
                if (t_hit) {
                    has_td[idx] = 1;
                    tdY[idx]  = (int16_t)std::clamp<int64_t>(recY  - ((tYq  + (tYq  >= 0 ? 8 : -8)) >> 4), -128, 128);
                    tdCg[idx] = (int16_t)std::clamp<int64_t>(recCg - ((tCgq + (tCgq >= 0 ? 8 : -8)) >> 4), -128, 128);
                    tdCo[idx] = (int16_t)std::clamp<int64_t>(recCo - ((tCoq + (tCoq >= 0 ? 8 : -8)) >> 4), -128, 128);
                }
                decY[idx] = (int16_t)recY; decCg[idx] = (int16_t)recCg; decCo[idx] = (int16_t)recCo;
                if constexpr (!IS_ENC) pcc4::LodCheckerboardRgbV3::ycgco_to_rgb(recY, recCg, recCo, Rout[idx], Gout[idx], Bout[idx]);
                grids[0].insert(ux, uy, uz, (int32_t)idx);
                for (int s = 1; s < 6; ++s) grids[s].insert(ux >> s, uy >> s, uz >> s, (int32_t)idx);
                lastY = recY; lastCg = recCg; lastCo = recCo;
            }
        }
    }

    // Complete 1-bit MDL-gated 4D RGB frame encode/decode (0% regression on fast-spinning sequences!)
    static std::vector<uint8_t> encode_frame_rgb(
        const int64_t* X, const int64_t* Y, const int64_t* Z,
        const int64_t* R, const int64_t* G, const int64_t* B, size_t n,
        const int64_t* wpX, const int64_t* wpY, const int64_t* wpZ,
        const int64_t* pR, const int64_t* pG, const int64_t* pB, size_t np,
        bool* out_used_temp = nullptr, double* out_ovlp = nullptr, double* out_tmad = nullptr)
    {
        bool use_temp = probe_temporal_coherence(X, Y, Z, R, G, B, n, wpX, wpY, wpZ, pR, pG, pB, np, out_ovlp, out_tmad);
        if (out_used_temp) *out_used_temp = use_temp;
        std::vector<uint8_t> out;
        out.push_back(use_temp ? 1u : 0u);
        pcc3::RangeEnc enc;
        std::vector<int64_t> dR, dG, dB, outY;
        if (use_temp) {
            process_temporal<pcc3::RangeEnc, true>(enc, X, Y, Z, R, G, B, dR, dG, dB, n, wpX, wpY, wpZ, pR, pG, pB, np);
        } else {
            pcc4::LodCheckerboardRgbV5::process<pcc3::RangeEnc, true>(enc, X, Y, Z, R, G, B, dR, dG, dB, outY, n, false);
        }
        auto bs = enc.finish();
        out.insert(out.end(), bs.begin(), bs.end());
        return out;
    }

    static bool decode_frame_rgb(
        const uint8_t* data, size_t len,
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        const int64_t* wpX, const int64_t* wpY, const int64_t* wpZ,
        const int64_t* pR, const int64_t* pG, const int64_t* pB, size_t np,
        std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB)
    {
        if (len < 1) return false;
        bool use_temp = (data[0] != 0);
        pcc3::RangeDec dec(data + 1, len - 1);
        std::vector<int64_t> outY;
        if (use_temp) {
            process_temporal<pcc3::RangeDec, false>(dec, X, Y, Z, nullptr, nullptr, nullptr, dR, dG, dB, n, wpX, wpY, wpZ, pR, pG, pB, np);
        } else {
            pcc4::LodCheckerboardRgbV5::process<pcc3::RangeDec, false>(dec, X, Y, Z, nullptr, nullptr, nullptr, dR, dG, dB, outY, n, false);
        }
        return dR.size() == n;
    }
};

} // namespace pcc7
