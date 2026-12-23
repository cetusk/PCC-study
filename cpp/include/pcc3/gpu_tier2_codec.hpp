// PCC3 Tier 2 (v2) — Data-Parallel Physical-DAG Prediction + 128-Lane Warp-Interleaved rANS
// Shared __host__ __device__ core: guarantees 100% SHA-256 bit-identical bitstreams
// between CPU reference and CUDA GPU execution!
// Upgrades in v2:
//   - 11-bit rANS (RANS_M = 2048): 2x smaller LUTs -> 4 contexts/axis in 24 KB shared mem!
//   - Cross-axis conditioning: |ex| -> Y ctx, (|ex|+|ey|)/2 -> Z ctx
//   - Register-only Y|X scanline tangent + 8-pt register sliding-window 2D-NN for Z
//   - Block-relative t=0 anchor (eliminates cold 64-bit absolute coordinate penalty)
//   - Causal pulse-step gps_time predictor (ret_num > 1 ? prev : prev + last_nz_dt)
//   - Fixed O(log log x) Newton isqrt_u64 (1200x faster on KITTI origin-LiDAR!)
#pragma once
#include "gpu_rans.hpp"
#include <cstdint>
#include <cstring>

namespace pcc3_gpu {

static constexpr uint32_t T2_LANES          = 128;  // 4 warps per GPU block
static constexpr uint32_t T2_LANE_PTS       = 256;  // contiguous scan-order points per lane (geom/col)
static constexpr uint32_t T2_BLOCK_PTS      = T2_LANES * T2_LANE_PTS;      // 32,768 pts / block
static constexpr uint32_t T2_BYTE_LANE_PTS  = 1024; // 4x longer lanes for byte/octree -> 0.047 bpp floor!
static constexpr uint32_t T2_BYTE_BLOCK_PTS = T2_LANES * T2_BYTE_LANE_PTS; // 131,072 pts / block

// Exact signed 128-bit (a * b) >> sh (for 1 <= sh <= 63), identical on CPU & CUDA!
PCC3_HD PCC3_FORCEINLINE int64_t mul_shr_s64(int64_t a, int64_t b, int sh) {
#ifdef __CUDA_ARCH__
    uint64_t lo = (uint64_t)a * (uint64_t)b;
    int64_t  hi = __mul64hi(a, b);
    return (int64_t)((((uint64_t)hi) << (64 - sh)) | (lo >> sh));
#else
    return (int64_t)(((__int128)a * (__int128)b) >> sh);
#endif
}

// Exact O(1) Newton integer sqrt of uint64_t (starts >= sqrt(x), converges in <= 6 steps!)
PCC3_HD PCC3_FORCEINLINE uint64_t isqrt_u64(uint64_t x) {
    if (x == 0) return 0;
    int bits = 64 - clz64_u(x);
    int sh = (bits + 1) >> 1; // 1..32
    uint64_t r = (sh >= 32) ? 0xFFFFFFFFull : (1ull << sh);
    while (true) {
        uint64_t nr = (r + x / r) >> 1;
        if (nr >= r) return r;
        r = nr;
    }
}

PCC3_HD PCC3_FORCEINLINE int64_t med3_s64(int64_t a, int64_t b, int64_t c) {
    if (a > b) { int64_t t = a; a = b; b = t; }
    if (b > c) { b = c; if (a > b) b = a; }
    return b;
}

PCC3_HD PCC3_FORCEINLINE int64_t clamp_s64(int64_t v, int64_t lo, int64_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct T2GeomAux {
    const uint8_t* ret_num  = nullptr;
    const uint8_t* num_ret  = nullptr;
    const int64_t* gps_time = nullptr;
    uint8_t        is_orig  = 0;
};

// ============================================================================
// Per-lane causal state for Tier 2 (v2) Physical-DAG Geometry Predictor
// Pure registers (~450 bytes), ZERO global hash lookups!
// Includes:
//   - Multi-return RCCD ray coupling (Z -> X, Y)
//   - Cross-axis Y|X scanline tangent expert + 8-pt register window 2D-NN for Z
//   - Origin-LiDAR polar rotation + cone slope expert
// ============================================================================
struct T2GeomLaneState {
    static constexpr int W = 8;
    int64_t wx[W] = {}, wy[W] = {}, wz[W] = {};
    int w_len = 0, w_head = 0;

    int64_t px = 0, py = 0, pz = 0;
    int64_t dx_h[3] = {0, 0, 0}, dy_h[3] = {0, 0, 0}, dz_h[3] = {0, 0, 0};
    int64_t prev_dx_nz = 0, prev_dy_nz = 0;
    uint32_t prim_cnt = 0;

    // Bit-cost EMAs:
    // X: 0=prev, 1=prev+d_last, 2=prev+med3, 3=prev+(d_last>>1), [4=polar if is_orig]
    // Y: 0=prev, 1=prev+d_last, 2=prev+med3, 3=prev+(d_last>>1), 4=Y|X_tangent, [5=polar if is_orig]
    // Z: 0=prev, 1=prev+d_last, 2=prev+med3, 3=prev+(d_last>>1), 4=win_2d_nn,   [5=cone if is_orig]
    int32_t ema_x[5] = {1050, 980, 950, 1020, 1020};
    int32_t ema_y[6] = {1050, 980, 950, 1020, 1020, 1020};
    int32_t ema_z[6] = {1050, 980, 950, 1020, 1020, 1020};

    // Multi-return causal ray tracker (RCCD!)
    int64_t ray_ux_q16 = 0, ray_uy_q16 = 0;
    int64_t cont_dz_ema = 0;
    uint8_t has_ray = 0;

    // Origin-LiDAR register polar tracker
    int64_t cos_dp = (1ll << 20), sin_dp = 0;
    int64_t prev_rho = 0;
    int64_t cone_sl_q16 = 0;
    uint8_t has_cone = 0;

    int64_t prev_ex = 0, prev_ey = 0, prev_ez = 0;
    int64_t last_x = 0, last_y = 0, last_z = 0;

    PCC3_HD PCC3_FORCEINLINE static int best_exp(const int32_t* ema, int nexp) {
        int b = 0;
        for (int e = 1; e < nexp; ++e) if (ema[e] < ema[b]) b = e;
        return b;
    }

    PCC3_HD PCC3_FORCEINLINE void push_win(int64_t x, int64_t y, int64_t z) {
        wx[w_head] = x; wy[w_head] = y; wz[w_head] = z;
        w_head = (w_head + 1) & (W - 1);
        if (w_len < W) ++w_len;
    }

    PCC3_HD PCC3_FORCEINLINE bool check_cont(size_t gi, size_t local_t, const T2GeomAux& aux) const {
        if (local_t == 0 || !aux.ret_num || !aux.num_ret) return false;
        if (aux.ret_num[gi] <= 1) return false;
        if (aux.gps_time && aux.gps_time[gi] != aux.gps_time[gi - 1]) return false;
        return true;
    }

    // Step 1 of primary point: predict X
    PCC3_HD PCC3_FORCEINLINE int64_t predict_x(uint8_t is_orig, int64_t (&cx)[5]) const {
        int64_t dxl = prim_cnt ? dx_h[(prim_cnt - 1u) % 3u] : 0;
        int64_t mx  = (prim_cnt >= 3u) ? med3_s64(dx_h[0], dx_h[1], dx_h[2]) : dxl;
        cx[0] = px; cx[1] = px + dxl; cx[2] = px + mx; cx[3] = px + (dxl >> 1);
        cx[4] = is_orig ? (mul_shr_s64(px, cos_dp, 20) - mul_shr_s64(py, sin_dp, 20)) : px;
        return cx[best_exp(ema_x, is_orig ? 5 : 4)];
    }

    // Step 2 of primary point (GIVEN decoded X!): predict Y with causal Y|X tangent!
    PCC3_HD PCC3_FORCEINLINE int64_t predict_y(uint8_t is_orig, int64_t x, int64_t (&cy)[6]) const {
        int64_t dyl = prim_cnt ? dy_h[(prim_cnt - 1u) % 3u] : 0;
        int64_t my  = (prim_cnt >= 3u) ? med3_s64(dy_h[0], dy_h[1], dy_h[2]) : dyl;
        cy[0] = py; cy[1] = py + dyl; cy[2] = py + my; cy[3] = py + (dyl >> 1);
        int64_t dx_cur = x - px;
        if (abs_i64(prev_dx_nz) > 4 && abs_i64(dx_cur) < (1ll << 28) && abs_i64(prev_dy_nz) < (1ll << 28)) {
            cy[4] = py + (dx_cur * prev_dy_nz) / prev_dx_nz;
        } else {
            cy[4] = py + my;
        }
        cy[5] = is_orig ? (mul_shr_s64(px, sin_dp, 20) + mul_shr_s64(py, cos_dp, 20)) : py;
        return cy[best_exp(ema_y, is_orig ? 6 : 5)];
    }

    // Step 3 of primary point (GIVEN decoded X and Y!): predict Z with 8-pt register 2D-NN!
    PCC3_HD PCC3_FORCEINLINE int64_t predict_z(uint8_t is_orig, int64_t x, int64_t y, int64_t (&cz)[6], int64_t& out_rho) const {
        int64_t dzl = prim_cnt ? dz_h[(prim_cnt - 1u) % 3u] : 0;
        int64_t mz  = (prim_cnt >= 3u) ? med3_s64(dz_h[0], dz_h[1], dz_h[2]) : dzl;
        cz[0] = pz; cz[1] = pz + dzl; cz[2] = pz + mz; cz[3] = pz + (dzl >> 1);

        // Register-only 8-point 2D nearest-neighbor Z prediction (zero global memory!)
        int64_t best_z_nn = pz;
        uint64_t best_d = ~0ull;
        for (int j = 0; j < w_len; ++j) {
            uint64_t dx = (uint64_t)abs_i64(wx[j] - x);
            uint64_t dy = (uint64_t)abs_i64(wy[j] - y);
            uint64_t d1 = dx + dy; // L1 distance avoids 128-bit overflow & is 1 cycle!
            if (d1 < best_d) { best_d = d1; best_z_nn = wz[j]; }
        }
        cz[4] = best_z_nn;

        out_rho = 0;
        if (is_orig) {
            int64_t ax = abs_i64(x), ay = abs_i64(y);
            int64_t mxy = (ax > ay) ? ax : ay;
            int sh = 0; while ((mxy >> sh) > (1ll << 30)) ++sh;
            int64_t sx = x >> sh, sy = y >> sh;
            out_rho = (int64_t)(isqrt_u64((uint64_t)(sx * sx) + (uint64_t)(sy * sy)) << sh);
            cz[5] = (has_cone && out_rho > 0) ? mul_shr_s64(cone_sl_q16, out_rho, 16) : pz;
        } else {
            cz[5] = pz;
        }
        return cz[best_exp(ema_z, is_orig ? 6 : 5)];
    }

    PCC3_HD PCC3_FORCEINLINE void update_primary(
        uint8_t is_orig, int64_t x, int64_t y, int64_t z, int64_t rho,
        const int64_t (&cx)[5], const int64_t (&cy)[6], const int64_t (&cz)[6],
        int64_t ex, int64_t ey, int64_t ez)
    {
        int nx = is_orig ? 5 : 4;
        int nyz = is_orig ? 6 : 5;
        for (int e = 0; e < nx;  ++e) ema_x[e] = (ema_x[e] * 7 + bit_cost_q8(x - cx[e])) >> 3;
        for (int e = 0; e < nyz; ++e) ema_y[e] = (ema_y[e] * 7 + bit_cost_q8(y - cy[e])) >> 3;
        for (int e = 0; e < nyz; ++e) ema_z[e] = (ema_z[e] * 7 + bit_cost_q8(z - cz[e])) >> 3;

        if (is_orig && rho > 500) {
            int64_t sl = (abs_i64(z) < (1ll << 45)) ? ((z << 16) / rho) : 0;
            if (!has_cone) { cone_sl_q16 = sl; has_cone = 1; }
            else if (abs_i64(sl - cone_sl_q16) < 4096) cone_sl_q16 = (cone_sl_q16 * 7 + sl) >> 3;
            else cone_sl_q16 = sl;

            int64_t ax = abs_i64(x), ay = abs_i64(y);
            int64_t mxy = (ax > ay) ? ax : ay;
            if (prev_rho > 500 && mxy < (1ll << 28) && abs_i64(px) < (1ll << 28) && abs_i64(py) < (1ll << 28)) {
                int64_t dot = px * x + py * y;
                int64_t crs = px * y - py * x;
                int64_t den = prev_rho * rho;
                if (dot > 0 && den > 0) {
                    int64_t cn = (dot < (1ll << 42)) ? ((dot << 20) / den) : (1ll << 20);
                    int64_t sn = (abs_i64(crs) < (1ll << 42)) ? ((crs << 20) / den) : 0;
                    if (cn > (1ll << 19) && abs_i64(sn) < (1ll << 16)) {
                        cos_dp = (cos_dp * 7 + cn) >> 3;
                        sin_dp = (sin_dp * 7 + sn) >> 3;
                    }
                }
            }
            prev_rho = rho;
        }
        int64_t ddx = x - px, ddy = y - py, ddz = z - pz;
        dx_h[prim_cnt % 3u] = ddx;
        dy_h[prim_cnt % 3u] = ddy;
        dz_h[prim_cnt % 3u] = ddz;
        if (ddx != 0 && ddy != 0 && abs_i64(ddx) < 100000 && abs_i64(ddy) < 100000) {
            prev_dx_nz = ddx; prev_dy_nz = ddy;
        }
        px = x; py = y; pz = z;
        last_x = x; last_y = y; last_z = z;
        push_win(x, y, z);
        ++prim_cnt;
        prev_ex = ex; prev_ey = ey; prev_ez = ez;
    }

    PCC3_HD PCC3_FORCEINLINE void update_cont(int64_t x, int64_t y, int64_t z,
                                              int64_t ex, int64_t ey, int64_t ez) {
        int64_t rdx = x - last_x, rdy = y - last_y, rdz = z - last_z;
        if (abs_i64(rdz) >= 50 && abs_i64(rdx) < 200000 && abs_i64(rdy) < 200000) {
            int64_t nux = (rdx << 16) / rdz;
            int64_t nuy = (rdy << 16) / rdz;
            if (!has_ray) { ray_ux_q16 = nux; ray_uy_q16 = nuy; has_ray = 1; }
            else {
                ray_ux_q16 = (ray_ux_q16 * 3 + nux) >> 2;
                ray_uy_q16 = (ray_uy_q16 * 3 + nuy) >> 2;
            }
        }
        cont_dz_ema = (cont_dz_ema * 7 + rdz) >> 3;
        last_x = x; last_y = y; last_z = z;
        push_win(x, y, z);
        prev_ex = ex; prev_ey = ey; prev_ez = ez;
    }
};

// ============================================================================
// Tier 2 (v2) Geometry Lane Pass 1: 4 contexts/axis (12 tables total!)
// Packed byte = (sym & 63) | (ctx4 << 6) -> fits in 1 uint8_t (6 + 2 = 8 bits)!
// ============================================================================
PCC3_HD inline uint32_t t2_geom_lane_predict(
    const int64_t* X, const int64_t* Y, const int64_t* Z,
    size_t lane_beg, uint32_t lane_len,
    int64_t blk_x0, int64_t blk_y0, int64_t blk_z0,
    const T2GeomAux& aux,
    uint8_t* out_sym_ctx,  // 3 * lane_len bytes: (sym | (ctx4 << 6))
    uint8_t* out_is_cont,  // lane_len bytes
    uint32_t* raw_buf,
    uint32_t* local_hist)  // [3][4][64] = 768 uint32_t (optional)
{
    BitWriter32 bw;
    bw.init(raw_buf);
    T2GeomLaneState st;

    for (uint32_t t = 0; t < lane_len; ++t) {
        size_t gi = lane_beg + t;
        int64_t x = X[gi], y = Y[gi], z = Z[gi];

        if (t == 0) {
            int64_t ex = x - blk_x0, ey = y - blk_y0, ez = z - blk_z0;
            ResTok tx = encode_res_tok(ex);
            ResTok ty = encode_res_tok(ey);
            ResTok tz = encode_res_tok(ez);
            out_is_cont[0] = 0;
            out_sym_ctx[0] = (uint8_t)(tx.sym | (3u << 6));
            out_sym_ctx[1] = (uint8_t)(ty.sym | (3u << 6));
            out_sym_ctx[2] = (uint8_t)(tz.sym | (3u << 6));
            write_res_extra(bw, tx);
            write_res_extra(bw, ty);
            write_res_extra(bw, tz);
            if (local_hist) {
                local_hist[0 * 256 + 3 * 64 + tx.sym]++;
                local_hist[1 * 256 + 3 * 64 + ty.sym]++;
                local_hist[2 * 256 + 3 * 64 + tz.sym]++;
            }
            st.px = st.last_x = x;
            st.py = st.last_y = y;
            st.pz = st.last_z = z;
            st.push_win(x, y, z);
            st.prev_ex = ex; st.prev_ey = ey; st.prev_ez = ez;
            if (aux.is_orig) {
                int64_t ax = abs_i64(x), ay = abs_i64(y);
                int64_t mxy = (ax > ay) ? ax : ay;
                int sh = 0; while ((mxy >> sh) > (1ll << 30)) ++sh;
                int64_t sx = x >> sh, sy = y >> sh;
                st.prev_rho = (int64_t)(isqrt_u64((uint64_t)(sx * sx) + (uint64_t)(sy * sy)) << sh);
            }
            continue;
        }

        bool is_cont = st.check_cont(gi, t, aux);
        out_is_cont[t] = is_cont ? 1u : 0u;

        if (is_cont) {
            int64_t pred_z = st.last_z + st.cont_dz_ema;
            int64_t ez = z - pred_z;
            int64_t dz_ray = z - st.last_z;
            int64_t pred_x = st.last_x, pred_y = st.last_y;
            if (st.has_ray) {
                pred_x = st.last_x + mul_shr_s64(dz_ray, st.ray_ux_q16, 16);
                pred_y = st.last_y + mul_shr_s64(dz_ray, st.ray_uy_q16, 16);
            }
            int64_t ex = x - pred_x;
            int64_t ey = y - pred_y;

            uint32_t cz_id = res_ctx4(st.prev_ez);
            uint32_t cx_id = res_ctx4(dz_ray >> 2);
            uint32_t cy_id = res_ctx4(ex);

            ResTok tz = encode_res_tok(ez);
            ResTok tx = encode_res_tok(ex);
            ResTok ty = encode_res_tok(ey);

            out_sym_ctx[3u * t + 0u] = (uint8_t)(tz.sym | (cz_id << 6));
            out_sym_ctx[3u * t + 1u] = (uint8_t)(tx.sym | (cx_id << 6));
            out_sym_ctx[3u * t + 2u] = (uint8_t)(ty.sym | (cy_id << 6));
            write_res_extra(bw, tz);
            write_res_extra(bw, tx);
            write_res_extra(bw, ty);
            if (local_hist) {
                local_hist[2 * 256 + cz_id * 64 + tz.sym]++;
                local_hist[0 * 256 + cx_id * 64 + tx.sym]++;
                local_hist[1 * 256 + cy_id * 64 + ty.sym]++;
            }
            st.update_cont(x, y, z, ex, ey, ez);
        } else {
            int64_t cx[5], cy[6], cz[6];
            int64_t pred_x = st.predict_x(aux.is_orig, cx);
            int64_t ex = x - pred_x;
            int64_t pred_y = st.predict_y(aux.is_orig, x, cy);
            int64_t ey = y - pred_y;
            int64_t rho = 0;
            int64_t pred_z = st.predict_z(aux.is_orig, x, y, cz, rho);
            int64_t ez = z - pred_z;

            // Cross-axis causal contexts (known to decoder right before each axis!)
            uint32_t cx_id = res_ctx4(st.prev_ex);
            uint32_t cy_id = res_ctx4(ex);
            uint32_t cz_id = res_ctx4((abs_i64(ex) + abs_i64(ey)) >> 1);

            ResTok tx = encode_res_tok(ex);
            ResTok ty = encode_res_tok(ey);
            ResTok tz = encode_res_tok(ez);

            out_sym_ctx[3u * t + 0u] = (uint8_t)(tx.sym | (cx_id << 6));
            out_sym_ctx[3u * t + 1u] = (uint8_t)(ty.sym | (cy_id << 6));
            out_sym_ctx[3u * t + 2u] = (uint8_t)(tz.sym | (cz_id << 6));
            write_res_extra(bw, tx);
            write_res_extra(bw, ty);
            write_res_extra(bw, tz);
            if (local_hist) {
                local_hist[0 * 256 + cx_id * 64 + tx.sym]++;
                local_hist[1 * 256 + cy_id * 64 + ty.sym]++;
                local_hist[2 * 256 + cz_id * 64 + tz.sym]++;
            }
            st.update_primary(aux.is_orig, x, y, z, rho, cx, cy, cz, ex, ey, ez);
        }
    }
    return bw.finish();
}

// Pass 2: Reverse rANS Encode (12 tables: [3][4][64])
PCC3_HD inline uint32_t t2_geom_lane_rans_enc(
    uint32_t lane_len,
    const uint8_t* sym_ctx,
    const uint8_t* is_cont,
    const uint16_t* freq, // [3][4][64]
    const uint16_t* cdf,  // [3][4][64]
    uint16_t* rans_buf,
    uint32_t& out_final_state)
{
    uint32_t state = RANS_L;
    uint32_t n_words = 0;

    for (int t = (int)lane_len - 1; t >= 0; --t) {
        uint8_t p0 = sym_ctx[3 * t + 0];
        uint8_t p1 = sym_ctx[3 * t + 1];
        uint8_t p2 = sym_ctx[3 * t + 2];
        if (is_cont[t]) {
            uint32_t s2 = p2 & 63u, c2 = p2 >> 6;
            rans_enc_step(state, freq[1 * 256 + c2 * 64 + s2], cdf[1 * 256 + c2 * 64 + s2], rans_buf, n_words);
            uint32_t s1 = p1 & 63u, c1 = p1 >> 6;
            rans_enc_step(state, freq[0 * 256 + c1 * 64 + s1], cdf[0 * 256 + c1 * 64 + s1], rans_buf, n_words);
            uint32_t s0 = p0 & 63u, c0 = p0 >> 6;
            rans_enc_step(state, freq[2 * 256 + c0 * 64 + s0], cdf[2 * 256 + c0 * 64 + s0], rans_buf, n_words);
        } else {
            uint32_t s2 = p2 & 63u, c2 = p2 >> 6;
            rans_enc_step(state, freq[2 * 256 + c2 * 64 + s2], cdf[2 * 256 + c2 * 64 + s2], rans_buf, n_words);
            uint32_t s1 = p1 & 63u, c1 = p1 >> 6;
            rans_enc_step(state, freq[1 * 256 + c1 * 64 + s1], cdf[1 * 256 + c1 * 64 + s1], rans_buf, n_words);
            uint32_t s0 = p0 & 63u, c0 = p0 >> 6;
            rans_enc_step(state, freq[0 * 256 + c0 * 64 + s0], cdf[0 * 256 + c0 * 64 + s0], rans_buf, n_words);
        }
    }
    out_final_state = state;
    return n_words;
}

// Single Fused Decode (12 tables x 2048 B = 24 KB shared memory!)
PCC3_HD inline void t2_geom_lane_decode(
    size_t lane_beg, uint32_t lane_len,
    int64_t blk_x0, int64_t blk_y0, int64_t blk_z0,
    const T2GeomAux& aux,
    const uint8_t*  sym_lut, // [3][4][RANS_M] = 24 KB
    const uint16_t* freq,    // [3][4][64]
    const uint16_t* cdf,     // [3][4][64]
    uint32_t init_state,
    const uint16_t* rans_buf, uint32_t n_rans_words,
    const uint32_t* raw_buf,
    int64_t* Xout, int64_t* Yout, int64_t* Zout)
{
    uint32_t state = init_state;
    uint32_t rpos  = n_rans_words;
    BitReader32 br;
    br.init(raw_buf);
    T2GeomLaneState st;

    for (uint32_t t = 0; t < lane_len; ++t) {
        size_t gi = lane_beg + t;

        if (t == 0) {
            uint8_t sx = rans_dec_step(state, sym_lut + (0 * 4 + 3) * RANS_M, freq + (0 * 4 + 3) * 64, cdf + (0 * 4 + 3) * 64, rans_buf, rpos);
            uint8_t sy = rans_dec_step(state, sym_lut + (1 * 4 + 3) * RANS_M, freq + (1 * 4 + 3) * 64, cdf + (1 * 4 + 3) * 64, rans_buf, rpos);
            uint8_t sz = rans_dec_step(state, sym_lut + (2 * 4 + 3) * RANS_M, freq + (2 * 4 + 3) * 64, cdf + (2 * 4 + 3) * 64, rans_buf, rpos);
            int64_t ex = decode_res_from_sym(sx, br);
            int64_t ey = decode_res_from_sym(sy, br);
            int64_t ez = decode_res_from_sym(sz, br);
            int64_t x = blk_x0 + ex, y = blk_y0 + ey, z = blk_z0 + ez;
            Xout[gi] = x; Yout[gi] = y; Zout[gi] = z;
            st.px = st.last_x = x; st.py = st.last_y = y; st.pz = st.last_z = z;
            st.push_win(x, y, z);
            st.prev_ex = ex; st.prev_ey = ey; st.prev_ez = ez;
            if (aux.is_orig) {
                int64_t ax = abs_i64(x), ay = abs_i64(y);
                int64_t mxy = (ax > ay) ? ax : ay;
                int sh = 0; while ((mxy >> sh) > (1ll << 30)) ++sh;
                int64_t sxx = x >> sh, syy = y >> sh;
                st.prev_rho = (int64_t)(isqrt_u64((uint64_t)(sxx * sxx) + (uint64_t)(syy * syy)) << sh);
            }
            continue;
        }

        bool is_cont = st.check_cont(gi, t, aux);
        if (is_cont) {
            uint32_t cz_id = res_ctx4(st.prev_ez);
            uint8_t sz = rans_dec_step(state, sym_lut + (2 * 4 + cz_id) * RANS_M, freq + (2 * 4 + cz_id) * 64, cdf + (2 * 4 + cz_id) * 64, rans_buf, rpos);
            int64_t ez = decode_res_from_sym(sz, br);
            int64_t pred_z = st.last_z + st.cont_dz_ema;
            int64_t z = pred_z + ez;
            int64_t dz_ray = z - st.last_z;

            uint32_t cx_id = res_ctx4(dz_ray >> 2);
            uint8_t sx = rans_dec_step(state, sym_lut + (0 * 4 + cx_id) * RANS_M, freq + (0 * 4 + cx_id) * 64, cdf + (0 * 4 + cx_id) * 64, rans_buf, rpos);
            int64_t ex = decode_res_from_sym(sx, br);

            uint32_t cy_id = res_ctx4(ex);
            uint8_t sy = rans_dec_step(state, sym_lut + (1 * 4 + cy_id) * RANS_M, freq + (1 * 4 + cy_id) * 64, cdf + (1 * 4 + cy_id) * 64, rans_buf, rpos);
            int64_t ey = decode_res_from_sym(sy, br);

            int64_t pred_x = st.last_x, pred_y = st.last_y;
            if (st.has_ray) {
                pred_x = st.last_x + mul_shr_s64(dz_ray, st.ray_ux_q16, 16);
                pred_y = st.last_y + mul_shr_s64(dz_ray, st.ray_uy_q16, 16);
            }
            int64_t x = pred_x + ex, y = pred_y + ey;
            Xout[gi] = x; Yout[gi] = y; Zout[gi] = z;
            st.update_cont(x, y, z, ex, ey, ez);
        } else {
            int64_t cx[5], cy[6], cz[6];
            int64_t pred_x = st.predict_x(aux.is_orig, cx);
            uint32_t cx_id = res_ctx4(st.prev_ex);
            uint8_t sx = rans_dec_step(state, sym_lut + (0 * 4 + cx_id) * RANS_M, freq + (0 * 4 + cx_id) * 64, cdf + (0 * 4 + cx_id) * 64, rans_buf, rpos);
            int64_t ex = decode_res_from_sym(sx, br);
            int64_t x = pred_x + ex;

            int64_t pred_y = st.predict_y(aux.is_orig, x, cy);
            uint32_t cy_id = res_ctx4(ex);
            uint8_t sy = rans_dec_step(state, sym_lut + (1 * 4 + cy_id) * RANS_M, freq + (1 * 4 + cy_id) * 64, cdf + (1 * 4 + cy_id) * 64, rans_buf, rpos);
            int64_t ey = decode_res_from_sym(sy, br);
            int64_t y = pred_y + ey;

            int64_t rho = 0;
            int64_t pred_z = st.predict_z(aux.is_orig, x, y, cz, rho);
            uint32_t cz_id = res_ctx4((abs_i64(ex) + abs_i64(ey)) >> 1);
            uint8_t sz = rans_dec_step(state, sym_lut + (2 * 4 + cz_id) * RANS_M, freq + (2 * 4 + cz_id) * 64, cdf + (2 * 4 + cz_id) * 64, rans_buf, rpos);
            int64_t ez = decode_res_from_sym(sz, br);
            int64_t z = pred_z + ez;

            Xout[gi] = x; Yout[gi] = y; Zout[gi] = z;
            st.update_primary(aux.is_orig, x, y, z, rho, cx, cy, cz, ex, ey, ez);
        }
    }
}

// ============================================================================
// Tier 2 (v2) Single-Column Residual Codec (4-context 64-symbol rANS, 8 KB LUT!)
// pred_mode:
//   0 = raw (0 predictor)
//   1 = 1st-order delta (prev)
//   2 = 2nd-order delta (2*prev - prev2)
//   3 = gps_time pulse-step predictor: (ret_num > 1) ? prev : (prev + last_nz_dt)
//   4 = class-conditioned predictor: uses last value of same class/return bucket (aux_u8 & 7)!
// ============================================================================
PCC3_HD inline uint32_t t2_col_lane_predict(
    const int64_t* V, const uint8_t* aux_u8_opt,
    size_t lane_beg, uint32_t lane_len, uint8_t pred_mode,
    int64_t blk_v0,
    uint8_t* out_sym, uint8_t* out_ctx,
    uint32_t* raw_buf, uint32_t* local_hist)
{
    BitWriter32 bw;
    bw.init(raw_buf);
    int64_t prev = 0, prev2 = 0, prev_e = 0, last_nz_dt = 0;
    int64_t cls_ema[8];
    uint8_t cls_has[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 8; ++k) cls_ema[k] = blk_v0;

    for (uint32_t t = 0; t < lane_len; ++t) {
        size_t gi = lane_beg + t;
        int64_t v = V[gi];
        uint32_t cid = (t == 0) ? 3u : res_ctx4(prev_e);
        int64_t pred = blk_v0;
        if (t > 0) {
            if (pred_mode == 0) pred = 0;
            else if (pred_mode == 1) pred = prev;
            else if (pred_mode == 2) pred = (t >= 2) ? (2 * prev - prev2) : prev;
            else if (pred_mode == 3) {
                bool same_pulse = (aux_u8_opt != nullptr && aux_u8_opt[gi] > 1u);
                pred = same_pulse ? prev : (prev + last_nz_dt);
                cid  = same_pulse ? 0u : (1u + (res_ctx4(prev_e) < 3u ? res_ctx4(prev_e) : 2u));
            } else if (pred_mode == 4) {
                uint32_t k = aux_u8_opt ? (aux_u8_opt[gi] & 7u) : 0u;
                pred = cls_has[k] ? cls_ema[k] : prev;
            }
        } else if (pred_mode == 0) {
            pred = 0;
        }
        int64_t e = v - pred;
        ResTok tok = encode_res_tok(e);
        out_sym[t] = tok.sym;
        out_ctx[t] = (uint8_t)cid;
        write_res_extra(bw, tok);
        if (local_hist) local_hist[cid * 64u + tok.sym]++;

        if (t > 0 && pred_mode == 3) {
            int64_t dt = v - prev;
            if (dt != 0) last_nz_dt = dt;
        }
        if (pred_mode == 4) {
            uint32_t k = aux_u8_opt ? (aux_u8_opt[gi] & 7u) : 0u;
            cls_ema[k] = cls_has[k] ? ((cls_ema[k] + v) >> 1) : v;
            cls_has[k] = 1u;
        }
        prev2 = prev; prev = v; prev_e = e;
    }
    return bw.finish();
}

PCC3_HD inline uint32_t t2_col_lane_rans_enc(
    uint32_t lane_len,
    const uint8_t* sym_arr, const uint8_t* ctx_arr,
    const uint16_t* freq, const uint16_t* cdf,
    uint16_t* rans_buf, uint32_t& out_final_state)
{
    uint32_t state = RANS_L;
    uint32_t n_words = 0;
    for (int t = (int)lane_len - 1; t >= 0; --t) {
        uint32_t s = sym_arr[t], c = ctx_arr[t];
        rans_enc_step(state, freq[c * 64u + s], cdf[c * 64u + s], rans_buf, n_words);
    }
    out_final_state = state;
    return n_words;
}

PCC3_HD inline void t2_col_lane_decode(
    const uint8_t* aux_u8_opt,
    size_t lane_beg, uint32_t lane_len, uint8_t pred_mode,
    int64_t blk_v0,
    const uint8_t* sym_lut, const uint16_t* freq, const uint16_t* cdf,
    uint32_t init_state, const uint16_t* rans_buf, uint32_t n_rans_words,
    const uint32_t* raw_buf, int64_t* Vout)
{
    uint32_t state = init_state;
    uint32_t rpos  = n_rans_words;
    BitReader32 br;
    br.init(raw_buf);
    int64_t prev = 0, prev2 = 0, prev_e = 0, last_nz_dt = 0;
    int64_t cls_ema[8];
    uint8_t cls_has[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 8; ++k) cls_ema[k] = blk_v0;

    for (uint32_t t = 0; t < lane_len; ++t) {
        size_t gi = lane_beg + t;
        uint32_t cid = (t == 0) ? 3u : res_ctx4(prev_e);
        int64_t pred = blk_v0;
        if (t > 0) {
            if (pred_mode == 0) pred = 0;
            else if (pred_mode == 1) pred = prev;
            else if (pred_mode == 2) pred = (t >= 2) ? (2 * prev - prev2) : prev;
            else if (pred_mode == 3) {
                bool same_pulse = (aux_u8_opt != nullptr && aux_u8_opt[gi] > 1u);
                pred = same_pulse ? prev : (prev + last_nz_dt);
                cid  = same_pulse ? 0u : (1u + (res_ctx4(prev_e) < 3u ? res_ctx4(prev_e) : 2u));
            } else if (pred_mode == 4) {
                uint32_t k = aux_u8_opt ? (aux_u8_opt[gi] & 7u) : 0u;
                pred = cls_has[k] ? cls_ema[k] : prev;
            }
        } else if (pred_mode == 0) {
            pred = 0;
        }
        uint8_t sym = rans_dec_step(state, sym_lut + cid * RANS_M, freq + cid * 64u, cdf + cid * 64u, rans_buf, rpos);
        int64_t e = decode_res_from_sym(sym, br);
        int64_t v = pred + e;
        Vout[gi] = v;
        if (t > 0 && pred_mode == 3) {
            int64_t dt = v - prev;
            if (dt != 0) last_nz_dt = dt;
        }
        if (pred_mode == 4) {
            uint32_t k = aux_u8_opt ? (aux_u8_opt[gi] & 7u) : 0u;
            cls_ema[k] = cls_has[k] ? ((cls_ema[k] + v) >> 1) : v;
            cls_has[k] = 1u;
        }
        prev2 = prev; prev = v; prev_e = e;
    }
}

// ============================================================================
// Tier 2/3 Generic NCTX-Context 256-Symbol Byte Stream Codec (NCTX = 4 or 8!)
// With RANS_M = 2048: 8 contexts x 2048 B = 16 KB shared memory!
// ============================================================================
template <uint32_t NCTX>
PCC3_HD inline uint32_t t2_byteN_lane_rans_enc(
    const uint8_t* syms, const uint8_t* ctxs,
    size_t lane_beg, uint32_t lane_len,
    const uint16_t* freq, const uint16_t* cdf,
    uint16_t* rans_buf, uint32_t& out_final_state)
{
    uint32_t state = RANS_L;
    uint32_t n_words = 0;
    for (int t = (int)lane_len - 1; t >= 0; --t) {
        size_t gi = lane_beg + (size_t)t;
        uint32_t s = syms[gi];
        uint32_t c = ctxs ? (ctxs[gi] & (NCTX - 1u)) : ((t == 0) ? 0u : (syms[gi - 1] & (NCTX - 1u)));
        rans_enc_step(state, freq[c * 256u + s], cdf[c * 256u + s], rans_buf, n_words);
    }
    out_final_state = state;
    return n_words;
}

template <uint32_t NCTX>
PCC3_HD inline void t2_byteN_lane_decode(
    const uint8_t* ctxs,
    size_t lane_beg, uint32_t lane_len,
    const uint8_t* sym_lut, const uint16_t* freq, const uint16_t* cdf,
    uint32_t init_state, const uint16_t* rans_buf, uint32_t n_rans_words,
    uint8_t* out_syms)
{
    uint32_t state = init_state;
    uint32_t rpos  = n_rans_words;
    uint8_t prev = 0;
    for (uint32_t t = 0; t < lane_len; ++t) {
        size_t gi = lane_beg + t;
        uint32_t c = ctxs ? (ctxs[gi] & (NCTX - 1u)) : ((t == 0) ? 0u : (prev & (NCTX - 1u)));
        uint8_t s = rans_dec_step(state, sym_lut + c * RANS_M, freq + c * 256u, cdf + c * 256u, rans_buf, rpos);
        out_syms[gi] = s;
        prev = s;
    }
}

} // namespace pcc3_gpu
