// PCC3 Tier 2 Host Reference & Optional CUDA Dispatch Bridge
// Zero CUDA headers required: compiles cleanly with any C++17 compiler (GCC/Clang/MSVC).
// When built with -DPCC3_USE_CUDA (CMake -DENABLE_CUDA=ON), dispatches to CUDA kernels
// that produce 100% SHA-256 bit-identical byte streams!
#pragma once
#include "pcc3/gpu_tier2_codec.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pcc3_gpu {

struct T2Encoded {
    std::vector<uint32_t> block_offsets; // size = num_blocks + 1 (last = payload.size())
    std::vector<uint8_t>  global_tbl;    // non-empty for global-table byte8 streams
    std::vector<uint8_t>  payload;
    size_t n = 0;
};

#ifdef PCC3_USE_CUDA
T2Encoded cuda_t2_geom_encode(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n, const T2GeomAux& aux);
void      cuda_t2_geom_decode(const T2Encoded& s, const T2GeomAux& aux,
                              std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout);
T2Encoded cuda_t2_col_encode(const int64_t* V, size_t n, uint8_t pred_mode, const uint8_t* aux_u8);
void      cuda_t2_col_decode(const T2Encoded& s, uint8_t pred_mode, const uint8_t* aux_u8, std::vector<int64_t>& Vout);
T2Encoded cuda_t2_byte8_encode(const uint8_t* syms, size_t n);
void      cuda_t2_byte8_decode(const T2Encoded& s, std::vector<uint8_t>& out_syms);
#endif

static constexpr uint32_t H_MAX_LANE_RANS_GEOM = 768;
static constexpr uint32_t H_MAX_LANE_RAW_GEOM  = 1728;
static constexpr uint32_t H_MAX_LANE_RANS_COL  = 256;
static constexpr uint32_t H_MAX_LANE_RAW_COL   = 580;

inline T2Encoded host_t2_geom_encode(
    const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n, const T2GeomAux& aux)
{
    T2Encoded out; out.n = n;
    if (n == 0) return out;
    uint32_t num_blocks = (uint32_t)((n + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
    out.block_offsets.resize(num_blocks + 1, 0);

    std::vector<uint8_t> sc(T2_LANES * 3 * T2_LANE_PTS);
    std::vector<uint8_t> ct(T2_LANES * T2_LANE_PTS);
    std::vector<uint16_t> rb(T2_LANES * H_MAX_LANE_RANS_GEOM);
    std::vector<uint32_t> wb(T2_LANES * H_MAX_LANE_RAW_GEOM);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BLOCK_PTS, n - blk_beg);
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        int64_t ax0 = X[blk_beg], ay0 = Y[blk_beg], az0 = Z[blk_beg];

        uint32_t hist[12 * 64]{};
        uint16_t freq[12 * 64]{}, cdf[12 * 64]{};
        uint32_t states[T2_LANES]{};
        uint16_t rc[T2_LANES]{}, wc[T2_LANES]{};

        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            wc[lane] = (uint16_t)t2_geom_lane_predict(
                X, Y, Z, blk_beg + lane_off, lane_len, ax0, ay0, az0, aux,
                sc.data() + lane * 3 * T2_LANE_PTS, ct.data() + lane * T2_LANE_PTS,
                wb.data() + lane * H_MAX_LANE_RAW_GEOM, hist);
        }
        for (int k = 0; k < 12; ++k) normalize_freqs_4096<64>(hist + k * 64, freq + k * 64, cdf + k * 64);

        uint32_t sum_r = 0, sum_w = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            rc[lane] = (uint16_t)t2_geom_lane_rans_enc(
                lane_len, sc.data() + lane * 3 * T2_LANE_PTS, ct.data() + lane * T2_LANE_PTS,
                freq, cdf, rb.data() + lane * H_MAX_LANE_RANS_GEOM, states[lane]);
            sum_r += rc[lane]; sum_w += wc[lane];
        }

        uint8_t tbl_buf[1600];
        int64_t ancs[3] = {ax0, ay0, az0};
        for (int a = 0; a < 3; ++a) {
            uint64_t v = (uint64_t)ancs[a];
            for (int k = 0; k < 8; ++k) tbl_buf[a * 8 + k] = (uint8_t)((v >> (k * 8)) & 0xFFu);
        }
        uint32_t pos = 24;
        for (int k = 0; k < 12; ++k) pos += pack_freq_table<64>(freq + k * 64, tbl_buf + pos);
        while (pos & 3u) tbl_buf[pos++] = 0;

        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        uint32_t raw_bytes  = sum_w * 4u;
        uint32_t blk_bytes  = pos + n_active * 8u + rans_bytes + raw_bytes;

        size_t base = out.payload.size();
        out.block_offsets[blk] = (uint32_t)base;
        out.payload.resize(base + blk_bytes, 0);
        uint8_t* dst = out.payload.data() + base;
        std::memcpy(dst, tbl_buf, pos);
        std::memcpy(dst + pos, states, n_active * 4u);
        std::memcpy(dst + pos + n_active * 4u, rc, n_active * 2u);
        std::memcpy(dst + pos + n_active * 6u, wc, n_active * 2u);
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + pos + n_active * 8u);
        uint32_t ro = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dr + ro, rb.data() + lane * H_MAX_LANE_RANS_GEOM, rc[lane] * 2u);
            ro += rc[lane];
        }
        uint32_t* dw = reinterpret_cast<uint32_t*>(dst + pos + n_active * 8u + rans_bytes);
        uint32_t wo = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dw + wo, wb.data() + lane * H_MAX_LANE_RAW_GEOM, wc[lane] * 4u);
            wo += wc[lane];
        }
    }
    out.block_offsets[num_blocks] = (uint32_t)out.payload.size();
    return out;
}

inline void host_t2_geom_decode(
    const T2Encoded& s, const T2GeomAux& aux,
    std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout)
{
    Xout.resize(s.n); Yout.resize(s.n); Zout.resize(s.n);
    if (s.n == 0) return;
    uint32_t num_blocks = (uint32_t)s.block_offsets.size() - 1u;
    std::vector<uint8_t> lut(12 * RANS_M);
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BLOCK_PTS, s.n - blk_beg);
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        const uint8_t* src = s.payload.data() + s.block_offsets[blk];
        int64_t ancs[3];
        for (int a = 0; a < 3; ++a) {
            uint64_t v = 0;
            for (int k = 0; k < 8; ++k) v |= ((uint64_t)src[a * 8 + k]) << (k * 8);
            ancs[a] = (int64_t)v;
        }
        uint16_t freq[12 * 64]{}, cdf[12 * 64]{};
        uint32_t pos = 24;
        for (int k = 0; k < 12; ++k) {
            pos += unpack_freq_table<64>(src + pos, freq + k * 64, cdf + k * 64);
            build_sym_lut<64>(freq + k * 64, cdf + k * 64, lut.data() + k * RANS_M);
        }
        pos = (pos + 3u) & ~3u;
        const uint32_t* st = reinterpret_cast<const uint32_t*>(src + pos);
        const uint16_t* rc = reinterpret_cast<const uint16_t*>(src + pos + n_active * 4u);
        const uint16_t* wc = reinterpret_cast<const uint16_t*>(src + pos + n_active * 6u);
        uint32_t sum_r = 0;
        for (uint32_t i = 0; i < n_active; ++i) sum_r += rc[i];
        uint32_t rans_base  = pos + n_active * 8u;
        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        uint32_t raw_base   = rans_base + rans_bytes;
        uint32_t ro = 0, wo = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + rans_base) + ro;
            const uint32_t* mw = reinterpret_cast<const uint32_t*>(src + raw_base) + wo;
            t2_geom_lane_decode(blk_beg + lane_off, lane_len, ancs[0], ancs[1], ancs[2], aux,
                                lut.data(), freq, cdf, st[lane], mr, rc[lane], mw,
                                Xout.data(), Yout.data(), Zout.data());
            ro += rc[lane]; wo += wc[lane];
        }
    }
}

inline T2Encoded host_t2_col_encode(const int64_t* V, size_t n, uint8_t pred_mode, const uint8_t* aux_u8 = nullptr) {
    T2Encoded out; out.n = n;
    if (n == 0) return out;
    uint32_t num_blocks = (uint32_t)((n + T2_BLOCK_PTS - 1) / T2_BLOCK_PTS);
    out.block_offsets.resize(num_blocks + 1, 0);

    std::vector<uint8_t> sym(T2_LANES * T2_LANE_PTS), ctx(T2_LANES * T2_LANE_PTS);
    std::vector<uint16_t> rb(T2_LANES * H_MAX_LANE_RANS_COL);
    std::vector<uint32_t> wb(T2_LANES * H_MAX_LANE_RAW_COL);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BLOCK_PTS, n - blk_beg);
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        int64_t anc = V[blk_beg];

        uint32_t hist[4 * 64]{};
        uint16_t freq[4 * 64]{}, cdf[4 * 64]{};
        uint32_t states[T2_LANES]{};
        uint16_t rc[T2_LANES]{}, wc[T2_LANES]{};

        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            wc[lane] = (uint16_t)t2_col_lane_predict(
                V, aux_u8, blk_beg + lane_off, lane_len, pred_mode, anc,
                sym.data() + lane * T2_LANE_PTS, ctx.data() + lane * T2_LANE_PTS,
                wb.data() + lane * H_MAX_LANE_RAW_COL, hist);
        }
        for (int k = 0; k < 4; ++k) normalize_freqs_4096<64>(hist + k * 64, freq + k * 64, cdf + k * 64);

        uint32_t sum_r = 0, sum_w = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            rc[lane] = (uint16_t)t2_col_lane_rans_enc(
                lane_len, sym.data() + lane * T2_LANE_PTS, ctx.data() + lane * T2_LANE_PTS,
                freq, cdf, rb.data() + lane * H_MAX_LANE_RANS_COL, states[lane]);
            sum_r += rc[lane]; sum_w += wc[lane];
        }

        uint8_t tbl_buf[600];
        uint64_t av = (uint64_t)anc;
        for (int k = 0; k < 8; ++k) tbl_buf[k] = (uint8_t)((av >> (k * 8)) & 0xFFu);
        uint32_t pos = 8;
        for (int k = 0; k < 4; ++k) pos += pack_freq_table<64>(freq + k * 64, tbl_buf + pos);
        while (pos & 3u) tbl_buf[pos++] = 0;

        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        uint32_t raw_bytes  = sum_w * 4u;
        uint32_t blk_bytes  = pos + n_active * 8u + rans_bytes + raw_bytes;

        size_t base = out.payload.size();
        out.block_offsets[blk] = (uint32_t)base;
        out.payload.resize(base + blk_bytes, 0);
        uint8_t* dst = out.payload.data() + base;
        std::memcpy(dst, tbl_buf, pos);
        std::memcpy(dst + pos, states, n_active * 4u);
        std::memcpy(dst + pos + n_active * 4u, rc, n_active * 2u);
        std::memcpy(dst + pos + n_active * 6u, wc, n_active * 2u);
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + pos + n_active * 8u);
        uint32_t ro = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dr + ro, rb.data() + lane * H_MAX_LANE_RANS_COL, rc[lane] * 2u);
            ro += rc[lane];
        }
        uint32_t* dw = reinterpret_cast<uint32_t*>(dst + pos + n_active * 8u + rans_bytes);
        uint32_t wo = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dw + wo, wb.data() + lane * H_MAX_LANE_RAW_COL, wc[lane] * 4u);
            wo += wc[lane];
        }
    }
    out.block_offsets[num_blocks] = (uint32_t)out.payload.size();
    return out;
}

inline void host_t2_col_decode(const T2Encoded& s, uint8_t pred_mode, const uint8_t* aux_u8, std::vector<int64_t>& Vout) {
    Vout.resize(s.n);
    if (s.n == 0) return;
    uint32_t num_blocks = (uint32_t)s.block_offsets.size() - 1u;
    std::vector<uint8_t> lut(4 * RANS_M);
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BLOCK_PTS, s.n - blk_beg);
        uint32_t n_active = (blk_pts + T2_LANE_PTS - 1u) / T2_LANE_PTS;
        const uint8_t* src = s.payload.data() + s.block_offsets[blk];
        uint64_t av = 0;
        for (int k = 0; k < 8; ++k) av |= ((uint64_t)src[k]) << (k * 8);
        int64_t anc = (int64_t)av;
        uint16_t freq[4 * 64]{}, cdf[4 * 64]{};
        uint32_t pos = 8;
        for (int k = 0; k < 4; ++k) {
            pos += unpack_freq_table<64>(src + pos, freq + k * 64, cdf + k * 64);
            build_sym_lut<64>(freq + k * 64, cdf + k * 64, lut.data() + k * RANS_M);
        }
        pos = (pos + 3u) & ~3u;
        const uint32_t* st = reinterpret_cast<const uint32_t*>(src + pos);
        const uint16_t* rc = reinterpret_cast<const uint16_t*>(src + pos + n_active * 4u);
        const uint16_t* wc = reinterpret_cast<const uint16_t*>(src + pos + n_active * 6u);
        uint32_t sum_r = 0;
        for (uint32_t i = 0; i < n_active; ++i) sum_r += rc[i];
        uint32_t rans_base  = pos + n_active * 8u;
        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        uint32_t raw_base   = rans_base + rans_bytes;
        uint32_t ro = 0, wo = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_LANE_PTS, blk_pts - lane_off);
            const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + rans_base) + ro;
            const uint32_t* mw = reinterpret_cast<const uint32_t*>(src + raw_base) + wo;
            t2_col_lane_decode(aux_u8, blk_beg + lane_off, lane_len, pred_mode, anc,
                               lut.data(), freq, cdf, st[lane], mr, rc[lane], mw, Vout.data());
            ro += rc[lane]; wo += wc[lane];
        }
    }
}

inline T2Encoded host_t2_byte8_encode(const uint8_t* syms, size_t n) {
    T2Encoded out; out.n = n;
    if (n == 0) return out;
    uint32_t nb = (uint32_t)((n + T2_BYTE_BLOCK_PTS - 1) / T2_BYTE_BLOCK_PTS);
    out.block_offsets.resize(nb + 1, 0);

    uint32_t hist[8 * 256]{};
    for (uint32_t blk = 0; blk < nb; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BYTE_BLOCK_PTS, n - blk_beg);
        uint32_t n_active = (blk_pts + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_BYTE_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_BYTE_LANE_PTS, blk_pts - lane_off);
            size_t lb = blk_beg + lane_off;
            for (uint32_t t = 0; t < lane_len; ++t) {
                uint32_t s = syms[lb + t];
                uint32_t c = (t == 0) ? 0u : (syms[lb + t - 1] & 7u);
                hist[c * 256u + s]++;
            }
        }
    }
    uint16_t freq[8 * 256]{}, cdf[8 * 256]{};
    for (uint32_t c = 0; c < 8; ++c) normalize_freqs_4096<256>(hist + c * 256, freq + c * 256, cdf + c * 256);
    out.global_tbl.resize(8 * 450);
    uint32_t tpos = 0;
    for (uint32_t c = 0; c < 8; ++c) tpos += pack_freq_table<256>(freq + c * 256, out.global_tbl.data() + tpos);
    out.global_tbl.resize(tpos);

    std::vector<uint16_t> rb(T2_LANES * T2_BYTE_LANE_PTS);
    for (uint32_t blk = 0; blk < nb; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BYTE_BLOCK_PTS, n - blk_beg);
        uint32_t n_active = (blk_pts + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
        uint32_t states[T2_LANES]{};
        uint16_t rc[T2_LANES]{};
        uint32_t sum_r = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_BYTE_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_BYTE_LANE_PTS, blk_pts - lane_off);
            rc[lane] = (uint16_t)t2_byteN_lane_rans_enc<8>(
                syms, nullptr, blk_beg + lane_off, lane_len, freq, cdf,
                rb.data() + lane * T2_BYTE_LANE_PTS, states[lane]);
            sum_r += rc[lane];
        }
        uint32_t meta = ((n_active * 6u) + 3u) & ~3u;
        uint32_t rans_bytes = ((sum_r * 2u) + 3u) & ~3u;
        size_t base = out.payload.size();
        out.block_offsets[blk] = (uint32_t)base;
        out.payload.resize(base + meta + rans_bytes, 0);
        uint8_t* dst = out.payload.data() + base;
        std::memcpy(dst, states, n_active * 4u);
        std::memcpy(dst + n_active * 4u, rc, n_active * 2u);
        uint16_t* dr = reinterpret_cast<uint16_t*>(dst + meta);
        uint32_t ro = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            std::memcpy(dr + ro, rb.data() + lane * T2_BYTE_LANE_PTS, rc[lane] * 2u);
            ro += rc[lane];
        }
    }
    out.block_offsets[nb] = (uint32_t)out.payload.size();
    return out;
}

inline void host_t2_byte8_decode(const T2Encoded& s, std::vector<uint8_t>& out_syms) {
    out_syms.resize(s.n);
    if (s.n == 0) return;
    uint32_t nb = (uint32_t)s.block_offsets.size() - 1u;
    uint16_t freq[8 * 256]{}, cdf[8 * 256]{};
    std::vector<uint8_t> lut(8 * RANS_M);
    uint32_t tpos = 0;
    for (uint32_t c = 0; c < 8; ++c) {
        tpos += unpack_freq_table<256>(s.global_tbl.data() + tpos, freq + c * 256, cdf + c * 256);
        build_sym_lut<256>(freq + c * 256, cdf + c * 256, lut.data() + c * RANS_M);
    }
    for (uint32_t blk = 0; blk < nb; ++blk) {
        size_t blk_beg = (size_t)blk * T2_BYTE_BLOCK_PTS;
        uint32_t blk_pts = (uint32_t)std::min<size_t>(T2_BYTE_BLOCK_PTS, s.n - blk_beg);
        uint32_t n_active = (blk_pts + T2_BYTE_LANE_PTS - 1u) / T2_BYTE_LANE_PTS;
        const uint8_t* src = s.payload.data() + s.block_offsets[blk];
        const uint32_t* st = reinterpret_cast<const uint32_t*>(src);
        const uint16_t* rc = reinterpret_cast<const uint16_t*>(src + n_active * 4u);
        uint32_t meta = ((n_active * 6u) + 3u) & ~3u;
        uint32_t ro = 0;
        for (uint32_t lane = 0; lane < n_active; ++lane) {
            uint32_t lane_off = lane * T2_BYTE_LANE_PTS;
            uint32_t lane_len = std::min<uint32_t>(T2_BYTE_LANE_PTS, blk_pts - lane_off);
            const uint16_t* mr = reinterpret_cast<const uint16_t*>(src + meta) + ro;
            t2_byteN_lane_decode<8>(nullptr, blk_beg + lane_off, lane_len,
                                    lut.data(), freq, cdf, st[lane], mr, rc[lane], out_syms.data());
            ro += rc[lane];
        }
    }
}

// Unified CPU/CUDA dispatch entry points (100% SHA-256 bit-identical!)
inline T2Encoded t2_geom_encode_auto(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n, const T2GeomAux& aux) {
#ifdef PCC3_USE_CUDA
    return cuda_t2_geom_encode(X, Y, Z, n, aux);
#else
    return host_t2_geom_encode(X, Y, Z, n, aux);
#endif
}
inline void t2_geom_decode_auto(const T2Encoded& s, const T2GeomAux& aux,
                                std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout) {
#ifdef PCC3_USE_CUDA
    cuda_t2_geom_decode(s, aux, Xout, Yout, Zout);
#else
    host_t2_geom_decode(s, aux, Xout, Yout, Zout);
#endif
}
inline T2Encoded t2_col_encode_auto(const int64_t* V, size_t n, uint8_t pred_mode, const uint8_t* aux_u8 = nullptr) {
#ifdef PCC3_USE_CUDA
    return cuda_t2_col_encode(V, n, pred_mode, aux_u8);
#else
    return host_t2_col_encode(V, n, pred_mode, aux_u8);
#endif
}
inline void t2_col_decode_auto(const T2Encoded& s, uint8_t pred_mode, const uint8_t* aux_u8, std::vector<int64_t>& Vout) {
#ifdef PCC3_USE_CUDA
    cuda_t2_col_decode(s, pred_mode, aux_u8, Vout);
#else
    host_t2_col_decode(s, pred_mode, aux_u8, Vout);
#endif
}
inline T2Encoded t2_byte8_encode_auto(const uint8_t* syms, size_t n) {
#ifdef PCC3_USE_CUDA
    return cuda_t2_byte8_encode(syms, n);
#else
    return host_t2_byte8_encode(syms, n);
#endif
}
#ifdef PCC3_USE_CUDA
bool cuda_sl_gpu_decode(const uint8_t* data, size_t len, size_t n,
                        std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout);
std::vector<uint8_t> cuda_oct_gpu_encode(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                                         std::vector<uint32_t>* out_perm = nullptr);
std::vector<uint8_t> cuda_rgb_lod_gpu_encode(const int64_t* X, const int64_t* Y, const int64_t* Z,
                                             const int64_t* R, const int64_t* G, const int64_t* B,
                                             std::vector<int64_t>& outY, size_t n);
bool cuda_oct_gpu_decode(const uint8_t* data, size_t len,
                         std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout);
bool cuda_rgb_lod_gpu_decode(const uint8_t* data, size_t len,
                             const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                             std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
                             std::vector<int64_t>& outY);
bool cuda_rgb_lod_p7_gpu_decode(const uint8_t* data, size_t len,
                                const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                                std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
                                std::vector<int64_t>& outY);
#endif
inline void t2_byte8_decode_auto(const T2Encoded& s, std::vector<uint8_t>& out_syms) {
#ifdef PCC3_USE_CUDA
    cuda_t2_byte8_decode(s, out_syms);
#else
    host_t2_byte8_decode(s, out_syms);
#endif
}

} // namespace pcc3_gpu
