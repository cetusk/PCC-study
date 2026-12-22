// PCC3 Phase B (Iter 6) — Ultra-Sharp Pure-Integer Deterministic Entropy Core:
//   - Skewed Binary Tree for magnitude bit-length k:
//       * k = 0, 1, 2 coded in 1..3 unary steps (optimal for small residuals)
//       * k >= 3 coded via exact 6-bit MSB-first binary tree (eliminates 24-slot unary
//         cold-start & rounding tax on peaked large-k clouds like extra, vegetation, bun000!)
//   - Size-adaptive context scaling (compact tables on small files, rich tables on large clouds)
//   - Exact full bit-trees for small magnitudes k <= 6 (|e| <= 64)
//   - Dead-Zone Adaptive Low-Bit Modeling for k >= 7 (0% noise tax on uniform bits,
//     full compression on structured lower mantissas!)
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace pcc3 {

inline constexpr int PBITS = 12;
inline constexpr uint32_t PONE = 1u << PBITS;      // 4096
inline constexpr uint32_t PMASK = PONE - 1;        // 4095
inline constexpr uint32_t RTOP = 1u << 24;

struct LogisticLUT {
    std::array<int16_t, PONE> stretch{};
    std::array<uint16_t, 4097> squash{};

    static uint16_t calc_squash(int x) {
        if (x >= 2047) return PONE - 1;
        if (x <= -2047) return 1;
        static constexpr int16_t t[33] = {
            1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101,
            1546, 2048, 2550, 2995, 3349, 3608, 3786, 3902, 3976, 4023,
            4051, 4069, 4080, 4086, 4090, 4093, 4094, 4095
        };
        int d = x + 2048;
        int w = d & 127;
        int idx = d >> 7;
        if (idx >= 32) return PONE - 1;
        int v = (t[idx] * (128 - w) + t[idx + 1] * w + 64) >> 7;
        if (v < 1) v = 1;
        if (v > (int)(PONE - 1)) v = (int)(PONE - 1);
        return (uint16_t)v;
    }

    LogisticLUT() {
        for (int x = -2048; x <= 2048; ++x) squash[(size_t)(x + 2048)] = calc_squash(x);
        int pi = 0;
        for (int x = -2048; x <= 2048; ++x) {
            int i = squash[(size_t)(x + 2048)];
            for (int j = pi; j <= i && j < (int)PONE; ++j) stretch[(size_t)j] = (int16_t)x;
            pi = i + 1;
        }
        stretch[0] = -2047;
        for (int j = pi; j < (int)PONE; ++j) stretch[(size_t)j] = 2047;
    }

    inline int16_t st(uint32_t p) const {
        if (p < 1) p = 1;
        if (p >= PONE) p = PONE - 1;
        return stretch[p];
    }
    inline uint16_t sq(int x) const {
        if (x < -2048) x = -2048;
        if (x > 2048) x = 2048;
        return squash[(size_t)(x + 2048)];
    }
};

inline const LogisticLUT& lut() {
    static const LogisticLUT g_lut;
    return g_lut;
}

class RangeEnc {
public:
    RangeEnc() { out_.reserve(1 << 16); }

    inline void enc_bit(uint32_t p1, int bit) {
        if (p1 < 1) p1 = 1;
        if (p1 >= PONE) p1 = PONE - 1;
        uint32_t p0 = PONE - p1;
        uint32_t bound = (range_ >> PBITS) * p0;
        if (bit) {
            low_ += bound;
            range_ -= bound;
        } else {
            range_ = bound;
        }
        while (range_ < RTOP) {
            range_ <<= 8;
            shift_low();
        }
    }

    inline void enc_raw(uint64_t v, int nbits) {
        for (int i = nbits - 1; i >= 0; --i) {
            range_ >>= 1;
            if ((v >> i) & 1ull) low_ += range_;
            while (range_ < RTOP) {
                range_ <<= 8;
                shift_low();
            }
        }
    }

    std::vector<uint8_t> finish() {
        for (int i = 0; i < 5; ++i) shift_low();
        return std::move(out_);
    }

    size_t bytes_written() const { return out_.size(); }

private:
    inline void shift_low() {
        if (low_ < 0xFF000000ull || low_ > 0xFFFFFFFFull) {
            uint8_t carry = (uint8_t)(low_ >> 32);
            uint8_t t = cache_;
            do {
                out_.push_back((uint8_t)(t + carry));
                t = 0xFF;
            } while (--cache_size_);
            cache_ = (uint8_t)((low_ >> 24) & 0xFF);
        }
        ++cache_size_;
        low_ = (low_ << 8) & 0xFFFFFFFFull;
    }

    uint64_t low_ = 0;
    uint32_t range_ = 0xFFFFFFFFu;
    uint8_t cache_ = 0;
    uint32_t cache_size_ = 1;
    std::vector<uint8_t> out_;
};

class RangeDec {
public:
    RangeDec(const uint8_t* data, size_t n) : buf_(data), n_(n), pos_(1) {
        for (int i = 0; i < 4; ++i) code_ = (code_ << 8) | next_byte();
    }

    inline int dec_bit(uint32_t p1) {
        if (p1 < 1) p1 = 1;
        if (p1 >= PONE) p1 = PONE - 1;
        uint32_t p0 = PONE - p1;
        uint32_t bound = (range_ >> PBITS) * p0;
        int bit;
        if (code_ >= bound) {
            code_ -= bound;
            range_ -= bound;
            bit = 1;
        } else {
            range_ = bound;
            bit = 0;
        }
        while (range_ < RTOP) {
            range_ <<= 8;
            code_ = (code_ << 8) | next_byte();
        }
        return bit;
    }

    inline uint64_t dec_raw(int nbits) {
        uint64_t v = 0;
        for (int i = 0; i < nbits; ++i) {
            range_ >>= 1;
            uint32_t bit = (code_ >= range_) ? 1u : 0u;
            if (bit) code_ -= range_;
            v = (v << 1) | bit;
            while (range_ < RTOP) {
                range_ <<= 8;
                code_ = (code_ << 8) | next_byte();
            }
        }
        return v;
    }

private:
    inline uint8_t next_byte() { return pos_ < n_ ? buf_[pos_++] : 0; }
    const uint8_t* buf_;
    size_t n_;
    size_t pos_;
    uint32_t range_ = 0xFFFFFFFFu;
    uint32_t code_ = 0;
};

struct BitEst {
    uint16_t p1 = 32768;
    uint8_t cnt = 0;

    inline uint32_t prob12() const {
        uint32_t p = p1 >> 4;
        return p < 1 ? 1 : (p >= PONE ? PONE - 1 : p);
    }

    inline uint32_t prob12_deadzone(int thresh = 1500) const {
        if (cnt < 8) return 2048;
        int diff = (int)p1 - 32768;
        if (cnt >= 24 && std::abs(diff) < thresh) return 2048;
        if (cnt < 24 && std::abs(diff) < thresh * 2) return 2048;
        return prob12();
    }

    inline void update(int bit, int max_shift = 7) {
        int s;
        if (cnt < 2) s = 1;
        else if (cnt < 6) s = 2;
        else if (cnt < 14) s = 3;
        else if (cnt < 30) s = 4;
        else if (cnt < 64) s = 5;
        else if (cnt < 140) s = 6;
        else s = 7;
        if (s > max_shift) s = max_shift;
        if (cnt < 255) ++cnt;
        if (bit) p1 = (uint16_t)(p1 + ((65536u - p1) >> s));
        else     p1 = (uint16_t)(p1 - (p1 >> s));
    }
};

template <int N>
class LogisticMixer {
public:
    explicit LogisticMixer(int n_mctx = 1, bool global_first = false)
        : n_mctx_(n_mctx), w_((size_t)n_mctx * (N + 1), 0) {
        for (int c = 0; c < n_mctx; ++c) {
            if (global_first && N >= 2) {
                w_[(size_t)c * (N + 1) + 0] = 160;
                w_[(size_t)c * (N + 1) + 1] = 64;
                int rem = (N > 2) ? std::max(8, 32 / (N - 2)) : 0;
                for (int i = 2; i < N; ++i) w_[(size_t)c * (N + 1) + i] = (int16_t)rem;
            } else {
                int w0 = std::max(16, 256 / N);
                for (int i = 0; i < N; ++i) w_[(size_t)c * (N + 1) + i] = (int16_t)w0;
            }
            w_[(size_t)c * (N + 1) + N] = 0;
        }
    }

    inline std::pair<uint32_t, int> predict(int mctx, const int16_t (&s)[N]) const {
        const int16_t* wt = &w_[(size_t)mctx * (N + 1)];
        int64_t sum = (int64_t)wt[N] * 256;
        for (int i = 0; i < N; ++i) sum += (int64_t)wt[i] * s[i];
        int x = (int)(sum >> 8);
        if (x < -2047) x = -2047;
        if (x > 2047) x = 2047;
        return {lut().sq(x), x};
    }

    inline void update(int mctx, const int16_t (&s)[N], uint32_t p1, int bit, int lr_shift = 15) {
        int16_t* wt = &w_[(size_t)mctx * (N + 1)];
        int err = ((bit << PBITS) - (int)p1);
        for (int i = 0; i < N; ++i) {
            int64_t delta = ((int64_t)err * s[i]) >> lr_shift;
            int nw = (int)wt[i] + (int)delta;
            if (nw < -2048) nw = -2048;
            if (nw > 4096) nw = 4096;
            wt[i] = (int16_t)nw;
        }
        int nb = (int)wt[N] + (err >> (lr_shift - 7));
        if (nb < -1024) nb = -1024;
        if (nb > 1024) nb = 1024;
        wt[N] = (int16_t)nb;
    }

private:
    int n_mctx_;
    std::vector<int16_t> w_;
};

class SseTable {
public:
    static constexpr int BINS = 33;
    explicit SseTable(int n_ctx = 1)
        : n_ctx_(n_ctx), tab_((size_t)n_ctx * BINS) {
        for (int c = 0; c < n_ctx; ++c) {
            for (int i = 0; i < BINS; ++i) {
                int x = (i - 16) * 128;
                tab_[(size_t)c * BINS + i] = (uint16_t)(lut().sq(x) << 4);
            }
        }
    }

    inline uint32_t map(int ctx, int logit, int& out_idx, int& out_w) const {
        int d = logit + 2048;
        if (d < 0) d = 0;
        if (d > 4095) d = 4095;
        int idx = d >> 7;
        int w = d & 127;
        out_idx = ctx * BINS + idx;
        out_w = w;
        uint32_t p0 = tab_[(size_t)out_idx];
        uint32_t p1 = tab_[(size_t)(out_idx + 1)];
        uint32_t p = ((p0 * (128 - w) + p1 * w) >> 11);
        return p < 1 ? 1 : (p >= PONE ? PONE - 1 : p);
    }

    inline void update(int idx, int bit, int shift = 5) {
        uint32_t target = bit ? 65535u : 0u;
        auto upd = [&](int k, int sh) {
            int p = (int)tab_[(size_t)k];
            p += ((int)target - p) >> sh;
            if (p < 16) p = 16;
            if (p > 65519) p = 65519;
            tab_[(size_t)k] = (uint16_t)p;
        };
        upd(idx, shift);
        upd(idx + 1, shift + 1);
    }

private:
    [[maybe_unused]] int n_ctx_;
    std::vector<uint16_t> tab_;
};

// Adaptive Factored Residual Coder:
//   - is_zero: 6-input LogisticMixer + SSE
//   - sign:    6-input LogisticMixer + SSE (fed causal 4-bit sign history via c1!)
//   - k in [0..63]: 24-slot unary + LogisticMixer on normal clouds (optimal smooth hazard rate),
//                   or skewed binary tree when use_tree_k=true (tiny clouds n < 3000 like extra).
//   - mantissa: exact full tree for k <= 6; top-3 modeled bits (24 k-buckets) + dead-zone low bits.
class FactoredResidualCoder {
public:
    static constexpr int MAX_K = 63;
    static constexpr int UNARY_MAX = 24;
    static constexpr int TREE_SLOTS = 67; // 0..2 unary + 3..65 binary tree
    static constexpr int RAW_KEEP_TOP = 3;
    static constexpr int FULL_MODEL_K = 6;

    FactoredResidualCoder(int n0, int n1, int n2, int n3, bool use_tree_k = false)
        : n0_(n0), n1_(n1), n2_(n2), n3_(n3),
          use_tree_k_(use_tree_k),
          kslots_(use_tree_k ? TREE_SLOTS : UNARY_MAX),
          z_m0s_(n0), z_m0f_(n0), z_m1_(n1), z_m2_(n2), z_m3_(n3),
          z_mix_(std::min(n2, 8), true), z_sse_(std::min(n2, 8)),
          s_m0s_(n0), s_m0f_(n0), s_m1_(n1), s_m2_(n2), s_m3_(n3),
          s_mix_(std::min(n2, 8), true), s_sse_(std::min(n2, 8)),
          k_glob_(kslots_),
          k_m0s_((size_t)n0 * kslots_), k_m0f_((size_t)n0 * kslots_),
          k_m1_((size_t)n1 * kslots_), k_m2_((size_t)n2 * kslots_), k_m3_((size_t)n3 * kslots_),
          k_mix_(use_tree_k ? 10 : 16, true), k_sse_(use_tree_k ? 10 : 16),
          m_exact_((size_t)7 * 64),
          m_scale_((size_t)8 * 24 * 8),
          m_regime_((size_t)std::min(n2, 8) * 24 * 8),
          m_glob_((size_t)24 * 8),
          m_low_((size_t)32 * 8) {}

    template <typename Coder, bool IS_ENC>
    inline int64_t code_residual(Coder& rc, int64_t val, int c0, int c1, int c2, int c3) {
        c0 = c0 % n0_; c1 = c1 % n1_; c2 = c2 % n2_; c3 = c3 % n3_;
        const int mc = c2 & (std::min(n2_, 8) - 1);
        const auto& L = lut();

        // 1. is_zero (1 = non-zero)
        int nz = IS_ENC ? (val != 0 ? 1 : 0) : 0;
        {
            BitEst& e0s = z_m0s_[(size_t)c0];
            BitEst& e0f = z_m0f_[(size_t)c0];
            BitEst& e1  = z_m1_[(size_t)c1];
            BitEst& e2  = z_m2_[(size_t)c2];
            BitEst& e3  = z_m3_[(size_t)c3];
            int16_t st[6] = {L.st(z_glob_.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                             L.st(e1.prob12()), L.st(e2.prob12()), L.st(e3.prob12())};
            auto [pmix, xmix] = z_mix_.predict(mc, st);
            int sidx, sw;
            uint32_t psse = z_sse_.map(mc, xmix, sidx, sw);
            uint32_t pfin = (psse * 3 + pmix) >> 2;
            if constexpr (IS_ENC) rc.enc_bit(pfin, nz);
            else nz = rc.dec_bit(pfin);
            z_glob_.update(nz, 7);
            e0s.update(nz, 7); e0f.update(nz, 4); e1.update(nz, 6); e2.update(nz, 6); e3.update(nz, 6);
            z_mix_.update(mc, st, pmix, nz, 15);
            z_sse_.update(sidx, nz, 5);
        }
        if (!nz) return 0;

        // 2. sign (1 = negative)
        int neg = IS_ENC ? (val < 0 ? 1 : 0) : 0;
        {
            BitEst& e0s = s_m0s_[(size_t)c0];
            BitEst& e0f = s_m0f_[(size_t)c0];
            BitEst& e1  = s_m1_[(size_t)c1];
            BitEst& e2  = s_m2_[(size_t)c2];
            BitEst& e3  = s_m3_[(size_t)c3];
            int16_t st[6] = {L.st(s_glob_.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                             L.st(e1.prob12()), L.st(e2.prob12()), L.st(e3.prob12())};
            auto [pmix, xmix] = s_mix_.predict(mc, st);
            int sidx, sw;
            uint32_t psse = s_sse_.map(mc, xmix, sidx, sw);
            uint32_t pfin = (psse * 3 + pmix) >> 2;
            if constexpr (IS_ENC) rc.enc_bit(pfin, neg);
            else neg = rc.dec_bit(pfin);
            s_glob_.update(neg, 7);
            e0s.update(neg, 7); e0f.update(neg, 4); e1.update(neg, 6); e2.update(neg, 6); e3.update(neg, 6);
            s_mix_.update(mc, st, pmix, neg, 15);
            s_sse_.update(sidx, neg, 5);
        }

        // 3. magnitude mag = |val| - 1 >= 0
        uint64_t mag = 0;
        int k = 0;
        if constexpr (IS_ENC) {
            uint64_t av = neg ? (uint64_t)(-(val + 1)) + 1ull : (uint64_t)val;
            mag = av - 1ull;
            k = (mag == 0) ? 0 : (64 - __builtin_clzll(mag));
            if (k > MAX_K) k = MAX_K;
        }

        auto code_k_bit = [&](int slot, int mix_lvl, int bit_in) -> int {
            BitEst& eg  = k_glob_[(size_t)slot];
            BitEst& e0s = k_m0s_[(size_t)c0 * kslots_ + slot];
            BitEst& e0f = k_m0f_[(size_t)c0 * kslots_ + slot];
            BitEst& e1  = k_m1_[(size_t)c1 * kslots_ + slot];
            BitEst& e2  = k_m2_[(size_t)c2 * kslots_ + slot];
            BitEst& e3  = k_m3_[(size_t)c3 * kslots_ + slot];
            int16_t st[6] = {L.st(eg.prob12()), L.st(e0s.prob12()), L.st(e0f.prob12()),
                             L.st(e1.prob12()), L.st(e2.prob12()), L.st(e3.prob12())};
            auto [pmix, xmix] = k_mix_.predict(mix_lvl, st);
            int sidx, sw;
            uint32_t psse = k_sse_.map(mix_lvl, xmix, sidx, sw);
            uint32_t pfin = (psse * 3 + pmix) >> 2;
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(pfin, bit);
            else bit = rc.dec_bit(pfin);
            eg.update(bit, 7);
            e0s.update(bit, 7); e0f.update(bit, 4); e1.update(bit, 6); e2.update(bit, 6); e3.update(bit, 6);
            k_mix_.update(mix_lvl, st, pmix, bit, 15);
            k_sse_.update(sidx, bit, 5);
            return bit;
        };

        if (use_tree_k_) {
            if constexpr (IS_ENC) {
                if (k == 0) { code_k_bit(0, 0, 0); }
                else {
                    code_k_bit(0, 0, 1);
                    if (k == 1) { code_k_bit(1, 1, 0); }
                    else {
                        code_k_bit(1, 1, 1);
                        if (k == 2) { code_k_bit(2, 2, 0); }
                        else {
                            code_k_bit(2, 2, 1);
                            int kv = k - 3;
                            int node = 1;
                            for (int sh = 5; sh >= 0; --sh) {
                                int bit = (kv >> sh) & 1;
                                code_k_bit(2 + node, 3 + (5 - sh), bit);
                                node = (node << 1) | bit;
                            }
                        }
                    }
                }
            } else {
                if (!code_k_bit(0, 0, 0)) k = 0;
                else if (!code_k_bit(1, 1, 0)) k = 1;
                else if (!code_k_bit(2, 2, 0)) k = 2;
                else {
                    int node = 1, kv = 0;
                    for (int sh = 5; sh >= 0; --sh) {
                        int bit = code_k_bit(2 + node, 3 + (5 - sh), 0);
                        kv = (kv << 1) | bit;
                        node = (node << 1) | bit;
                    }
                    k = 3 + kv;
                    if (k > MAX_K) k = MAX_K;
                }
            }
        } else {
            if constexpr (IS_ENC) {
                int u = (k < UNARY_MAX) ? k : UNARY_MAX;
                for (int j = 0; j < u; ++j) code_k_bit(j, j < 15 ? j : 15, 1);
                if (k < UNARY_MAX) code_k_bit(u, u < 15 ? u : 15, 0);
                else rc.enc_raw((uint64_t)(k - UNARY_MAX), 6);
            } else {
                k = 0;
                while (k < UNARY_MAX) {
                    int bit = code_k_bit(k, k < 15 ? k : 15, 0);
                    if (!bit) break;
                    ++k;
                }
                if (k == UNARY_MAX) {
                    k = UNARY_MAX + (int)rc.dec_raw(6);
                    if (k > MAX_K) k = MAX_K;
                }
            }
        }

        if (k == 0) {
            mag = 0;
        } else if (k <= FULL_MODEL_K) {
            int rem_bits = k - 1;
            int sc = std::min(7, (c0 * 8) / n0_);
            int kb = k - 1;
            uint32_t tree = 1;
            uint64_t rem = 0;
            for (int t = 0; t < rem_bits; ++t) {
                int bit_pos = rem_bits - 1 - t;
                BitEst& bex = m_exact_[(size_t)k * 64 + tree];
                uint32_t p1 = bex.prob12();
                if (t < 3) {
                    BitEst& bs = m_scale_[((size_t)sc * 24 + kb) * 8 + tree];
                    p1 = (p1 * 3 + bs.prob12()) >> 2;
                    int bit;
                    if constexpr (IS_ENC) { bit = (int)((mag >> bit_pos) & 1ull); rc.enc_bit(p1, bit); }
                    else { bit = rc.dec_bit(p1); rem = (rem << 1) | (uint64_t)bit; }
                    bex.update(bit, 7);
                    bs.update(bit, 7);
                    tree = (tree << 1) | (uint32_t)bit;
                } else {
                    int bit;
                    if constexpr (IS_ENC) { bit = (int)((mag >> bit_pos) & 1ull); rc.enc_bit(p1, bit); }
                    else { bit = rc.dec_bit(p1); rem = (rem << 1) | (uint64_t)bit; }
                    bex.update(bit, 7);
                    tree = (tree << 1) | (uint32_t)bit;
                }
            }
            if constexpr (!IS_ENC) mag = (1ull << rem_bits) | rem;
        } else {
            int rem_bits = k - 1;
            int modeled = std::min(rem_bits, RAW_KEEP_TOP);
            int kb = (k - 1) < 23 ? (k - 1) : 23;
            int sc = std::min(7, (c0 * 8) / n0_);
            int r2 = c2 & (std::min(n2_, 8) - 1);
            uint32_t tree = 1;
            uint64_t rem = 0;
            int prev2 = 0;
            for (int t = 0; t < modeled; ++t) {
                int bit_pos = rem_bits - 1 - t;
                BitEst& bs = m_scale_[((size_t)sc * 24 + kb) * 8 + tree];
                BitEst& br = m_regime_[((size_t)r2 * 24 + kb) * 8 + tree];
                BitEst& bg = m_glob_[(size_t)kb * 8 + tree];
                uint32_t p1 = (bs.prob12() * 2 + br.prob12() + bg.prob12()) >> 2;
                int bit;
                if constexpr (IS_ENC) {
                    bit = (int)((mag >> bit_pos) & 1ull);
                    rc.enc_bit(p1, bit);
                } else {
                    bit = rc.dec_bit(p1);
                    rem = (rem << 1) | (uint64_t)bit;
                }
                bs.update(bit, 7);
                br.update(bit, 7);
                bg.update(bit, 7);
                tree = (tree << 1) | (uint32_t)bit;
                prev2 = ((prev2 << 1) | bit) & 3;
            }
            int dz_thresh = low_structured_ ? 450 : 1500;
            for (int bit_pos = rem_bits - modeled - 1; bit_pos >= 0; --bit_pos) {
                int bp_idx = bit_pos < 31 ? bit_pos : 31;
                BitEst& bl = m_low_[(size_t)bp_idx * 8 + (prev2 & 7)];
                if (!low_structured_ && bl.cnt >= 24 && std::abs((int)bl.p1 - 32768) > 3200) {
                    low_structured_ = true;
                    dz_thresh = 450;
                }
                uint32_t p1 = bl.prob12_deadzone(dz_thresh);
                int bit;
                if constexpr (IS_ENC) {
                    bit = (int)((mag >> bit_pos) & 1ull);
                    if (p1 == 2048) rc.enc_raw((uint64_t)bit, 1);
                    else            rc.enc_bit(p1, bit);
                } else {
                    bit = (p1 == 2048) ? (int)rc.dec_raw(1) : rc.dec_bit(p1);
                    rem = (rem << 1) | (uint64_t)bit;
                }
                bl.update(bit, 7);
                prev2 = ((prev2 << 1) | bit) & 7;
            }
            if constexpr (!IS_ENC) mag = (1ull << rem_bits) | rem;
        }

        if constexpr (IS_ENC) return val;
        uint64_t av = mag + 1ull;
        return neg ? -(int64_t)(av - 1ull) - 1 : (int64_t)av;
    }

    inline void encode(RangeEnc& rc, int64_t val, int c0, int c1, int c2, int c3) {
        code_residual<RangeEnc, true>(rc, val, c0, c1, c2, c3);
    }
    inline int64_t decode(RangeDec& rc, int c0, int c1, int c2, int c3) {
        return code_residual<RangeDec, false>(rc, 0, c0, c1, c2, c3);
    }

private:
    int n0_, n1_, n2_, n3_;
    bool use_tree_k_;
    int kslots_;
    BitEst z_glob_, s_glob_;
    std::vector<BitEst> z_m0s_, z_m0f_, z_m1_, z_m2_, z_m3_;
    LogisticMixer<6> z_mix_;
    SseTable z_sse_;

    std::vector<BitEst> s_m0s_, s_m0f_, s_m1_, s_m2_, s_m3_;
    LogisticMixer<6> s_mix_;
    SseTable s_sse_;

    std::vector<BitEst> k_glob_;
    std::vector<BitEst> k_m0s_, k_m0f_, k_m1_, k_m2_, k_m3_;
    LogisticMixer<6> k_mix_;
    SseTable k_sse_;

    std::vector<BitEst> m_exact_, m_scale_, m_regime_, m_glob_, m_low_;
    bool low_structured_ = false;
};

// ============================================================================
// Ultra-Fast Lightweight Factored Residual Coder (--profile fast):
//   - Zero LogisticMixer / zero SseTable / zero stretch-squash LUTs!
//   - Direct 2-to-3 table weighted BitEst blend (~8-10x faster encode & decode!)
//   - Same exact bit-exact sign-separated + deadzone architecture.
// ============================================================================
class FastResidualCoder {
public:
    static constexpr int MAX_K = 63;
    static constexpr int UNARY_MAX = 20;

    FastResidualCoder(int n0, int n1, int n2, int n3)
        : n0_(std::max(1, n0)), n1_(std::max(1, n1)), n2_(std::max(1, n2)), n3_(std::max(1, n3)),
          z0_(n0_), z1_(n2_),
          s0_(n1_), s1_(n0_),
          k0_((size_t)n0_ * UNARY_MAX), k1_((size_t)n1_ * UNARY_MAX), k2_((size_t)n2_ * UNARY_MAX),
          m_top_((size_t)24 * 8) {}

    template <typename Coder, bool IS_ENC>
    inline int64_t code_residual(Coder& rc, int64_t val, int c0, int c1, int c2, int /*c3*/) {
        c0 = c0 % n0_; c1 = c1 % n1_; c2 = c2 % n2_;

        // 1. is_zero
        int nz = IS_ENC ? (val != 0 ? 1 : 0) : 0;
        {
            BitEst& e0 = z0_[(size_t)c0];
            BitEst& e1 = z1_[(size_t)c2];
            uint32_t p = (e0.prob12() * 3 + e1.prob12()) >> 2;
            if constexpr (IS_ENC) rc.enc_bit(p, nz);
            else nz = rc.dec_bit(p);
            e0.update(nz, 6); e1.update(nz, 6);
        }
        if (!nz) return 0;

        // 2. sign (c1 = 4-bit sign history!)
        int neg = IS_ENC ? (val < 0 ? 1 : 0) : 0;
        {
            BitEst& e0 = s0_[(size_t)c1];
            BitEst& e1 = s1_[(size_t)c0];
            uint32_t p = (e0.prob12() * 3 + e1.prob12()) >> 2;
            if constexpr (IS_ENC) rc.enc_bit(p, neg);
            else neg = rc.dec_bit(p);
            e0.update(neg, 6); e1.update(neg, 6);
        }

        // 3. magnitude mag = |val| - 1
        uint64_t mag = 0;
        int k = 0;
        if constexpr (IS_ENC) {
            uint64_t av = neg ? (uint64_t)(-(val + 1)) + 1ull : (uint64_t)val;
            mag = av - 1ull;
            k = (mag == 0) ? 0 : (64 - __builtin_clzll(mag));
            if (k > MAX_K) k = MAX_K;
        }

        auto code_k_bit = [&](int j, int bit_in) -> int {
            BitEst& e0 = k0_[(size_t)c0 * UNARY_MAX + j];
            BitEst& e1 = k1_[(size_t)c1 * UNARY_MAX + j];
            BitEst& e2 = k2_[(size_t)c2 * UNARY_MAX + j];
            uint32_t p = (e0.prob12() * 2 + e1.prob12() + e2.prob12()) >> 2;
            int bit = bit_in;
            if constexpr (IS_ENC) rc.enc_bit(p, bit);
            else bit = rc.dec_bit(p);
            e0.update(bit, 6); e1.update(bit, 6); e2.update(bit, 6);
            return bit;
        };

        if constexpr (IS_ENC) {
            int u = (k < UNARY_MAX) ? k : UNARY_MAX;
            for (int j = 0; j < u; ++j) code_k_bit(j, 1);
            if (k < UNARY_MAX) code_k_bit(u, 0);
            else rc.enc_raw((uint64_t)(k - UNARY_MAX), 6);
        } else {
            k = 0;
            while (k < UNARY_MAX) {
                if (!code_k_bit(k, 0)) break;
                ++k;
            }
            if (k == UNARY_MAX) {
                k = UNARY_MAX + (int)rc.dec_raw(6);
                if (k > MAX_K) k = MAX_K;
            }
        }

        if (k == 0) {
            mag = 0;
        } else {
            int rem_bits = k - 1;
            int modeled = std::min(rem_bits, 3);
            int kb = (k - 1) < 23 ? (k - 1) : 23;
            uint32_t tree = 1;
            uint64_t rem = 0;
            for (int t = 0; t < modeled; ++t) {
                int bit_pos = rem_bits - 1 - t;
                BitEst& bm = m_top_[(size_t)kb * 8 + tree];
                int bit;
                if constexpr (IS_ENC) {
                    bit = (int)((mag >> bit_pos) & 1ull);
                    rc.enc_bit(bm.prob12(), bit);
                } else {
                    bit = rc.dec_bit(bm.prob12());
                    rem = (rem << 1) | (uint64_t)bit;
                }
                bm.update(bit, 7);
                tree = (tree << 1) | (uint32_t)bit;
            }
            int raw_rem = rem_bits - modeled;
            if (raw_rem > 0) {
                if constexpr (IS_ENC) {
                    uint64_t mask = (raw_rem == 64) ? ~0ull : ((1ull << raw_rem) - 1ull);
                    rc.enc_raw(mag & mask, raw_rem);
                } else {
                    rem = (rem << raw_rem) | rc.dec_raw(raw_rem);
                }
            }
            if constexpr (!IS_ENC) mag = (1ull << rem_bits) | rem;
        }

        if constexpr (IS_ENC) return val;
        uint64_t av = mag + 1ull;
        return neg ? -(int64_t)(av - 1ull) - 1 : (int64_t)av;
    }

private:
    int n0_, n1_, n2_, n3_;
    std::vector<BitEst> z0_, z1_, s0_, s1_, k0_, k1_, k2_, m_top_;
};

} // namespace pcc3
