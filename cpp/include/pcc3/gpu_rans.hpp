// PCC3 GPU-Native Pure-Integer Deterministic rANS & Tokenizer Core
// Shared __host__ __device__ header: compiles identically with g++/clang++ and nvcc.
// Guarantees 100% bit-exact CPU <-> GPU SHA-256 determinism (zero libm, zero floats).
#pragma once
#include <cstdint>
#include <cstddef>

#ifdef __CUDACC__
#define PCC3_HD __host__ __device__
#define PCC3_FORCEINLINE __forceinline__
#else
#define PCC3_HD
#define PCC3_FORCEINLINE inline
#endif

namespace pcc3_gpu {

static constexpr uint32_t RANS_PROB_BITS = 11;
static constexpr uint32_t RANS_M         = 1u << RANS_PROB_BITS; // 2048
static constexpr uint32_t RANS_MASK      = RANS_M - 1u;          // 2047
static constexpr uint32_t RANS_L         = 1u << 16;             // 65536

static constexpr uint32_t RES_SYMS       = 64;
static constexpr uint32_t BYTE_SYMS      = 256;

// Portable pure-integer clz64 (x > 0)
PCC3_HD PCC3_FORCEINLINE int clz64_u(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll((long long)x);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    if ((x & 0xFFFFFFFF00000000ull) == 0) { n += 32; x <<= 32; }
    if ((x & 0xFFFF000000000000ull) == 0) { n += 16; x <<= 16; }
    if ((x & 0xFF00000000000000ull) == 0) { n += 8;  x <<= 8;  }
    if ((x & 0xF000000000000000ull) == 0) { n += 4;  x <<= 4;  }
    if ((x & 0xC000000000000000ull) == 0) { n += 2;  x <<= 2;  }
    if ((x & 0x8000000000000000ull) == 0) { n += 1; }
    return n;
#endif
}

PCC3_HD PCC3_FORCEINLINE int ilog2_abs_i64(int64_t v) {
    uint64_t a = (v < 0) ? ((uint64_t)(-(v + 1)) + 1ull) : (uint64_t)v;
    return (a == 0) ? 0 : (64 - clz64_u(a));
}

PCC3_HD PCC3_FORCEINLINE int64_t abs_i64(int64_t v) {
    return (v < 0) ? -v : v;
}

PCC3_HD PCC3_FORCEINLINE int32_t bit_cost_q8(int64_t v) {
    uint64_t a = (v < 0) ? ((uint64_t)(-(v + 1)) + 1ull) : (uint64_t)v;
    if (a == 0) return 0;
    int bl = 64 - clz64_u(a);
    int top = (bl >= 5) ? (int)((a >> (bl - 5)) & 15u) : (int)((a << (5 - bl)) & 15u);
    return (bl << 8) + (top << 4);
}

// ============================================================================
// Pure-integer 64-symbol lossless residual tokenizer (covers full int64_t)
//   sym = 0       : val = 0
//   sym = 1..30   : exact signed +1, -1, +2, -2, ..., +15, -15 (0 extra bits)
//   sym = 31..62  : |val| in [16 .. 2^20 - 1], bl in [5..20], neg in {0,1}
//                   extra = |val| & ((1 << (bl-1)) - 1), nbits = bl - 1 (4..19)
//   sym = 63      : escape for |val| >= 2^20:
//                   writes 7-bit header ((neg << 6) | (bl - 21)) + (bl-1)-bit rem
// ============================================================================
struct ResTok {
    uint8_t  sym;
    uint8_t  nbits;      // for sym in [31..62]: 4..19; for sym==63: bl-1 (20..63)
    uint8_t  esc_hdr;    // for sym==63: (neg << 6) | (bl - 21)
    uint64_t extra;
};

PCC3_HD PCC3_FORCEINLINE ResTok encode_res_tok(int64_t val) {
    ResTok t{0, 0, 0, 0};
    if (val == 0) return t;
    uint32_t neg = (val < 0) ? 1u : 0u;
    uint64_t av = neg ? ((uint64_t)(-(val + 1)) + 1ull) : (uint64_t)val;
    if (av <= 15ull) {
        t.sym = (uint8_t)(((uint32_t)(av - 1ull) << 1) + 1u + neg);
        return t;
    }
    int bl = 64 - clz64_u(av); // >= 5, <= 64
    if (bl <= 20) {
        t.sym   = (uint8_t)(31u + ((uint32_t)(bl - 5) << 1) + neg);
        t.nbits = (uint8_t)(bl - 1);
        t.extra = av & ((1ull << t.nbits) - 1ull);
        return t;
    }
    t.sym     = 63u;
    t.nbits   = (uint8_t)(bl - 1); // 20..63
    t.esc_hdr = (uint8_t)((neg << 6) | (uint32_t)(bl - 21));
    t.extra   = (t.nbits == 63) ? (av & 0x7FFFFFFFFFFFFFFFull) : (av & ((1ull << t.nbits) - 1ull));
    return t;
}

// Context bucket from previous residual magnitude (2 or 4 contexts)
PCC3_HD PCC3_FORCEINLINE uint32_t res_ctx2(int64_t prev_e) {
    uint64_t a = (prev_e < 0) ? ((uint64_t)(-(prev_e + 1)) + 1ull) : (uint64_t)prev_e;
    return (a >= 4ull) ? 1u : 0u;
}

PCC3_HD PCC3_FORCEINLINE uint32_t res_ctx4(int64_t prev_e) {
    uint64_t a = (prev_e < 0) ? ((uint64_t)(-(prev_e + 1)) + 1ull) : (uint64_t)prev_e;
    if (a == 0ull) return 0u;
    if (a <= 3ull) return 1u;
    if (a <= 31ull) return 2u;
    return 3u;
}

// ============================================================================
// Pure-integer forward bit buffer (uint32_t words) for extra tail bits
// ============================================================================
struct BitWriter32 {
    uint32_t* buf;
    uint32_t  wpos;
    uint64_t  acc;
    uint32_t  nbits;

    PCC3_HD PCC3_FORCEINLINE void init(uint32_t* p) {
        buf = p; wpos = 0; acc = 0; nbits = 0;
    }
    PCC3_HD PCC3_FORCEINLINE void put(uint64_t v, uint32_t n) {
        if (n == 0) return;
        // Split if n > 32 so acc never overflows 64 bits
        if (n > 32) {
            put(v & 0xFFFFFFFFull, 32);
            v >>= 32;
            n -= 32;
        }
        acc |= (v << nbits);
        nbits += n;
        if (nbits >= 32) {
            buf[wpos++] = (uint32_t)(acc & 0xFFFFFFFFull);
            acc >>= 32;
            nbits -= 32;
        }
    }
    PCC3_HD PCC3_FORCEINLINE uint32_t finish() {
        if (nbits > 0) {
            buf[wpos++] = (uint32_t)(acc & 0xFFFFFFFFull);
            acc = 0;
            nbits = 0;
        }
        return wpos;
    }
};

struct BitReader32 {
    const uint32_t* buf;
    uint32_t        rpos;
    uint64_t        acc;
    uint32_t        nbits;

    PCC3_HD PCC3_FORCEINLINE void init(const uint32_t* p) {
        buf = p; rpos = 0; acc = 0; nbits = 0;
    }
    PCC3_HD PCC3_FORCEINLINE uint64_t get(uint32_t n) {
        if (n == 0) return 0;
        if (n > 32) {
            uint64_t lo = get(32);
            uint64_t hi = get(n - 32);
            return lo | (hi << 32);
        }
        if (nbits < n) {
            acc |= ((uint64_t)buf[rpos++]) << nbits;
            nbits += 32;
        }
        uint64_t mask = (n == 32) ? 0xFFFFFFFFull : ((1ull << n) - 1ull);
        uint64_t out = acc & mask;
        acc >>= n;
        nbits -= n;
        return out;
    }
};

PCC3_HD PCC3_FORCEINLINE void write_res_extra(BitWriter32& bw, const ResTok& t) {
    if (t.sym <= 30u) return;
    if (t.sym < 63u) {
        bw.put(t.extra, t.nbits);
    } else {
        bw.put((uint64_t)t.esc_hdr, 7u);
        bw.put(t.extra, t.nbits);
    }
}

PCC3_HD PCC3_FORCEINLINE int64_t decode_res_from_sym(uint8_t sym, BitReader32& br) {
    if (sym == 0u) return 0;
    if (sym <= 30u) {
        uint32_t m = (uint32_t)(sym - 1u);
        uint32_t neg = m & 1u;
        int64_t av = (int64_t)((m >> 1) + 1u);
        return neg ? -av : av;
    }
    if (sym < 63u) {
        uint32_t m = (uint32_t)(sym - 31u);
        uint32_t neg = m & 1u;
        uint32_t bl  = (m >> 1) + 5u;
        uint32_t nb  = bl - 1u;
        uint64_t rem = br.get(nb);
        uint64_t av  = (1ull << nb) | rem;
        return neg ? -(int64_t)av : (int64_t)av;
    }
    uint32_t hdr = (uint32_t)br.get(7u);
    uint32_t neg = (hdr >> 6) & 1u;
    uint32_t bl  = (hdr & 63u) + 21u;
    uint32_t nb  = bl - 1u; // 20..63
    uint64_t rem = br.get(nb);
    uint64_t av  = (1ull << nb) | rem;
    if (neg) {
        if (av == 0x8000000000000000ull) return (-9223372036854775807ll - 1ll);
        return -(int64_t)av;
    }
    return (int64_t)av;
}

// ============================================================================
// Pure-integer deterministic frequency normalization to exact sum = RANS_M (4096)
// Identical on CPU & GPU (zero floating-point, fixed tie-breaking).
// ============================================================================
template <uint32_t S>
PCC3_HD inline void normalize_freqs_4096(const uint32_t* hist, uint16_t* freq, uint16_t* cdf) {
    uint64_t total = 0;
    uint32_t nz = 0;
    uint32_t last_nz = 0;
    for (uint32_t s = 0; s < S; ++s) {
        total += hist[s];
        if (hist[s] > 0) { ++nz; last_nz = s; }
        freq[s] = 0;
    }
    if (total == 0) {
        freq[0] = (uint16_t)RANS_M;
    } else if (nz == 1) {
        freq[last_nz] = (uint16_t)RANS_M;
    } else {
        uint32_t sum_f = 0;
        for (uint32_t s = 0; s < S; ++s) {
            if (hist[s] > 0) {
                uint32_t f = (uint32_t)(((uint64_t)hist[s] * (uint64_t)RANS_M) / total);
                if (f == 0) f = 1u;
                freq[s] = (uint16_t)f;
                sum_f += f;
            }
        }
        // Greedy KL-optimal integer adjustment (strictly bounded <= S iterations)
        while (sum_f < RANS_M) {
            uint32_t best = 0;
            bool found = false;
            for (uint32_t s = 0; s < S; ++s) {
                if (hist[s] == 0) continue;
                if (!found) { best = s; found = true; continue; }
                // Compare hist[s] / freq[s] > hist[best] / freq[best]
                uint64_t lhs = (uint64_t)hist[s] * (uint64_t)freq[best];
                uint64_t rhs = (uint64_t)hist[best] * (uint64_t)freq[s];
                if (lhs > rhs) best = s;
            }
            freq[best]++;
            sum_f++;
        }
        while (sum_f > RANS_M) {
            uint32_t best = 0;
            bool found = false;
            for (uint32_t s = 0; s < S; ++s) {
                if (freq[s] <= 1u) continue;
                if (!found) { best = s; found = true; continue; }
                // Minimize loss: pick smallest hist[s] / (freq[s] - 1)
                uint64_t lhs = (uint64_t)hist[s] * (uint64_t)(freq[best] - 1u);
                uint64_t rhs = (uint64_t)hist[best] * (uint64_t)(freq[s] - 1u);
                if (lhs < rhs || (lhs == rhs && s > best)) best = s;
            }
            freq[best]--;
            sum_f--;
        }
    }
    uint16_t acc = 0;
    for (uint32_t s = 0; s < S; ++s) {
        cdf[s] = acc;
        acc = (uint16_t)(acc + freq[s]);
    }
}

template <uint32_t S>
PCC3_HD inline void build_sym_lut(const uint16_t* freq, const uint16_t* cdf, uint8_t* sym_lut) {
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t f = freq[s];
        uint32_t c = cdf[s];
        for (uint32_t j = 0; j < f; ++j) {
            sym_lut[c + j] = (uint8_t)s;
        }
    }
}

// ============================================================================
// Pure-integer 32-bit rANS step (16-bit renorm, M=4096, zero division decode!)
// ============================================================================
PCC3_HD PCC3_FORCEINLINE void rans_enc_step(
    uint32_t& state, uint16_t freq, uint16_t cdf,
    uint16_t* out_words, uint32_t& n_words)
{
    if (freq < RANS_M) {
        // M = 2048 (2^11), L = 2^16, b = 2^16 => x_max = ((L/M)*b)*freq = (32<<16)*freq = freq << 21
        uint32_t x_max = ((uint32_t)freq) << (32u - RANS_PROB_BITS);
        if (state >= x_max) {
            out_words[n_words++] = (uint16_t)(state & 0xFFFFu);
            state >>= 16;
        }
        uint32_t q = state / (uint32_t)freq;
        uint32_t r = state - q * (uint32_t)freq;
        state = (q << RANS_PROB_BITS) + r + (uint32_t)cdf;
    }
}

PCC3_HD PCC3_FORCEINLINE uint8_t rans_dec_step(
    uint32_t& state,
    const uint8_t* sym_lut, const uint16_t* freq, const uint16_t* cdf,
    const uint16_t* in_words, uint32_t& pos)
{
    uint32_t slot = state & RANS_MASK;
    uint8_t  sym  = sym_lut[slot];
    uint32_t f    = (uint32_t)freq[sym];
    uint32_t c    = (uint32_t)cdf[sym];
    state = f * (state >> RANS_PROB_BITS) + (slot - c);
    if (state < RANS_L) {
        state = (state << 16) | (uint32_t)in_words[--pos];
    }
    return sym;
}

// Compact 12-bit serialization for a frequency table of S symbols (S = 64 or 256)
// Format: (S/64) x uint64_t presence masks, then packed 12-bit (freq[s]-1) for set bits.
template <uint32_t S>
inline uint32_t pack_freq_table(const uint16_t* freq, uint8_t* dst) {
    constexpr uint32_t NW = S / 64;
    uint32_t pos = 0;
    uint16_t vals[S];
    uint32_t nnz = 0;
    for (uint32_t w = 0; w < NW; ++w) {
        uint64_t mask = 0;
        for (uint32_t b = 0; b < 64; ++b) {
            uint32_t s = w * 64 + b;
            if (freq[s] > 0) {
                mask |= (1ull << b);
                vals[nnz++] = (uint16_t)(freq[s] - 1u);
            }
        }
        for (int k = 0; k < 8; ++k) dst[pos++] = (uint8_t)((mask >> (k * 8)) & 0xFFu);
    }
    // Pack pairs of 12-bit values into 3 bytes
    uint32_t i = 0;
    for (; i + 1 < nnz; i += 2) {
        uint32_t a = vals[i] & 0xFFFu;
        uint32_t b = vals[i + 1] & 0xFFFu;
        dst[pos++] = (uint8_t)(a & 0xFFu);
        dst[pos++] = (uint8_t)(((a >> 8) & 0x0Fu) | ((b & 0x0Fu) << 4));
        dst[pos++] = (uint8_t)((b >> 4) & 0xFFu);
    }
    if (i < nnz) {
        uint32_t a = vals[i] & 0xFFFu;
        dst[pos++] = (uint8_t)(a & 0xFFu);
        dst[pos++] = (uint8_t)((a >> 8) & 0x0Fu);
    }
    return pos;
}

template <uint32_t S>
PCC3_HD inline uint32_t unpack_freq_table(const uint8_t* src, uint16_t* freq, uint16_t* cdf) {
    constexpr uint32_t NW = S / 64;
    uint32_t pos = 0;
    uint64_t masks[NW];
    uint32_t nnz = 0;
    for (uint32_t w = 0; w < NW; ++w) {
        uint64_t m = 0;
        for (int k = 0; k < 8; ++k) m |= ((uint64_t)src[pos++]) << (k * 8);
        masks[w] = m;
        for (uint32_t b = 0; b < 64; ++b) {
            if ((m >> b) & 1ull) ++nnz;
        }
    }
    uint16_t vals[S];
    uint32_t i = 0;
    for (; i + 1 < nnz; i += 2) {
        uint32_t b0 = src[pos++], b1 = src[pos++], b2 = src[pos++];
        vals[i]     = (uint16_t)((b0 | ((b1 & 0x0Fu) << 8)) + 1u);
        vals[i + 1] = (uint16_t)((((b1 >> 4) & 0x0Fu) | (b2 << 4)) + 1u);
    }
    if (i < nnz) {
        uint32_t b0 = src[pos++], b1 = src[pos++];
        vals[i] = (uint16_t)((b0 | ((b1 & 0x0Fu) << 8)) + 1u);
    }
    uint32_t vi = 0;
    uint16_t acc = 0;
    for (uint32_t w = 0; w < NW; ++w) {
        uint64_t m = masks[w];
        for (uint32_t b = 0; b < 64; ++b) {
            uint32_t s = w * 64 + b;
            uint16_t f = ((m >> b) & 1ull) ? vals[vi++] : 0u;
            freq[s] = f;
            cdf[s] = acc;
            acc = (uint16_t)(acc + f);
        }
    }
    return pos;
}

} // namespace pcc3_gpu
