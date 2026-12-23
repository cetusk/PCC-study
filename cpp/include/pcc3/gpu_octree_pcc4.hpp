// PCC4 Track C — 100% Pure-Integer Deterministic GPU-Parallel Order-Free 3D Geometry Codec
//   - Shared __host__ __device__ header (compiles identically under g++, clang++, and nvcc!)
//   - Zero external learned weights, zero floats, zero libm on BOTH encode and decode!
//   - 8-Phase Global Checkerboard Octree + 2-Color Parent-Parity Sub-Waves
//   - Full 20 exact S_3 face-topology classes x NF=96 (24 x __dp4a on sm_61+ GPUs!)
//   - 2-Stage Nonlinear Residual Calibration LUT (nl1[512] + nl2[128]) + Rice-k=2 model packing
//   - Persistent 256-Stream (8-Warp) 11-bit Binary rANS (ZERO per-phase / per-level flush!)
//   - Parallel GPU-IDCM for sparse clouds + exact duplicate multiplicity support
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define PCC4_HD __host__ __device__
#define PCC4_FI __forceinline__
#else
#define PCC4_HD
#define PCC4_FI inline
#endif

namespace pcc4_gpu {

static constexpr uint32_t BRANS_BITS = 11;
static constexpr uint32_t BRANS_M    = 1u << BRANS_BITS; // 2048
static constexpr uint32_t BRANS_MASK = BRANS_M - 1u;
static constexpr uint32_t BRANS_L    = 1u << 16;         // 65536
static constexpr uint32_t BRANS_S    = 256;              // 8 full GPU warps (1.5 KB flush total!)

static constexpr int OCT_NF    = 96; // 24 x __dp4a!
static constexpr int OCT_N_CLS = 20; // Full 20 exact S_3 face topologies!

PCC4_HD PCC4_FI uint64_t dilate3_u21(uint32_t v) {
    uint64_t x = v & 0x1FFFFFu;
    x = (x | (x << 32)) & 0x1F00000000FFFFull;
    x = (x | (x << 16)) & 0x1F0000FF0000FFull;
    x = (x | (x << 8))  & 0x100F00F00F00F00Full;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ull;
    x = (x | (x << 2))  & 0x1249249249249249ull;
    return x;
}

PCC4_HD PCC4_FI uint32_t compact3_u21(uint64_t x) {
    x &= 0x1249249249249249ull;
    x = (x ^ (x >> 2))  & 0x10C30C30C30C30C3ull;
    x = (x ^ (x >> 4))  & 0x100F00F00F00F00Full;
    x = (x ^ (x >> 8))  & 0x1F0000FF0000FFull;
    x = (x ^ (x >> 16)) & 0x1F00000000FFFFull;
    x = (x ^ (x >> 32)) & 0x1FFFFFu;
    return (uint32_t)x;
}

PCC4_HD PCC4_FI uint64_t morton3_u21(uint32_t x, uint32_t y, uint32_t z) {
    return (dilate3_u21(x) << 2) | (dilate3_u21(y) << 1) | dilate3_u21(z);
}

PCC4_HD PCC4_FI int32_t find_morton_sorted(const uint64_t* keys, uint32_t M, uint64_t target, uint32_t hint) {
    if (M == 0) return -1;
    if (keys[hint] == target) return (int32_t)hint;
    if (target > keys[hint]) {
        uint32_t hi = (hint + 8u < M) ? (hint + 8u) : (M - 1u);
        if (keys[hi] >= target) {
            uint32_t lo = hint + 1u;
            while (lo <= hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (keys[mid] < target) lo = mid + 1u;
                else if (keys[mid] > target) { if (mid == 0) return -1; hi = mid - 1u; }
                else return (int32_t)mid;
            }
            return -1;
        }
        uint32_t lo = hi + 1u;
        hi = M;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (keys[mid] < target) lo = mid + 1u;
            else hi = mid;
        }
        return (lo < M && keys[lo] == target) ? (int32_t)lo : -1;
    } else {
        uint32_t lo = (hint >= 8u) ? (hint - 8u) : 0u;
        if (keys[lo] <= target) {
            uint32_t hi = hint;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (keys[mid] < target) lo = mid + 1u;
                else hi = mid;
            }
            return (lo < M && keys[lo] == target) ? (int32_t)lo : -1;
        }
        uint32_t hi = lo;
        lo = 0u;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (keys[mid] < target) lo = mid + 1u;
            else hi = mid;
        }
        return (lo < M && keys[lo] == target) ? (int32_t)lo : -1;
    }
}

// 100% Pure-Integer Deterministic Sigmoid & Logit LUTs (ZERO libm, bit-exact across CPU & CUDA!)
struct PureIntSigLut {
    uint16_t sig[1025]; // Q6 logit x in [-512..+512] -> prob in [1..2047]
    int16_t  lgt[2048]; // prob p in [1..2047] -> Q6 logit in [-512..+512]
    PureIntSigLut() {
        auto exp2_q16 = [](int32_t q16_x) -> uint64_t {
            int32_t ip = q16_x >> 16;
            if (ip >= 14) return 1ull << 30;
            uint64_t f = (uint64_t)(q16_x & 0xFFFF);
            uint64_t f2 = (f * f) >> 16;
            uint64_t f3 = (f2 * f) >> 16;
            uint64_t f4 = (f3 * f) >> 16;
            uint64_t frac = 65536ull + ((45426ull * f) >> 16) + ((15743ull * f2) >> 16)
                          + ((3637ull * f3) >> 16) + ((630ull * f4) >> 16);
            return frac << ip;
        };
        for (int i = 0; i <= 1024; ++i) {
            int32_t x_q6 = i - 512;
            int32_t ax = (x_q6 < 0) ? -x_q6 : x_q6;
            uint64_t ex = exp2_q16((int32_t)(((int64_t)ax * 94548LL) >> 6));
            uint64_t p_q11 = (x_q6 >= 0)
                ? ((ex * 2048ull + ((ex + 65536ull) >> 1)) / (ex + 65536ull))
                : ((65536ull * 2048ull + ((ex + 65536ull) >> 1)) / (ex + 65536ull));
            if (p_q11 < 1ull) p_q11 = 1ull;
            if (p_q11 > 2047ull) p_q11 = 2047ull;
            sig[i] = (uint16_t)p_q11;
        }
        lgt[0] = -512;
        for (int p = 1; p < 2048; ++p) {
            int lo = 0, hi = 1024;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (sig[mid] < (uint16_t)p) lo = mid + 1;
                else hi = mid;
            }
            lgt[p] = (int16_t)(lo - 512);
        }
    }
    PCC4_HD PCC4_FI uint16_t sq(int32_t x) const {
        if (x < -512) x = -512;
        if (x >  512) x =  512;
        return sig[x + 512];
    }
    PCC4_HD PCC4_FI int16_t st(uint32_t p) const {
        if (p < 1u) p = 1u;
        if (p > 2047u) p = 2047u;
        return lgt[p];
    }
};

inline const PureIntSigLut& oct_sig_lut() { static PureIntSigLut L; return L; }

// Pure-integer bit writer / reader + Rice-k=2 (shared serialization for model + IDCM + duplicates)
struct BitBufW {
    std::vector<uint8_t> buf;
    size_t nbits = 0;
    inline void put_bit(uint32_t b) {
        if ((nbits & 7u) == 0) buf.push_back(0);
        if (b & 1u) buf[nbits >> 3] |= (uint8_t)(1u << (nbits & 7u));
        ++nbits;
    }
    inline void put_bits(uint64_t v, int k) {
        for (int i = k - 1; i >= 0; --i) put_bit((uint32_t)((v >> i) & 1ull));
    }
    inline void put_rice_u32(uint32_t u, int k) {
        uint32_t q = u >> k;
        for (uint32_t i = 0; i < q; ++i) put_bit(1);
        put_bit(0);
        if (k > 0) put_bits(u & ((1u << k) - 1u), k);
    }
    inline void put_rice_i8(int8_t v, int k) {
        uint32_t u = (v >= 0) ? (uint32_t)(v * 2) : (uint32_t)(-v * 2 - 1);
        put_rice_u32(u, k);
    }
    inline void align_byte() { while (nbits & 7u) put_bit(0); }
    inline void put_u32_le(uint32_t v) { align_byte(); for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)((v >> (i * 8)) & 0xFFu)); nbits = buf.size() * 8; }
    inline void put_u64_le(uint64_t v) { align_byte(); for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)((v >> (i * 8)) & 0xFFu)); nbits = buf.size() * 8; }
    inline void put_bytes(const uint8_t* p, size_t n) {
        align_byte();
        buf.insert(buf.end(), p, p + n);
        nbits = buf.size() * 8;
    }
};

struct BitBufR {
    const uint8_t* buf = nullptr;
    size_t len = 0;
    size_t pos = 0;
    bool ok = true;
    inline uint32_t get_bit() {
        if ((pos >> 3) >= len) { ok = false; return 0; }
        uint32_t b = (buf[pos >> 3] >> (pos & 7u)) & 1u;
        ++pos;
        return b;
    }
    inline uint64_t get_bits(int k) {
        uint64_t v = 0;
        for (int i = 0; i < k; ++i) v = (v << 1) | get_bit();
        return v;
    }
    inline uint32_t get_rice_u32(int k) {
        uint32_t q = 0;
        while (ok && get_bit()) ++q;
        uint32_t r = k > 0 ? (uint32_t)get_bits(k) : 0u;
        return (q << k) | r;
    }
    inline int8_t get_rice_i8(int k) {
        uint32_t u = get_rice_u32(k);
        return (int8_t)((u & 1u) ? -((int32_t)(u + 1u) >> 1) : (int32_t)(u >> 1));
    }
    inline void align_byte() { pos = (pos + 7u) & ~7ull; }
    inline uint32_t get_u32_le() {
        align_byte();
        size_t o = pos >> 3;
        if (o + 4 > len) { ok = false; return 0; }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= ((uint32_t)buf[o + i]) << (i * 8);
        pos = (o + 4) * 8;
        return v;
    }
    inline uint64_t get_u64_le() {
        align_byte();
        size_t o = pos >> 3;
        if (o + 8 > len) { ok = false; return 0; }
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= ((uint64_t)buf[o + i]) << (i * 8);
        pos = (o + 8) * 8;
        return v;
    }
    inline const uint8_t* get_bytes_ptr(size_t n) {
        align_byte();
        size_t o = pos >> 3;
        if (o + n > len) { ok = false; return nullptr; }
        pos = (o + n) * 8;
        return buf + o;
    }
};

// Plain-POD tables (copyable directly to CUDA __constant__ memory!)
struct OctCL { uint8_t p_off, c_oct, c_phase; };

struct OctS3Tables {
    int8_t  nb26[26][3];
    uint8_t phase_oct[8];
    uint8_t oct_phase[8];
    uint8_t s3_cid[64];
    uint8_t s3_g[64];
    uint8_t perm26[6][26];
    uint8_t perm24[6][24];
    OctCL   cl26[8][26];
    OctCL   cl_kn[8][24];
    OctCL   cl_ex6[8][6];
    uint8_t canon_p[8][26];
};

inline const OctS3Tables& oct_s3_tables() {
    static const OctS3Tables T = []() {
        OctS3Tables t{};
        static constexpr int8_t NB26[26][3] = {
            {-1,0,0}, {1,0,0}, {0,-1,0}, {0,1,0}, {0,0,-1}, {0,0,1},
            {-1,-1,0}, {-1,1,0}, {1,-1,0}, {1,1,0},
            {-1,0,-1}, {-1,0,1}, {1,0,-1}, {1,0,1},
            {0,-1,-1}, {0,-1,1}, {0,1,-1}, {0,1,1},
            {-1,-1,-1}, {-1,-1,1}, {-1,1,-1}, {-1,1,1},
            {1,-1,-1},  {1,-1,1},  {1,1,-1},  {1,1,1}
        };
        static constexpr int8_t KN24[24][3] = {
            {-2,-1,0},{-2,1,0},{2,-1,0},{2,1,0},{-2,0,-1},{-2,0,1},{2,0,-1},{2,0,1},
            {-1,-2,0},{1,-2,0},{-1,2,0},{1,2,0},{0,-2,-1},{0,-2,1},{0,2,-1},{0,2,1},
            {-1,0,-2},{1,0,-2},{-1,0,2},{1,0,2},{0,-1,-2},{0,1,-2},{0,-1,2},{0,1,2}
        };
        static constexpr int8_t EX6[6][3] = {{-2,0,0},{2,0,0},{0,-2,0},{0,2,0},{0,0,-2},{0,0,2}};
        static constexpr uint8_t PO[8] = {0, 3, 5, 6, 1, 2, 4, 7};
        static constexpr uint8_t OP[8] = {0, 4, 5, 1, 6, 2, 3, 7};
        std::memcpy(t.nb26, NB26, sizeof(NB26));
        std::memcpy(t.phase_oct, PO, 8);
        std::memcpy(t.oct_phase, OP, 8);
        auto o26 = [&](int dx, int dy, int dz) {
            if (!dx && !dy && !dz) return 26;
            for (int j = 0; j < 26; ++j) if (NB26[j][0]==dx && NB26[j][1]==dy && NB26[j][2]==dz) return j;
            return 26;
        };
        auto o24 = [&](int dx, int dy, int dz) {
            for (int j = 0; j < 24; ++j) if (KN24[j][0]==dx && KN24[j][1]==dy && KN24[j][2]==dz) return j;
            return 0;
        };
        static constexpr int P6[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (int p = 0; p < 6; ++p) {
            for (int k = 0; k < 26; ++k) { int v[3]={NB26[k][0],NB26[k][1],NB26[k][2]}; t.perm26[p][k]=(uint8_t)o26(v[P6[p][0]],v[P6[p][1]],v[P6[p][2]]); }
            for (int k = 0; k < 24; ++k) { int v[3]={KN24[k][0],KN24[k][1],KN24[k][2]}; t.perm24[p][k]=(uint8_t)o24(v[P6[p][0]],v[P6[p][1]],v[P6[p][2]]); }
        }
        int uniq[64], n_uniq = 0;
        for (int m = 0; m < 64; ++m) {
            int best_m = 64, best_g = 0;
            for (int gi = 0; gi < 6; ++gi) {
                int nm = 0;
                for (int b = 0; b < 6; ++b) if ((m >> t.perm26[gi][b]) & 1) nm |= (1 << b);
                if (nm < best_m) { best_m = nm; best_g = gi; }
            }
            t.s3_g[m] = (uint8_t)best_g;
            int id = -1;
            for (int u = 0; u < n_uniq; ++u) if (uniq[u] == best_m) { id = u; break; }
            if (id < 0) { id = n_uniq; uniq[n_uniq++] = best_m; }
            t.s3_cid[m] = (uint8_t)id;
        }
        for (int o = 0; o < 8; ++o) {
            int ox = (o >> 2) & 1, oy = (o >> 1) & 1, oz = o & 1;
            int sx = ox ? 1 : -1, sy = oy ? 1 : -1, sz = oz ? 1 : -1;
            auto mk = [&](int dx, int dy, int dz) -> OctCL {
                int tx = ox + sx * dx, ty = oy + sy * dy, tz = oz + sz * dz;
                int dpx = (tx < 0) ? -1 : (tx >= 2 ? 1 : 0);
                int dpy = (ty < 0) ? -1 : (ty >= 2 ? 1 : 0);
                int dpz = (tz < 0) ? -1 : (tz >= 2 ? 1 : 0);
                uint8_t co = (uint8_t)(((tx & 1) << 2) | ((ty & 1) << 1) | (tz & 1));
                return {(uint8_t)o26(dpx, dpy, dpz), co, OP[co]};
            };
            for (int k = 0; k < 26; ++k) {
                t.canon_p[o][k] = (uint8_t)o26(sx * NB26[k][0], sy * NB26[k][1], sz * NB26[k][2]);
                t.cl26[o][k] = mk(NB26[k][0], NB26[k][1], NB26[k][2]);
            }
            for (int k = 0; k < 24; ++k) t.cl_kn[o][k] = mk(KN24[k][0], KN24[k][1], KN24[k][2]);
            for (int k = 0; k < 6; ++k)  t.cl_ex6[o][k] = mk(EX6[k][0], EX6[k][1], EX6[k][2]);
        }
        return t;
    }();
    return T;
}

// Plain-POD group model (2.5 KB total -> fits in GPU Shared Memory / Constant Cache!)
struct OctGroupModel {
    uint8_t  mode;
    uint16_t p_const;
    uint32_t cls_mask;
    int8_t   W[OCT_N_CLS][OCT_NF]; // aligned 4-byte multiples for __dp4a!
    int8_t   nl1[512];
    int8_t   nl2[128];

    inline void serialize(BitBufW& bw) const {
        bw.put_bits(mode, 2);
        if (mode == 0) { bw.put_bits(p_const, 11); return; }
        if (mode == 1) {
            for (int k = 0; k < OCT_NF; ++k) bw.put_rice_i8(W[0][k], 2);
            return;
        }
        bw.put_bits(cls_mask, OCT_N_CLS);
        for (int c = 0; c < OCT_N_CLS; ++c) {
            if (!((cls_mask >> c) & 1u)) continue;
            for (int k = 0; k < OCT_NF; ++k) bw.put_rice_i8(W[c][k], 2);
        }
        bool any1 = false;
        for (int c = 0; c < 512; ++c) if (nl1[c] != 0) { any1 = true; break; }
        bw.put_bit(any1 ? 1u : 0u);
        if (any1) {
            for (int c = 0; c < 512; ++c) {
                bw.put_bit(nl1[c] != 0 ? 1u : 0u);
                if (nl1[c] != 0) bw.put_rice_i8(nl1[c], 2);
            }
        }
        bool any2 = false;
        for (int c = 0; c < 128; ++c) if (nl2[c] != 0) { any2 = true; break; }
        bw.put_bit(any2 ? 1u : 0u);
        if (any2) {
            for (int c = 0; c < 128; ++c) {
                bw.put_bit(nl2[c] != 0 ? 1u : 0u);
                if (nl2[c] != 0) bw.put_rice_i8(nl2[c], 2);
            }
        }
    }
    inline void deserialize(BitBufR& br) {
        std::memset(this, 0, sizeof(*this));
        mode = (uint8_t)br.get_bits(2);
        if (mode == 0) { p_const = (uint16_t)br.get_bits(11); return; }
        if (mode == 1) {
            cls_mask = 1u;
            for (int k = 0; k < OCT_NF; ++k) W[0][k] = br.get_rice_i8(2);
            return;
        }
        cls_mask = (uint32_t)br.get_bits(OCT_N_CLS);
        for (int c = 0; c < OCT_N_CLS; ++c) {
            if (!((cls_mask >> c) & 1u)) continue;
            for (int k = 0; k < OCT_NF; ++k) W[c][k] = br.get_rice_i8(2);
        }
        if (br.get_bit()) {
            for (int c = 0; c < 512; ++c) if (br.get_bit()) nl1[c] = br.get_rice_i8(2);
        }
        if (br.get_bit()) {
            for (int c = 0; c < 128; ++c) if (br.get_bit()) nl2[c] = br.get_rice_i8(2);
        }
    }
};

// Shared __host__ __device__ feature extraction (100% bit-identical CPU == CUDA!)
PCC4_HD PCC4_FI void oct_build_feat_hd(
    const OctS3Tables& T, uint32_t i, int ph, int sub, int n_sub, uint8_t o,
    const int32_t* pnb_all, const uint8_t* ppar, const uint8_t* dec_occ,
    int8_t f[OCT_NF], uint8_t& out_cid, uint16_t& out_nl1, uint8_t& out_nl2)
{
    const int32_t* row = pnb_all + (size_t)i * 26;
    const uint8_t* cp = T.canon_p[o];
    int8_t pf[26], cf[26], kf[24], ex6[6];
    uint32_t p6 = 0;
    for (int k = 0; k < 26; ++k) {
        bool oc = (row[cp[k]] >= 0);
        pf[k] = oc ? 1 : -1;
        if (k < 6 && oc) p6 |= (1u << k);
    }
    auto eval_c = [&](const OctCL& c) -> int8_t {
        int32_t pidx = (c.p_off == 26) ? (int32_t)i : row[c.p_off];
        if (pidx < 0) return -1;
        if (c.c_phase < ph || (c.c_phase == ph && n_sub == 2 && sub == 1 && ppar[pidx] == 0))
            return ((dec_occ[(size_t)pidx] >> c.c_oct) & 1u) ? 1 : -1;
        return 0;
    };
    uint32_t cf6 = 0;
    int ce_cnt = 0, cc_cnt = 0, kn_cnt = 0, ex6_cnt = 0;
    for (int k = 0; k < 26; ++k) {
        int8_t v = eval_c(T.cl26[o][k]);
        cf[k] = v;
        if (v == 1) {
            if (k < 6) cf6 |= (1u << k);
            else if (k < 18) ++ce_cnt;
            else ++cc_cnt;
        }
    }
    for (int k = 0; k < 24; ++k) { kf[k] = eval_c(T.cl_kn[o][k]); if (kf[k] == 1) ++kn_cnt; }
    for (int k = 0; k < 6; ++k)  { ex6[k] = eval_c(T.cl_ex6[o][k]); if (ex6[k] == 1) ++ex6_cnt; }

    uint32_t key6 = (ph >= 4) ? cf6 : p6;
    uint8_t g = T.s3_g[key6];
    out_cid = T.s3_cid[key6];
    for (int k = 0; k < 26; ++k) f[k]      = pf[T.perm26[g][k]];
    for (int k = 0; k < 26; ++k) f[26 + k] = cf[T.perm26[g][k]];
    for (int k = 0; k < 24; ++k) f[52 + k] = kf[T.perm24[g][k]];
    for (int k = 0; k < 6; ++k)  f[76 + k] = ex6[T.perm26[g][k]];
    int8_t p5_6[6];
    for (int k = 0; k < 6; ++k) {
        int32_t mid = row[cp[k]];
        p5_6[k] = (mid < 0) ? -1 : ((pnb_all[(size_t)mid * 26 + cp[k]] >= 0) ? 1 : -1);
    }
    for (int k = 0; k < 6; ++k) f[82 + k] = p5_6[T.perm26[g][k]];
    f[88] = (int8_t)(f[0]  * f[1]);
    f[89] = (int8_t)(f[2]  * f[3]);
    f[90] = (int8_t)(f[26] * f[27]);
    f[91] = (int8_t)(f[28] * f[29]);
    int ph_in = ph & 3;
    f[92] = (ph_in == 1 || ph_in == 3) ? 1 : -1;
    f[93] = (ph_in >= 2) ? 1 : -1;
    f[94] = (sub == 1) ? 1 : -1;
    f[95] = 2;

    uint32_t pf_t3 = ((p6 >> 1) & 1u) | (((p6 >> 3) & 1u) << 1) | (((p6 >> 5) & 1u) << 2);
    if (ph >= 4) {
        out_nl1 = (uint16_t)((cf6 << 3) | pf_t3);
        uint32_t ccb = (uint32_t)((cc_cnt + 1) >> 1);
        if (ccb > 3u) ccb = 3u;
        uint32_t ceb = (ce_cnt >= 2) ? 1u : 0u;
        uint32_t knb = (kn_cnt >= 3) ? 1u : 0u;
        out_nl2 = (uint8_t)((out_cid * 6u + ccb + ceb + knb) & 127u);
    } else if (ph == 0) {
        uint32_t pe_t3 = ((pf[9] == 1) ? 1u : 0u) | ((pf[13] == 1) ? 2u : 0u) | ((pf[17] == 1) ? 4u : 0u);
        out_nl1 = (uint16_t)((p6 << 3) | pe_t3);
        uint32_t e5 = (ex6_cnt > 5) ? 5u : (uint32_t)ex6_cnt;
        out_nl2 = (uint8_t)((out_cid * 6u + e5) & 127u);
    } else {
        uint32_t ce7 = (ce_cnt > 7) ? 7u : (uint32_t)ce_cnt;
        out_nl1 = (uint16_t)((p6 << 3) | ce7);
        uint32_t s5 = (uint32_t)((ce_cnt + ex6_cnt) >> 1);
        if (s5 > 5u) s5 = 5u;
        out_nl2 = (uint8_t)((out_cid * 6u + s5) & 127u);
    }
}

// Shared __host__ __device__ probability evaluation (uses hardware __dp4a on sm_61+ GPUs -> 100% bit-exact!)
PCC4_HD PCC4_FI uint16_t oct_eval_prob_hd(
    const OctGroupModel& M, const uint16_t* sig_tbl,
    uint8_t cid, uint16_t nl1, uint8_t nl2, const int8_t f[OCT_NF])
{
    if (M.mode == 0) return M.p_const;
    uint8_t k = (M.mode == 2 && ((M.cls_mask >> cid) & 1u)) ? cid : 0u;
    const int8_t* w = M.W[k];
    int32_t acc = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    const int32_t* w4 = reinterpret_cast<const int32_t*>(w);
    const int32_t* f4 = reinterpret_cast<const int32_t*>(f);
    #pragma unroll
    for (int j = 0; j < OCT_NF / 4; ++j) acc = __dp4a(w4[j], f4[j], acc);
#else
    for (int t = 0; t < OCT_NF; ++t) acc += (int32_t)w[t] * (int32_t)f[t];
#endif
    int32_t q6 = (acc << 1) + ((int32_t)M.nl1[nl1] << 2) + ((int32_t)M.nl2[nl2] << 2);
    if (q6 < -512) q6 = -512;
    if (q6 >  512) q6 =  512;
    return sig_tbl[q6 + 512];
}

// Parsed header representation (shared between CPU decoder and CUDA decoder!)
struct OctGpuParsed {
    int64_t xmin = 0, ymin = 0, zmin = 0;
    uint64_t gx = 1, gy = 1, gz = 1;
    int bx = 0, by = 0, bz = 0;
    uint32_t n_pts = 0;
    uint8_t sparse_idcm_max_nb = 0;
    bool has_dups = false;
    struct Level {
        uint16_t idcm_prob = 1024;
        int n_grp = 2;
        OctGroupModel grp[3];
    };
    std::vector<Level> levels;
    const uint8_t* idcm_raw_ptr = nullptr;
    size_t idcm_raw_bytes = 0;
    uint32_t stream_off[BRANS_S + 1]{};
    const uint8_t* rans_bytes = nullptr;
    size_t rans_len = 0;
    const uint8_t* dup_ptr = nullptr;
    size_t dup_bytes = 0;
};

class OctGpuPcc4 {
public:
    static inline bool fits_u21_after_gcd(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n) {
        if (n == 0) return true;
        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        auto gcd_u = [](uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; };
        uint64_t gx = 0, gy = 0, gz = 0;
        for (size_t i = 0; i < n; ++i) {
            gx = gcd_u(gx, (uint64_t)(X[i] - xmin));
            gy = gcd_u(gy, (uint64_t)(Y[i] - ymin));
            gz = gcd_u(gz, (uint64_t)(Z[i] - zmin));
            if (gx == 1 && gy == 1 && gz == 1) break;
        }
        if (!gx) gx = 1;
        if (!gy) gy = 1;
        if (!gz) gz = 1;
        uint64_t rx = (uint64_t)(xmax - xmin) / gx;
        uint64_t ry = (uint64_t)(ymax - ymin) / gy;
        uint64_t rz = (uint64_t)(zmax - zmin) / gz;
        return (rx <= 0x1FFFFFull && ry <= 0x1FFFFFull && rz <= 0x1FFFFFull);
    }

    static std::vector<uint8_t> encode(
        const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
        std::vector<uint32_t>* out_perm = nullptr)
    {
        if (out_perm) { out_perm->clear(); out_perm->reserve(n); }
        BitBufW out;
        out.put_u32_le((uint32_t)n);
        if (n == 0) return out.buf;

        int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
        for (size_t i = 1; i < n; ++i) {
            if (X[i] < xmin) xmin = X[i];
            if (X[i] > xmax) xmax = X[i];
            if (Y[i] < ymin) ymin = Y[i];
            if (Y[i] > ymax) ymax = Y[i];
            if (Z[i] < zmin) zmin = Z[i];
            if (Z[i] > zmax) zmax = Z[i];
        }
        auto gcd_u = [](uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; };
        uint64_t gx = 0, gy = 0, gz = 0;
        for (size_t i = 0; i < n; ++i) {
            gx = gcd_u(gx, (uint64_t)(X[i] - xmin));
            gy = gcd_u(gy, (uint64_t)(Y[i] - ymin));
            gz = gcd_u(gz, (uint64_t)(Z[i] - zmin));
            if (gx == 1 && gy == 1 && gz == 1) break;
        }
        if (!gx) gx = 1;
        if (!gy) gy = 1;
        if (!gz) gz = 1;
        uint64_t rx = (uint64_t)(xmax - xmin) / gx;
        uint64_t ry = (uint64_t)(ymax - ymin) / gy;
        uint64_t rz = (uint64_t)(zmax - zmin) / gz;
        auto bits_of = [](uint64_t r) { return r == 0 ? 0 : (64 - __builtin_clzll(r)); };
        int bx = bits_of(rx), by = bits_of(ry), bz = bits_of(rz);
        int max_b = std::max({bx, by, bz});

        out.put_u64_le((uint64_t)xmin);
        out.put_u64_le((uint64_t)ymin);
        out.put_u64_le((uint64_t)zmin);
        bool has_gcd = (gx > 1 || gy > 1 || gz > 1);
        out.put_bits((uint64_t)bx, 8);
        out.put_bits((uint64_t)by, 8);
        out.put_bits((uint64_t)bz, 8);
        out.put_bit(has_gcd ? 1u : 0u);
        if (has_gcd) {
            out.put_u64_le(gx);
            out.put_u64_le(gy);
            out.put_u64_le(gz);
        }
        if (max_b == 0) {
            if (out_perm) for (size_t i = 0; i < n; ++i) out_perm->push_back((uint32_t)i);
            return out.buf;
        }

        // Morton sort + exact duplicate deduplication
        std::vector<std::pair<uint64_t, uint32_t>> raw(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t ux = (uint32_t)((uint64_t)(X[i] - xmin) / gx);
            uint32_t uy = (uint32_t)((uint64_t)(Y[i] - ymin) / gy);
            uint32_t uz = (uint32_t)((uint64_t)(Z[i] - zmin) / gz);
            raw[i] = {morton3_u21(ux, uy, uz), (uint32_t)i};
        }
        std::sort(raw.begin(), raw.end());

        std::vector<uint64_t> leaf_keys;
        std::vector<uint32_t> leaf_cnt, leaf_obeg, orig_idx(n);
        leaf_keys.reserve(n); leaf_cnt.reserve(n); leaf_obeg.reserve(n);
        bool has_dups = false;
        for (size_t i = 0; i < n; ++i) orig_idx[i] = raw[i].second;
        for (size_t i = 0; i < n; ) {
            size_t j = i + 1;
            while (j < n && raw[j].first == raw[i].first) ++j;
            uint32_t c = (uint32_t)(j - i);
            if (c > 1) has_dups = true;
            leaf_keys.push_back(raw[i].first);
            leaf_cnt.push_back(c);
            leaf_obeg.push_back((uint32_t)i);
            i = j;
        }
        std::vector<std::pair<uint64_t, uint32_t>>().swap(raw);

        const auto& T = oct_s3_tables();
        size_t d1_hits = 0, samps = 0, step = std::max<size_t>(1, leaf_keys.size() / 4096);
        for (size_t i = 0; i < leaf_keys.size(); i += step) {
            ++samps;
            uint64_t k0 = leaf_keys[i];
            int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
            int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
            int32_t z0 = (int32_t)compact3_u21(k0);
            for (int nb = 0; nb < 6; ++nb) {
                int32_t nx = x0 + T.nb26[nb][0], ny = y0 + T.nb26[nb][1], nz = z0 + T.nb26[nb][2];
                if (nx >= 0 && ny >= 0 && nz >= 0 &&
                    find_morton_sorted(leaf_keys.data(), (uint32_t)leaf_keys.size(),
                                       morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), (uint32_t)i) >= 0) {
                    ++d1_hits; break;
                }
            }
        }
        uint8_t sparse_max_nb = (d1_hits * 10 < samps * 5) ? 2u : 0u;
        out.put_bits(sparse_max_nb, 4);
        out.put_bit(has_dups ? 1u : 0u);

        struct BitSlice { std::vector<uint8_t> bits; std::vector<uint16_t> probs; };
        std::vector<BitSlice> slices;
        BitBufW mbw, idcm_bw;

        std::vector<uint64_t> cur_keys{0}, nxt_keys;
        std::vector<uint32_t> cur_beg{0}, cur_end{(uint32_t)leaf_keys.size()}, nxt_beg, nxt_end;
        std::vector<uint32_t> idcm_leaf_idx;

        for (int d = max_b - 1; d >= 0; --d) {
            uint32_t M = (uint32_t)cur_keys.size();
            std::vector<int32_t> pnb((size_t)M * 26, -1);
            std::vector<uint8_t> ppar(M, 0), pcnt26(M, 0);
            for (uint32_t i = 0; i < M; ++i) {
                uint64_t k0 = cur_keys[i];
                int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
                int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
                int32_t z0 = (int32_t)compact3_u21(k0);
                ppar[i] = (uint8_t)((x0 + y0 + z0) & 1);
                uint8_t cnt = 0;
                for (int nb = 0; nb < 26; ++nb) {
                    int32_t nx = x0 + T.nb26[nb][0], ny = y0 + T.nb26[nb][1], nz = z0 + T.nb26[nb][2];
                    if (nx < 0 || ny < 0 || nz < 0) continue;
                    int32_t j = find_morton_sorted(cur_keys.data(), M,
                                                   morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), i);
                    pnb[(size_t)i * 26 + nb] = j;
                    if (j >= 0) ++cnt;
                }
                pcnt26[i] = cnt;
            }

            std::vector<uint8_t> was_idcm(M, 0);
            uint16_t idcm_prob = 1024;
            if (d >= 2 && M >= 32) {
                BitSlice id_sl;
                uint32_t c1 = 0;
                uint8_t max_nb = (d >= 3) ? sparse_max_nb : 0;
                for (uint32_t i = 0; i < M; ++i) {
                    if (pcnt26[i] > max_nb) continue;
                    uint8_t is_s = (cur_end[i] - cur_beg[i] == 1u) ? 1u : 0u;
                    id_sl.bits.push_back(is_s);
                    c1 += is_s;
                    if (is_s) {
                        was_idcm[i] = 1;
                        idcm_leaf_idx.push_back(cur_beg[i]);
                        uint64_t lk = leaf_keys[cur_beg[i]];
                        uint32_t lx = compact3_u21(lk >> 2), ly = compact3_u21(lk >> 1), lz = compact3_u21(lk);
                        int rx = std::min(d + 1, bx), ry = std::min(d + 1, by), rz = std::min(d + 1, bz);
                        if (rx > 0) idcm_bw.put_bits(lx & ((1u << rx) - 1u), rx);
                        if (ry > 0) idcm_bw.put_bits(ly & ((1u << ry) - 1u), ry);
                        if (rz > 0) idcm_bw.put_bits(lz & ((1u << rz) - 1u), rz);
                    }
                }
                if (!id_sl.bits.empty()) {
                    idcm_prob = (uint16_t)std::clamp<uint32_t>(
                        (uint32_t)(((uint64_t)(c1 * 2u + 1u) << 10) / (id_sl.bits.size() + 1u)), 1u, 2047u);
                    id_sl.probs.assign(id_sl.bits.size(), idcm_prob);
                    slices.push_back(std::move(id_sl));
                }
            }
            mbw.put_bits(idcm_prob, 11);

            std::vector<uint8_t> true_occ(M, 0), dec_occ(M, 0);
            std::vector<std::array<uint32_t, 9>> cb(M);
            for (uint32_t i = 0; i < M; ++i) {
                if (was_idcm[i]) continue;
                uint32_t p = cur_beg[i], pe = cur_end[i];
                uint8_t occ = 0;
                for (int o = 0; o < 8; ++o) {
                    cb[i][o] = p;
                    while (p < pe && (int)((leaf_keys[p] >> (3 * d)) & 7ull) == o) ++p;
                    if (p > cb[i][o]) occ |= (uint8_t)(1u << o);
                }
                cb[i][8] = pe;
                true_occ[i] = occ;
            }

            int ax = (d < bx), ay = (d < by), az = (d < bz);
            int act[8], na = 0;
            for (int ph = 0; ph < 8; ++ph) {
                uint8_t o = T.phase_oct[ph];
                if (!ax && ((o >> 2) & 1)) continue;
                if (!ay && ((o >> 1) & 1)) continue;
                if (!az && (o & 1)) continue;
                act[na++] = ph;
            }

            const auto& SL = oct_sig_lut();
            int n_grp = (d == 0) ? 3 : 2;
            for (int grp = 0; grp < n_grp; ++grp) {
                std::vector<int8_t> g_feats;
                std::vector<uint8_t> g_cids, g_nl2s, g_bits;
                std::vector<uint16_t> g_nl1s;
                std::vector<uint32_t> sl_sizes;
                for (int pi = 0; pi < na; ++pi) {
                    int ph = act[pi];
                    int pgrp = (n_grp == 3) ? ((ph == 0) ? 0 : (ph < 4 ? 1 : 2)) : (ph < 4 ? 0 : 1);
                    if (pgrp != grp) continue;
                    uint8_t o = T.phase_oct[ph];
                    bool is_last = (pi == na - 1);
                    int n_sub = (M >= 16384 && (ph < 4 || d == 0)) ? 2 : 1;
                    for (int sub = 0; sub < n_sub; ++sub) {
                        uint32_t start_sz = (uint32_t)g_bits.size();
                        for (uint32_t i = 0; i < M; ++i) {
                            if (was_idcm[i]) continue;
                            if (n_sub == 2 && ppar[i] != sub) continue;
                            if (is_last && dec_occ[i] == 0) continue;
                            size_t fpos = g_feats.size();
                            g_feats.resize(fpos + OCT_NF);
                            uint8_t cid = 0, nl2 = 0;
                            uint16_t nl1 = 0;
                            oct_build_feat_hd(T, i, ph, sub, n_sub, o, pnb.data(), ppar.data(), dec_occ.data(),
                                              g_feats.data() + fpos, cid, nl1, nl2);
                            g_cids.push_back(cid);
                            g_nl1s.push_back(nl1);
                            g_nl2s.push_back(nl2);
                            g_bits.push_back((uint8_t)((true_occ[i] >> o) & 1u));
                        }
                        sl_sizes.push_back((uint32_t)g_bits.size() - start_sz);
                        for (uint32_t i = 0; i < M; ++i) {
                            if (was_idcm[i]) continue;
                            if (n_sub == 2 && ppar[i] != sub) continue;
                            if ((true_occ[i] >> o) & 1u) dec_occ[i] |= (uint8_t)(1u << o);
                        }
                    }
                }
                OctGroupModel gm{};
                fit_group_model(g_cids.data(), g_nl1s.data(), g_nl2s.data(), g_feats.data(), g_bits.data(),
                                (uint32_t)g_bits.size(), gm);
                gm.serialize(mbw);
                uint32_t off = 0;
                for (uint32_t sz : sl_sizes) {
                    BitSlice sl;
                    sl.bits.resize(sz);
                    sl.probs.resize(sz);
                    for (uint32_t j = 0; j < sz; ++j) {
                        uint32_t idx = off + j;
                        sl.bits[j] = g_bits[idx];
                        sl.probs[j] = oct_eval_prob_hd(gm, SL.sig, g_cids[idx], g_nl1s[idx], g_nl2s[idx],
                                                       g_feats.data() + (size_t)idx * OCT_NF);
                    }
                    slices.push_back(std::move(sl));
                    off += sz;
                }
            }

            nxt_keys.clear(); nxt_beg.clear(); nxt_end.clear();
            for (uint32_t i = 0; i < M; ++i) {
                if (was_idcm[i]) continue;
                uint64_t pk = cur_keys[i] << 3;
                uint8_t occ = true_occ[i];
                for (int o = 0; o < 8; ++o) {
                    if (!((occ >> o) & 1u)) continue;
                    nxt_keys.push_back(pk | (uint64_t)o);
                    nxt_beg.push_back(cb[i][o]);
                    nxt_end.push_back(cb[i][o + 1]);
                }
            }
            cur_keys.swap(nxt_keys);
            cur_beg.swap(nxt_beg);
            cur_end.swap(nxt_end);
        }

        // Persistent 256-stream binary rANS encode
        std::vector<uint8_t> sbuf[BRANS_S];
        for (uint32_t s = 0; s < BRANS_S; ++s) {
            uint32_t x = BRANS_L;
            for (int pi = (int)slices.size() - 1; pi >= 0; --pi) {
                uint32_t cnt = (uint32_t)slices[(size_t)pi].bits.size();
                if (s >= cnt) continue;
                const uint8_t* bt = slices[(size_t)pi].bits.data();
                const uint16_t* pr = slices[(size_t)pi].probs.data();
                uint32_t k_max = (cnt - 1u - s) / BRANS_S;
                for (int32_t k = (int32_t)k_max; k >= 0; --k) {
                    uint32_t idx = (uint32_t)k * BRANS_S + s;
                    uint32_t bit = bt[idx], p1 = pr[idx];
                    uint32_t freq = bit ? p1 : (BRANS_M - p1);
                    uint32_t start = bit ? (BRANS_M - p1) : 0u;
                    uint32_t x_max = ((BRANS_L >> BRANS_BITS) << 8) * freq;
                    while (x >= x_max) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
                    x = ((x / freq) << BRANS_BITS) + (x % freq) + start;
                }
            }
            for (int b = 0; b < 4; ++b) { sbuf[s].push_back((uint8_t)(x & 0xFFu)); x >>= 8; }
            std::reverse(sbuf[s].begin(), sbuf[s].end());
        }

        // Emit model_blob + idcm_raw + 256 stream lengths + rans_bytes + optional dups
        out.put_u32_le((uint32_t)mbw.buf.size());
        out.put_bytes(mbw.buf.data(), mbw.buf.size());
        out.put_u32_le((uint32_t)idcm_bw.buf.size());
        out.put_bytes(idcm_bw.buf.data(), idcm_bw.buf.size());
        size_t rans_tot = 0;
        for (uint32_t s = 0; s < BRANS_S; ++s) {
            out.put_u32_le((uint32_t)sbuf[s].size());
            rans_tot += sbuf[s].size();
        }
        out.put_u32_le((uint32_t)rans_tot);
        for (uint32_t s = 0; s < BRANS_S; ++s) out.put_bytes(sbuf[s].data(), sbuf[s].size());

        // Exact output point order: all IDCM points followed by all leaf points!
        std::vector<uint32_t> final_leaf_order;
        final_leaf_order.reserve(leaf_keys.size());
        for (uint32_t li : idcm_leaf_idx) final_leaf_order.push_back(li);
        for (uint32_t bi : cur_beg) final_leaf_order.push_back(bi);

        if (has_dups) {
            BitBufW dup_bw;
            for (uint32_t li : final_leaf_order) dup_bw.put_rice_u32(leaf_cnt[li] - 1u, 1);
            out.put_u32_le((uint32_t)dup_bw.buf.size());
            out.put_bytes(dup_bw.buf.data(), dup_bw.buf.size());
        }
        if (out_perm) {
            for (uint32_t li : final_leaf_order) {
                uint32_t beg = leaf_obeg[li], cnt = leaf_cnt[li];
                for (uint32_t k = 0; k < cnt; ++k) out_perm->push_back(orig_idx[beg + k]);
            }
        }
        return out.buf;
    }

    static bool parse(const uint8_t* data, size_t len, OctGpuParsed& P) {
        P = OctGpuParsed{};
        BitBufR br{data, len, 0, true};
        P.n_pts = br.get_u32_le();
        if (!br.ok) return false;
        if (P.n_pts == 0) return true;
        P.xmin = (int64_t)br.get_u64_le();
        P.ymin = (int64_t)br.get_u64_le();
        P.zmin = (int64_t)br.get_u64_le();
        P.bx = (int)br.get_bits(8);
        P.by = (int)br.get_bits(8);
        P.bz = (int)br.get_bits(8);
        bool has_gcd = br.get_bit() != 0;
        if (has_gcd) {
            P.gx = br.get_u64_le();
            P.gy = br.get_u64_le();
            P.gz = br.get_u64_le();
        }
        if (!br.ok) return false;
        int max_b = std::max({P.bx, P.by, P.bz});
        if (max_b == 0) return true;
        P.sparse_idcm_max_nb = (uint8_t)br.get_bits(4);
        P.has_dups = br.get_bit() != 0;
        uint32_t msz = br.get_u32_le();
        const uint8_t* mptr = br.get_bytes_ptr(msz);
        uint32_t isz = br.get_u32_le();
        P.idcm_raw_ptr = br.get_bytes_ptr(isz);
        P.idcm_raw_bytes = isz;
        uint32_t acc = 0;
        for (uint32_t s = 0; s < BRANS_S; ++s) {
            P.stream_off[s] = acc;
            acc += br.get_u32_le();
        }
        P.stream_off[BRANS_S] = acc;
        uint32_t rtot = br.get_u32_le();
        if (!br.ok || rtot != acc) return false;
        P.rans_bytes = br.get_bytes_ptr(rtot);
        P.rans_len = rtot;
        if (P.has_dups) {
            uint32_t dsz = br.get_u32_le();
            P.dup_ptr = br.get_bytes_ptr(dsz);
            P.dup_bytes = dsz;
        }
        if (!br.ok) return false;

        BitBufR mbr{mptr, msz, 0, true};
        P.levels.resize((size_t)max_b);
        for (int idx = 0; idx < max_b; ++idx) {
            int d = max_b - 1 - idx;
            auto& lv = P.levels[(size_t)idx];
            lv.idcm_prob = (uint16_t)mbr.get_bits(11);
            lv.n_grp = (d == 0) ? 3 : 2;
            for (int g = 0; g < lv.n_grp; ++g) lv.grp[g].deserialize(mbr);
        }
        return mbr.ok;
    }

    static bool decode_cpu(const uint8_t* data, size_t len,
                           std::vector<int64_t>& X, std::vector<int64_t>& Y, std::vector<int64_t>& Z) {
        X.clear(); Y.clear(); Z.clear();
        OctGpuParsed P;
        if (!parse(data, len, P)) return false;
        if (P.n_pts == 0) return true;
        int max_b = std::max({P.bx, P.by, P.bz});
        if (max_b == 0) {
            X.assign(P.n_pts, P.xmin);
            Y.assign(P.n_pts, P.ymin);
            Z.assign(P.n_pts, P.zmin);
            return true;
        }

        uint32_t r_state[BRANS_S], r_ptr[BRANS_S];
        for (uint32_t s = 0; s < BRANS_S; ++s) {
            uint32_t p = P.stream_off[s];
            r_state[s] = ((uint32_t)P.rans_bytes[p] << 24) | ((uint32_t)P.rans_bytes[p + 1] << 16)
                       | ((uint32_t)P.rans_bytes[p + 2] << 8) | (uint32_t)P.rans_bytes[p + 3];
            r_ptr[s] = p + 4u;
        }
        auto decode_slice = [&](const uint16_t* probs, uint32_t cnt, uint8_t* out_bits) {
            uint32_t active_s = std::min(BRANS_S, cnt);
            for (uint32_t s = 0; s < active_s; ++s) {
                uint32_t x = r_state[s], p = r_ptr[s];
                uint32_t k_max = (cnt - 1u - s) / BRANS_S;
                for (uint32_t k = 0; k <= k_max; ++k) {
                    uint32_t idx = k * BRANS_S + s;
                    uint32_t p1 = probs[idx], p0 = BRANS_M - p1;
                    uint32_t slot = x & BRANS_MASK;
                    uint32_t bit = (slot >= p0) ? 1u : 0u;
                    uint32_t freq = bit ? p1 : p0, start = bit ? p0 : 0u;
                    out_bits[idx] = (uint8_t)bit;
                    x = freq * (x >> BRANS_BITS) + (slot - start);
                    while (x < BRANS_L) { x = (x << 8) | (uint32_t)P.rans_bytes[p++]; }
                }
                r_state[s] = x;
                r_ptr[s] = p;
            }
        };

        const auto& T = oct_s3_tables();
        const auto& SL = oct_sig_lut();
        BitBufR idcm_br{P.idcm_raw_ptr, P.idcm_raw_bytes, 0, true};
        std::vector<uint64_t> cur_keys{0}, nxt_keys, idcm_keys;

        for (int idx = 0; idx < max_b; ++idx) {
            int d = max_b - 1 - idx;
            const auto& lv = P.levels[(size_t)idx];
            uint32_t M = (uint32_t)cur_keys.size();
            std::vector<int32_t> pnb((size_t)M * 26, -1);
            std::vector<uint8_t> ppar(M, 0), pcnt26(M, 0);
            for (uint32_t i = 0; i < M; ++i) {
                uint64_t k0 = cur_keys[i];
                int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
                int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
                int32_t z0 = (int32_t)compact3_u21(k0);
                ppar[i] = (uint8_t)((x0 + y0 + z0) & 1);
                uint8_t cnt = 0;
                for (int nb = 0; nb < 26; ++nb) {
                    int32_t nx = x0 + T.nb26[nb][0], ny = y0 + T.nb26[nb][1], nz = z0 + T.nb26[nb][2];
                    if (nx < 0 || ny < 0 || nz < 0) continue;
                    int32_t j = find_morton_sorted(cur_keys.data(), M,
                                                   morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), i);
                    pnb[(size_t)i * 26 + nb] = j;
                    if (j >= 0) ++cnt;
                }
                pcnt26[i] = cnt;
            }

            std::vector<uint8_t> was_idcm(M, 0);
            if (d >= 2 && M >= 32) {
                uint8_t max_nb = (d >= 3) ? P.sparse_idcm_max_nb : 0;
                std::vector<uint32_t> iso;
                for (uint32_t i = 0; i < M; ++i) if (pcnt26[i] <= max_nb) iso.push_back(i);
                if (!iso.empty()) {
                    std::vector<uint16_t> pr(iso.size(), lv.idcm_prob);
                    std::vector<uint8_t> bt(iso.size(), 0);
                    decode_slice(pr.data(), (uint32_t)iso.size(), bt.data());
                    int rx = std::min(d + 1, P.bx), ry = std::min(d + 1, P.by), rz = std::min(d + 1, P.bz);
                    for (size_t j = 0; j < iso.size(); ++j) {
                        if (!bt[j]) continue;
                        uint32_t i = iso[j];
                        was_idcm[i] = 1;
                        uint64_t k0 = cur_keys[i];
                        uint32_t cx = compact3_u21(k0 >> 2), cy = compact3_u21(k0 >> 1), cz = compact3_u21(k0);
                        uint32_t fx = rx ? ((cx << rx) | (uint32_t)idcm_br.get_bits(rx)) : cx;
                        uint32_t fy = ry ? ((cy << ry) | (uint32_t)idcm_br.get_bits(ry)) : cy;
                        uint32_t fz = rz ? ((cz << rz) | (uint32_t)idcm_br.get_bits(rz)) : cz;
                        idcm_keys.push_back(morton3_u21(fx, fy, fz));
                    }
                }
            }

            std::vector<uint8_t> dec_occ(M, 0);
            int ax = (d < P.bx), ay = (d < P.by), az = (d < P.bz);
            int act[8], na = 0;
            for (int ph = 0; ph < 8; ++ph) {
                uint8_t o = T.phase_oct[ph];
                if (!ax && ((o >> 2) & 1)) continue;
                if (!ay && ((o >> 1) & 1)) continue;
                if (!az && (o & 1)) continue;
                act[na++] = ph;
            }
            std::vector<uint32_t> act_i;
            std::vector<uint16_t> pr_buf;
            std::vector<uint8_t> bt_buf;
            int8_t f[OCT_NF];
            for (int grp = 0; grp < lv.n_grp; ++grp) {
                const OctGroupModel& gm = lv.grp[grp];
                for (int pi = 0; pi < na; ++pi) {
                    int ph = act[pi];
                    int pgrp = (lv.n_grp == 3) ? ((ph == 0) ? 0 : (ph < 4 ? 1 : 2)) : (ph < 4 ? 0 : 1);
                    if (pgrp != grp) continue;
                    uint8_t o = T.phase_oct[ph];
                    bool is_last = (pi == na - 1);
                    int n_sub = (M >= 16384 && (ph < 4 || d == 0)) ? 2 : 1;
                    for (int sub = 0; sub < n_sub; ++sub) {
                        act_i.clear(); pr_buf.clear();
                        for (uint32_t i = 0; i < M; ++i) {
                            if (was_idcm[i]) continue;
                            if (n_sub == 2 && ppar[i] != sub) continue;
                            if (is_last && dec_occ[i] == 0) { dec_occ[i] |= (uint8_t)(1u << o); continue; }
                            uint8_t cid = 0, nl2 = 0;
                            uint16_t nl1 = 0;
                            oct_build_feat_hd(T, i, ph, sub, n_sub, o, pnb.data(), ppar.data(), dec_occ.data(),
                                              f, cid, nl1, nl2);
                            act_i.push_back(i);
                            pr_buf.push_back(oct_eval_prob_hd(gm, SL.sig, cid, nl1, nl2, f));
                        }
                        bt_buf.resize(act_i.size());
                        decode_slice(pr_buf.data(), (uint32_t)act_i.size(), bt_buf.data());
                        for (size_t j = 0; j < act_i.size(); ++j)
                            if (bt_buf[j]) dec_occ[act_i[j]] |= (uint8_t)(1u << o);
                    }
                }
            }
            nxt_keys.clear(); nxt_keys.reserve(M * 2);
            for (uint32_t i = 0; i < M; ++i) {
                if (was_idcm[i]) continue;
                uint64_t pk = cur_keys[i] << 3;
                uint8_t occ = dec_occ[i];
                for (int o = 0; o < 8; ++o) if ((occ >> o) & 1u) nxt_keys.push_back(pk | (uint64_t)o);
            }
            cur_keys.swap(nxt_keys);
        }

        X.reserve(P.n_pts); Y.reserve(P.n_pts); Z.reserve(P.n_pts);
        BitBufR dup_br{P.dup_ptr, P.dup_bytes, 0, true};
        auto emit_key = [&](uint64_t k) {
            int64_t px = P.xmin + (int64_t)((uint64_t)compact3_u21(k >> 2) * P.gx);
            int64_t py = P.ymin + (int64_t)((uint64_t)compact3_u21(k >> 1) * P.gy);
            int64_t pz = P.zmin + (int64_t)((uint64_t)compact3_u21(k)      * P.gz);
            uint32_t cnt = P.has_dups ? (dup_br.get_rice_u32(1) + 1u) : 1u;
            for (uint32_t c = 0; c < cnt; ++c) { X.push_back(px); Y.push_back(py); Z.push_back(pz); }
        };
        for (uint64_t k : idcm_keys) emit_key(k);
        for (uint64_t k : cur_keys)  emit_key(k);
        return X.size() == P.n_pts && idcm_br.ok && (!P.has_dups || dup_br.ok);
    }

private:
    static void fit_one_kernel_int(
        const std::vector<uint32_t>& idxs, const int8_t* all_f, const uint8_t* bits, int8_t out_w[OCT_NF])
    {
        const auto& SL = oct_sig_lut();
        int32_t w[OCT_NF]{}, vel[OCT_NF]{};
        uint32_t n = (uint32_t)idxs.size();
        uint32_t c1 = 0;
        for (uint32_t idx : idxs) c1 += bits[idx];
        uint32_t p0 = std::clamp<uint32_t>((uint32_t)(((uint64_t)(c1 * 2u + 1u) << 10) / (n + 1u)), 1u, 2047u);
        w[OCT_NF - 1] = std::clamp<int32_t>((int32_t)SL.st(p0) << 3, -120 * 32, 120 * 32);
        uint32_t stride = std::max<uint32_t>(1u, n / 40000u);
        for (int it = 0; it < 28; ++it) {
            int64_t g[OCT_NF]{}, h[OCT_NF]{};
            for (uint32_t j = 0; j < n; j += stride) {
                uint32_t idx = idxs[j];
                const int8_t* f = all_f + (size_t)idx * OCT_NF;
                int32_t acc_q10 = 0;
                for (int k = 0; k < OCT_NF; ++k) acc_q10 += w[k] * (int32_t)f[k];
                int32_t q6 = (acc_q10 >= 0) ? (acc_q10 >> 4) : -((-acc_q10) >> 4);
                int32_t p = (int32_t)SL.sq(q6);
                int32_t err = (bits[idx] ? 2048 : 0) - p;
                int32_t wt  = (p * (2048 - p)) >> 11;
                for (int k = 0; k < OCT_NF; ++k) {
                    int32_t fk = f[k];
                    if (fk == 0) continue;
                    g[k] += (int64_t)err * fk;
                    h[k] += (int64_t)wt  * (fk * fk);
                }
            }
            int64_t damp_num = (it < 16) ? 30LL : 18LL;
            for (int k = 0; k < OCT_NF; ++k) {
                int64_t reg_g = (k == OCT_NF - 1) ? 0LL : ((int64_t)w[k] << 2);
                int64_t gk = g[k] - reg_g;
                int64_t hk = h[k] + ((k == OCT_NF - 1) ? 2048LL : 4096LL) + 16384LL;
                int64_t num = damp_num * gk;
                int64_t step = (num >= 0) ? (num / hk) : -((-num) / hk);
                int64_t v = (int64_t)vel[k] * 184LL;
                vel[k] = (int32_t)((v >= 0) ? (v >> 8) : -((-v) >> 8)) + (int32_t)step;
                w[k] = std::clamp<int32_t>(w[k] + vel[k], -120 * 32, 120 * 32);
            }
        }
        for (int k = 0; k < OCT_NF; ++k) {
            int32_t q = (w[k] >= 0) ? ((w[k] + 16) >> 5) : -((-w[k] + 16) >> 5);
            out_w[k] = (int8_t)std::clamp<int32_t>(q, -120, 120);
        }
    }

    static void fit_group_model(
        const uint8_t* cids, const uint16_t* nl1s, const uint8_t* nl2s, const int8_t* all_f,
        const uint8_t* bits, uint32_t cnt, OctGroupModel& M)
    {
        std::memset(&M, 0, sizeof(M));
        uint32_t c1 = 0;
        for (uint32_t i = 0; i < cnt; ++i) c1 += bits[i];
        M.p_const = (uint16_t)std::clamp<uint32_t>(
            (uint32_t)(((uint64_t)(c1 * 2u + 1u) << 10) / (cnt + 1u)), 1u, 2047u);
        if (cnt < 2048u) { M.mode = 0; return; }
        if (cnt < 28000u) {
            M.mode = 1;
            M.cls_mask = 1u;
            std::vector<uint32_t> all(cnt);
            for (uint32_t i = 0; i < cnt; ++i) all[i] = i;
            fit_one_kernel_int(all, all_f, bits, M.W[0]);
            return;
        }
        M.mode = 2;
        std::vector<uint32_t> by_c[OCT_N_CLS], fb;
        for (uint32_t i = 0; i < cnt; ++i) by_c[cids[i]].push_back(i);
        uint32_t min_k = std::max<uint32_t>(6000u, cnt / 32u);
        for (int c = 1; c < OCT_N_CLS; ++c) {
            if (by_c[c].size() >= min_k) {
                M.cls_mask |= (1u << c);
                fit_one_kernel_int(by_c[c], all_f, bits, M.W[c]);
            } else {
                fb.insert(fb.end(), by_c[c].begin(), by_c[c].end());
            }
        }
        fb.insert(fb.end(), by_c[0].begin(), by_c[0].end());
        if (!fb.empty()) {
            M.cls_mask |= 1u;
            fit_one_kernel_int(fb, all_f, bits, M.W[0]);
        }

        const auto& SL = oct_sig_lut();
        std::vector<int32_t> q6_buf(cnt);
        int64_t err1[512]{}, wt1[512]{};
        uint32_t cnt1[512]{};
        for (uint32_t i = 0; i < cnt; ++i) {
            uint8_t k = ((M.cls_mask >> cids[i]) & 1u) ? cids[i] : 0u;
            int32_t acc = 0;
            const int8_t* f = all_f + (size_t)i * OCT_NF;
            for (int t = 0; t < OCT_NF; ++t) acc += (int32_t)M.W[k][t] * (int32_t)f[t];
            int32_t q6 = std::clamp(acc << 1, -512, 512);
            q6_buf[i] = q6;
            int32_t p = (int32_t)SL.sq(q6);
            uint16_t nc = nl1s[i];
            err1[nc] += (bits[i] ? 2048 : 0) - p;
            wt1[nc]  += (p * (2048 - p)) >> 11;
            ++cnt1[nc];
        }
        for (int c = 0; c < 512; ++c) {
            if (cnt1[c] >= 24) {
                int64_t num = err1[c] * 16LL, den = wt1[c] + 16384LL;
                int64_t q = (num >= 0) ? (num / den) : -((-num) / den);
                M.nl1[c] = (int8_t)std::clamp<int64_t>(q, -63, 63);
            }
        }
        int64_t err2[128]{}, wt2[128]{};
        uint32_t cnt2[128]{};
        for (uint32_t i = 0; i < cnt; ++i) {
            int32_t q6 = std::clamp(q6_buf[i] + ((int32_t)M.nl1[nl1s[i]] << 2), -512, 512);
            int32_t p = (int32_t)SL.sq(q6);
            uint8_t nc = nl2s[i];
            err2[nc] += (bits[i] ? 2048 : 0) - p;
            wt2[nc]  += (p * (2048 - p)) >> 11;
            ++cnt2[nc];
        }
        for (int c = 0; c < 128; ++c) {
            if (cnt2[c] >= 36) {
                int64_t num = err2[c] * 16LL, den = wt2[c] + 24576LL;
                int64_t q = (num >= 0) ? (num / den) : -((-num) / den);
                M.nl2[c] = (int8_t)std::clamp<int64_t>(q, -63, 63);
            }
        }
    }
};

} // namespace pcc4_gpu
