// PCC4 Track C — CUDA (sm_75+) Hardware-Accelerated Encoders for OctGpuPcc4 & RgbLodGpuPcc4
//   - 100% Pure-Integer Deterministic (zero libm, zero floats, exact 64-bit integer reductions)
//   - 100% Bit-Exact SHA-256 identical archive output to CPU encoders (OctGpuPcc4::encode & RgbLodGpuPcc4::encode)
//   - Transposed zero-atomic shared-memory Diagonal-Newton training + 24x __dp4a + 256-Stream (8-Warp) rANS
#pragma once

namespace pcc4_gpu {

__constant__ int16_t c_oct_lgt[2048];

__device__ __forceinline__ uint16_t dev_oct_sq(int32_t x) {
    if (x < -512) x = -512;
    if (x >  512) x =  512;
    return c_oct_sig[x + 512];
}

__device__ __forceinline__ int16_t dev_oct_st(uint32_t p) {
    if (p < 1u) p = 1u;
    if (p > 2047u) p = 2047u;
    return c_oct_lgt[p];
}

// ============================================================================
// PART 1: OctGpuPcc4 CUDA Encode Kernels
// ============================================================================
__global__ void k_oct_make_morton(
    const int64_t* __restrict__ X, const int64_t* __restrict__ Y, const int64_t* __restrict__ Z,
    uint32_t n, int64_t xmin, int64_t ymin, int64_t zmin, uint64_t gx, uint64_t gy, uint64_t gz,
    uint64_t* __restrict__ out_keys, uint32_t* __restrict__ out_idx)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t ux = (uint32_t)((uint64_t)(X[i] - xmin) / gx);
    uint32_t uy = (uint32_t)((uint64_t)(Y[i] - ymin) / gy);
    uint32_t uz = (uint32_t)((uint64_t)(Z[i] - zmin) / gz);
    out_keys[i] = morton3_u21(ux, uy, uz);
    out_idx[i]  = i;
}

__global__ void k_oct_sum_u8(const uint8_t* __restrict__ bits, uint32_t cnt, uint32_t* __restrict__ out_sum) {
    __shared__ uint32_t sh[256];
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    sh[threadIdx.x] = (i < cnt) ? (uint32_t)bits[i] : 0u;
    __syncthreads();
    for (uint32_t s = 128u; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_sum, sh[0]);
}

__global__ void k_oct_enc_idcm_check(
    const uint8_t*  __restrict__ pcnt26,
    const uint32_t* __restrict__ cur_beg,
    const uint32_t* __restrict__ cur_end,
    uint32_t M, uint8_t max_nb,
    uint32_t* __restrict__ iso_flags,
    uint8_t*  __restrict__ was_idcm)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    if (pcnt26[i] <= max_nb) {
        iso_flags[i] = 1u;
        was_idcm[i]  = (cur_end[i] - cur_beg[i] == 1u) ? 1u : 0u;
    } else {
        iso_flags[i] = 0u;
        was_idcm[i]  = 0u;
    }
}

__global__ void k_oct_enc_gather_idcm(
    const uint32_t* __restrict__ iso_flags,
    const uint32_t* __restrict__ iso_off,
    const uint8_t*  __restrict__ was_idcm,
    const uint32_t* __restrict__ cur_beg,
    uint32_t M,
    uint8_t*  __restrict__ out_bits,
    uint32_t* __restrict__ out_leaf_idx)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M || !iso_flags[i]) return;
    uint32_t pos = iso_off[i];
    out_bits[pos]     = was_idcm[i];
    out_leaf_idx[pos] = cur_beg[i];
}

__global__ void k_oct_enc_true_occ(
    const uint64_t* __restrict__ leaf_keys,
    const uint32_t* __restrict__ cur_beg,
    const uint32_t* __restrict__ cur_end,
    const uint8_t*  __restrict__ was_idcm,
    uint32_t M, int d,
    uint8_t*  __restrict__ true_occ,
    uint32_t* __restrict__ cb9)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    if (was_idcm[i]) {
        true_occ[i] = 0;
        return;
    }
    uint32_t p = cur_beg[i], pe = cur_end[i];
    uint8_t occ = 0;
    int sh = 3 * d;
    uint32_t* cb = cb9 + (size_t)i * 9u;
    for (int o = 0; o < 8; ++o) {
        cb[o] = p;
        uint32_t lo = p, hi = pe;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if ((int)((leaf_keys[mid] >> sh) & 7ull) <= o) lo = mid + 1;
            else hi = mid;
        }
        if (lo > p) occ |= (uint8_t)(1u << o);
        p = lo;
    }
    cb[8] = pe;
    true_occ[i] = occ;
}

__global__ void k_oct_enc_mark_act(
    const uint8_t* __restrict__ was_idcm,
    const uint8_t* __restrict__ ppar,
    const uint8_t* __restrict__ dec_occ,
    uint32_t M, int sub, int n_sub, bool is_last,
    uint32_t* __restrict__ flags)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    if (was_idcm[i] || (n_sub == 2 && ppar[i] != sub) || (is_last && dec_occ[i] == 0)) {
        flags[i] = 0u;
    } else {
        flags[i] = 1u;
    }
}

__global__ void k_oct_enc_build_feats(
    const uint32_t* __restrict__ act_idx, uint32_t n_act,
    int ph, int sub, int n_sub, int o,
    const int32_t*  __restrict__ pnb,
    const uint8_t*  __restrict__ ppar,
    const uint8_t*  __restrict__ dec_occ,
    const uint8_t*  __restrict__ true_occ,
    uint32_t g_off,
    int8_t*   __restrict__ g_feats,
    uint8_t*  __restrict__ g_cids,
    uint16_t* __restrict__ g_nl1s,
    uint8_t*  __restrict__ g_nl2s,
    uint8_t*  __restrict__ g_bits)
{
    uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_act) return;
    uint32_t i = act_idx[a];
    uint32_t pos = g_off + a;
    uint8_t cid = 0, nl2 = 0;
    uint16_t nl1 = 0;
    oct_build_feat_hd(c_oct_s3, i, ph, sub, n_sub, o, pnb, ppar, dec_occ,
                      g_feats + (size_t)pos * OCT_NF, cid, nl1, nl2);
    g_cids[pos] = cid;
    g_nl1s[pos] = nl1;
    g_nl2s[pos] = nl2;
    g_bits[pos] = (uint8_t)((true_occ[i] >> o) & 1u);
}

__global__ void k_oct_enc_commit_occ(
    const uint8_t* __restrict__ was_idcm,
    const uint8_t* __restrict__ ppar,
    const uint8_t* __restrict__ true_occ,
    uint32_t M, int sub, int n_sub, int o,
    uint8_t* __restrict__ dec_occ)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M || was_idcm[i]) return;
    if (n_sub == 2 && ppar[i] != sub) return;
    if ((true_occ[i] >> o) & 1u) dec_occ[i] |= (uint8_t)(1u << o);
}

__global__ void k_oct_blk_hist20(
    const uint8_t* __restrict__ cids, uint32_t cnt, uint32_t* __restrict__ blk_cnt)
{
    __shared__ uint32_t sh[OCT_N_CLS];
    if (threadIdx.x < OCT_N_CLS) sh[threadIdx.x] = 0u;
    __syncthreads();
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < cnt) atomicAdd(&sh[cids[i]], 1u);
    __syncthreads();
    if (threadIdx.x < OCT_N_CLS) blk_cnt[blockIdx.x * OCT_N_CLS + threadIdx.x] = sh[threadIdx.x];
}

__global__ void k_oct_scan_hist20(
    const uint32_t* __restrict__ blk_cnt, uint32_t n_blk,
    uint32_t* __restrict__ blk_off, uint32_t* __restrict__ tot_cnt)
{
    uint32_t c = threadIdx.x;
    if (c >= OCT_N_CLS) return;
    uint32_t run = 0;
    for (uint32_t b = 0; b < n_blk; ++b) {
        blk_off[b * OCT_N_CLS + c] = run;
        run += blk_cnt[b * OCT_N_CLS + c];
    }
    tot_cnt[c] = run;
}

__global__ void k_oct_blk_scatter20(
    const uint8_t*  __restrict__ cids, uint32_t cnt,
    const uint32_t* __restrict__ blk_off,
    const uint32_t* __restrict__ bin_base,
    uint32_t* __restrict__ cls_idxs)
{
    __shared__ uint8_t sc[256];
    uint32_t base_i = blockIdx.x * 256u;
    uint32_t block_n = (cnt > base_i) ? ((cnt - base_i < 256u) ? (cnt - base_i) : 256u) : 0u;
    if (threadIdx.x < block_n) sc[threadIdx.x] = cids[base_i + threadIdx.x];
    __syncthreads();
    if (threadIdx.x < OCT_N_CLS) {
        uint32_t c = threadIdx.x;
        uint32_t dst = bin_base[c] + blk_off[blockIdx.x * OCT_N_CLS + c];
        for (uint32_t k = 0; k < block_n; ++k) {
            if (sc[k] == c) cls_idxs[dst++] = base_i + k;
        }
    }
}

struct OctClsJob {
    uint32_t cls;
    uint32_t off;
    uint32_t len;
};

// Zero-atomic transposed pure-integer Diagonal-Newton trainer (100% bit-identical to fit_one_kernel_int!)
// Launch: <<<n_jobs, 192>>> (2 halves x 96 features, 64-sample shared tile)
__global__ void k_oct_fit_kernels_gpu(
    const OctClsJob* __restrict__ jobs,
    const uint32_t*  __restrict__ cls_idxs, // nullptr => identity index (mode == 1)
    const int8_t*    __restrict__ all_f,
    const uint8_t*   __restrict__ bits,
    int8_t*          __restrict__ out_W)    // OCT_N_CLS * OCT_NF
{
    const OctClsJob job = jobs[blockIdx.x];
    const uint32_t n = job.len;
    const uint32_t tid = threadIdx.x;
    const uint32_t k_feat = tid % OCT_NF;
    const uint32_t h_id   = tid / OCT_NF; // 0 or 1

    __shared__ int32_t  sw[OCT_NF];
    __shared__ int32_t  svel[OCT_NF];
    __shared__ uint32_t sc1[192];
    __shared__ int8_t   sf[64][100]; // padded to avoid shared bank conflicts
    __shared__ int32_t  serr[64];
    __shared__ int32_t  swt[64];
    __shared__ int64_t  sg1[OCT_NF];
    __shared__ int64_t  sh1[OCT_NF];

    // Exact c1 count across ALL n elements in class (not strided, matching CPU line 1101)
    uint32_t lc1 = 0;
    for (uint32_t j = tid; j < n; j += 192u) {
        uint32_t idx = cls_idxs ? cls_idxs[job.off + j] : (job.off + j);
        lc1 += bits[idx];
    }
    sc1[tid] = lc1;
    __syncthreads();
    if (tid == 0) {
        uint32_t c1 = 0;
        for (int t = 0; t < 192; ++t) c1 += sc1[t];
        uint32_t p0 = (uint32_t)(((uint64_t)(c1 * 2u + 1u) << 10) / (n + 1u));
        if (p0 < 1u) p0 = 1u;
        if (p0 > 2047u) p0 = 2047u;
        int32_t b0 = (int32_t)dev_oct_st(p0) << 3;
        if (b0 < -120 * 32) b0 = -120 * 32;
        if (b0 >  120 * 32) b0 =  120 * 32;
        sw[OCT_NF - 1] = b0;
        svel[OCT_NF - 1] = 0;
    }
    if (tid < OCT_NF - 1) {
        sw[tid] = 0;
        svel[tid] = 0;
    }
    __syncthreads();

    uint32_t stride = n / 40000u;
    if (stride < 1u) stride = 1u;
    uint32_t n_samps = (n + stride - 1u) / stride;

    for (int it = 0; it < 28; ++it) {
        int64_t lg = 0, lh = 0;
        for (uint32_t base = 0; base < n_samps; base += 64u) {
            uint32_t tile_n = (n_samps - base < 64u) ? (n_samps - base) : 64u;
            if (tid < tile_n) {
                uint32_t j = (base + tid) * stride;
                uint32_t idx = cls_idxs ? cls_idxs[job.off + j] : (job.off + j);
                const int8_t* f = all_f + (size_t)idx * OCT_NF;
                int32_t acc_q10 = 0;
                for (int k = 0; k < OCT_NF; ++k) {
                    int8_t fk = f[k];
                    sf[tid][k] = fk;
                    acc_q10 += sw[k] * (int32_t)fk;
                }
                int32_t q6 = (acc_q10 >= 0) ? (acc_q10 >> 4) : -((-acc_q10) >> 4);
                int32_t p = (int32_t)dev_oct_sq(q6);
                serr[tid] = (bits[idx] ? 2048 : 0) - p;
                swt[tid]  = (p * (2048 - p)) >> 11;
            }
            __syncthreads();
            uint32_t sb = h_id * 32u;
            uint32_t se = sb + 32u;
            if (se > tile_n) se = tile_n;
            for (uint32_t s = sb; s < se; ++s) {
                int32_t fk = (int32_t)sf[s][k_feat];
                if (fk != 0) {
                    lg += (int64_t)serr[s] * fk;
                    lh += (int64_t)swt[s]  * (fk * fk);
                }
            }
            __syncthreads();
        }
        if (h_id == 1u) {
            sg1[k_feat] = lg;
            sh1[k_feat] = lh;
        }
        __syncthreads();
        if (h_id == 0u) {
            int64_t gtot = lg + sg1[k_feat];
            int64_t htot = lh + sh1[k_feat];
            int64_t damp_num = (it < 16) ? 30LL : 18LL;
            int64_t reg_g = (k_feat == OCT_NF - 1) ? 0LL : ((int64_t)sw[k_feat] << 2);
            int64_t gk = gtot - reg_g;
            int64_t hk = htot + ((k_feat == OCT_NF - 1) ? 2048LL : 4096LL) + 16384LL;
            int64_t num = damp_num * gk;
            int64_t step = (num >= 0) ? (num / hk) : -((-num) / hk);
            int64_t v = (int64_t)svel[k_feat] * 184LL;
            int32_t nv = (int32_t)((v >= 0) ? (v >> 8) : -((-v) >> 8)) + (int32_t)step;
            svel[k_feat] = nv;
            int32_t nw = sw[k_feat] + nv;
            if (nw < -120 * 32) nw = -120 * 32;
            if (nw >  120 * 32) nw =  120 * 32;
            sw[k_feat] = nw;
        }
        __syncthreads();
    }

    if (tid < OCT_NF) {
        int32_t wk = sw[tid];
        int32_t q = (wk >= 0) ? ((wk + 16) >> 5) : -((-wk + 16) >> 5);
        if (q < -120) q = -120;
        if (q >  120) q =  120;
        out_W[job.cls * OCT_NF + tid] = (int8_t)q;
    }
}

__global__ void k_oct_nl1_accum(
    const uint8_t*  __restrict__ cids,
    const uint16_t* __restrict__ nl1s,
    const int8_t*   __restrict__ all_f,
    const uint8_t*  __restrict__ bits,
    const int8_t*   __restrict__ W_flat,
    uint32_t cls_mask, uint32_t cnt,
    int32_t*  __restrict__ q6_buf,
    int64_t*  __restrict__ err1,
    int64_t*  __restrict__ wt1,
    uint32_t* __restrict__ cnt1)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    uint8_t k = ((cls_mask >> cids[i]) & 1u) ? cids[i] : 0u;
    const int32_t* w32 = reinterpret_cast<const int32_t*>(W_flat + (size_t)k * OCT_NF);
    const int32_t* f32 = reinterpret_cast<const int32_t*>(all_f + (size_t)i * OCT_NF);
    int32_t acc = 0;
#pragma unroll
    for (int j = 0; j < OCT_NF / 4; ++j) acc = __dp4a(w32[j], f32[j], acc);
    int32_t q6 = acc << 1;
    if (q6 < -512) q6 = -512;
    if (q6 >  512) q6 =  512;
    q6_buf[i] = q6;
    int32_t p = (int32_t)dev_oct_sq(q6);
    int64_t e = (int64_t)((bits[i] ? 2048 : 0) - p);
    int64_t wt = (int64_t)((p * (2048 - p)) >> 11);
    uint16_t nc = nl1s[i];
    atomicAdd(reinterpret_cast<unsigned long long*>(&err1[nc]), static_cast<unsigned long long>(e));
    atomicAdd(reinterpret_cast<unsigned long long*>(&wt1[nc]),  static_cast<unsigned long long>(wt));
    atomicAdd(&cnt1[nc], 1u);
}

__global__ void k_oct_nl1_finalize(
    const int64_t* __restrict__ err1, const int64_t* __restrict__ wt1,
    const uint32_t* __restrict__ cnt1, int8_t* __restrict__ out_nl1)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 512u) return;
    if (cnt1[c] >= 24u) {
        int64_t num = err1[c] * 16LL, den = wt1[c] + 16384LL;
        int64_t q = (num >= 0) ? (num / den) : -((-num) / den);
        if (q < -63) q = -63;
        if (q >  63) q =  63;
        out_nl1[c] = (int8_t)q;
    } else {
        out_nl1[c] = 0;
    }
}

__global__ void k_oct_nl2_accum(
    const int32_t*  __restrict__ q6_buf,
    const uint16_t* __restrict__ nl1s,
    const uint8_t*  __restrict__ nl2s,
    const uint8_t*  __restrict__ bits,
    const int8_t*   __restrict__ nl1_tbl,
    uint32_t cnt,
    int64_t*  __restrict__ err2,
    int64_t*  __restrict__ wt2,
    uint32_t* __restrict__ cnt2)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    int32_t q6 = q6_buf[i] + ((int32_t)nl1_tbl[nl1s[i]] << 2);
    if (q6 < -512) q6 = -512;
    if (q6 >  512) q6 =  512;
    int32_t p = (int32_t)dev_oct_sq(q6);
    int64_t e = (int64_t)((bits[i] ? 2048 : 0) - p);
    int64_t wt = (int64_t)((p * (2048 - p)) >> 11);
    uint8_t nc = nl2s[i];
    atomicAdd(reinterpret_cast<unsigned long long*>(&err2[nc]), static_cast<unsigned long long>(e));
    atomicAdd(reinterpret_cast<unsigned long long*>(&wt2[nc]),  static_cast<unsigned long long>(wt));
    atomicAdd(&cnt2[nc], 1u);
}

__global__ void k_oct_nl2_finalize(
    const int64_t* __restrict__ err2, const int64_t* __restrict__ wt2,
    const uint32_t* __restrict__ cnt2, int8_t* __restrict__ out_nl2)
{
    uint32_t c = threadIdx.x;
    if (c >= 128u) return;
    if (cnt2[c] >= 36u) {
        int64_t num = err2[c] * 16LL, den = wt2[c] + 24576LL;
        int64_t q = (num >= 0) ? (num / den) : -((-num) / den);
        if (q < -63) q = -63;
        if (q >  63) q =  63;
        out_nl2[c] = (int8_t)q;
    } else {
        out_nl2[c] = 0;
    }
}

__global__ void k_oct_eval_probs_enc(
    const uint8_t*  __restrict__ g_cids,
    const uint16_t* __restrict__ g_nl1s,
    const uint8_t*  __restrict__ g_nl2s,
    const int8_t*   __restrict__ g_feats,
    uint32_t cnt,
    uint16_t* __restrict__ out_probs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    out_probs[i] = oct_eval_prob_hd(c_oct_gm, c_oct_sig, g_cids[i], g_nl1s[i], g_nl2s[i],
                                    g_feats + (size_t)i * OCT_NF);
}

__global__ void k_oct_enc_expand_next(
    const uint64_t* __restrict__ cur_keys,
    const uint8_t*  __restrict__ was_idcm,
    const uint8_t*  __restrict__ true_occ,
    const uint32_t* __restrict__ cb9,
    const uint32_t* __restrict__ child_off,
    uint32_t M,
    uint64_t* __restrict__ nxt_keys,
    uint32_t* __restrict__ nxt_beg,
    uint32_t* __restrict__ nxt_end)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M || was_idcm[i]) return;
    uint64_t pk = cur_keys[i] << 3;
    uint8_t occ = true_occ[i];
    const uint32_t* cb = cb9 + (size_t)i * 9u;
    uint32_t dst = child_off[i];
    for (int o = 0; o < 8; ++o) {
        if (!((occ >> o) & 1u)) continue;
        nxt_keys[dst] = pk | (uint64_t)o;
        nxt_beg[dst]  = cb[o];
        nxt_end[dst]  = cb[o + 1];
        ++dst;
    }
}

// Persistent 256-Stream (8-Warp) Binary rANS Encode across 8 SMs (<<<8, 32>>>)
__global__ void k_oct_brans_encode(
    const uint8_t*  __restrict__ all_bits,
    const uint16_t* __restrict__ all_probs,
    const uint32_t* __restrict__ sl_off,
    const uint32_t* __restrict__ sl_cnt,
    uint32_t n_slices,
    uint8_t*  __restrict__ sbuf_all,
    uint32_t  sbuf_stride,
    uint32_t* __restrict__ out_slen)
{
    uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= BRANS_S) return;
    uint8_t* buf = sbuf_all + (size_t)s * sbuf_stride;
    uint32_t len = 0;
    uint32_t x = BRANS_L;
    for (int pi = (int)n_slices - 1; pi >= 0; --pi) {
        uint32_t cnt = sl_cnt[pi];
        if (s >= cnt) continue;
        uint32_t off = sl_off[pi];
        const uint8_t*  bt = all_bits + off;
        const uint16_t* pr = all_probs + off;
        uint32_t k_max = (cnt - 1u - s) / BRANS_S;
        for (int32_t k = (int32_t)k_max; k >= 0; --k) {
            uint32_t idx = (uint32_t)k * BRANS_S + s;
            uint32_t bit = bt[idx], p1 = pr[idx];
            uint32_t freq  = bit ? p1 : (BRANS_M - p1);
            uint32_t start = bit ? (BRANS_M - p1) : 0u;
            uint32_t x_max = ((BRANS_L >> BRANS_BITS) << 8) * freq;
            while (x >= x_max) { buf[len++] = (uint8_t)(x & 0xFFu); x >>= 8; }
            x = ((x / freq) << BRANS_BITS) + (x % freq) + start;
        }
    }
    for (int b = 0; b < 4; ++b) { buf[len++] = (uint8_t)(x & 0xFFu); x >>= 8; }
    // Reverse in-place so decoder reads forward
    for (uint32_t l = 0, r = len - 1u; l < r; ++l, --r) {
        uint8_t tmp = buf[l]; buf[l] = buf[r]; buf[r] = tmp;
    }
    out_slen[s] = len;
}

inline std::vector<uint8_t> pcc4_oct_cuda_encode_impl(
    const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
    std::vector<uint32_t>* out_perm = nullptr,
    double* out_ms = nullptr)
{
    if (out_perm) { out_perm->clear(); out_perm->reserve(n); }
    BitBufW out;
    out.put_u32_le((uint32_t)n);
    if (n == 0) { if (out_ms) *out_ms = 0.0; return out.buf; }

    auto t_wall0 = std::chrono::steady_clock::now();

    static bool const_enc_inited = false;
    if (!const_enc_inited) {
        const auto& T = oct_s3_tables();
        const auto& SL = oct_sig_lut();
        cudaMemcpyToSymbol(c_oct_s3,  &T,     sizeof(OctS3Tables));
        cudaMemcpyToSymbol(c_oct_sig, SL.sig, sizeof(SL.sig));
        cudaMemcpyToSymbol(c_oct_lgt, SL.lgt, sizeof(SL.lgt));
        const_enc_inited = true;
    }

    int64_t xmin = X[0], xmax = X[0], ymin = Y[0], ymax = Y[0], zmin = Z[0], zmax = Z[0];
    for (size_t i = 1; i < n; ++i) {
        if (X[i] < xmin) xmin = X[i]; if (X[i] > xmax) xmax = X[i];
        if (Y[i] < ymin) ymin = Y[i]; if (Y[i] > ymax) ymax = Y[i];
        if (Z[i] < zmin) zmin = Z[i]; if (Z[i] > zmax) zmax = Z[i];
    }
    auto gcd_u = [](uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; };
    uint64_t gx = 0, gy = 0, gz = 0;
    for (size_t i = 0; i < n; ++i) {
        gx = gcd_u(gx, (uint64_t)(X[i] - xmin));
        gy = gcd_u(gy, (uint64_t)(Y[i] - ymin));
        gz = gcd_u(gz, (uint64_t)(Z[i] - zmin));
        if (gx == 1 && gy == 1 && gz == 1) break;
    }
    if (!gx) gx = 1; if (!gy) gy = 1; if (!gz) gz = 1;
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
    if (has_gcd) { out.put_u64_le(gx); out.put_u64_le(gy); out.put_u64_le(gz); }
    if (max_b == 0) {
        if (out_perm) for (size_t i = 0; i < n; ++i) out_perm->push_back((uint32_t)i);
        if (out_ms) *out_ms = 0.0;
        return out.buf;
    }

    // GPU Morton key generation + stable CUB RadixSort
    int64_t *d_X = nullptr, *d_Y = nullptr, *d_Z = nullptr;
    uint64_t *d_mk_in = nullptr, *d_mk_out = nullptr;
    uint32_t *d_idx_in = nullptr, *d_idx_out = nullptr;
    cudaMalloc(&d_X, sizeof(int64_t) * n); cudaMalloc(&d_Y, sizeof(int64_t) * n); cudaMalloc(&d_Z, sizeof(int64_t) * n);
    cudaMalloc(&d_mk_in, sizeof(uint64_t) * n); cudaMalloc(&d_mk_out, sizeof(uint64_t) * n);
    cudaMalloc(&d_idx_in, sizeof(uint32_t) * n); cudaMalloc(&d_idx_out, sizeof(uint32_t) * n);
    cudaMemcpy(d_X, X, sizeof(int64_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_Y, Y, sizeof(int64_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_Z, Z, sizeof(int64_t) * n, cudaMemcpyHostToDevice);
    k_oct_make_morton<<<((uint32_t)n + 255u) / 256u, 256>>>(d_X, d_Y, d_Z, (uint32_t)n, xmin, ymin, zmin, gx, gy, gz, d_mk_in, d_idx_in);
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Z);

    void* d_cub = nullptr; size_t cub_sz = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, cub_sz, d_mk_in, d_mk_out, d_idx_in, d_idx_out, (int)n, 0, 63);
    cudaMalloc(&d_cub, cub_sz);
    cub::DeviceRadixSort::SortPairs(d_cub, cub_sz, d_mk_in, d_mk_out, d_idx_in, d_idx_out, (int)n, 0, 63);

    std::vector<uint64_t> sorted_k(n);
    std::vector<uint32_t> orig_idx(n);
    cudaMemcpy(sorted_k.data(), d_mk_out, sizeof(uint64_t) * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(orig_idx.data(), d_idx_out, sizeof(uint32_t) * n, cudaMemcpyDeviceToHost);
    cudaFree(d_mk_in); cudaFree(d_mk_out); cudaFree(d_idx_in); cudaFree(d_idx_out);

    std::vector<uint64_t> leaf_keys;
    std::vector<uint32_t> leaf_cnt, leaf_obeg;
    leaf_keys.reserve(n); leaf_cnt.reserve(n); leaf_obeg.reserve(n);
    bool has_dups = false;
    for (size_t i = 0; i < n; ) {
        size_t j = i + 1;
        while (j < n && sorted_k[j] == sorted_k[i]) ++j;
        uint32_t c = (uint32_t)(j - i);
        if (c > 1) has_dups = true;
        leaf_keys.push_back(sorted_k[i]);
        leaf_cnt.push_back(c);
        leaf_obeg.push_back((uint32_t)i);
        i = j;
    }
    std::vector<uint64_t>().swap(sorted_k);

    const auto& T = oct_s3_tables();
    size_t n_u = leaf_keys.size();
    size_t d1_hits = 0, samps = 0, step = std::max<size_t>(1, n_u / 4096);
    for (size_t i = 0; i < n_u; i += step) {
        ++samps;
        uint64_t k0 = leaf_keys[i];
        int32_t x0 = (int32_t)compact3_u21(k0 >> 2);
        int32_t y0 = (int32_t)compact3_u21(k0 >> 1);
        int32_t z0 = (int32_t)compact3_u21(k0);
        for (int nb = 0; nb < 6; ++nb) {
            int32_t nx = x0 + T.nb26[nb][0], ny = y0 + T.nb26[nb][1], nz = z0 + T.nb26[nb][2];
            if (nx >= 0 && ny >= 0 && nz >= 0 &&
                find_morton_sorted(leaf_keys.data(), (uint32_t)n_u,
                                   morton3_u21((uint32_t)nx, (uint32_t)ny, (uint32_t)nz), (uint32_t)i) >= 0) {
                ++d1_hits; break;
            }
        }
    }
    uint8_t sparse_max_nb = (d1_hits * 10 < samps * 5) ? 2u : 0u;
    out.put_bits(sparse_max_nb, 4);
    out.put_bit(has_dups ? 1u : 0u);

    uint64_t* d_leaf_keys = nullptr;
    cudaMalloc(&d_leaf_keys, sizeof(uint64_t) * n_u);
    cudaMemcpy(d_leaf_keys, leaf_keys.data(), sizeof(uint64_t) * n_u, cudaMemcpyHostToDevice);

    uint32_t cap = std::max<uint32_t>((uint32_t)n_u, 1024u);
    uint64_t *d_cur_k = nullptr, *d_nxt_k = nullptr;
    uint32_t *d_cur_b = nullptr, *d_cur_e = nullptr, *d_nxt_b = nullptr, *d_nxt_e = nullptr;
    int32_t  *d_pnb = nullptr;
    uint8_t  *d_ppar = nullptr, *d_pcnt = nullptr, *d_widcm = nullptr, *d_tocc = nullptr, *d_docc = nullptr;
    uint32_t *d_cb9 = nullptr, *d_flags = nullptr, *d_off = nullptr, *d_act = nullptr, *d_u32_tmp = nullptr;
    cudaMalloc(&d_cur_k, sizeof(uint64_t) * cap); cudaMalloc(&d_nxt_k, sizeof(uint64_t) * cap);
    cudaMalloc(&d_cur_b, sizeof(uint32_t) * cap); cudaMalloc(&d_cur_e, sizeof(uint32_t) * cap);
    cudaMalloc(&d_nxt_b, sizeof(uint32_t) * cap); cudaMalloc(&d_nxt_e, sizeof(uint32_t) * cap);
    cudaMalloc(&d_pnb,   sizeof(int32_t) * (size_t)cap * 26u);
    cudaMalloc(&d_ppar,  cap); cudaMalloc(&d_pcnt, cap); cudaMalloc(&d_widcm, cap);
    cudaMalloc(&d_tocc,  cap); cudaMalloc(&d_docc, cap);
    cudaMalloc(&d_cb9,   sizeof(uint32_t) * (size_t)cap * 9u);
    cudaMalloc(&d_flags, sizeof(uint32_t) * cap);
    cudaMalloc(&d_off,   sizeof(uint32_t) * cap);
    cudaMalloc(&d_act,   sizeof(uint32_t) * cap);
    cudaMalloc(&d_u32_tmp, sizeof(uint32_t) * cap);

    // Group feature buffers (resized dynamically as needed, max 4*M)
    size_t g_cap = 0;
    int8_t   *d_g_feats = nullptr;
    uint8_t  *d_g_cids = nullptr, *d_g_nl2s = nullptr, *d_g_bits = nullptr;
    uint16_t *d_g_nl1s = nullptr;
    uint32_t *d_cls_idxs = nullptr, *d_blk_cnt = nullptr, *d_blk_off = nullptr;
    int32_t  *d_q6_buf = nullptr;
    size_t blk_cap = 0;

    auto ensure_g_cap = [&](size_t need) {
        if (need <= g_cap) return;
        if (d_g_feats) {
            cudaFree(d_g_feats); cudaFree(d_g_cids); cudaFree(d_g_nl1s); cudaFree(d_g_nl2s);
            cudaFree(d_g_bits); cudaFree(d_cls_idxs); cudaFree(d_q6_buf);
        }
        g_cap = std::max(need, g_cap * 2);
        cudaMalloc(&d_g_feats, g_cap * OCT_NF);
        cudaMalloc(&d_g_cids,  g_cap);
        cudaMalloc(&d_g_nl1s,  sizeof(uint16_t) * g_cap);
        cudaMalloc(&d_g_nl2s,  g_cap);
        cudaMalloc(&d_g_bits,  g_cap);
        cudaMalloc(&d_cls_idxs, sizeof(uint32_t) * g_cap);
        cudaMalloc(&d_q6_buf,   sizeof(int32_t)  * g_cap);
        size_t nb = (g_cap + 255u) / 256u;
        if (nb > blk_cap) {
            if (d_blk_cnt) { cudaFree(d_blk_cnt); cudaFree(d_blk_off); }
            blk_cap = nb;
            cudaMalloc(&d_blk_cnt, sizeof(uint32_t) * blk_cap * OCT_N_CLS);
            cudaMalloc(&d_blk_off, sizeof(uint32_t) * blk_cap * OCT_N_CLS);
        }
    };

    // Persistent slice bit/prob accumulator on GPU
    size_t sl_cap = std::max<size_t>(n_u * 8u, 65536u);
    size_t sl_tot = 0;
    uint8_t  *d_all_bits  = nullptr;
    uint16_t *d_all_probs = nullptr;
    cudaMalloc(&d_all_bits,  sl_cap);
    cudaMalloc(&d_all_probs, sizeof(uint16_t) * sl_cap);
    auto ensure_sl_cap = [&](size_t need) {
        if (need <= sl_cap) return;
        size_t ncap = std::max(need, sl_cap * 2);
        uint8_t* nb = nullptr; uint16_t* np = nullptr;
        cudaMalloc(&nb, ncap); cudaMalloc(&np, sizeof(uint16_t) * ncap);
        if (sl_tot > 0) {
            cudaMemcpy(nb, d_all_bits,  sl_tot, cudaMemcpyDeviceToDevice);
            cudaMemcpy(np, d_all_probs, sizeof(uint16_t) * sl_tot, cudaMemcpyDeviceToDevice);
        }
        cudaFree(d_all_bits); cudaFree(d_all_probs);
        d_all_bits = nb; d_all_probs = np; sl_cap = ncap;
    };

    // Small persistent device scratch for model fitting
    uint32_t *d_tot_cnt = nullptr, *d_bin_base = nullptr, *d_cnt1 = nullptr, *d_cnt2 = nullptr, *d_sum_out = nullptr;
    int64_t  *d_err1 = nullptr, *d_wt1 = nullptr, *d_err2 = nullptr, *d_wt2 = nullptr;
    int8_t   *d_W = nullptr, *d_nl1 = nullptr, *d_nl2 = nullptr;
    OctClsJob* d_jobs = nullptr;
    cudaMalloc(&d_tot_cnt,  sizeof(uint32_t) * OCT_N_CLS);
    cudaMalloc(&d_bin_base, sizeof(uint32_t) * OCT_N_CLS);
    cudaMalloc(&d_W,        OCT_N_CLS * OCT_NF);
    cudaMalloc(&d_nl1,      512);
    cudaMalloc(&d_nl2,      128);
    cudaMalloc(&d_err1,     sizeof(int64_t) * 512);
    cudaMalloc(&d_wt1,      sizeof(int64_t) * 512);
    cudaMalloc(&d_cnt1,     sizeof(uint32_t) * 512);
    cudaMalloc(&d_err2,     sizeof(int64_t) * 128);
    cudaMalloc(&d_wt2,      sizeof(int64_t) * 128);
    cudaMalloc(&d_cnt2,     sizeof(uint32_t) * 128);
    cudaMalloc(&d_jobs,     sizeof(OctClsJob) * OCT_N_CLS);
    cudaMalloc(&d_sum_out,  sizeof(uint32_t));

    auto ensure_cub_scan = [&](uint32_t count) {
        if (count == 0) return;
        size_t need = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, need, d_flags, d_off, count);
        if (need > cub_sz) { cudaFree(d_cub); cub_sz = need; cudaMalloc(&d_cub, cub_sz); }
    };

    uint64_t root_k = 0; uint32_t root_b = 0, root_e = (uint32_t)n_u;
    cudaMemcpy(d_cur_k, &root_k, sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cur_b, &root_b, sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cur_e, &root_e, sizeof(uint32_t), cudaMemcpyHostToDevice);
    uint32_t M = 1;

    BitBufW mbw, idcm_bw;
    std::vector<uint32_t> idcm_leaf_idx;
    std::vector<uint32_t> sl_off_h, sl_cnt_h;

    for (int d = max_b - 1; d >= 0; --d) {
        uint32_t blkM = (M + 255u) / 256u;
        if (M > 0) {
            ensure_cub_scan(M);
            k_oct_build_pnb<<<blkM, 256>>>(d_cur_k, M, d_pnb, d_ppar, d_pcnt);
            cudaMemset(d_widcm, 0, M);
        }

        uint16_t idcm_prob = 1024;
        if (d >= 2 && M >= 32) {
            uint8_t max_nb = (d >= 3) ? sparse_max_nb : 0;
            k_oct_enc_idcm_check<<<blkM, 256>>>(d_pcnt, d_cur_b, d_cur_e, M, max_nb, d_flags, d_widcm);
            cub::DeviceScan::ExclusiveSum(d_cub, cub_sz, d_flags, d_off, M);
            uint32_t last_f = 0, last_o = 0;
            cudaMemcpy(&last_f, d_flags + (M - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&last_o, d_off   + (M - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost);
            uint32_t n_iso = last_f + last_o;
            if (n_iso > 0) {
                ensure_sl_cap(sl_tot + n_iso);
                k_oct_enc_gather_idcm<<<blkM, 256>>>(d_flags, d_off, d_widcm, d_cur_b, M,
                                                     d_all_bits + sl_tot, d_u32_tmp);
                std::vector<uint8_t> h_ibits(n_iso);
                std::vector<uint32_t> h_ileaf(n_iso);
                cudaMemcpy(h_ibits.data(), d_all_bits + sl_tot, n_iso, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ileaf.data(), d_u32_tmp, sizeof(uint32_t) * n_iso, cudaMemcpyDeviceToHost);
                uint32_t c1 = 0;
                int rx = std::min(d + 1, bx), ry = std::min(d + 1, by), rz = std::min(d + 1, bz);
                for (uint32_t j = 0; j < n_iso; ++j) {
                    c1 += h_ibits[j];
                    if (h_ibits[j]) {
                        uint32_t li = h_ileaf[j];
                        idcm_leaf_idx.push_back(li);
                        uint64_t lk = leaf_keys[li];
                        uint32_t lx = compact3_u21(lk >> 2), ly = compact3_u21(lk >> 1), lz = compact3_u21(lk);
                        if (rx > 0) idcm_bw.put_bits(lx & ((1u << rx) - 1u), rx);
                        if (ry > 0) idcm_bw.put_bits(ly & ((1u << ry) - 1u), ry);
                        if (rz > 0) idcm_bw.put_bits(lz & ((1u << rz) - 1u), rz);
                    }
                }
                idcm_prob = (uint16_t)std::clamp<uint32_t>(
                    (uint32_t)(((uint64_t)(c1 * 2u + 1u) << 10) / (n_iso + 1u)), 1u, 2047u);
                std::vector<uint16_t> h_ip(n_iso, idcm_prob);
                cudaMemcpy(d_all_probs + sl_tot, h_ip.data(), sizeof(uint16_t) * n_iso, cudaMemcpyHostToDevice);
                sl_off_h.push_back((uint32_t)sl_tot);
                sl_cnt_h.push_back(n_iso);
                sl_tot += n_iso;
            }
        }
        mbw.put_bits(idcm_prob, 11);

        if (M > 0) {
            k_oct_enc_true_occ<<<blkM, 256>>>(d_leaf_keys, d_cur_b, d_cur_e, d_widcm, M, d, d_tocc, d_cb9);
            cudaMemset(d_docc, 0, M);
        }

        int ax = (d < bx), ay = (d < by), az = (d < bz);
        uint8_t act_ph[8]; int na = 0;
        for (int ph = 0; ph < 8; ++ph) {
            int o = T.phase_oct[ph];
            if ((!ax && (o & 4)) || (!ay && (o & 2)) || (!az && (o & 1))) continue;
            act_ph[na++] = (uint8_t)ph;
        }
        {
            if (M > 0) ensure_g_cap((size_t)M * 4u);
            int n_grp = (d == 0) ? 3 : 2;
            for (int grp = 0; grp < n_grp; ++grp) {
                uint32_t g_cnt = 0;
                std::vector<uint32_t> grp_sl_sizes;
                for (int pi = 0; pi < na; ++pi) {
                    int ph = act_ph[pi];
                    int pgrp = (n_grp == 3) ? ((ph == 0) ? 0 : (ph < 4 ? 1 : 2)) : (ph < 4 ? 0 : 1);
                    if (pgrp != grp) continue;
                    int o = T.phase_oct[ph];
                    bool is_last = (pi == na - 1);
                    int n_sub = (M >= 16384 && (ph < 4 || d == 0)) ? 2 : 1;
                    for (int sub = 0; sub < n_sub; ++sub) {
                        uint32_t n_act = 0;
                        if (M > 0) {
                            k_oct_enc_mark_act<<<blkM, 256>>>(d_widcm, d_ppar, d_docc, M, sub, n_sub, is_last, d_flags);
                            cub::DeviceScan::ExclusiveSum(d_cub, cub_sz, d_flags, d_off, M);
                            uint32_t lf = 0, lo = 0;
                            cudaMemcpy(&lf, d_flags + (M - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost);
                            cudaMemcpy(&lo, d_off   + (M - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost);
                            n_act = lf + lo;
                            if (n_act > 0) {
                                k_oct_gather_idx<<<blkM, 256>>>(d_flags, d_off, M, d_act);
                                ensure_g_cap((size_t)g_cnt + n_act);
                                k_oct_enc_build_feats<<<(n_act + 255u) / 256u, 256>>>(
                                    d_act, n_act, ph, sub, n_sub, o, d_pnb, d_ppar, d_docc, d_tocc,
                                    g_cnt, d_g_feats, d_g_cids, d_g_nl1s, d_g_nl2s, d_g_bits);
                                g_cnt += n_act;
                            }
                            k_oct_enc_commit_occ<<<blkM, 256>>>(d_widcm, d_ppar, d_tocc, M, sub, n_sub, o, d_docc);
                        }
                        grp_sl_sizes.push_back(n_act);
                    }
                }

                // Fit OctGroupModel 100% on GPU (bit-exact with fit_group_model!)
                OctGroupModel gm{};
                uint32_t c1 = 0;
                if (g_cnt > 0) {
                    cudaMemset(d_sum_out, 0, sizeof(uint32_t));
                    k_oct_sum_u8<<<(g_cnt + 255u) / 256u, 256>>>(d_g_bits, g_cnt, d_sum_out);
                    cudaMemcpy(&c1, d_sum_out, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                }
                gm.p_const = (uint16_t)std::clamp<uint32_t>(
                    (uint32_t)(((uint64_t)(c1 * 2u + 1u) << 10) / (g_cnt + 1u)), 1u, 2047u);

                if (g_cnt < 2048u) {
                    gm.mode = 0;
                } else if (g_cnt < 28000u) {
                    gm.mode = 1;
                    gm.cls_mask = 1u;
                    OctClsJob job{0u, 0u, g_cnt};
                    cudaMemcpy(d_jobs, &job, sizeof(OctClsJob), cudaMemcpyHostToDevice);
                    cudaMemset(d_W, 0, OCT_N_CLS * OCT_NF);
                    k_oct_fit_kernels_gpu<<<1, 192>>>(d_jobs, nullptr, d_g_feats, d_g_bits, d_W);
                    cudaMemcpy(gm.W[0], d_W, OCT_NF, cudaMemcpyDeviceToHost);
                } else {
                    gm.mode = 2;
                    uint32_t n_blk = (g_cnt + 255u) / 256u;
                    k_oct_blk_hist20<<<n_blk, 256>>>(d_g_cids, g_cnt, d_blk_cnt);
                    k_oct_scan_hist20<<<1, OCT_N_CLS>>>(d_blk_cnt, n_blk, d_blk_off, d_tot_cnt);
                    uint32_t tot_c[OCT_N_CLS]{};
                    cudaMemcpy(tot_c, d_tot_cnt, sizeof(tot_c), cudaMemcpyDeviceToHost);

                    uint32_t min_k = std::max<uint32_t>(6000u, g_cnt / 32u);
                    uint32_t bin_base[OCT_N_CLS]{};
                    std::vector<OctClsJob> jobs;
                    uint32_t cur = 0;
                    for (int c = 1; c < OCT_N_CLS; ++c) {
                        if (tot_c[c] >= min_k) {
                            gm.cls_mask |= (1u << c);
                            bin_base[c] = cur;
                            jobs.push_back({(uint32_t)c, cur, tot_c[c]});
                            cur += tot_c[c];
                        }
                    }
                    uint32_t fb_off = cur;
                    for (int c = 1; c < OCT_N_CLS; ++c) {
                        if (tot_c[c] < min_k) {
                            bin_base[c] = cur;
                            cur += tot_c[c];
                        }
                    }
                    bin_base[0] = cur;
                    cur += tot_c[0];
                    if (cur > fb_off) {
                        gm.cls_mask |= 1u;
                        jobs.push_back({0u, fb_off, cur - fb_off});
                    }
                    cudaMemcpy(d_bin_base, bin_base, sizeof(bin_base), cudaMemcpyHostToDevice);
                    k_oct_blk_scatter20<<<n_blk, 256>>>(d_g_cids, g_cnt, d_blk_off, d_bin_base, d_cls_idxs);

                    cudaMemcpy(d_jobs, jobs.data(), sizeof(OctClsJob) * jobs.size(), cudaMemcpyHostToDevice);
                    cudaMemset(d_W, 0, OCT_N_CLS * OCT_NF);
                    k_oct_fit_kernels_gpu<<<(uint32_t)jobs.size(), 192>>>(d_jobs, d_cls_idxs, d_g_feats, d_g_bits, d_W);

                    cudaMemset(d_err1, 0, sizeof(int64_t) * 512);
                    cudaMemset(d_wt1,  0, sizeof(int64_t) * 512);
                    cudaMemset(d_cnt1, 0, sizeof(uint32_t) * 512);
                    k_oct_nl1_accum<<<n_blk, 256>>>(d_g_cids, d_g_nl1s, d_g_feats, d_g_bits, d_W,
                                                    gm.cls_mask, g_cnt, d_q6_buf, d_err1, d_wt1, d_cnt1);
                    k_oct_nl1_finalize<<<2, 256>>>(d_err1, d_wt1, d_cnt1, d_nl1);

                    cudaMemset(d_err2, 0, sizeof(int64_t) * 128);
                    cudaMemset(d_wt2,  0, sizeof(int64_t) * 128);
                    cudaMemset(d_cnt2, 0, sizeof(uint32_t) * 128);
                    k_oct_nl2_accum<<<n_blk, 256>>>(d_q6_buf, d_g_nl1s, d_g_nl2s, d_g_bits, d_nl1,
                                                    g_cnt, d_err2, d_wt2, d_cnt2);
                    k_oct_nl2_finalize<<<1, 128>>>(d_err2, d_wt2, d_cnt2, d_nl2);

                    cudaMemcpy(gm.W,   d_W,   OCT_N_CLS * OCT_NF, cudaMemcpyDeviceToHost);
                    cudaMemcpy(gm.nl1, d_nl1, 512, cudaMemcpyDeviceToHost);
                    cudaMemcpy(gm.nl2, d_nl2, 128, cudaMemcpyDeviceToHost);
                }

                gm.serialize(mbw);
                if (g_cnt > 0) {
                    cudaMemcpyToSymbol(c_oct_gm, &gm, sizeof(OctGroupModel));
                    ensure_sl_cap(sl_tot + g_cnt);
                    cudaMemcpy(d_all_bits + sl_tot, d_g_bits, g_cnt, cudaMemcpyDeviceToDevice);
                    k_oct_eval_probs_enc<<<(g_cnt + 255u) / 256u, 256>>>(
                        d_g_cids, d_g_nl1s, d_g_nl2s, d_g_feats, g_cnt, d_all_probs + sl_tot);
                }
                uint32_t off = (uint32_t)sl_tot;
                for (uint32_t sz : grp_sl_sizes) {
                    sl_off_h.push_back(off);
                    sl_cnt_h.push_back(sz);
                    off += sz;
                }
                sl_tot += g_cnt;
            }
        }

        // Expand next level on GPU
        uint32_t nxt_M = 0;
        if (M > 0) {
            k_oct_popc_active<<<blkM, 256>>>(d_widcm, d_tocc, M, d_flags);
            ensure_cub_scan(M);
            cub::DeviceScan::ExclusiveSum(d_cub, cub_sz, d_flags, d_off, M);
            uint32_t lf = 0, lo = 0;
            cudaMemcpy(&lf, d_flags + (M - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&lo, d_off   + (M - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost);
            nxt_M = lf + lo;
            if (nxt_M > 0) {
                k_oct_enc_expand_next<<<blkM, 256>>>(d_cur_k, d_widcm, d_tocc, d_cb9, d_off, M,
                                                     d_nxt_k, d_nxt_b, d_nxt_e);
            }
        }
        std::swap(d_cur_k, d_nxt_k);
        std::swap(d_cur_b, d_nxt_b);
        std::swap(d_cur_e, d_nxt_e);
        M = nxt_M;
    }

    // Read final cur_beg for final_leaf_order
    std::vector<uint32_t> cur_beg_h(M);
    if (M > 0) cudaMemcpy(cur_beg_h.data(), d_cur_b, sizeof(uint32_t) * M, cudaMemcpyDeviceToHost);

    // 256-Stream (8-Warp) Binary rANS Encode ON GPU
    uint32_t n_slices = (uint32_t)sl_cnt_h.size();
    uint32_t *d_sl_off = nullptr, *d_sl_cnt = nullptr, *d_slen = nullptr;
    uint32_t sbuf_stride = (uint32_t)((sl_tot / BRANS_S + n_slices + 64u) * 2u + 64u);
    uint8_t* d_sbuf = nullptr;
    cudaMalloc(&d_sl_off, sizeof(uint32_t) * std::max(1u, n_slices));
    cudaMalloc(&d_sl_cnt, sizeof(uint32_t) * std::max(1u, n_slices));
    cudaMalloc(&d_slen,   sizeof(uint32_t) * BRANS_S);
    cudaMalloc(&d_sbuf,   (size_t)BRANS_S * sbuf_stride);
    if (n_slices > 0) {
        cudaMemcpy(d_sl_off, sl_off_h.data(), sizeof(uint32_t) * n_slices, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sl_cnt, sl_cnt_h.data(), sizeof(uint32_t) * n_slices, cudaMemcpyHostToDevice);
    }
    k_oct_brans_encode<<<8, 32>>>(d_all_bits, d_all_probs, d_sl_off, d_sl_cnt, n_slices, d_sbuf, sbuf_stride, d_slen);

    uint32_t h_slen[BRANS_S]{};
    cudaMemcpy(h_slen, d_slen, sizeof(h_slen), cudaMemcpyDeviceToHost);
    size_t rans_tot = 0; uint32_t max_slen = 1;
    for (uint32_t s = 0; s < BRANS_S; ++s) { rans_tot += h_slen[s]; if (h_slen[s] > max_slen) max_slen = h_slen[s]; }
    std::vector<uint8_t> h_sbuf((size_t)BRANS_S * max_slen);
    cudaMemcpy2D(h_sbuf.data(), max_slen, d_sbuf, sbuf_stride, max_slen, BRANS_S, cudaMemcpyDeviceToHost);

    out.put_u32_le((uint32_t)mbw.buf.size());
    out.put_bytes(mbw.buf.data(), mbw.buf.size());
    out.put_u32_le((uint32_t)idcm_bw.buf.size());
    out.put_bytes(idcm_bw.buf.data(), idcm_bw.buf.size());
    for (uint32_t s = 0; s < BRANS_S; ++s) out.put_u32_le(h_slen[s]);
    out.put_u32_le((uint32_t)rans_tot);
    for (uint32_t s = 0; s < BRANS_S; ++s) out.put_bytes(h_sbuf.data() + (size_t)s * max_slen, h_slen[s]);

    std::vector<uint32_t> final_leaf_order;
    final_leaf_order.reserve(n_u);
    for (uint32_t li : idcm_leaf_idx) final_leaf_order.push_back(li);
    for (uint32_t bi : cur_beg_h)     final_leaf_order.push_back(bi);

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

    cudaFree(d_cub); cudaFree(d_leaf_keys);
    cudaFree(d_cur_k); cudaFree(d_nxt_k); cudaFree(d_cur_b); cudaFree(d_cur_e); cudaFree(d_nxt_b); cudaFree(d_nxt_e);
    cudaFree(d_pnb); cudaFree(d_ppar); cudaFree(d_pcnt); cudaFree(d_widcm); cudaFree(d_tocc); cudaFree(d_docc);
    cudaFree(d_cb9); cudaFree(d_flags); cudaFree(d_off); cudaFree(d_act); cudaFree(d_u32_tmp);
    if (d_g_feats) {
        cudaFree(d_g_feats); cudaFree(d_g_cids); cudaFree(d_g_nl1s); cudaFree(d_g_nl2s);
        cudaFree(d_g_bits); cudaFree(d_cls_idxs); cudaFree(d_q6_buf);
    }
    if (d_blk_cnt) { cudaFree(d_blk_cnt); cudaFree(d_blk_off); }
    cudaFree(d_all_bits); cudaFree(d_all_probs);
    cudaFree(d_tot_cnt); cudaFree(d_bin_base); cudaFree(d_W); cudaFree(d_nl1); cudaFree(d_nl2);
    cudaFree(d_err1); cudaFree(d_wt1); cudaFree(d_cnt1); cudaFree(d_err2); cudaFree(d_wt2); cudaFree(d_cnt2);
    cudaFree(d_jobs); cudaFree(d_sum_out);
    cudaFree(d_sl_off); cudaFree(d_sl_cnt); cudaFree(d_slen); cudaFree(d_sbuf);

    if (out_ms) {
        auto t_wall1 = std::chrono::steady_clock::now();
        *out_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    }
    return out.buf;
}

// ============================================================================
// PART 2: RgbLodGpuPcc4 CUDA Encode Kernels (100% Bit-Exact with CPU encode)
// ============================================================================
__global__ void k_rgb_enc_wave(
    const uint32_t* __restrict__ wpts, uint32_t M,
    uint8_t shift, uint8_t tier, bool is_dense, int min_s,
    const uint64_t* __restrict__ ukeys, uint32_t n_pts,
    const uint8_t*  __restrict__ decoded,
    DevCoarsePtrs cp,
    const int16_t*  __restrict__ tY,
    const int16_t*  __restrict__ tCg,
    const int16_t*  __restrict__ tCo,
    uint32_t offY, uint32_t offCg, uint32_t offCo,
    uint8_t*  __restrict__ sl_ctx,
    uint8_t*  __restrict__ sl_sym,
    uint16_t* __restrict__ sl_ex,
    uint32_t* __restrict__ d_cnt) // 3 * 32 * 56
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M) return;
    uint32_t idx = wpts[k];

    RgbNb nbs[16];
    int ncnt = rgb_find_3d_nbs_hd(c_oct_s3.nb26, ukeys, n_pts, decoded,
                                  cp.ck, cp.cr, cp.sz, is_dense, min_s, idx, shift, nbs);

    int64_t pY, meanY, pCg, meanCg, pCo;
    uint8_t cY, cCg, cCo;
    rgb_predict_Y_hd(nbs, ncnt, tY, 128, tier, pY, meanY, cY);
    int64_t eY = (int64_t)tY[idx] - pY;
    rgb_predict_Cg_hd(nbs, ncnt, tY, tCg, tY[idx], meanY, eY, 0, tier, pCg, meanCg, cCg);
    int64_t eCg = (int64_t)tCg[idx] - pCg;
    rgb_predict_Co_hd(nbs, ncnt, tY, tCg, tCo, tY[idx], tCg[idx],
                      meanY, meanCg, eY, eCg, 0, tier, pCo, cCo);

    RgbUTok tkY = enc_utok_hd(fold_bounded_hd(tY[idx], pY, 0, 255));
    sl_ctx[offY + k] = cY;
    sl_sym[offY + k] = tkY.sym;
    sl_ex[offY + k]  = tkY.extra;
    atomicAdd(&d_cnt[(0u * RGB_SR_CTXS + cY) * RGB_SR_SYMS + tkY.sym], 1u);

    int64_t loCg, hiCg; cg_bounds_hd(tY[idx], loCg, hiCg);
    RgbUTok tkCg = enc_utok_hd(fold_bounded_hd(tCg[idx], pCg, loCg, hiCg));
    sl_ctx[offCg + k] = cCg;
    sl_sym[offCg + k] = tkCg.sym;
    sl_ex[offCg + k]  = tkCg.extra;
    atomicAdd(&d_cnt[(1u * RGB_SR_CTXS + cCg) * RGB_SR_SYMS + tkCg.sym], 1u);

    int64_t loCo, hiCo; co_bounds_hd(tY[idx] - (tCg[idx] >> 1), loCo, hiCo);
    RgbUTok tkCo = enc_utok_hd(fold_bounded_hd(tCo[idx], pCo, loCo, hiCo));
    sl_ctx[offCo + k] = cCo;
    sl_sym[offCo + k] = tkCo.sym;
    sl_ex[offCo + k]  = tkCo.extra;
    atomicAdd(&d_cnt[(2u * RGB_SR_CTXS + cCo) * RGB_SR_SYMS + tkCo.sym], 1u);
}

__global__ void k_rgb_mark_decoded(const uint32_t* __restrict__ wpts, uint32_t M, uint8_t* __restrict__ decoded) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < M) decoded[wpts[k]] = 1u;
}

__global__ void k_rgb_srans_encode(
    const RgbSymTable32* __restrict__ tbls,
    const uint8_t*  __restrict__ sl_ctx,
    const uint8_t*  __restrict__ sl_sym,
    const uint16_t* __restrict__ sl_ex,
    const uint32_t* __restrict__ sl_off,
    const uint32_t* __restrict__ sl_cnt,
    const uint8_t*  __restrict__ sl_ch,
    uint32_t n_slices,
    uint8_t*  __restrict__ sbuf_all,
    uint32_t  sbuf_stride,
    uint32_t* __restrict__ out_slen)
{
    uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= RGB_SR_S) return;
    uint8_t* buf = sbuf_all + (size_t)s * sbuf_stride;
    uint32_t len = 0;
    uint32_t x = RGB_SR_L;
    for (int si = (int)n_slices - 1; si >= 0; --si) {
        uint32_t mcnt = sl_cnt[si];
        if (s >= mcnt) continue;
        uint32_t off = sl_off[si];
        const RgbSymTable32& tbl = tbls[sl_ch[si]];
        const uint8_t*  ctx = sl_ctx + off;
        const uint8_t*  sym = sl_sym + off;
        const uint16_t* ex  = sl_ex  + off;
        uint32_t k_max = (mcnt - 1u - s) / RGB_SR_S;
        for (int32_t k = (int32_t)k_max; k >= 0; --k) {
            uint32_t idx = (uint32_t)k * RGB_SR_S + s;
            uint8_t sy = sym[idx], nb = utok_nbits_hd(sy);
            if (nb > 0) {
                uint32_t ev = ex[idx], freq = 1u << (RGB_SR_BITS - nb), start = ev << (RGB_SR_BITS - nb);
                uint32_t x_max = ((RGB_SR_L >> RGB_SR_BITS) << 8) * freq;
                while (x >= x_max) { buf[len++] = (uint8_t)(x & 0xFFu); x >>= 8; }
                x = ((x / freq) << RGB_SR_BITS) + (x % freq) + start;
            }
            uint8_t c = ctx[idx];
            uint32_t freq = tbl.freq[c][sy], start = tbl.cdf[c][sy];
            uint32_t x_max = ((RGB_SR_L >> RGB_SR_BITS) << 8) * freq;
            while (x >= x_max) { buf[len++] = (uint8_t)(x & 0xFFu); x >>= 8; }
            x = ((x / freq) << RGB_SR_BITS) + (x % freq) + start;
        }
    }
    for (int b = 0; b < 4; ++b) { buf[len++] = (uint8_t)(x & 0xFFu); x >>= 8; }
    for (uint32_t l = 0, r = len - 1u; l < r; ++l, --r) {
        uint8_t tmp = buf[l]; buf[l] = buf[r]; buf[r] = tmp;
    }
    out_slen[s] = len;
}

inline std::vector<uint8_t> pcc4_rgb_lod_cuda_encode_impl(
    const int64_t* X, const int64_t* Y, const int64_t* Z,
    const int64_t* R, const int64_t* G, const int64_t* B,
    std::vector<int64_t>& outY, size_t n,
    double* out_ms = nullptr)
{
    outY.assign(n, 0);
    BitBufW out;
    if (n == 0) { if (out_ms) *out_ms = 0.0; return out.buf; }

    auto t_wall0 = std::chrono::steady_clock::now();

    static bool rgb_const_inited = false;
    if (!rgb_const_inited) {
        const auto& T = oct_s3_tables();
        cudaMemcpyToSymbol(c_oct_s3, &T, sizeof(OctS3Tables));
        rgb_const_inited = true;
    }

    RgbWavePlan P = RgbLodGpuPcc4::build_plan(X, Y, Z, n);
    std::vector<int16_t> tY(n), tCg(n), tCo(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t oi = P.order[i];
        int64_t y, cg, co;
        rgb_to_ycgco_hd(R[oi], G[oi], B[oi], y, cg, co);
        tY[i] = (int16_t)y; tCg[i] = (int16_t)cg; tCo[i] = (int16_t)co;
        outY[oi] = y;
    }

    uint64_t* d_ukeys = nullptr;
    int16_t *d_tY = nullptr, *d_tCg = nullptr, *d_tCo = nullptr;
    uint8_t *d_decoded = nullptr;
    uint32_t *d_cnt = nullptr;
    uint64_t* d_ck[RGB_N_SC]{};
    uint32_t* d_cr[RGB_N_SC]{};
    DevCoarsePtrs cp{};

    cudaMalloc(&d_ukeys,   sizeof(uint64_t) * n);
    cudaMalloc(&d_tY,      sizeof(int16_t)  * n);
    cudaMalloc(&d_tCg,     sizeof(int16_t)  * n);
    cudaMalloc(&d_tCo,     sizeof(int16_t)  * n);
    cudaMalloc(&d_decoded, n);
    cudaMalloc(&d_cnt,     sizeof(uint32_t) * 3u * RGB_SR_CTXS * RGB_SR_SYMS);
    cudaMemcpy(d_ukeys, P.ukeys.data(), sizeof(uint64_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tY,  tY.data(),  sizeof(int16_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tCg, tCg.data(), sizeof(int16_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tCo, tCo.data(), sizeof(int16_t) * n, cudaMemcpyHostToDevice);
    cudaMemset(d_decoded, 0, n);
    cudaMemset(d_cnt,     0, sizeof(uint32_t) * 3u * RGB_SR_CTXS * RGB_SR_SYMS);

    for (int s = 0; s < RGB_N_SC; ++s) {
        cp.sz[s] = (uint32_t)P.c_keys[s].size();
        if (cp.sz[s] > 0) {
            cudaMalloc(&d_ck[s], sizeof(uint64_t) * cp.sz[s]);
            cudaMalloc(&d_cr[s], sizeof(uint32_t) * cp.sz[s]);
            cudaMemcpy(d_ck[s], P.c_keys[s].data(), sizeof(uint64_t) * cp.sz[s], cudaMemcpyHostToDevice);
            cudaMemcpy(d_cr[s], P.c_rep[s].data(),  sizeof(uint32_t) * cp.sz[s], cudaMemcpyHostToDevice);
        }
        cp.ck[s] = d_ck[s];
        cp.cr[s] = d_cr[s];
    }

    size_t tot_syms = 3u * n;
    uint8_t  *d_sl_ctx = nullptr, *d_sl_sym = nullptr;
    uint16_t *d_sl_ex  = nullptr;
    uint32_t *d_wpts   = nullptr;
    cudaMalloc(&d_sl_ctx, tot_syms);
    cudaMalloc(&d_sl_sym, tot_syms);
    cudaMalloc(&d_sl_ex,  sizeof(uint16_t) * tot_syms);
    uint32_t max_M = 1;
    for (const auto& W : P.waves) max_M = std::max(max_M, (uint32_t)W.pts.size());
    cudaMalloc(&d_wpts, sizeof(uint32_t) * max_M);

    std::vector<uint32_t> sl_off_h, sl_cnt_h;
    std::vector<uint8_t>  sl_ch_h;
    uint32_t cnt_h[3][RGB_SR_CTXS][RGB_SR_SYMS]{};
    uint32_t cur_off = 0;

    for (size_t wi = 0; wi < P.waves.size(); ++wi) {
        const auto& W = P.waves[wi];
        uint32_t M = (uint32_t)W.pts.size();
        uint32_t offY = cur_off, offCg = cur_off + M, offCo = cur_off + 2u * M;
        sl_off_h.push_back(offY);  sl_cnt_h.push_back(M); sl_ch_h.push_back(0);
        sl_off_h.push_back(offCg); sl_cnt_h.push_back(M); sl_ch_h.push_back(1);
        sl_off_h.push_back(offCo); sl_cnt_h.push_back(M); sl_ch_h.push_back(2);
        cur_off += 3u * M;

        cudaMemcpy(d_wpts, W.pts.data(), sizeof(uint32_t) * M, cudaMemcpyHostToDevice);
        if (wi == 0) {
            std::vector<uint8_t>  h_ctx(3u * M), h_sym(3u * M);
            std::vector<uint16_t> h_ex(3u * M);
            for (uint32_t k = 0; k < M; ++k) {
                uint32_t idx = W.pts[k];
                int64_t pY  = (k == 0) ? 128 : tY[W.pts[k - 1]];
                int64_t pCg = (k == 0) ? 0   : tCg[W.pts[k - 1]];
                int64_t pCo = (k == 0) ? 0   : tCo[W.pts[k - 1]];
                RgbUTok tkY = enc_utok_hd(fold_bounded_hd(tY[idx], pY, 0, 255));
                h_ctx[k] = 6; h_sym[k] = tkY.sym; h_ex[k] = tkY.extra; ++cnt_h[0][6][tkY.sym];

                int64_t loCg, hiCg; cg_bounds_hd(tY[idx], loCg, hiCg);
                RgbUTok tkCg = enc_utok_hd(fold_bounded_hd(tCg[idx], pCg, loCg, hiCg));
                h_ctx[M + k] = 12; h_sym[M + k] = tkCg.sym; h_ex[M + k] = tkCg.extra; ++cnt_h[1][12][tkCg.sym];

                int64_t loCo, hiCo; co_bounds_hd(tY[idx] - (tCg[idx] >> 1), loCo, hiCo);
                RgbUTok tkCo = enc_utok_hd(fold_bounded_hd(tCo[idx], pCo, loCo, hiCo));
                h_ctx[2u * M + k] = 12; h_sym[2u * M + k] = tkCo.sym; h_ex[2u * M + k] = tkCo.extra; ++cnt_h[2][12][tkCo.sym];
            }
            cudaMemcpy(d_sl_ctx + offY, h_ctx.data(), 3u * M, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sl_sym + offY, h_sym.data(), 3u * M, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sl_ex  + offY, h_ex.data(),  sizeof(uint16_t) * 3u * M, cudaMemcpyHostToDevice);
        } else {
            uint32_t blk = (M + 255u) / 256u;
            k_rgb_enc_wave<<<blk, 256>>>(d_wpts, M, W.shift, W.tier, P.is_dense, P.min_s,
                                         d_ukeys, (uint32_t)n, d_decoded, cp,
                                         d_tY, d_tCg, d_tCo,
                                         offY, offCg, offCo, d_sl_ctx, d_sl_sym, d_sl_ex, d_cnt);
        }
        k_rgb_mark_decoded<<<(M + 255u) / 256u, 256>>>(d_wpts, M, d_decoded);
    }

    uint32_t cnt_dev[3][RGB_SR_CTXS][RGB_SR_SYMS]{};
    cudaMemcpy(cnt_dev, d_cnt, sizeof(cnt_dev), cudaMemcpyDeviceToHost);
    for (int ch = 0; ch < 3; ++ch)
        for (uint32_t c = 0; c < RGB_SR_CTXS; ++c)
            for (uint32_t s = 0; s < RGB_SR_SYMS; ++s)
                cnt_h[ch][c][s] += cnt_dev[ch][c][s];

    RgbSymTable32 tbls[3];
    for (int ch = 0; ch < 3; ++ch) {
        tbls[ch].build_from_counts(cnt_h[ch]);
        tbls[ch].serialize(out);
    }

    RgbSymTable32* d_tbls = nullptr;
    uint32_t n_slices = (uint32_t)sl_cnt_h.size();
    uint32_t *d_sl_off = nullptr, *d_sl_cnt = nullptr, *d_slen = nullptr;
    uint8_t  *d_sl_ch  = nullptr, *d_sbuf   = nullptr;
    uint32_t sbuf_stride = (uint32_t)((tot_syms / RGB_SR_S + n_slices + 64u) * 4u + 64u);

    cudaMalloc(&d_tbls,   sizeof(RgbSymTable32) * 3u);
    cudaMalloc(&d_sl_off, sizeof(uint32_t) * n_slices);
    cudaMalloc(&d_sl_cnt, sizeof(uint32_t) * n_slices);
    cudaMalloc(&d_sl_ch,  n_slices);
    cudaMalloc(&d_slen,   sizeof(uint32_t) * RGB_SR_S);
    cudaMalloc(&d_sbuf,   (size_t)RGB_SR_S * sbuf_stride);
    cudaMemcpy(d_tbls,   tbls, sizeof(RgbSymTable32) * 3u, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sl_off, sl_off_h.data(), sizeof(uint32_t) * n_slices, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sl_cnt, sl_cnt_h.data(), sizeof(uint32_t) * n_slices, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sl_ch,  sl_ch_h.data(),  n_slices, cudaMemcpyHostToDevice);

    k_rgb_srans_encode<<<8, 32>>>(d_tbls, d_sl_ctx, d_sl_sym, d_sl_ex,
                                  d_sl_off, d_sl_cnt, d_sl_ch, n_slices,
                                  d_sbuf, sbuf_stride, d_slen);

    uint32_t h_slen[RGB_SR_S]{};
    cudaMemcpy(h_slen, d_slen, sizeof(h_slen), cudaMemcpyDeviceToHost);
    size_t rtot = 0; uint32_t max_slen = 1;
    for (uint32_t s = 0; s < RGB_SR_S; ++s) { rtot += h_slen[s]; if (h_slen[s] > max_slen) max_slen = h_slen[s]; }
    std::vector<uint8_t> h_sbuf((size_t)RGB_SR_S * max_slen);
    cudaMemcpy2D(h_sbuf.data(), max_slen, d_sbuf, sbuf_stride, max_slen, RGB_SR_S, cudaMemcpyDeviceToHost);

    for (uint32_t s = 0; s < RGB_SR_S; ++s) out.put_u32_le(h_slen[s]);
    out.put_u32_le((uint32_t)rtot);
    for (uint32_t s = 0; s < RGB_SR_S; ++s) out.put_bytes(h_sbuf.data() + (size_t)s * max_slen, h_slen[s]);

    for (int s = 0; s < RGB_N_SC; ++s) { if (d_ck[s]) cudaFree(d_ck[s]); if (d_cr[s]) cudaFree(d_cr[s]); }
    cudaFree(d_ukeys); cudaFree(d_tY); cudaFree(d_tCg); cudaFree(d_tCo); cudaFree(d_decoded); cudaFree(d_cnt);
    cudaFree(d_sl_ctx); cudaFree(d_sl_sym); cudaFree(d_sl_ex); cudaFree(d_wpts);
    cudaFree(d_tbls); cudaFree(d_sl_off); cudaFree(d_sl_cnt); cudaFree(d_sl_ch); cudaFree(d_slen); cudaFree(d_sbuf);

    if (out_ms) {
        auto t_wall1 = std::chrono::steady_clock::now();
        *out_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    }
    return out.buf;
}

} // namespace pcc4_gpu
