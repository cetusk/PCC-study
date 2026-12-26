// CUDA dispatch backend for `pcc3 --profile gpu` (compiled only when -DENABLE_CUDA=ON)
#include "pcc3/gpu_t2_host.hpp"
#include "pcc3/gpu_tier2_cuda.cuh"
#include "pcc3/gpu_pcc4_cuda.cuh"
#include "pcc3/pcc4_sl_cuda.cuh"

namespace pcc3_gpu {

T2Encoded cuda_t2_geom_encode(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n, const T2GeomAux& aux) {
    auto s = gpu_t2_geom_encode(X, Y, Z, n, aux);
    T2Encoded out;
    out.block_offsets = std::move(s.block_offsets);
    out.global_tbl    = std::move(s.global_tbl);
    out.payload       = std::move(s.payload);
    out.n             = s.n;
    return out;
}

void cuda_t2_geom_decode(const T2Encoded& s, const T2GeomAux& aux,
                         std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout) {
    T2Stream ts;
    ts.block_offsets = s.block_offsets;
    ts.global_tbl    = s.global_tbl;
    ts.payload       = s.payload;
    ts.n             = s.n;
    double km = 0, tm = 0;
    gpu_t2_geom_decode(ts, aux, Xout, Yout, Zout, km, tm);
}

T2Encoded cuda_t2_col_encode(const int64_t* V, size_t n, uint8_t pred_mode, const uint8_t* aux_u8) {
    auto s = gpu_t2_col_encode(V, n, pred_mode, aux_u8);
    T2Encoded out;
    out.block_offsets = std::move(s.block_offsets);
    out.global_tbl    = std::move(s.global_tbl);
    out.payload       = std::move(s.payload);
    out.n             = s.n;
    return out;
}

void cuda_t2_col_decode(const T2Encoded& s, uint8_t pred_mode, const uint8_t* aux_u8, std::vector<int64_t>& Vout) {
    T2Stream ts;
    ts.block_offsets = s.block_offsets;
    ts.global_tbl    = s.global_tbl;
    ts.payload       = s.payload;
    ts.n             = s.n;
    double km = 0, tm = 0;
    gpu_t2_col_decode(ts, pred_mode, Vout, km, tm, aux_u8);
}

T2Encoded cuda_t2_byte8_encode(const uint8_t* syms, size_t n) {
    T2Encoded out; out.n = n;
    if (n == 0) return out;
    uint8_t* d_in = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_in, n));
    PCC3_CUDA_CHECK(cudaMemcpy(d_in, syms, n, cudaMemcpyHostToDevice));
    auto s = gpu_t2_byteN_global_encode_dev<8>(d_in, nullptr, n);
    cudaFree(d_in);
    out.block_offsets = std::move(s.block_offsets);
    out.global_tbl    = std::move(s.global_tbl);
    out.payload       = std::move(s.payload);
    out.n             = s.n;
    return out;
}

void cuda_t2_byte8_decode(const T2Encoded& s, std::vector<uint8_t>& out_syms) {
    out_syms.resize(s.n);
    if (s.n == 0) return;
    T2Stream ts;
    ts.block_offsets = s.block_offsets;
    ts.global_tbl    = s.global_tbl;
    ts.payload       = s.payload;
    ts.n             = s.n;
    uint8_t* d_out = nullptr;
    PCC3_CUDA_CHECK(cudaMalloc(&d_out, s.n));
    gpu_t2_byteN_global_decode_dev<8>(ts, nullptr, d_out);
    PCC3_CUDA_CHECK(cudaMemcpy(out_syms.data(), d_out, s.n, cudaMemcpyDeviceToHost));
    cudaFree(d_out);
}


bool cuda_sl_gpu_decode(const uint8_t* data, size_t len, size_t n,
                        std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout) {
    return pcc4_sl_cuda_decode_impl(data, len, n, Xout, Yout, Zout);
}

std::vector<uint8_t> cuda_oct_gpu_encode(const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                                         std::vector<uint32_t>* out_perm) {
    return pcc4_gpu::pcc4_oct_cuda_encode_impl(X, Y, Z, n, out_perm);
}

std::vector<uint8_t> cuda_rgb_lod_gpu_encode(const int64_t* X, const int64_t* Y, const int64_t* Z,
                                             const int64_t* R, const int64_t* G, const int64_t* B,
                                             std::vector<int64_t>& outY, size_t n) {
    return pcc4_gpu::pcc4_rgb_lod_cuda_encode_impl(X, Y, Z, R, G, B, outY, n);
}

bool cuda_oct_gpu_decode(const uint8_t* data, size_t len,
                         std::vector<int64_t>& Xout, std::vector<int64_t>& Yout, std::vector<int64_t>& Zout) {
    return pcc4_gpu::pcc4_oct_cuda_decode_impl(data, len, Xout, Yout, Zout);
}

bool cuda_rgb_lod_gpu_decode(const uint8_t* data, size_t len,
                             const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                             std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
                             std::vector<int64_t>& outY) {
    return pcc4_gpu::pcc4_rgb_lod_cuda_decode_impl(data, len, X, Y, Z, n, dR, dG, dB, outY);
}

bool cuda_rgb_lod_p7_gpu_decode(const uint8_t* data, size_t len,
                                const int64_t* X, const int64_t* Y, const int64_t* Z, size_t n,
                                std::vector<int64_t>& dR, std::vector<int64_t>& dG, std::vector<int64_t>& dB,
                                std::vector<int64_t>& outY) {
    return pcc4_gpu::pcc7_rgb_lod_cuda_decode_impl(data, len, X, Y, Z, n, dR, dG, dB, outY);
}

} // namespace pcc3_gpu
