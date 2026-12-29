#pragma once

// Normative FITQ 2.0 block-128 signed-int8 (A8) GEMM path for SM121a.
// Exact operation order follows FORMAT.md section 4: per-block FP32 quantization
// with amax floor 1e-8 and RNE, signed int8 block dot products, block-scale
// weighted FP64 epilogue, output rotation, and out_signs application.

#include "fitq_a8_common.cuh"

namespace fitq2 {

template <int MODE>
__global__ void __launch_bounds__(32)
fitq_a8_gemm_kernel(
    const int N, const int K, const float unit, const int nb, const int kt_per_block,
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q, const float* __restrict__ scales,
    const int32_t* __restrict__ bsum, float* __restrict__ y_rot
) {
    using Cfg = ModeCfg<MODE>;
    constexpr int kTileWords = Cfg::kWords;
    const int nt = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int n_tiles = N >> 4;
    const size_t stride_k = static_cast<size_t>(n_tiles) * static_cast<size_t>(kTileWords);
    const StepMeta meta0 = make_step_meta<MODE>((gid << 2) | tid);
    const StepMeta meta1 = make_step_meta<MODE>(((8 + gid) << 2) | tid);
    const float* sc_row = scales + static_cast<size_t>(row) * static_cast<size_t>(nb);
    const int32_t* bs_row = bsum + static_cast<size_t>(row) * static_cast<size_t>(nb);

    double wsum_a = 0.0;
    for (int b = 0; b < nb; ++b) {
        wsum_a = a8_dadd(wsum_a, a8_dmul(static_cast<double>(__ldg(bs_row + b)), static_cast<double>(__ldg(sc_row + b))));
    }

    const int8_t* xq_row = x_q + static_cast<size_t>(row) * static_cast<size_t>(K);
    double wacc0 = 0.0;
    double wacc1 = 0.0;
    int kt = 0;
    for (int b = 0; b < nb; ++b) {
        int acc0 = 0;
        int acc1 = 0;
        for (int kk = 0; kk < kt_per_block; ++kk, ++kt) {
            const uint32_t* tile = streams + (static_cast<size_t>(kt) * stride_k) + static_cast<size_t>(nt) * static_cast<size_t>(kTileWords);
            const uint32_t w_lane = (lane < kTileWords) ? __ldg(tile + lane) : 0u;
            const uint32_t q0 = decode_step_meta<MODE>(w_lane, meta0);
            const uint32_t q1 = decode_step_meta<MODE>(w_lane, meta1);
            const int col = (kt << 4) + (tid << 2);
            const int32_t xpack = __ldg(reinterpret_cast<const int32_t*>(xq_row + col));
            const int x0 = static_cast<int>(static_cast<int8_t>(xpack & 0xFF));
            const int x1 = static_cast<int>(static_cast<int8_t>((xpack >> 8) & 0xFF));
            const int x2 = static_cast<int>(static_cast<int8_t>((xpack >> 16) & 0xFF));
            const int x3 = static_cast<int>(static_cast<int8_t>((xpack >> 24) & 0xFF));
            acc0 += static_cast<int>(q0 & 0xFFu) * x0 + static_cast<int>((q0 >> 8) & 0xFFu) * x1
                  + static_cast<int>((q0 >> 16) & 0xFFu) * x2 + static_cast<int>((q0 >> 24) & 0xFFu) * x3;
            acc1 += static_cast<int>(q1 & 0xFFu) * x0 + static_cast<int>((q1 >> 8) & 0xFFu) * x1
                  + static_cast<int>((q1 >> 16) & 0xFFu) * x2 + static_cast<int>((q1 >> 24) & 0xFFu) * x3;
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
        if (tid == 0) {
            const double sc = static_cast<double>(__ldg(sc_row + b));
            wacc0 = a8_dadd(wacc0, a8_dmul(static_cast<double>(acc0), sc));
            wacc1 = a8_dadd(wacc1, a8_dmul(static_cast<double>(acc1), sc));
        }
    }

    if (tid == 0) {
        const double centre = static_cast<double>(ModeCfg<MODE>::kCentre);
        const double centred_sum = a8_dmul(centre, wsum_a);
        const double inner0 = a8_dsub(wacc0, centred_sum);
        const double inner1 = a8_dsub(wacc1, centred_sum);
        const double unit_d = static_cast<double>(unit);
        const int r0 = (nt << 4) + gid;
        const int r1 = r0 + 8;
        const double factor0 = a8_dmul(static_cast<double>(__ldg(s_row + r0)), unit_d);
        const double factor1 = a8_dmul(static_cast<double>(__ldg(s_row + r1)), unit_d);
        const size_t out_base = static_cast<size_t>(row) * static_cast<size_t>(N);
        y_rot[out_base + r0] = a8_d2f(a8_dmul(factor0, inner0));
        y_rot[out_base + r1] = a8_d2f(a8_dmul(factor1, inner1));
    }
}

template <typename T>
static bool a8_ensure_buf(T*& ptr, size_t& cap, const size_t need) {
    if (need == 0u || (cap >= need && ptr != nullptr)) return true;
    if (ptr != nullptr) cudaFree(ptr);
    ptr = nullptr;
    if (cudaMalloc(&ptr, need * sizeof(T)) != cudaSuccess) {
        cap = 0u;
        (void)cudaGetLastError();
        return false;
    }
    cap = need;
    return true;
}

static float* g_a8_xrot = nullptr;
static size_t g_a8_xrot_cap = 0u;
static int8_t* g_a8_xq = nullptr;
static size_t g_a8_xq_cap = 0u;
static float* g_a8_scale = nullptr;
static size_t g_a8_scale_cap = 0u;
static int32_t* g_a8_bsum = nullptr;
static size_t g_a8_bsum_cap = 0u;
static float* g_a8_yrot = nullptr;
static size_t g_a8_yrot_cap = 0u;

static cudaError_t fitq_a8_launch(
    const int M, const int N, const int K, const int mode, const float unit,
    const int rot_in, const int rot_out, const int a8_block_size,
    const int32_t* streams, const float* s_row,
    const uint32_t* in_signs, const uint32_t* out_signs,
    const float* x, float* out, cudaStream_t stream
) {
    if (
        M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0
        || mode < MODE_FQ2 || mode > MODE_FQ3
        || !is_valid_rot_block_size(rot_in) || !is_valid_rot_block_size(rot_out)
        || !a8_block_size_valid(a8_block_size)
        || streams == nullptr || s_row == nullptr || x == nullptr || out == nullptr
    ) {
        return cudaErrorInvalidValue;
    }
    const int eff_in = effective_rot_block_size(K, rot_in);
    const int eff_out = effective_rot_block_size(N, rot_out);
    const int a8_eff = a8_effective_block(K, a8_block_size);
    if (eff_in < 1 || eff_out < 1 || a8_eff < 1 || (K % a8_eff) != 0 || (a8_eff & 15) != 0) {
        return cudaErrorInvalidValue;
    }
    const int nb = K / a8_eff;
    const int kt_per_block = a8_eff >> 4;
    const size_t mk = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t mnb = static_cast<size_t>(M) * static_cast<size_t>(nb);
    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (
        !a8_ensure_buf(g_a8_xrot, g_a8_xrot_cap, mk)
        || !a8_ensure_buf(g_a8_xq, g_a8_xq_cap, mk)
        || !a8_ensure_buf(g_a8_scale, g_a8_scale_cap, mnb)
        || !a8_ensure_buf(g_a8_bsum, g_a8_bsum_cap, mnb)
        || !a8_ensure_buf(g_a8_yrot, g_a8_yrot_cap, mn)
    ) {
        return cudaErrorMemoryAllocation;
    }

    const uint32_t* u_streams = reinterpret_cast<const uint32_t*>(streams);
    if (eff_in >= 2) {
        const dim3 grid(static_cast<unsigned>(K / eff_in), static_cast<unsigned>(M));
        fitq_a8_rotate_in_kernel<<<grid, eff_in, 0, stream>>>(K, eff_in, in_signs, x, g_a8_xrot);
    } else {
        const unsigned blocks = static_cast<unsigned>((mk + A8_QUANT_THREADS - 1u) / A8_QUANT_THREADS);
        fitq_a8_copy_f32_kernel<<<blocks, A8_QUANT_THREADS, 0, stream>>>(x, g_a8_xrot, mk);
    }
    {
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(M));
        fitq_a8_quant_kernel<<<grid, A8_QUANT_THREADS, 0, stream>>>(
            K, a8_eff, nb, g_a8_xrot, g_a8_xq, g_a8_scale, g_a8_bsum
        );
    }
    {
        const dim3 grid(static_cast<unsigned>(N >> 4), static_cast<unsigned>(M));
        if (mode == MODE_FQ2) {
            fitq_a8_gemm_kernel<MODE_FQ2><<<grid, 32, 0, stream>>>(
                N, K, unit, nb, kt_per_block, u_streams, s_row, g_a8_xq, g_a8_scale, g_a8_bsum, g_a8_yrot
            );
        } else if (mode == MODE_FQ2P5) {
            fitq_a8_gemm_kernel<MODE_FQ2P5><<<grid, 32, 0, stream>>>(
                N, K, unit, nb, kt_per_block, u_streams, s_row, g_a8_xq, g_a8_scale, g_a8_bsum, g_a8_yrot
            );
        } else {
            fitq_a8_gemm_kernel<MODE_FQ3><<<grid, 32, 0, stream>>>(
                N, K, unit, nb, kt_per_block, u_streams, s_row, g_a8_xq, g_a8_scale, g_a8_bsum, g_a8_yrot
            );
        }
    }
    if (eff_out >= 2) {
        const dim3 grid(static_cast<unsigned>(N / eff_out), static_cast<unsigned>(M));
        fitq_a8_rotate_out_kernel<<<grid, eff_out, 0, stream>>>(N, eff_out, out_signs, g_a8_yrot, out);
    } else {
        const unsigned blocks = static_cast<unsigned>((mn + A8_QUANT_THREADS - 1u) / A8_QUANT_THREADS);
        fitq_a8_copy_f32_kernel<<<blocks, A8_QUANT_THREADS, 0, stream>>>(g_a8_yrot, out, mn);
    }
    return cudaGetLastError();
}

}  // namespace fitq2
