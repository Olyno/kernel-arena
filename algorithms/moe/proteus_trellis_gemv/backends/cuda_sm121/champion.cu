#include <cuda_runtime.h>
#include <stdint.h>

// SM121 Lookup-Free Trellis Routed MoE GEMV (`proteus_trellis_gemv`):
// - Zero shared-memory / constant / global codebook LUT loads: every dequantized weight is
//   computed in registers from the 16-state shift-register window.
// - MUL-BAL compute-code path (variant 0): closed-form 4-bit window read + one integer
//   multiply mix `(state * 0x9E3779B9u) >> 24`, mapped to a signed normalized value, then
//   the per-group affine Gaussianizer via `fmaf(sigma, v, mu)`. Warp-cooperative K-loop
//   (lane stride 32) with `__shfl_down` tree reduction.
// - XOR-Trellis path (variant 1): parity-feedback state must stay sequential, so one
//   thread owns each routed expert row; per-channel curvature scale multiplies the
//   parity-signed magnitude.
// - Activations staged once per block in dynamic shared memory; `__launch_bounds__(256)`
//   keeps both kernels spill-free.

namespace {

__device__ __forceinline__ uint32_t stream_bits(
    const uint8_t* __restrict__ row, uint32_t bit_off, uint32_t width
) {
    uint32_t v = 0u;
    for (uint32_t i = 0u; i < width; ++i) {
        const uint32_t o = bit_off + i;
        const uint32_t b = (uint32_t)(__ldg(&row[o >> 3u]) >> (7u - (o & 7u))) & 1u;
        v = (v << 1u) | b;
    }
    return v;
}

__device__ __forceinline__ uint32_t window_bits(
    const uint8_t* __restrict__ row, uint32_t row_bytes, uint32_t end, uint32_t len
) {
    const uint32_t start = (end > len) ? (end - len) : 0u;
    const uint32_t idx = start >> 3u;
    const uint32_t sh = start & 7u;
    const uint32_t b0 = (idx < row_bytes) ? static_cast<uint32_t>(__ldg(&row[idx])) : 0u;
    const uint32_t b1 = (idx + 1u < row_bytes) ? static_cast<uint32_t>(__ldg(&row[idx + 1u])) : 0u;
    const uint32_t pair = (b0 << 8u) | b1;
    return (pair >> (16u - sh - len)) & ((1u << len) - 1u);
}

__device__ __forceinline__ uint32_t mulbal_mix(uint32_t state) {
    return (state * 0x9E3779B9u) >> 24u;
}

__device__ __forceinline__ uint32_t prefix_bits(uint32_t weights, uint32_t rate2) {
    if (rate2 == 3) {
        const uint32_t pairs = weights >> 1u;
        return (weights & 1u) ? (pairs * 3u + 2u) : (pairs * 3u);
    }
    return weights * 2u;
}

__global__ void __launch_bounds__(256) proteus_mulbal_warp_kernel(
    int hidden,
    int inter,
    int top_k,
    int groups,
    int rate2,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_bits,
    const float* __restrict__ mu,
    const float* __restrict__ sigma,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    float* __restrict__ out
) {
    extern __shared__ float xs[];
    const int tok = static_cast<int>(blockIdx.y);
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.x) * 8 + wid;

    const size_t row_bytes = static_cast<size_t>(hidden) * rate2 / 16;
    for (int k = static_cast<int>(threadIdx.x); k < hidden; k += 256) {
        xs[k] = x[static_cast<size_t>(tok) * hidden + k];
    }
    __syncthreads();
    if (r >= inter) return;

    const uint32_t gsz = static_cast<uint32_t>(hidden) / static_cast<uint32_t>(groups);
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int eid = expert_ids[static_cast<size_t>(tok) * top_k + slot];
        const float wt = expert_wts[static_cast<size_t>(tok) * top_k + slot];
        const uint8_t* row = w_bits + (static_cast<size_t>(eid) * inter + r) * row_bytes;
        const float* mu_row = mu + (static_cast<size_t>(eid) * inter + r) * groups;
        const float* sig_row = sigma + (static_cast<size_t>(eid) * inter + r) * groups;

        float acc = 0.0f;
        uint32_t last_g = 0xFFFFFFFFu;
        float mu_g = 0.0f, sig_g = 0.0f;
        for (uint32_t k = static_cast<uint32_t>(lane); k < static_cast<uint32_t>(hidden); k += 32u) {
            const uint32_t end = prefix_bits(k + 1u, static_cast<uint32_t>(rate2));
            const uint32_t len = (end < 4u) ? end : 4u;
            const uint32_t state = window_bits(row, static_cast<uint32_t>(row_bytes), end, len);
            const uint32_t q = mulbal_mix(state);
            const float v = ((float)q - 127.5f) * (1.0f / 128.0f);
            const uint32_t g = k / gsz;
            if (g != last_g) {
                mu_g = __ldg(&mu_row[g]);
                sig_g = __ldg(&sig_row[g]);
                last_g = g;
            }
            acc = __fmaf_rn(__fmaf_rn(sig_g, v, mu_g), xs[k], acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) {
            total += wt * acc;
        }
    }
    if (lane == 0) {
        out[static_cast<size_t>(tok) * inter + r] = total;
    }
}

__global__ void __launch_bounds__(256) proteus_xor_trellis_thread_kernel(
    int hidden,
    int inter,
    int top_k,
    int rate2,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_bits,
    const float* __restrict__ kappa,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    float* __restrict__ out
) {
    extern __shared__ float xs[];
    const int tok = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);

    const size_t row_bytes = static_cast<size_t>(hidden) * rate2 / 16;
    for (int k = static_cast<int>(threadIdx.x); k < hidden; k += 256) {
        xs[k] = x[static_cast<size_t>(tok) * hidden + k];
    }
    __syncthreads();
    if (r >= inter) return;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int eid = expert_ids[static_cast<size_t>(tok) * top_k + slot];
        const float wt = expert_wts[static_cast<size_t>(tok) * top_k + slot];
        const uint8_t* row = w_bits + (static_cast<size_t>(eid) * inter + r) * row_bytes;
        const float kappa_row = __ldg(&kappa[static_cast<size_t>(eid) * inter + r]);

        uint32_t state = 0u;
        uint32_t bit_off = 0u;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < static_cast<uint32_t>(hidden); ++k) {
            const uint32_t width = (rate2 == 3 && (k & 1u)) ? 1u : 2u;
            state = ((state << width) | stream_bits(row, bit_off, width)) & 15u;
            bit_off += width;
            state ^= (state >> 2u) & 3u;
            const uint32_t parity =
                (state ^ (state >> 1u) ^ (state >> 2u) ^ (state >> 3u)) & 1u;
            const float m = ((float)(state & 7u) + 0.5f) * (1.0f / 8.0f);
            acc = __fmaf_rn(kappa_row * (parity ? -m : m), xs[k], acc);
        }
        total += wt * acc;
    }
    out[static_cast<size_t>(tok) * inter + r] = total;
}

}  // namespace

extern "C" void proteus_trellis_gemv_cuda_launch(
    int num_tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    int groups,
    int rate2,
    int variant,
    const float* x,
    const uint8_t* w_bits,
    const float* mu,
    const float* sigma,
    const float* kappa,
    const int32_t* expert_ids,
    const float* expert_wts,
    float* out,
    cudaStream_t stream
) {
    (void)n_experts;
    if (num_tokens <= 0 || hidden <= 0 || inter <= 0 || top_k <= 0) return;
    if (groups <= 0 || (hidden % groups) != 0) return;
    if (rate2 != 3 && rate2 != 4) return;
    if (hidden > 4096) return;
    const unsigned smem = static_cast<unsigned>(hidden) * 4u;

    if (variant == 0) {
        const dim3 grid(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(num_tokens));
        proteus_mulbal_warp_kernel<<<grid, 256, smem, stream>>>(
            hidden, inter, top_k, groups, rate2, x, w_bits, mu, sigma, expert_ids, expert_wts, out
        );
    } else {
        const dim3 grid(static_cast<unsigned>((inter + 255) / 256), static_cast<unsigned>(num_tokens));
        proteus_xor_trellis_thread_kernel<<<grid, 256, smem, stream>>>(
            hidden, inter, top_k, rate2, x, w_bits, kappa, expert_ids, expert_wts, out
        );
    }
}
