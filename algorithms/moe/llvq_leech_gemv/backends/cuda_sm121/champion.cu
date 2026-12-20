#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 24D Extended-Golay (Leech shell) Lattice-VQ Decode GEMV Champion:
// - Branch-free register-only G24 parity expansion: each 12-bit message expands
//   to its 24-bit extended Golay codeword through twelve mask-and-XOR steps
//   (mask immediates live in registers, zero global/SMEM codebook reads).
//   The basis masks are the cyclic-shift basis of the binary QR(23) code with an
//   overall parity extension; brute force over all 4096 combinations confirms
//   minimum distance 8 and the extended Golay weight enumerator
//   (A0=1, A8=759, A12=2576, A16=759, A24=1).
// - One 39-bit field (three G24 messages + 3-bit shell header: D24-to-Leech
//   half-shift glue bit and shell level S in 1..4) per 24-weight block:
//   39 bits / 24 weights = 1.625 bpw (36..39-bit design family).
// - Shell scaling and the Golay sign pattern collapse into 24 register-signed
//   coefficients, FMAs run straight against __ldg'd float4 activations, and each
//   warp's dot products reduce once via warp shuffles into a SMEM partial tile.

namespace {

constexpr int kBlock = 24;
constexpr int kMaxTokens = 8;

// Extended binary Golay G24 basis: cyclic-shift basis of the QR(23) code with
// support = nonzero quadratic residues mod 23, each shift extended with an
// overall parity bit (bit 23). Verified [24,12,8] with the Golay weight enumerator.
__device__ __constant__ uint32_t kG24Basis[12] = {
    0x0085335Eu, 0x008A66BCu, 0x0094CD78u, 0x00A99AF0u,
    0x00D335E0u, 0x00A66BC1u, 0x00CCD782u, 0x0099AF05u,
    0x00B35E0Au, 0x00E6BC14u, 0x00CD7829u, 0x009AF053u
};

__device__ __forceinline__ uint32_t golay24_expand(uint32_t m) {
    uint32_t c = 0u;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        c ^= kG24Basis[i] & (0u - ((m >> i) & 1u));
    }
    return c;
}

__device__ __forceinline__ float warp_reduce_sum(float acc) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

__global__ void __launch_bounds__(128, 6) llvq_leech_gemv_kernel(
    int num_tokens,
    int num_rows,
    int hidden,
    const float* __restrict__ x,
    const uint8_t* __restrict__ llvq_bits,
    const float* __restrict__ row_scale,
    float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= num_rows) return;

    __shared__ float s_part[4][kMaxTokens];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int blocks = hidden / kBlock;
    const size_t row_bit0 = static_cast<size_t>(r) * static_cast<size_t>(blocks) * 39u;
    const uint32_t words_n = static_cast<uint32_t>(
        (static_cast<long long>(num_rows) * hidden * 39 / 192) >> 2);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(llvq_bits);

    float acc[kMaxTokens];
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) acc[t] = 0.0f;

    // Lane l streams fields (pass*4 + wid)*32 + l of this row; every field
    // spans at most three covering words, read as a 96-bit window.
    for (int base = wid * 32; base < blocks; base += 128) {
        const int b = base + lane;
        if (b >= blocks) continue;

        const size_t p = row_bit0 + static_cast<size_t>(b) * 39u;
        const uint32_t wi = static_cast<uint32_t>(p >> 5u);
        const uint32_t s = static_cast<uint32_t>(p & 31u);
        const uint32_t wa = (wi < words_n) ? __ldg(&words[wi]) : 0u;
        const uint32_t wb = (wi + 1u < words_n) ? __ldg(&words[wi + 1u]) : 0u;
        const uint32_t wc = (s > 25u && wi + 2u < words_n) ? __ldg(&words[wi + 2u]) : 0u;
        uint64_t v = ((static_cast<uint64_t>(wb) << 32) | static_cast<uint64_t>(wa)) >> s;
        if (s > 25u) v |= static_cast<uint64_t>(wc) << (64u - s);
        const uint64_t f = v & 0x7FFFFFFFFFull;

        const uint32_t c1 = golay24_expand(static_cast<uint32_t>(f & 0xFFFu));
        const uint32_t c2 = golay24_expand(static_cast<uint32_t>((f >> 12) & 0xFFFu));
        const uint32_t c3 = golay24_expand(static_cast<uint32_t>((f >> 24) & 0xFFFu));
        const uint32_t h = static_cast<uint32_t>(f >> 36) & 0x7u;
        const float glue = static_cast<float>(h & 1u) * 0.5f;
        const float s_lvl = static_cast<float>((h >> 1) + 1u);

        float wm[kBlock];
#pragma unroll
        for (int d = 0; d < kBlock; ++d) {
            const uint32_t bit = 1u << static_cast<uint32_t>(d);
            const float sign = ((c1 & bit) != 0u) ? -1.0f : 1.0f;
            const uint32_t u = 2u * ((c3 & bit) != 0u) + ((c2 & bit) != 0u);
            wm[d] = sign * (s_lvl * static_cast<float>(u) + glue);
        }

        const size_t koff = static_cast<size_t>(b) * kBlock;
#pragma unroll
        for (int t = 0; t < kMaxTokens; ++t) {
            if (t >= num_tokens) break;
            const float4* xp = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(t) * hidden + koff);
            const float4 x0 = __ldg(&xp[0]);
            const float4 x1 = __ldg(&xp[1]);
            const float4 x2 = __ldg(&xp[2]);
            const float4 x3 = __ldg(&xp[3]);
            const float4 x4 = __ldg(&xp[4]);
            const float4 x5 = __ldg(&xp[5]);
            float a = acc[t];
            a = fmaf(wm[0], x0.x, a);  a = fmaf(wm[1], x0.y, a);
            a = fmaf(wm[2], x0.z, a);  a = fmaf(wm[3], x0.w, a);
            a = fmaf(wm[4], x1.x, a);  a = fmaf(wm[5], x1.y, a);
            a = fmaf(wm[6], x1.z, a);  a = fmaf(wm[7], x1.w, a);
            a = fmaf(wm[8], x2.x, a);  a = fmaf(wm[9], x2.y, a);
            a = fmaf(wm[10], x2.z, a); a = fmaf(wm[11], x2.w, a);
            a = fmaf(wm[12], x3.x, a); a = fmaf(wm[13], x3.y, a);
            a = fmaf(wm[14], x3.z, a); a = fmaf(wm[15], x3.w, a);
            a = fmaf(wm[16], x4.x, a); a = fmaf(wm[17], x4.y, a);
            a = fmaf(wm[18], x4.z, a); a = fmaf(wm[19], x4.w, a);
            a = fmaf(wm[20], x5.x, a); a = fmaf(wm[21], x5.y, a);
            a = fmaf(wm[22], x5.z, a); a = fmaf(wm[23], x5.w, a);
            acc[t] = a;
        }
    }

    for (int t = 0; t < num_tokens; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        for (int t = 0; t < num_tokens; ++t) s_part[wid][t] = acc[t];
    }
    __syncthreads();
    if (tid < num_tokens) {
        const float total = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        out[static_cast<size_t>(tid) * num_rows + r] = row_scale[r] * total;
    }
}

}  // namespace

extern "C" void llvq_leech_gemv_cuda_launch(
    int num_tokens,
    int num_rows,
    int hidden,
    const float* x,
    const uint8_t* llvq_bits,
    const float* row_scale,
    float* out,
    cudaStream_t stream
) {
    if (num_tokens <= 0 || num_rows <= 0 || hidden <= 0) return;
    if (num_tokens > kMaxTokens) return;
    if ((hidden % 24) != 0) return;  // spec geometry: 24-coordinate lattice blocks
    // Word-aligned packed stream (spec shapes satisfy this by construction).
    if (((static_cast<long long>(num_rows) * hidden * 39 / 192) % 4) != 0) return;

    llvq_leech_gemv_kernel<<<static_cast<unsigned>(num_rows), 128, 0, stream>>>(
        num_tokens, num_rows, hidden, x, llvq_bits, row_scale, out
    );
}
