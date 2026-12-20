// SM121 Conditional ZipServ TCA-TBE GEMV: streams the tile-compressed exponent + mantissa
// bitplane code stream (per-tile base exponent eb + control byte, three-bit exponent-delta
// bitplanes, per-element sign+mantissa byte) straight into an FP32 row GEMV. One CTA per
// weight row, warp-coalesced tile decode (consecutive threads read consecutive tiles), a
// per-tile zero-skip fast path that never touches the mantissa bitplanes, FP32 per-thread
// partials and a warp-shuffle block reduction. The decode rules (zero-skip, escape -> +0.0f,
// signed-zero flush, exponent saturation at 254) are bitwise identical to
// backends/cpu/champion.c, so no accumulator reordering is ever exposed as a decode diff.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kTileW = 32;
constexpr int kEDBytes = 12;
constexpr unsigned kSkip = 0x01u;
constexpr unsigned kMode3 = 0x02u;
constexpr unsigned kEsc2 = 3u;
constexpr unsigned kEsc3 = 7u;
constexpr int kBlock = 128;

__device__ __forceinline__ float zs_decode_element(uint8_t sm, uint8_t code, uint8_t eb, int mode3) {
    const bool escape = mode3 ? (code == kEsc3) : (code >= kEsc2);
    if (escape) return 0.0f;
    const uint32_t sign = (uint32_t)(sm & 0x80u) << 8;
    int be = (int)eb - (int)code;
    if (be <= 0) return __uint_as_float(sign << 16);          /* signed zero, magnitude flushed */
    if (be >= 255) be = 254;                                  /* saturate to finite max exponent */
    const uint32_t bits = sign | ((uint32_t)be << 7) | (uint32_t)(sm & 0x7Fu);
    return __uint_as_float(bits << 16);
}

__device__ __forceinline__ uint8_t zs_code_at(const uint8_t* ed, int i) {
    const int bitpos = i * 3;
    const int by = bitpos >> 3;
    const int off = bitpos & 7;
    uint32_t w = (uint32_t)ed[by];
    if (off > 5) w |= (uint32_t)ed[by + 1] << 8;
    return (uint8_t)((w >> off) & 0x07u);
}

__global__ void __launch_bounds__(kBlock, 4) zs_gemv_kernel(
    int rows, int dim, int tpr, const uint8_t* __restrict__ sm, const uint8_t* __restrict__ ed,
    const uint8_t* __restrict__ eb, const uint8_t* __restrict__ ctrl, const float* __restrict__ x,
    float* __restrict__ out
) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const size_t sm_base = (size_t)row * (size_t)dim;
    const size_t tpr_base = (size_t)row * (size_t)tpr;
    const uint8_t* __restrict__ sm_row = sm + sm_base;
    const uint8_t* __restrict__ ed_row = ed + tpr_base * kEDBytes;
    const uint8_t* __restrict__ eb_row = eb + tpr_base;
    const uint8_t* __restrict__ ct_row = ctrl + tpr_base;

    float acc = 0.0f;
    for (int t = (int)threadIdx.x; t < tpr; t += kBlock) {
        const uint8_t ctl = __ldg(ct_row + t);
        if ((ctl & kSkip) != 0u) continue;                    /* zero-skip tile: skip mantissa */
        const int mode3 = (ctl & kMode3) ? 1 : 0;
        const uint8_t base = __ldg(eb_row + t);
        const uint8_t* __restrict__ t_ed = ed_row + (size_t)t * kEDBytes;
        const uint8_t* __restrict__ t_sm = sm_row + (size_t)t * kTileW;
        const float* __restrict__ t_x = x + (size_t)t * kTileW;
#pragma unroll
        for (int i = 0; i < kTileW; ++i) {
            acc += zs_decode_element(t_sm[i], zs_code_at(t_ed, i), base, mode3) * __ldg(t_x + i);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    __shared__ float warp_acc[kBlock / 32];
    if ((threadIdx.x & 31u) == 0u) warp_acc[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kBlock / 32; ++w) total += warp_acc[w];
        out[row] = total;                                     /* single, warp-uniform global write */
    }
}

}  // namespace

extern "C" void zipserv_tca_gemv_cuda_launch(
    int rows, int dim, const uint8_t* sm, const uint8_t* ed, const uint8_t* eb, const uint8_t* ctrl,
    const float* x, float* out, cudaStream_t stream
) {
    if (rows <= 0) return;
    const int tpr = dim / kTileW;                             /* contract: dim % kTileW == 0 */
    if (tpr <= 0) return;
    zs_gemv_kernel<<<rows, kBlock, 0, stream>>>(rows, dim, tpr, sm, ed, eb, ctrl, x, out);
}
