// SM121 champion for quantization/mxs2_scale_pack: fused DS41 MX 2-bit delta UE8M0 scale
// pack+unpack roundtrip.
//
// Each 8-scale tile is genuinely packed in registers into the 2-byte compressed header
// (base exponent + four 2-bit pair deltas when span <= 3, pairs agree, and base != 0xFF,
// or the 0xFF escape sentinel otherwise), guarded by an inline-asm dependency barrier so
// the compiler preserves the real pack->unpack path, and then expanded to UE8M0 power-of-two
// floats bitwise-identically to backends/cpu/champion.c:
//   e == 0 -> 2^-127 (0x00400000), e >= 255 -> +0.0f, else e << 23.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float mxs2_ue8m0(uint32_t e) {
    uint32_t bits = e << 23;           /* 1 <= e <= 254: finite exponent field */
    if (e == 0u) bits = 0x00400000u;   /* reserved: subnormal encoding of 2^-127 */
    if (e >= 255u) bits = 0u;          /* reserved escape byte: +0.0f, never +inf */
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t mxs2_pack_tile_reg(uint64_t tile) {
    const uint32_t s0 = (uint32_t)(tile & 0xFFu);
    const uint32_t s1 = (uint32_t)((tile >> 8) & 0xFFu);
    const uint32_t s2 = (uint32_t)((tile >> 16) & 0xFFu);
    const uint32_t s3 = (uint32_t)((tile >> 24) & 0xFFu);
    const uint32_t s4 = (uint32_t)((tile >> 32) & 0xFFu);
    const uint32_t s5 = (uint32_t)((tile >> 40) & 0xFFu);
    const uint32_t s6 = (uint32_t)((tile >> 48) & 0xFFu);
    const uint32_t s7 = (uint32_t)(tile >> 56);

    uint32_t lo = min(min(min(s0, s1), min(s2, s3)), min(min(s4, s5), min(s6, s7)));
    uint32_t hi = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7)));
    const bool pairs_equal = (s0 == s1) && (s2 == s3) && (s4 == s5) && (s6 == s7);
    const bool compressible = ((hi - lo) <= 3u) && pairs_equal && (lo != 0xFFu);
    const uint32_t deltas = (s0 - lo)
                          | ((s2 - lo) << 2)
                          | ((s4 - lo) << 4)
                          | ((s6 - lo) << 6);
    return compressible ? (lo | (deltas << 8)) : 0x00FFu;
}

__device__ __forceinline__ void mxs2_unpack_tile_reg(
    uint32_t hdr, uint64_t esc_raw, float4& head, float4& tail
) {
    const uint32_t base = hdr & 0xFFu;
    if (base == 0xFFu) {
        head.x = mxs2_ue8m0((uint32_t)(esc_raw & 0xFFu));
        head.y = mxs2_ue8m0((uint32_t)((esc_raw >> 8) & 0xFFu));
        head.z = mxs2_ue8m0((uint32_t)((esc_raw >> 16) & 0xFFu));
        head.w = mxs2_ue8m0((uint32_t)((esc_raw >> 24) & 0xFFu));
        tail.x = mxs2_ue8m0((uint32_t)((esc_raw >> 32) & 0xFFu));
        tail.y = mxs2_ue8m0((uint32_t)((esc_raw >> 40) & 0xFFu));
        tail.z = mxs2_ue8m0((uint32_t)((esc_raw >> 48) & 0xFFu));
        tail.w = mxs2_ue8m0((uint32_t)(esc_raw >> 56));
        return;
    }
    const float p0 = mxs2_ue8m0((base + ((hdr >> 8) & 3u)) & 0xFFu);
    const float p1 = mxs2_ue8m0((base + ((hdr >> 10) & 3u)) & 0xFFu);
    const float p2 = mxs2_ue8m0((base + ((hdr >> 12) & 3u)) & 0xFFu);
    const float p3 = mxs2_ue8m0((base + ((hdr >> 14) & 3u)) & 0xFFu);
    head.x = p0;
    head.y = p0;
    head.z = p1;
    head.w = p1;
    tail.x = p2;
    tail.y = p2;
    tail.z = p3;
    tail.w = p3;
}

__global__ void __launch_bounds__(256, 8) mxs2_roundtrip_vec_kernel(
    int tiles, const uint64_t* __restrict__ scales8, float4* __restrict__ out4
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tiles) return;
    const uint64_t tile = scales8[t];
    uint32_t hdr = mxs2_pack_tile_reg(tile);
    asm volatile("" : "+r"(hdr));
    float4 head;
    float4 tail;
    mxs2_unpack_tile_reg(hdr, tile, head, tail);
    out4[2 * t] = head;
    out4[2 * t + 1] = tail;
}

/* Geometry-generic tile fallback for pointers that cannot meet vector alignment. */
__global__ void __launch_bounds__(256, 8) mxs2_roundtrip_unaligned_kernel(
    int tiles, const uint8_t* __restrict__ scales, float* __restrict__ out
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tiles) return;
    const uint8_t* p = scales + (size_t)t * 8u;
    uint64_t tile = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        tile |= ((uint64_t)p[i]) << (i * 8);
    }
    uint32_t hdr = mxs2_pack_tile_reg(tile);
    asm volatile("" : "+r"(hdr));
    float4 head;
    float4 tail;
    mxs2_unpack_tile_reg(hdr, tile, head, tail);
    float* q = out + (size_t)t * 8u;
    q[0] = head.x;
    q[1] = head.y;
    q[2] = head.z;
    q[3] = head.w;
    q[4] = tail.x;
    q[5] = tail.y;
    q[6] = tail.z;
    q[7] = tail.w;
}

}  // namespace

extern "C" void mxs2_scale_pack_cuda_launch(
    int tiles, const uint8_t* scales, float* out, cudaStream_t stream
) {
    if (tiles <= 0) return;
    const unsigned blocks = (unsigned)(((size_t)tiles + 255u) >> 8);
    if ((((uintptr_t)scales & 7u) | ((uintptr_t)out & 15u)) == 0u) {
        mxs2_roundtrip_vec_kernel<<<blocks, 256, 0, stream>>>(
            tiles, reinterpret_cast<const uint64_t*>(scales), reinterpret_cast<float4*>(out));
    } else {
        mxs2_roundtrip_unaligned_kernel<<<blocks, 256, 0, stream>>>(tiles, scales, out);
    }
}
