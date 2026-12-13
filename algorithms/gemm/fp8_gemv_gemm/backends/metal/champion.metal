#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal.
struct Fp8GemmParams {
    uint m;
    uint n;
    uint k;
    uint block_size;
};

inline float metal_fp8_e4m3(uchar v) {
    const int sign = (v & 0x80u) ? -1 : 1;
    const int exp = (v >> 3) & 0x0Fu;
    const int mant = v & 0x07u;
    if (exp == 0 && mant == 0) return 0.0f;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return float(sign) * ldexp(float(mant) * 0.125f, -6);
    return float(sign) * ldexp(1.0f + float(mant) * 0.125f, exp - 7);
}

kernel void fp8_gemm_metal(
    device const float* a      [[buffer(0)]],
    device const uchar* w_fp8  [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant Fp8GemmParams& p  [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    const uint blocks_per_row = p.k / p.block_size;
    const device float* a_row = a + row * p.k;
    const device uchar* w_row = w_fp8 + col * p.k;
    const device float* s_row = scales + col * blocks_per_row;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        const uint k0 = b * p.block_size;
        float sub = 0.0f;
        for (uint k = 0u; k < p.block_size; ++k) {
            sub += metal_fp8_e4m3(w_row[k0 + k]) * a_row[k0 + k];
        }
        acc += sub * s_row[b];
    }
    out[row * p.n + col] = acc;
}
