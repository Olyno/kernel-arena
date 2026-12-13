#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (uzu_w4a8_asym_g32_gemm).
struct Nvfp4GemmParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
};

inline float metal_gemm_e2m1(uchar nib) {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

kernel void nvfp4_gemm_metal(
    device const float* a        [[buffer(0)]],
    device const uchar* b_packed [[buffer(1)]],
    device const float* b_scales [[buffer(2)]],
    device float*       c_out    [[buffer(3)]],
    constant Nvfp4GemmParams& p [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    const uint groups = p.k / p.group_size;
    const uint packed_stride = (p.k + 1u) / 2u;
    const device float* a_row = a + row * p.k;
    const device uchar* b_row = b_packed + col * packed_stride;
    const device float* s_row = b_scales + col * groups;

    float acc = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * p.group_size;
        float sub = 0.0f;
        for (uint j = 0u; j < (p.group_size >> 1); ++j) {
            const uchar pb = b_row[(k0 >> 1) + j];
            sub += metal_gemm_e2m1(pb & 0x0Fu) * a_row[k0 + j * 2u];
            sub += metal_gemm_e2m1((pb >> 4) & 0x0Fu) * a_row[k0 + j * 2u + 1u];
        }
        acc += s_row[g] * sub;
    }
    c_out[row * p.n + col] = acc;
}
