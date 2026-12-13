#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (simdgroup NVFP4 GEMV).
struct Nvfp4GemvParams {
    uint rows;
    uint cols;
    uint group_size;
};

inline float metal_e2m1(uchar code) {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[code & 7u];
    return (code & 8u) ? -v : v;
}

kernel void nvfp4_gemv_metal(
    device const uchar* w_packed [[buffer(0)]],
    device const float* scales   [[buffer(1)]],
    device const float* x_in     [[buffer(2)]],
    device float*       y_out    [[buffer(3)]],
    constant Nvfp4GemvParams& p [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint num_sgs                 [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float sh_partial[32];
    const uint groups = p.cols / p.group_size;
    const uint packed_stride = p.cols >> 1;
    const device uchar* row_p = w_packed + row * packed_stride;
    const device float* row_s = scales + row * groups;

    float acc = 0.0f;
    for (uint g = sg_id * 32u + lane; g < groups; g += num_sgs * 32u) {
        const uint k0 = g * p.group_size;
        float sub = 0.0f;
        for (uint j = 0u; j < (p.group_size >> 1); ++j) {
            const uchar pb = row_p[(k0 >> 1) + j];
            sub += metal_e2m1(pb & 0x0Fu) * x_in[k0 + j * 2u];
            sub += metal_e2m1((pb >> 4) & 0x0Fu) * x_in[k0 + j * 2u + 1u];
        }
        acc += row_s[g] * sub;
    }

    float sg_sum = simd_sum(acc);
    if (lane == 0u) sh_partial[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane < num_sgs) ? sh_partial[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) y_out[row] = tot;
    }
}
