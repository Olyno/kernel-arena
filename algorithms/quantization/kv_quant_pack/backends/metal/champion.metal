// Metal Champion for quantization/kv_quant_pack (informed by ZenQSA-Metal & uzu):
// 1 simdgroup (32 lanes) per 64-element group using simd_max symmetric INT8 quant+pack.
#include <metal_stdlib>
using namespace metal;

struct KvQuantPackParams {
    uint rows;
    uint n_kv_heads;
    uint head_dim;
    uint group_size;
};

kernel void kv_quant_pack_metal(
    device const float* k_src [[buffer(0)]],
    device float*       out   [[buffer(1)]],
    constant KvQuantPackParams& p [[buffer(2)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    const uint r = gid.x;
    const uint hg = gid.y;
    const uint groups = p.head_dim / p.group_size;
    const uint kvh = hg / groups;
    const uint g = hg % groups;
    if (r >= p.rows || kvh >= p.n_kv_heads) return;

    const uint goff = ((r * p.n_kv_heads + kvh) * p.head_dim) + g * p.group_size;
    float amax = 0.0f;
    for (uint i = lane; i < p.group_size; i += 32u) {
        amax = fmax(amax, fabs(k_src[goff + i]));
    }
    amax = simd_max(amax);

    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint i = lane; i < p.group_size; i += 32u) {
        const float qf = clamp(rint(k_src[goff + i] * inv), -127.0f, 127.0f);
        out[goff + i] = float(char(int(qf))) * sc;
    }
}
