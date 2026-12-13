#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (flashqla_gdn_fused_step).
struct GdnStepParams {
    uint B;
    uint H;
    uint D;
};

kernel void gdn_step_metal(
    device const float* state [[buffer(0)]],
    device const float* q     [[buffer(1)]],
    device const float* k     [[buffer(2)]],
    device const float* v     [[buffer(3)]],
    device const float* alpha [[buffer(4)]],
    device const float* beta  [[buffer(5)]],
    device float*       out   [[buffer(6)]],
    constant GdnStepParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x;
    const uint h = gid.y;
    if (h >= p.B * p.H || j >= p.D) return;
    const device float* s_ptr = state + h * p.D * p.D;
    const device float* q_ptr = q + h * p.D;
    const device float* k_ptr = k + h * p.D;
    const float a = alpha[h];
    const float b = beta[h];
    float pred = 0.0f;
    for (uint i = 0u; i < p.D; ++i) pred += s_ptr[i * p.D + j] * k_ptr[i];
    const float dj = b * (v[h * p.D + j] - a * pred);
    float acc = 0.0f;
    for (uint i = 0u; i < p.D; ++i) acc += (a * s_ptr[i * p.D + j] + dj * k_ptr[i]) * q_ptr[i];
    out[h * p.D + j] = acc;
}
