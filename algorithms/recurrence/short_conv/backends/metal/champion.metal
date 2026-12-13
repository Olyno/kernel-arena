#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (ink2_conv_sum_state_strip).
struct ShortConvParams {
    uint rows;
    uint C;
};

kernel void short_conv_metal(
    device const float* x          [[buffer(0)]],
    device const float* conv_state [[buffer(1)]],
    device const float* conv_w     [[buffer(2)]],
    device float*       out        [[buffer(3)]],
    constant ShortConvParams& p    [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.C) return;
    float h0 = conv_state[0u * p.C + c];
    float h1 = conv_state[1u * p.C + c];
    float h2 = conv_state[2u * p.C + c];
    const float w0 = conv_w[c * 4u + 0u];
    const float w1 = conv_w[c * 4u + 1u];
    const float w2 = conv_w[c * 4u + 2u];
    const float w3 = conv_w[c * 4u + 3u];
    for (uint t = 0u; t < p.rows; ++t) {
        const float xt = x[t * p.C + c];
        const float acc = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
        out[t * p.C + c] = acc / (1.0f + fast::exp(-acc));
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }
}
