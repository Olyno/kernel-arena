#include <math.h>

/* C99 Champion: 4-tap causal depthwise short convolution + SiLU. */
void short_conv_run(
    int rows,
    int C,
    const float* x,
    const float* conv_state,
    const float* conv_w,
    float* out
) {
    for (int c = 0; c < C; ++c) {
        float h0 = conv_state[0 * C + c];
        float h1 = conv_state[1 * C + c];
        float h2 = conv_state[2 * C + c];
        const float w0 = conv_w[c * 4 + 0];
        const float w1 = conv_w[c * 4 + 1];
        const float w2 = conv_w[c * 4 + 2];
        const float w3 = conv_w[c * 4 + 3];
        for (int t = 0; t < rows; ++t) {
            const float xt = x[t * C + c];
            const float acc = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
            out[t * C + c] = acc / (1.0f + expf(-acc));
            h0 = h1;
            h1 = h2;
            h2 = xt;
        }
    }
}
