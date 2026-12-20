// Fused residual-update + stream-mix + next-block RMSNorm device helpers,
// included inside the anonymous namespace of champion.cu.

__device__ __forceinline__ float hyper_gate(float g, int apply_sigmoid) {
    return apply_sigmoid ? 1.0f / (1.0f + __expf(-g)) : g;
}

/* Fast path: one block per row, float4 vector loads, mixed streams staged in
 * shared memory, __shfl_xor_sync RMS reduction, no global atomics and no
 * intermediate DRAM round-trip between the phases. */
__global__ void __launch_bounds__(256) hyper_inject_residual_norm_f4_kernel(
    int rows, int hc, int H, int unit_offset, int apply_sigmoid, float eps,
    const float* __restrict__ hidden, const float* __restrict__ block_out,
    const float* __restrict__ inject_w, const float* __restrict__ mix_w,
    const float* __restrict__ norm_w, float* __restrict__ hidden_out, float* __restrict__ norm_out
) {
    extern __shared__ float s_mix[];
    __shared__ float s_gate[8];
    __shared__ float s_mw[8];
    __shared__ float s_red[8];
    __shared__ float s_rinv;

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int s = tid; s < hc; s += nt) {
        s_gate[s] = hyper_gate(__ldg(&inject_w[static_cast<size_t>(r) * hc + s]), apply_sigmoid);
        s_mw[s] = mix_w ? __ldg(&mix_w[static_cast<size_t>(r) * hc + s]) : inv_hc;
    }
    __syncthreads();

    const size_t hbase = static_cast<size_t>(r) * hc * static_cast<size_t>(H);
    const float4* b4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(r) * H);
    const int n4 = H >> 2;
    float ss = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += nt) {
        const float4 bv = __ldg(&b4[i4]);
        float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < hc; ++s) {
            const float4 hv = __ldg(reinterpret_cast<const float4*>(hidden + hbase + static_cast<size_t>(s) * H) + i4);
            float4 u;
            u.x = fmaf(s_gate[s], bv.x, hv.x);
            u.y = fmaf(s_gate[s], bv.y, hv.y);
            u.z = fmaf(s_gate[s], bv.z, hv.z);
            u.w = fmaf(s_gate[s], bv.w, hv.w);
            reinterpret_cast<float4*>(hidden_out + hbase + static_cast<size_t>(s) * H)[i4] = u;
            m.x = fmaf(u.x, s_mw[s], m.x);
            m.y = fmaf(u.y, s_mw[s], m.y);
            m.z = fmaf(u.z, s_mw[s], m.z);
            m.w = fmaf(u.w, s_mw[s], m.w);
        }
        ss = fmaf(m.x, m.x, ss);
        ss = fmaf(m.y, m.y, ss);
        ss = fmaf(m.z, m.z, ss);
        ss = fmaf(m.w, m.w, ss);
        reinterpret_cast<float4*>(&s_mix[i4 << 2])[0] = m;
    }

    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (nt >> 5); ++w) tot += s_red[w];
        s_rinv = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float rinv = s_rinv;
    float4* nrow = reinterpret_cast<float4*>(norm_out + static_cast<size_t>(r) * H);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    for (int i4 = tid; i4 < n4; i4 += nt) {
        float4 m = reinterpret_cast<const float4*>(&s_mix[i4 << 2])[0];
        if (norm_w) {
            const float4 wv = __ldg(&w4[i4]);
            m.x *= rinv * (unit_offset ? 1.0f + wv.x : wv.x);
            m.y *= rinv * (unit_offset ? 1.0f + wv.y : wv.y);
            m.z *= rinv * (unit_offset ? 1.0f + wv.z : wv.z);
            m.w *= rinv * (unit_offset ? 1.0f + wv.w : wv.w);
        } else {
            m.x *= rinv; m.y *= rinv; m.z *= rinv; m.w *= rinv;
        }
        nrow[i4] = m;
    }
}

/* Generic path: any H / alignment / hc. One block per row; the updated streams
 * are re-read from hidden_out after the RMS reduction (same-block, post
 * __syncthreads), so no separate intermediate buffer ever leaves the chip. */
__global__ void __launch_bounds__(256) hyper_inject_residual_norm_gen_kernel(
    int rows, int hc, int H, int unit_offset, int apply_sigmoid, float eps,
    const float* __restrict__ hidden, const float* __restrict__ block_out,
    const float* __restrict__ inject_w, const float* __restrict__ mix_w,
    const float* __restrict__ norm_w, float* __restrict__ hidden_out, float* __restrict__ norm_out
) {
    __shared__ float s_red[8];
    __shared__ float s_rinv;

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    const size_t hbase = static_cast<size_t>(r) * hc * static_cast<size_t>(H);
    const float inv_hc = 1.0f / static_cast<float>(hc);

    float ss = 0.0f;
    for (int d = tid; d < H; d += nt) {
        float m = 0.0f;
        const float bv = __ldg(&block_out[static_cast<size_t>(r) * H + d]);
        for (int s = 0; s < hc; ++s) {
            const float g = hyper_gate(__ldg(&inject_w[static_cast<size_t>(r) * hc + s]), apply_sigmoid);
            const float v = hidden[hbase + static_cast<size_t>(s) * H + d] + g * bv;
            hidden_out[hbase + static_cast<size_t>(s) * H + d] = v;
            m = fmaf(v, mix_w ? __ldg(&mix_w[static_cast<size_t>(r) * hc + s]) : inv_hc, m);
        }
        ss = fmaf(m, m, ss);
    }

    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (nt >> 5); ++w) tot += s_red[w];
        s_rinv = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float rinv = s_rinv;
    for (int d = tid; d < H; d += nt) {
        float m = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float mw = mix_w ? __ldg(&mix_w[static_cast<size_t>(r) * hc + s]) : inv_hc;
            m = fmaf(hidden_out[hbase + static_cast<size_t>(s) * H + d], mw, m);
        }
        float w = 1.0f;
        if (norm_w) w = unit_offset ? 1.0f + norm_w[d] : norm_w[d];
        norm_out[static_cast<size_t>(r) * H + d] = m * rinv * w;
    }
}
