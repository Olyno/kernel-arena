// SM121a TreeWY / Twig parallel tree-structured Gated DeltaNet verification kernel.
// Solves up to W=32 speculative tree branches sharing ancestor prefixes in a single
// tree-masked unit lower-triangular WY system (I + A) W = B using <= 21 KiB static SMEM
// and bitmask ancestor traversal, avoiding per-node D x D state snapshots (0 spills).

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int TREE_WY_MAX_W = 32;
constexpr int TREE_WY_TILE_J = 32;
constexpr int TREE_WY_THREADS = 256;
constexpr int TREE_WY_WARPS = 8;

__device__ __forceinline__ int tree_wy_ffs(const uint32_t mask) {
#if defined(__CUDA_ARCH__)
    return __ffs(static_cast<int>(mask)) - 1;
#else
    for (int i = 0; i < 32; ++i) {
        if ((mask >> i) & 1u) return i;
    }
    return -1;
#endif
}

__device__ __forceinline__ float tree_wy_warp_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__global__ void __launch_bounds__(TREE_WY_THREADS, 3)
tree_wy_gdn_kernel(
    const int W,
    const int H,
    const int D,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ out
) {
    const int j_base = static_cast<int>(blockIdx.x) * TREE_WY_TILE_J;
    const int head = static_cast<int>(blockIdx.y);
    if (head >= H || j_base >= D || W <= 0 || W > TREE_WY_MAX_W) return;

    __shared__ __align__(16) float s_g[TREE_WY_MAX_W][TREE_WY_MAX_W];
    __shared__ __align__(16) float s_a[TREE_WY_MAX_W][TREE_WY_MAX_W];
    __shared__ __align__(16) float s_c[TREE_WY_MAX_W][TREE_WY_MAX_W];
    __shared__ __align__(16) float s_w[TREE_WY_MAX_W][TREE_WY_TILE_J];
    __shared__ __align__(16) float s_qs0[TREE_WY_MAX_W][TREE_WY_TILE_J];
    __shared__ float s_root_g[TREE_WY_MAX_W];
    __shared__ float s_beta[TREE_WY_MAX_W];
    __shared__ uint32_t s_anc_mask[TREE_WY_MAX_W];
    __shared__ uint32_t s_inc_mask[TREE_WY_MAX_W];
    __shared__ int32_t s_parent[TREE_WY_MAX_W];
    __shared__ int s_valid;

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;

    // 1. Initialize shared matrices and validate topological order (-1 <= parent[i] < i).
    if (tx == 0) s_valid = 1;
    for (int idx = tx; idx < TREE_WY_MAX_W * TREE_WY_MAX_W; idx += TREE_WY_THREADS) {
        const int row = idx >> 5;
        const int col = idx & 31;
        s_g[row][col] = 0.0f;
        s_a[row][col] = 0.0f;
        s_c[row][col] = 0.0f;
    }
    __syncthreads();

    if (tx < W) {
        const int32_t par = __ldg(parent_idx + tx);
        s_parent[tx] = par;
        s_beta[tx] = __ldg(beta + tx * H + head);
        if (par < -1 || par >= tx) s_valid = 0;
    }
    __syncthreads();
    if (s_valid == 0) return;

    // 2. Build cumulative tree decay table and ancestor bitmasks (zero alpha division).
    if (warp == 0 && lane < W) {
        const int node = lane;
        const float a_node = __ldg(alpha + node * H + head);
        s_g[node][node] = 1.0f;
        uint32_t anc_mask = 0u;
        float prod = a_node;
        int32_t anc = s_parent[node];
        while (anc >= 0) {
            anc_mask |= (1u << anc);
            s_g[node][anc] = prod;
            prod *= __ldg(alpha + anc * H + head);
            anc = s_parent[anc];
        }
        s_anc_mask[node] = anc_mask;
        s_inc_mask[node] = anc_mask | (1u << node);
        s_root_g[node] = prod;
    }
    __syncthreads();

    // 3. Build tree-masked Gram matrices A (strict) and C (inclusive), coalesced over D.
    const size_t hd_stride = static_cast<size_t>(H) * static_cast<size_t>(D);
    const size_t head_off = static_cast<size_t>(head) * static_cast<size_t>(D);
    for (int node = warp; node < W; node += TREE_WY_WARPS) {
        const float* q_node = q + static_cast<size_t>(node) * hd_stride + head_off;
        const float* k_node = k + static_cast<size_t>(node) * hd_stride + head_off;
        const float b_node = s_beta[node];

        float qk_self = 0.0f;
        for (int col = lane; col < D; col += 32) {
            qk_self = fmaf(__ldg(q_node + col), __ldg(k_node + col), qk_self);
        }
        qk_self = tree_wy_warp_sum(qk_self);
        if (lane == 0) s_c[node][node] = qk_self;

        uint32_t mask = s_anc_mask[node];
        while (mask != 0u) {
            const int anc = tree_wy_ffs(mask);
            mask &= (mask - 1u);
            const float* k_anc = k + static_cast<size_t>(anc) * hd_stride + head_off;
            float kk = 0.0f;
            float qk = 0.0f;
            for (int col = lane; col < D; col += 32) {
                const float ka = __ldg(k_anc + col);
                kk = fmaf(__ldg(k_node + col), ka, kk);
                qk = fmaf(__ldg(q_node + col), ka, qk);
            }
            kk = tree_wy_warp_sum(kk);
            qk = tree_wy_warp_sum(qk);
            if (lane == 0) {
                const float g_val = s_g[node][anc];
                s_a[node][anc] = b_node * g_val * kk;
                s_c[node][anc] = g_val * qk;
            }
        }
    }

    // 4. Form RHS B = beta * (v - G * S0^T k) and G * S0^T q (4 nodes share each S0 load).
    const int j_col = j_base + lane;
    const bool valid_j = (j_col < D);
    const float* s0_ptr = state0 + static_cast<size_t>(head) * static_cast<size_t>(D) * static_cast<size_t>(D);
    if (valid_j) {
        float ks0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qs0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < D; ++i) {
            const float sij = __ldg(s0_ptr + static_cast<size_t>(i) * static_cast<size_t>(D) + j_col);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int node = warp + r * TREE_WY_WARPS;
                if (node < W) {
                    const size_t base = static_cast<size_t>(node) * hd_stride + head_off + i;
                    ks0[r] = fmaf(__ldg(k + base), sij, ks0[r]);
                    qs0[r] = fmaf(__ldg(q + base), sij, qs0[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int node = warp + r * TREE_WY_WARPS;
            if (node < W) {
                const float g_root = s_root_g[node];
                const float b_node = s_beta[node];
                const float v_val = __ldg(v + static_cast<size_t>(node) * hd_stride + head_off + j_col);
                s_w[node][lane] = b_node * (v_val - g_root * ks0[r]);
                s_qs0[node][lane] = g_root * qs0[r];
            }
        }
    }
    __syncthreads();

    // 5. Solve single tree-masked unit lower-triangular system (I + A) W = B across tile cols.
    if (warp == 0 && valid_j) {
        for (int node = 0; node < W; ++node) {
            float w_val = s_w[node][lane];
            uint32_t mask = s_anc_mask[node];
            while (mask != 0u) {
                const int anc = tree_wy_ffs(mask);
                mask &= (mask - 1u);
                w_val = fmaf(-s_a[node][anc], s_w[anc][lane], w_val);
            }
            s_w[node][lane] = w_val;
        }
    }
    __syncthreads();

    // 6. Emit outputs out = diag(G) (Q S0) + C W without per-node state snapshots.
    if (valid_j) {
        for (int node = warp; node < W; node += TREE_WY_WARPS) {
            float acc = s_qs0[node][lane];
            uint32_t mask = s_inc_mask[node];
            while (mask != 0u) {
                const int anc = tree_wy_ffs(mask);
                mask &= (mask - 1u);
                acc = fmaf(s_c[node][anc], s_w[anc][lane], acc);
            }
            out[static_cast<size_t>(node) * hd_stride + head_off + j_col] = acc;
        }
    }
}

}  // namespace

extern "C" cudaError_t tree_wy_gdn_cuda_launch(
    const int W,
    const int H,
    const int D,
    const float* state0,
    const float* q,
    const float* k,
    const float* v,
    const float* alpha,
    const float* beta,
    const int32_t* parent_idx,
    float* out,
    cudaStream_t stream
) {
    if (
        W <= 0
        || W > TREE_WY_MAX_W
        || H <= 0
        || D <= 0
        || state0 == nullptr
        || q == nullptr
        || k == nullptr
        || v == nullptr
        || alpha == nullptr
        || beta == nullptr
        || parent_idx == nullptr
        || out == nullptr
    ) {
        return cudaErrorInvalidValue;
    }

    const int j_tiles = (D + TREE_WY_TILE_J - 1) / TREE_WY_TILE_J;
    const dim3 grid(static_cast<unsigned>(j_tiles), static_cast<unsigned>(H));
    tree_wy_gdn_kernel<<<grid, TREE_WY_THREADS, 0, stream>>>(
        W, H, D, state0, q, k, v, alpha, beta, parent_idx, out
    );
    return cudaGetLastError();
}
