// SM121 Challenger (`vhead_ldcs_4x4`) for sampling/vhead_bitplane:
// Processes 4 vocab rows/warp (v, v+1, v+2, v+3) sharing every sx4 SMEM load across 4 weights,
// uses streaming __ldcs (no L2 cache pollution), unbranched nr==4 path, and 192 SMs-aligned CTAs.
// The per-row reduction state lives in caller-owned scratch (never a shared device global), so
// concurrent streams and graph replays can never alias each other's accumulators.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int kMaxBatchedRows = 64;

// Scratch contract: one packed uint64 (ord, ~id) per batch row at offset 0 of the caller's
// block, on a kVh4ScratchAlign-byte base. The geometry requirement is rows * kVh4RowBytes.
static constexpr unsigned long long kVh4RowBytes = 8ull;
static constexpr unsigned long long kVh4ScratchAlign = 256ull;

// Contract verdicts: 0 accepted; a refusal performs no launch and leaves every buffer alone.
static constexpr int kVh4RcMemory = 3;
static constexpr int kVh4RcUnsatisfied = 4;  // capacity short or base misaligned
static constexpr int kVh4RcInvalid = 5;      // unusable geometry or null buffer

__device__ __forceinline__ uint32_t vh4_float_to_ord(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float vh4_ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint64_t vh4_pack_best(float val, int id) {
    const uint32_t ord = vh4_float_to_ord(val);
    const uint32_t inv_id = 0xFFFFFFFFu - static_cast<uint32_t>(id);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(inv_id);
}

__global__ void vh4_init_best_kernel(uint64_t* __restrict__ row_best, int rows) {
    const int r = static_cast<int>(threadIdx.x);
    if (r < rows && r < kMaxBatchedRows) row_best[r] = 0ull;
}

__global__ void __launch_bounds__(128) vh_ldcs_4x4_kernel(
    int rows, int vocab, int dim,
    const float* __restrict__ x,
    const float* __restrict__ lm_head_w,
    uint64_t* __restrict__ row_best
) {
    const int row_base = static_cast<int>(blockIdx.y) * 4;
    const int rem = rows - row_base;
    const int nr = (rem > 4) ? 4 : rem;
    if (nr <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    extern __shared__ float sh_x[];
    const int dim4 = dim >> 2;
    float4* __restrict__ sx4 = reinterpret_cast<float4*>(sh_x);
    for (int r = 0; r < nr; ++r) {
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(
            x + static_cast<size_t>(row_base + r) * dim);
        float4* __restrict__ sr4 = sx4 + static_cast<size_t>(r) * dim4;
        for (int d4 = tid; d4 < dim4; d4 += 128) sr4[d4] = __ldg(xr4 + d4);
    }
    __syncthreads();

    const int n_blocks_v = static_cast<int>(gridDim.x);
    const int chunk = (vocab + n_blocks_v - 1) / n_blocks_v;
    const int v_start = static_cast<int>(blockIdx.x) * chunk;
    const int v_end_raw = v_start + chunk;
    const int v_end = (v_end_raw < vocab) ? v_end_raw : vocab;

    float best_v0 = -1e30f, best_v1 = -1e30f, best_v2 = -1e30f, best_v3 = -1e30f;
    int best_i0 = 0x7fffffff, best_i1 = 0x7fffffff, best_i2 = 0x7fffffff, best_i3 = 0x7fffffff;
    const float4* __restrict__ w4_base = reinterpret_cast<const float4*>(lm_head_w);

    if (nr == 4) {
        int v = v_start + warp * 4;
        for (; v + 3 < v_end; v += 16) {
            const float4* __restrict__ w0p = w4_base + static_cast<size_t>(v) * dim4;
            const float4* __restrict__ w1p = w0p + dim4;
            const float4* __restrict__ w2p = w1p + dim4;
            const float4* __restrict__ w3p = w2p + dim4;

            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            float s20 = 0.0f, s21 = 0.0f, s22 = 0.0f, s23 = 0.0f;
            float s30 = 0.0f, s31 = 0.0f, s32 = 0.0f, s33 = 0.0f;

            for (int d4 = lane; d4 < dim4; d4 += 32) {
                const float4 wv0 = __ldcs(w0p + d4);
                const float4 wv1 = __ldcs(w1p + d4);
                const float4 wv2 = __ldcs(w2p + d4);
                const float4 wv3 = __ldcs(w3p + d4);
                const float4 x0 = sx4[d4];
                const float4 x1 = sx4[dim4 + d4];
                const float4 x2 = sx4[2 * dim4 + d4];
                const float4 x3 = sx4[3 * dim4 + d4];

                s00 = fmaf(x0.x, wv0.x, fmaf(x0.y, wv0.y, fmaf(x0.z, wv0.z, fmaf(x0.w, wv0.w, s00))));
                s01 = fmaf(x0.x, wv1.x, fmaf(x0.y, wv1.y, fmaf(x0.z, wv1.z, fmaf(x0.w, wv1.w, s01))));
                s02 = fmaf(x0.x, wv2.x, fmaf(x0.y, wv2.y, fmaf(x0.z, wv2.z, fmaf(x0.w, wv2.w, s02))));
                s03 = fmaf(x0.x, wv3.x, fmaf(x0.y, wv3.y, fmaf(x0.z, wv3.z, fmaf(x0.w, wv3.w, s03))));

                s10 = fmaf(x1.x, wv0.x, fmaf(x1.y, wv0.y, fmaf(x1.z, wv0.z, fmaf(x1.w, wv0.w, s10))));
                s11 = fmaf(x1.x, wv1.x, fmaf(x1.y, wv1.y, fmaf(x1.z, wv1.z, fmaf(x1.w, wv1.w, s11))));
                s12 = fmaf(x1.x, wv2.x, fmaf(x1.y, wv2.y, fmaf(x1.z, wv2.z, fmaf(x1.w, wv2.w, s12))));
                s13 = fmaf(x1.x, wv3.x, fmaf(x1.y, wv3.y, fmaf(x1.z, wv3.z, fmaf(x1.w, wv3.w, s13))));

                s20 = fmaf(x2.x, wv0.x, fmaf(x2.y, wv0.y, fmaf(x2.z, wv0.z, fmaf(x2.w, wv0.w, s20))));
                s21 = fmaf(x2.x, wv1.x, fmaf(x2.y, wv1.y, fmaf(x2.z, wv1.z, fmaf(x2.w, wv1.w, s21))));
                s22 = fmaf(x2.x, wv2.x, fmaf(x2.y, wv2.y, fmaf(x2.z, wv2.z, fmaf(x2.w, wv2.w, s22))));
                s23 = fmaf(x2.x, wv3.x, fmaf(x2.y, wv3.y, fmaf(x2.z, wv3.z, fmaf(x2.w, wv3.w, s23))));

                s30 = fmaf(x3.x, wv0.x, fmaf(x3.y, wv0.y, fmaf(x3.z, wv0.z, fmaf(x3.w, wv0.w, s30))));
                s31 = fmaf(x3.x, wv1.x, fmaf(x3.y, wv1.y, fmaf(x3.z, wv1.z, fmaf(x3.w, wv1.w, s31))));
                s32 = fmaf(x3.x, wv2.x, fmaf(x3.y, wv2.y, fmaf(x3.z, wv2.z, fmaf(x3.w, wv2.w, s32))));
                s33 = fmaf(x3.x, wv3.x, fmaf(x3.y, wv3.y, fmaf(x3.z, wv3.z, fmaf(x3.w, wv3.w, s33))));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s00 += __shfl_xor_sync(0xffffffffu, s00, off); s01 += __shfl_xor_sync(0xffffffffu, s01, off);
                s02 += __shfl_xor_sync(0xffffffffu, s02, off); s03 += __shfl_xor_sync(0xffffffffu, s03, off);
                s10 += __shfl_xor_sync(0xffffffffu, s10, off); s11 += __shfl_xor_sync(0xffffffffu, s11, off);
                s12 += __shfl_xor_sync(0xffffffffu, s12, off); s13 += __shfl_xor_sync(0xffffffffu, s13, off);
                s20 += __shfl_xor_sync(0xffffffffu, s20, off); s21 += __shfl_xor_sync(0xffffffffu, s21, off);
                s22 += __shfl_xor_sync(0xffffffffu, s22, off); s23 += __shfl_xor_sync(0xffffffffu, s23, off);
                s30 += __shfl_xor_sync(0xffffffffu, s30, off); s31 += __shfl_xor_sync(0xffffffffu, s31, off);
                s32 += __shfl_xor_sync(0xffffffffu, s32, off); s33 += __shfl_xor_sync(0xffffffffu, s33, off);
            }
            if (lane == 0) {
                auto upd = [](float sc, int vid, float& bv, int& bi) {
                    if (sc > bv || (sc == bv && vid < bi)) { bv = sc; bi = vid; }
                };
                upd(s00, v + 0, best_v0, best_i0); upd(s01, v + 1, best_v0, best_i0);
                upd(s02, v + 2, best_v0, best_i0); upd(s03, v + 3, best_v0, best_i0);
                upd(s10, v + 0, best_v1, best_i1); upd(s11, v + 1, best_v1, best_i1);
                upd(s12, v + 2, best_v1, best_i1); upd(s13, v + 3, best_v1, best_i1);
                upd(s20, v + 0, best_v2, best_i2); upd(s21, v + 1, best_v2, best_i2);
                upd(s22, v + 2, best_v2, best_i2); upd(s23, v + 3, best_v2, best_i2);
                upd(s30, v + 0, best_v3, best_i3); upd(s31, v + 1, best_v3, best_i3);
                upd(s32, v + 2, best_v3, best_i3); upd(s33, v + 3, best_v3, best_i3);
            }
        }
        for (; v < v_end; ++v) {
            const float4* __restrict__ wa = w4_base + static_cast<size_t>(v) * dim4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int d4 = lane; d4 < dim4; d4 += 32) {
                const float4 wva = __ldcs(wa + d4);
                const float4 x0 = sx4[d4], x1 = sx4[dim4 + d4];
                const float4 x2 = sx4[2 * dim4 + d4], x3 = sx4[3 * dim4 + d4];
                a0 = fmaf(x0.x, wva.x, fmaf(x0.y, wva.y, fmaf(x0.z, wva.z, fmaf(x0.w, wva.w, a0))));
                a1 = fmaf(x1.x, wva.x, fmaf(x1.y, wva.y, fmaf(x1.z, wva.z, fmaf(x1.w, wva.w, a1))));
                a2 = fmaf(x2.x, wva.x, fmaf(x2.y, wva.y, fmaf(x2.z, wva.z, fmaf(x2.w, wva.w, a2))));
                a3 = fmaf(x3.x, wva.x, fmaf(x3.y, wva.y, fmaf(x3.z, wva.z, fmaf(x3.w, wva.w, a3))));
            }
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, off); a1 += __shfl_xor_sync(0xffffffffu, a1, off);
                a2 += __shfl_xor_sync(0xffffffffu, a2, off); a3 += __shfl_xor_sync(0xffffffffu, a3, off);
            }
            if (lane == 0) {
                if (a0 > best_v0 || (a0 == best_v0 && v < best_i0)) { best_v0 = a0; best_i0 = v; }
                if (a1 > best_v1 || (a1 == best_v1 && v < best_i1)) { best_v1 = a1; best_i1 = v; }
                if (a2 > best_v2 || (a2 == best_v2 && v < best_i2)) { best_v2 = a2; best_i2 = v; }
                if (a3 > best_v3 || (a3 == best_v3 && v < best_i3)) { best_v3 = a3; best_i3 = v; }
            }
        }
    } else {
        for (int v = v_start + warp; v < v_end; v += 4) {
            const float4* __restrict__ wa = w4_base + static_cast<size_t>(v) * dim4;
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int d4 = lane; d4 < dim4; d4 += 32) {
                const float4 wva = __ldcs(wa + d4);
                for (int r = 0; r < nr; ++r) {
                    const float4 xv = sx4[r * dim4 + d4];
                    a[r] = fmaf(xv.x, wva.x, fmaf(xv.y, wva.y, fmaf(xv.z, wva.z, fmaf(xv.w, wva.w, a[r]))));
                }
            }
            for (int r = 0; r < nr; ++r)
                for (int off = 16; off > 0; off >>= 1) a[r] += __shfl_xor_sync(0xffffffffu, a[r], off);
            if (lane == 0) {
                if (a[0] > best_v0 || (a[0] == best_v0 && v < best_i0)) { best_v0 = a[0]; best_i0 = v; }
                if (nr > 1 && (a[1] > best_v1 || (a[1] == best_v1 && v < best_i1))) { best_v1 = a[1]; best_i1 = v; }
                if (nr > 2 && (a[2] > best_v2 || (a[2] == best_v2 && v < best_i2))) { best_v2 = a[2]; best_i2 = v; }
            }
        }
    }

    __shared__ uint64_t sh_warp_best[4][4];
    if (lane == 0) {
        sh_warp_best[0][warp] = vh4_pack_best(best_v0, best_i0);
        if (nr > 1) sh_warp_best[1][warp] = vh4_pack_best(best_v1, best_i1);
        if (nr > 2) sh_warp_best[2][warp] = vh4_pack_best(best_v2, best_i2);
        if (nr > 3) sh_warp_best[3][warp] = vh4_pack_best(best_v3, best_i3);
    }
    __syncthreads();

    if (warp < nr && lane == 0) {
        uint64_t blk_best = sh_warp_best[warp][0];
        for (int w = 1; w < 4; ++w) {
            const uint64_t cand = sh_warp_best[warp][w];
            if (cand > blk_best) blk_best = cand;
        }
        atomicMax(reinterpret_cast<unsigned long long*>(&row_best[row_base + warp]),
                  static_cast<unsigned long long>(blk_best));
    }
}

__global__ void vh4_finalize_kernel(
    const uint64_t* __restrict__ row_best, int rows, float* __restrict__ out
) {
    const int r = static_cast<int>(threadIdx.x);
    if (r >= rows || r >= kMaxBatchedRows) return;
    const uint64_t packed = row_best[r];
    const uint32_t ord = static_cast<uint32_t>(packed >> 32);
    const int id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull));
    out[r * 2 + 0] = static_cast<float>(id);
    out[r * 2 + 1] = vh4_ord_to_float(ord);
}

__global__ void __launch_bounds__(256) vh4_fb_kernel(
    int rows, int vocab, int dim, const float* __restrict__ x, const float* __restrict__ lm_head_w, float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * dim;
    float best_val = -1e30f; int best_id = 0x7fffffff;
    for (int v = tid; v < vocab; v += 256) {
        const float* wr = lm_head_w + static_cast<size_t>(v) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot = fmaf(xr[d], wr[d], dot);
        if (dot > best_val || (dot == best_val && v < best_id)) { best_val = dot; best_id = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_val, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (ov > best_val || (ov == best_val && oi < best_id)) { best_val = ov; best_id = oi; }
    }
    __shared__ float sh_v[8]; __shared__ int sh_i[8];
    if (lane == 0) { sh_v[warp] = best_val; sh_i[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float fv = sh_v[0]; int fi = sh_i[0];
        for (int w = 1; w < 8; ++w) if (sh_v[w] > fv || (sh_v[w] == fv && sh_i[w] < fi)) { fv = sh_v[w]; fi = sh_i[w]; }
        out[r * 2 + 0] = static_cast<float>(fi); out[r * 2 + 1] = fv;
    }
}

// Host side: geometry-sized scratch requirement and the stream-ordered launch contract.
bool vh4_use_fast_path(int rows, int dim) {
    return rows <= kMaxBatchedRows && (dim & 3) == 0 && static_cast<size_t>(dim) * 4u <= 12288u;
}

unsigned long long vh4_scratch_bytes(int rows, int dim) {
    return vh4_use_fast_path(rows, dim) ? static_cast<unsigned long long>(rows) * kVh4RowBytes : 0ull;
}

// Stream-ordered launch on scratch the caller (or this function, for a stream) owns. The init
// pass zeroes exactly the `rows` slots on the same stream before any accumulation, and the
// pool block taken for an implicit workspace is recycled only after that stream has passed
// every launch that referenced it -- no mutex, no device-wide synchronisation, no aliasing
// between streams, and legal to capture into a CUDA graph when the workspace is explicit.
int vh4_launch_core(
    int rows, int vocab, int dim, const float* x, const float* lm_head_w, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    if (rows < 1 || vocab < 1 || dim < 1 || x == nullptr || lm_head_w == nullptr || out == nullptr) {
        return kVh4RcInvalid;
    }
    const bool fast = vh4_use_fast_path(rows, dim);
    const unsigned long long need = vh4_scratch_bytes(rows, dim);
    if (ws != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
        if ((addr & (kVh4ScratchAlign - 1ull)) != 0ull || ws_bytes < need) return kVh4RcUnsatisfied;
    }
    if (fast) {
        static int carve = 0;
        if (!carve) {
            cudaFuncSetAttribute(vh_ldcs_4x4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            carve = 1;
        }
    }
    uint64_t* row_best = reinterpret_cast<uint64_t*>(ws);
    void* ws_base = nullptr;
    if (need > 0ull && ws == nullptr) {
        // Backward-compatible implicit workspace: a per-stream block from the async pool, so
        // simultaneous owners on different streams never share a scratch block.
        const size_t request = static_cast<size_t>(need + kVh4ScratchAlign);
        if (cudaMallocAsync(&ws_base, request, stream) != cudaSuccess) return kVh4RcMemory;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(ws_base);
        row_best = reinterpret_cast<uint64_t*>(
            (raw + (kVh4ScratchAlign - 1ull)) & ~(uintptr_t)(kVh4ScratchAlign - 1ull));
    }
    if (fast) {
        vh4_init_best_kernel<<<1, rows, 0, stream>>>(row_best, rows);
        const int row_groups = (rows + 3) / 4;
        const int grid_v = (vocab >= 4096) ? 192 : ((vocab + 7) / 8);
        const size_t smem = static_cast<size_t>((rows < 4 ? rows : 4) * dim) * sizeof(float);
        vh_ldcs_4x4_kernel<<<dim3(grid_v, row_groups), 128, smem, stream>>>(rows, vocab, dim, x, lm_head_w, row_best);
        vh4_finalize_kernel<<<1, rows, 0, stream>>>(row_best, rows, out);
    } else {
        vh4_fb_kernel<<<rows, 256, 0, stream>>>(rows, vocab, dim, x, lm_head_w, out);
    }
    if (ws_base != nullptr) cudaFreeAsync(ws_base, stream);
    return 0;
}

}  // namespace

// Workspace-aware entry (the contract the generated arena runner speaks once a workspace is
// declared): the caller owns the stream and a kVh4ScratchAlign-aligned block of at least
// rows * kVh4RowBytes bytes, sized by geometry before capture, and nothing here allocates,
// copies, synchronises or serialises. Returns 0 when the launch was accepted.
extern "C" int vhead_bitplane_cuda_launch_ws(
    int rows, int vocab, int dim, const float* x, const float* lm_head_w, float* out,
    void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    return vh4_launch_core(rows, vocab, dim, x, lm_head_w, out, ws, ws_bytes, stream);
}

// Backward-compatible stateless launcher for callers with no scratch pointer: takes a
// per-stream isolated block from the stream-ordered pool for the duration of the launch.
extern "C" void vhead_bitplane_cuda_launch(
    int rows, int vocab, int dim, const float* x, const float* lm_head_w, float* out, cudaStream_t stream
) {
    (void)vh4_launch_core(rows, vocab, dim, x, lm_head_w, out, nullptr, 0ull, stream);
}
