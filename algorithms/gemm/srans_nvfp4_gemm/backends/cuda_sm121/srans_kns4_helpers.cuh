// SPDX-License-Identifier: Apache-2.0
// Adapted from the TMA4 super-block rANS NVFP4 block-scale design by Layr Labs.
// Helper header: v2 warp-interleaved kNS=4 10-bit rANS ring stream, dual-slice
// FP16 activation pre-cast, v1 TMA scale decode, and split-K SwiGLU reduction.
#ifndef SRANS_KNS4_HELPERS_CUH
#define SRANS_KNS4_HELPERS_CUH

#include "srans_tma_helpers.cuh"

namespace {

constexpr int kSr2TileN = 32;
constexpr int kSr2NumStates = 4;
constexpr int kSr2RingWords = 512;
constexpr int kSr2HalfWords = 256;
constexpr size_t kSr2HdrBytes = 48u;
constexpr size_t kSr2LutOff = kSr2HdrBytes;
constexpr size_t kSr2MetaOff = kSr2LutOff + static_cast<size_t>(kSrRansM) * 4u;
constexpr size_t kSr2StateBytes = static_cast<size_t>(kSr2NumStates * kSrLanes) * 4u;

struct SrDecodeSmem {
    __align__(16) uint8_t sb_buf[2][kSrSbCapBytes];
    __align__(16) uint32_t lut[kSrRansM];
    __align__(16) uint8_t scales[kSrSbStages * kSrStageSyms];
    __align__(8) uint64_t mbar[2];
};

// Warp-interleaved kNS=4 10-bit rANS stream backed by a 512B x 2 cp.async.cg ring.
struct Sr2WarpStream {
    uint16_t* ring;
    const uint16_t* rans_ptr;
    uint32_t state0;
    uint32_t state1;
    uint32_t state2;
    uint32_t state3;
    uint32_t w_rd;
    uint32_t w_next_load;
    uint32_t w_total;
    uint32_t lane_lt;
    int lane;
    int w_avail;
    int next_half;

    __device__ __forceinline__ void init(
        uint16_t* ring_ptr, const uint32_t* init_states,
        const uint16_t* stream_rans, const uint32_t rans_words, const int lane_id
    ) {
        ring = ring_ptr;
        rans_ptr = stream_rans;
        state0 = __ldg(init_states + lane_id);
        state1 = __ldg(init_states + 32 + lane_id);
        state2 = __ldg(init_states + 64 + lane_id);
        state3 = __ldg(init_states + 96 + lane_id);
        w_rd = 0u;
        w_total = rans_words;
        lane_lt = (1u << lane_id) - 1u;
        lane = lane_id;

        const int off8 = lane_id * 8;
        *reinterpret_cast<uint4*>(ring + off8) = __ldg(reinterpret_cast<const uint4*>(rans_ptr + off8));
        *reinterpret_cast<uint4*>(ring + kSr2HalfWords + off8) =
            __ldg(reinterpret_cast<const uint4*>(rans_ptr + kSr2HalfWords + off8));
        __syncwarp();
        w_next_load = static_cast<uint32_t>(kSr2RingWords);
        w_avail = kSr2RingWords;
        next_half = 0;
    }

    __device__ __forceinline__ void maybe_prefetch_cp() {
        const uint32_t rd_half = w_rd & static_cast<uint32_t>(kSr2HalfWords);
        const int in_half = static_cast<int>(w_rd & static_cast<uint32_t>(kSr2HalfWords - 1));
        if (rd_half != static_cast<uint32_t>(next_half) && w_avail <= kSr2HalfWords - in_half && w_next_load < w_total) {
            sr_cp16(ring + next_half + lane * 8, rans_ptr + w_next_load + lane * 8);
            w_next_load += static_cast<uint32_t>(kSr2HalfWords);
            w_avail += kSr2HalfWords;
            next_half ^= kSr2HalfWords;
        }
    }

    __device__ __forceinline__ void decode4_to_smem(
        const uint32_t* __restrict__ lut, const float* __restrict__ pal, float* __restrict__ dst
    ) {
        const uint32_t mask = kSrRansM - 1u;
        const uint32_t entry0 = lut[state0 & mask];
        const uint32_t entry1 = lut[state1 & mask];
        const uint32_t entry2 = lut[state2 & mask];
        const uint32_t entry3 = lut[state3 & mask];

        state0 = ((entry0 >> 6) & 0x7FFu) * (state0 >> 10) + (entry0 >> 17);
        state1 = ((entry1 >> 6) & 0x7FFu) * (state1 >> 10) + (entry1 >> 17);
        state2 = ((entry2 >> 6) & 0x7FFu) * (state2 >> 10) + (entry2 >> 17);
        state3 = ((entry3 >> 6) & 0x7FFu) * (state3 >> 10) + (entry3 >> 17);

        const bool need0 = (state0 < kSrRansL);
        const bool need1 = (state1 < kSrRansL);
        const bool need2 = (state2 < kSrRansL);
        const bool need3 = (state3 < kSrRansL);
        const uint32_t mask0 = __ballot_sync(0xFFFFFFFFu, need0);
        const uint32_t mask1 = __ballot_sync(0xFFFFFFFFu, need1);
        const uint32_t mask2 = __ballot_sync(0xFFFFFFFFu, need2);
        const uint32_t mask3 = __ballot_sync(0xFFFFFFFFu, need3);
        const uint32_t cnt0 = static_cast<uint32_t>(__popc(mask0));
        const uint32_t cnt1 = static_cast<uint32_t>(__popc(mask1));
        const uint32_t cnt2 = static_cast<uint32_t>(__popc(mask2));
        const uint32_t cnt3 = static_cast<uint32_t>(__popc(mask3));
        const uint32_t pos0 = w_rd;
        const uint32_t pos1 = pos0 + cnt0;
        const uint32_t pos2 = pos1 + cnt1;
        const uint32_t pos3 = pos2 + cnt2;
        const uint32_t total = cnt0 + cnt1 + cnt2 + cnt3;
        const uint32_t rmask = static_cast<uint32_t>(kSr2RingWords - 1);

        w_rd = (pos0 + total) & rmask;
        w_avail -= static_cast<int>(total);
        if (need0) state0 = (state0 << 16) | static_cast<uint32_t>(ring[(pos0 + __popc(mask0 & lane_lt)) & rmask]);
        if (need1) state1 = (state1 << 16) | static_cast<uint32_t>(ring[(pos1 + __popc(mask1 & lane_lt)) & rmask]);
        if (need2) state2 = (state2 << 16) | static_cast<uint32_t>(ring[(pos2 + __popc(mask2 & lane_lt)) & rmask]);
        if (need3) state3 = (state3 << 16) | static_cast<uint32_t>(ring[(pos3 + __popc(mask3 & lane_lt)) & rmask]);

        dst[lane] = pal[entry0 & 63u];
        dst[32 + lane] = pal[entry1 & 63u];
        dst[64 + lane] = pal[entry2 & 63u];
        dst[96 + lane] = pal[entry3 & 63u];
    }
};

__global__ void __launch_bounds__(256) sr_cast_x_split_kernel(
    const int num_m, const int num_k,
    const float* __restrict__ x, __half* __restrict__ x_hi, __half* __restrict__ x_lo
) {
    const int total4 = (num_m * num_k) >> 2;
    const int k4 = num_k >> 2;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < total4; i += stride) {
        const int row = i / k4;
        const int col = (i - row * k4) << 2;
        const float4 fv = __ldg(reinterpret_cast<const float4*>(x) + i);
        const __half2 hi0 = __floats2half2_rn(fv.x, fv.y);
        const __half2 hi1 = __floats2half2_rn(fv.z, fv.w);
        const float2 fhi0 = __half22float2(hi0);
        const float2 fhi1 = __half22float2(hi1);
        const __half2 lo0 = __floats2half2_rn(fv.x - fhi0.x, fv.y - fhi0.y);
        const __half2 lo1 = __floats2half2_rn(fv.z - fhi1.x, fv.w - fhi1.y);
        const size_t off = static_cast<size_t>(row) * num_k + (col & ~63) + sr_swz64h(row, col & 63);
        *reinterpret_cast<uint2*>(x_hi + off) = make_uint2(
            *reinterpret_cast<const unsigned*>(&hi0), *reinterpret_cast<const unsigned*>(&hi1)
        );
        *reinterpret_cast<uint2*>(x_lo + off) = make_uint2(
            *reinterpret_cast<const unsigned*>(&lo0), *reinterpret_cast<const unsigned*>(&lo1)
        );
    }
}

__global__ void __launch_bounds__(128) sr_decode_scales_tma_kernel(
    const int num_n, const int num_k,
    const uint8_t* __restrict__ blob, uint8_t* __restrict__ scale_idx_out
) {
    extern __shared__ __align__(16) unsigned char raw[];
    SrDecodeSmem& sm = *reinterpret_cast<SrDecodeSmem*>(raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockIdx.x);
    const int k_tiles = num_k / kSrTileK;
    const int n_sbs_row = (k_tiles + kSrSbStages - 1) / kSrSbStages;
    const int groups_per_row = num_k / kSrGroup;
    const size_t total_sbs = static_cast<size_t>(num_n / kSrTileN) * static_cast<size_t>(n_sbs_row);
    const uint8_t* sb_base = blob + sr_align16(kSrOffTableOff + (total_sbs + 1u) * 4u);

    for (int i = tid; i < static_cast<int>(kSrRansM); i += 128) {
        sm.lut[i] = sr_load_u32(blob + kSrLutOff + static_cast<size_t>(i) * 4u);
    }
    if (tid == 0) {
        sr_mbar_init(&sm.mbar[0], 1u);
        sr_mbar_init(&sm.mbar[1], 1u);
    }
    __syncthreads();

    uint32_t p0 = 0u;
    uint32_t p1 = 0u;
    const size_t row_sb_base = static_cast<size_t>(nt) * static_cast<size_t>(n_sbs_row);
    if (tid == 0 && n_sbs_row > 0) {
        const uint32_t s0 = sr_load_u32(blob + kSrOffTableOff + row_sb_base * 4u);
        const uint32_t e0 = sr_load_u32(blob + kSrOffTableOff + (row_sb_base + 1u) * 4u);
        sr_mbar_expect_tx(&sm.mbar[0], e0 - s0);
        sr_tma_load_1d(sm.sb_buf[0], sb_base + s0, e0 - s0, &sm.mbar[0]);
    }

    for (int sb = 0; sb < n_sbs_row; ++sb) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;
        if (tid == 0 && sb + 1 < n_sbs_row) {
            const size_t nidx = row_sb_base + static_cast<size_t>(sb + 1);
            const uint32_t sn = sr_load_u32(blob + kSrOffTableOff + nidx * 4u);
            const uint32_t en = sr_load_u32(blob + kSrOffTableOff + (nidx + 1u) * 4u);
            sr_mbar_expect_tx(&sm.mbar[nxt], en - sn);
            sr_tma_load_1d(sm.sb_buf[nxt], sb_base + sn, en - sn, &sm.mbar[nxt]);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
            sr_mbar_wait_parity(&sm.mbar[cur], cur ? p1 : p0);
            if (cur) p1 ^= 1u;
            else p0 ^= 1u;
        }
#else
        (void)p0;
        (void)p1;
#endif
        __syncthreads();

        const int kt0 = sb * kSrSbStages;
        const int stages = (k_tiles - kt0 < kSrSbStages) ? (k_tiles - kt0) : kSrSbStages;
        if (tid < kSrLanes) sr_decode_sb_warp(sm.lut, sm.sb_buf[cur], stages, sm.scales, tid);
        __syncthreads();

        for (int st = 0; st < stages; ++st) {
            uint8_t* dst = scale_idx_out + static_cast<size_t>(nt * kSrTileN + tid) * groups_per_row + (kt0 + st) * kSrGroupsPerTile;
            const uint8_t* src = sm.scales + st * kSrStageSyms + tid * kSrGroupsPerTile;
#pragma unroll
            for (int g = 0; g < kSrGroupsPerTile; ++g) dst[g] = src[g];
        }
        __syncthreads();
    }
}

static __half* g_sr_xh = nullptr;
static __half* g_sr_xl = nullptr;
static size_t g_sr_xcap = 0u;
static float* g_sr_sw_ws = nullptr;
static size_t g_sr_sw_cap = 0u;

__host__ inline bool sr_valid_k_splits_host(const int num_k, const uint32_t k_splits) {
    if (k_splits == 0u || k_splits > 16u) return false;
    return ((static_cast<uint32_t>(num_k / kSrTileK)) % k_splits) == 0u;
}

// Returns 0 = invalid/raw, 1 = v1 super-block, 2 = v2 warp-interleaved kNS=4.
__host__ inline int sr_probe_blob_host(const int num_n, const int num_k, const uint8_t* blob, uint32_t* k_splits_out) {
    if (blob == nullptr || num_n <= 0 || num_k <= 0 || (num_k % kSrTileK) != 0) return 0;
    uint32_t hdr[8];
    if (cudaMemcpy(hdr, blob, sizeof(hdr), cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
    if (hdr[0] != kSrMagic || hdr[2] != static_cast<uint32_t>(num_n) || hdr[3] != static_cast<uint32_t>(num_k)) return 0;
    if (hdr[1] == kSrVersion && (num_n % kSrTileN) == 0) {
        const uint32_t n_sbs_row = (static_cast<uint32_t>(num_k / kSrTileK) + kSrSbStages - 1u) / kSrSbStages;
        if (hdr[7] == static_cast<uint32_t>(num_n / kSrTileN) * n_sbs_row) return 1;
    }
    if (
        hdr[1] == kSr2Version && (num_n % kSr2TileN) == 0
        && hdr[5] == static_cast<uint32_t>(kSr2TileN) && hdr[6] == static_cast<uint32_t>(kSrTileK)
        && sr_valid_k_splits_host(num_k, hdr[4])
    ) {
        if (k_splits_out != nullptr) *k_splits_out = hdr[4];
        return 2;
    }
    return 0;
}

__host__ inline bool sr_ensure_x_ws(const size_t need_elems) {
    if (g_sr_xcap >= need_elems) return true;
    if (g_sr_xh != nullptr) cudaFree(g_sr_xh);
    if (g_sr_xl != nullptr) cudaFree(g_sr_xl);
    g_sr_xh = nullptr;
    g_sr_xl = nullptr;
    g_sr_xcap = 0u;
    if (cudaMalloc(&g_sr_xh, need_elems * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_sr_xl, need_elems * sizeof(__half)) != cudaSuccess) {
        cudaFree(g_sr_xh);
        g_sr_xh = nullptr;
        return false;
    }
    g_sr_xcap = need_elems;
    return true;
}

__host__ inline bool sr_ensure_sw_ws(const size_t need_floats) {
    if (g_sr_sw_cap >= need_floats) return true;
    if (g_sr_sw_ws != nullptr) cudaFree(g_sr_sw_ws);
    g_sr_sw_ws = nullptr;
    g_sr_sw_cap = 0u;
    if (cudaMalloc(&g_sr_sw_ws, need_floats * sizeof(float)) != cudaSuccess) return false;
    g_sr_sw_cap = need_floats;
    return true;
}

__global__ void __launch_bounds__(256) sr_swiglu_reduce_kernel(
    const int num_m, const int half_n, const int k_splits,
    const float* __restrict__ partials, float* __restrict__ out
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= num_m * half_n) return;
    const int full_n = half_n << 1;
    const int row = idx / half_n;
    const int col = idx - row * half_n;
    const size_t stride = static_cast<size_t>(num_m) * full_n;
    float sum_g = 0.0f;
    float sum_u = 0.0f;
    for (int ks = 0; ks < k_splits; ++ks) {
        const float* base = partials + static_cast<size_t>(ks) * stride + static_cast<size_t>(row) * full_n + col;
        sum_g += base[0];
        sum_u += base[half_n];
    }
    out[idx] = (sum_g / (1.0f + expf(-sum_g))) * sum_u;
}

}  // namespace

#endif  // SRANS_KNS4_HELPERS_CUH
