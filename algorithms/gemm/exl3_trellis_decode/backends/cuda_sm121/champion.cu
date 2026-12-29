// SPDX-License-Identifier: Apache-2.0
// SM121a EXL3 16x16 circular-bitstream trellis decode GEMM.
// Independent implementation of the EXL3 weight-format mathematics: 4*k2 uint32
// ring words per tile (k2 in {2,3,4,5,7} for 1/1.5/2/2.5/3.5 bits), 256
// overlapping 16-bit big-endian ring windows mapped through the 3inst/mcg/mul1
// arithmetic codebooks to fp16 mma.m16n8k16 B fragments. The format was defined
// by ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp); no upstream source copied.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace {

enum Codec : int { kInst3 = 0, kMcg = 1, kMul1 = 2 };

template <int K2>
__host__ __device__ constexpr int ringWords() { return K2 * 4; }

// Exclusive ring-bit end E(p) = floor((p + 1) * k2 / 2) of value p's window.
template <int K2>
__host__ __device__ constexpr int windowEnd(const int p) { return ((p + 1) * K2) >> 1; }

// Most 32-bit words one lane's eight windows can touch.
template <int K2>
__host__ __device__ constexpr int wordsPerLane() {
    constexpr int kRingBits = K2 * 128;
    int maxBits = 0;
    for (int lane = 0; lane < 32; ++lane) {
        int start = windowEnd<K2>(lane << 3) + kRingBits - 16;
        if (start >= kRingBits) start -= kRingBits;
        const int span = windowEnd<K2>((lane << 3) + 7)
            - windowEnd<K2>(lane << 3) + 16;
        const int bits = (start & 31) + span;
        if (bits > maxBits) maxBits = bits;
    }
    return (maxBits + 31) >> 5;
}
// Ring word and bit offset (MSB-first) where this lane's first window begins.
template <int K2>
__device__ __forceinline__ void laneRingStart(
    const int lane, int &word, int &bit) {
    constexpr int kRingBits = K2 * 128;
    int start = windowEnd<K2>(lane << 3) + kRingBits - 16;
    if (start >= kRingBits) start -= kRingBits;
    word = start >> 5;
    bit = start & 31;
}
template <int K2>
__device__ __forceinline__ void fetchLaneWords(
    const uint32_t *tile, const int firstWord,
    uint32_t (&dst)[wordsPerLane<K2>()]) {
    constexpr int kRingW = ringWords<K2>();
#pragma unroll
    for (int i = 0; i < wordsPerLane<K2>(); ++i) {
        int pos = firstWord + i;
        if (pos >= kRingW) pos -= kRingW;
        dst[i] = tile[pos];
    }
}
__device__ __forceinline__ uint32_t shiftJoin(
    const uint32_t head, const uint32_t tail, const int skip) {
    return skip ? ((head << skip) | (tail >> (32 - skip))) : head;
}
// 16 bits starting D bits after the MSB-first head word of a 64-bit stream.
template <int D>
__device__ __forceinline__ uint32_t crop16(const uint32_t head, const uint32_t next) {
    static_assert(D >= 0 && D < 32, "window offset out of range");
    if constexpr (D <= 16) return (head >> (16 - D)) & 0xFFFFu;
    else return ((head << D) | (next >> (32 - D))) >> 16;
}
template <int K2, int J>
__device__ __forceinline__ uint32_t ringWindow(const uint32_t head, const uint32_t next) {
    constexpr int D = windowEnd<K2>(J) - windowEnd<K2>(0);
    return crop16<D>(head, next);
}
template <int K2>
__device__ __forceinline__ void ringStates(
    const uint32_t (&w)[wordsPerLane<K2>()], const int bitOffset,
    uint32_t (&st)[8]) {
    uint32_t guard = 0u;
    if constexpr (wordsPerLane<K2>() > 2) guard = w[2];
    const uint32_t head = shiftJoin(w[0], w[1], bitOffset);
    const uint32_t next = shiftJoin(w[1], guard, bitOffset);
    st[0] = ringWindow<K2, 0>(head, next);
    st[1] = ringWindow<K2, 1>(head, next);
    st[2] = ringWindow<K2, 2>(head, next);
    st[3] = ringWindow<K2, 3>(head, next);
    st[4] = ringWindow<K2, 4>(head, next);
    st[5] = ringWindow<K2, 5>(head, next);
    st[6] = ringWindow<K2, 6>(head, next);
    st[7] = ringWindow<K2, 7>(head, next);
}
__device__ __forceinline__ __half2 asHalf2(const uint32_t bits) {
    __half2 h; memcpy(&h, &bits, sizeof h); return h;
}
__device__ __forceinline__ uint32_t asBits(const __half2 h) {
    uint32_t bits; memcpy(&bits, &h, sizeof bits); return bits;
}
// 3inst/mcg: two folded 16-bit halves per state, summed pairwise as half2.
template <uint32_t MUL, uint32_t ADD>
__device__ __forceinline__ uint32_t addHalves(
    const uint32_t s0, const uint32_t s1) {
    const uint32_t a = ((s0 * MUL + ADD) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t b = ((s1 * MUL + ADD) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t low = __byte_perm(a, b, 0x5410u);
    const uint32_t high = __byte_perm(a, b, 0x7632u);
    return asBits(__hadd2(asHalf2(low), asHalf2(high)));
}
// mul1: byte dot of state*multiplier biases fp16 exponent bits, then one fma.
__device__ __forceinline__ uint32_t mul1Halves(
    const uint32_t s0, const uint32_t s1) {
    const uint32_t a = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t b = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t packed = __byte_perm(a, b, 0x5410u);
    return asBits(__hfma2(
        asHalf2(packed), asHalf2(0x1EEE1EEEu), asHalf2(0xC931C931u)));
}
template <int CODEC>
__device__ __forceinline__ uint32_t codebookPair(const uint32_t s0, const uint32_t s1) {
    if constexpr (CODEC == kMul1) return mul1Halves(s0, s1);
    constexpr uint32_t kMul = (CODEC == kMcg) ? 0xCBAC1FEDu : 89226354u;
    constexpr uint32_t kAdd = (CODEC == kMcg) ? 0u : 64248484u;
    return addHalves<kMul, kAdd>(s0, s1);
}
template <int K2, int CODEC>
__device__ __forceinline__ void decodeFragments(
    const uint32_t (&w)[wordsPerLane<K2>()], const int bitOffset,
    uint32_t (&bLow)[2], uint32_t (&bHigh)[2]) {
    uint32_t st[8];
    ringStates<K2>(w, bitOffset, st);
    bLow[0] = codebookPair<CODEC>(st[0], st[1]);
    bLow[1] = codebookPair<CODEC>(st[2], st[3]);
    bHigh[0] = codebookPair<CODEC>(st[4], st[5]);
    bHigh[1] = codebookPair<CODEC>(st[6], st[7]);
}
__device__ __forceinline__ int xorChunk(const int row, const int col) {
    return col ^ ((row & 7) << 3);
}
__device__ __forceinline__ void asyncCopy16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}
__device__ __forceinline__ void asyncCommit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int COUNT>
__device__ __forceinline__ void asyncWait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(COUNT));
#endif
}
__device__ __forceinline__ void ldMatrix4(
    const __half *addr, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem));
#else
    (void)addr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void tensorMma(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}
template <int K2, int CODEC, int MT, int NT, int STAGES>
__global__ void __launch_bounds__(NT * 32, (NT > 4) ? 2 : ((MT <= 1) ? 4 : 3))
trellisGemmKernel(
    const int M, const int N, const int K,
    const uint32_t *__restrict__ packed, const float *__restrict__ act,
    float *__restrict__ out) {
    constexpr int kThreads = NT * 32;
    constexpr int kBlockM = MT * 16;
    constexpr int kStepK = 64;
    constexpr int kStepTiles = 4;
    constexpr int kRingW = ringWords<K2>();
    constexpr int kTileVecs = kRingW / 4;
    __shared__ __align__(16) __half sAct[STAGES][kBlockM][kStepK];
    __shared__ __align__(16) uint32_t sW[STAGES][kStepTiles][NT][kRingW];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rowGrp = lane >> 2;
    const int colGrp = lane & 3;
    const int nTiles = N >> 4;
    const int kTiles = K >> 4;
    const int nSteps = (kTiles + kStepTiles - 1) >> 2;
    const int tileBaseN = static_cast<int>(blockIdx.x) * NT;
    const int rowBase = static_cast<int>(blockIdx.y) * kBlockM;
    if (nSteps <= 0) return;

    const size_t tileStride = static_cast<size_t>(nTiles) * kRingW;
    constexpr int kActChunks = (kBlockM * kStepK) / 8;
    constexpr int kWeightVecs = kStepTiles * NT * kTileVecs;
    int laneWord = 0, laneBit = 0;
    laneRingStart<K2>(lane, laneWord, laneBit);

    auto stageInto = [&](const int step) {
        const int slot = step % STAGES;
        const int kBase = step * kStepK;
#pragma unroll
        for (int idx = tid; idx < kActChunks; idx += kThreads) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int row = rowBase + r;
            uint4 pack = make_uint4(0u, 0u, 0u, 0u);
            if (row < M) {
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = kBase + c8 + j;
                    v[j] = (col < K)
                        ? __ldg(act + static_cast<size_t>(row) * K + col) : 0.0f;
                }
                const __half2 h[4] = {
                    __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]),
                    __floats2half2_rn(v[4], v[5]), __floats2half2_rn(v[6], v[7])};
                memcpy(&pack, h, sizeof pack);
            }
            *reinterpret_cast<uint4 *>(&sAct[slot][r][xorChunk(r, c8)]) = pack;
        }
        const int ktBase = step * kStepTiles;
#pragma unroll
        for (int idx = tid; idx < kWeightVecs; idx += kThreads) {
            const int v = idx % kTileVecs;
            const int t = idx / kTileVecs;
            const int kt = t / NT;
            const int nt = t % NT;
            uint32_t *dst = &sW[slot][kt][nt][v * 4];
            const int gt = ktBase + kt;
            const int gn = tileBaseN + nt;
            if (gt < kTiles && gn < nTiles) {
                const uint32_t *src = packed
                    + static_cast<size_t>(gt) * tileStride
                    + static_cast<size_t>(gn) * kRingW + v * 4;
                asyncCopy16(dst, src);
            } else {
                *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asyncCommit();
    };

    const int preload = (nSteps < (STAGES - 1)) ? nSteps : (STAGES - 1);
    for (int i = 0; i < preload; ++i) {
        stageInto(i);
    }

    float acc[MT][2][4] = {};
    const int halfSel = lane >> 3;
    const int rowLoad = (lane & 7) + ((halfSel & 1) << 3);
    const int kLoad = (halfSel >> 1) << 3;
    int cur = 0;
    for (int step = 0; step < nSteps; ++step) {
        if (step + (STAGES - 1) < nSteps) {
            stageInto(step + (STAGES - 1));
            asyncWait<STAGES - 1>();
        } else {
            const int left = nSteps - 1 - step;
            if constexpr (STAGES >= 3) {
                if (left == 1) asyncWait<1>();
                else asyncWait<0>();
            } else {
                asyncWait<0>();
            }
        }
        __syncthreads();
        const int now = cur;
        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);

        uint32_t words[wordsPerLane<K2>()];
        fetchLaneWords<K2>(sW[now][0][warp], laneWord, words);
#pragma unroll
        for (int sub = 0; sub < kStepTiles; ++sub) {
            const int kOff = sub * 16;
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = mt * 16 + rowLoad;
                ldMatrix4(&sAct[now][r][xorChunk(r, kOff + kLoad)],
                          a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            }
            uint32_t bLow[2], bHigh[2];
            decodeFragments<K2, CODEC>(words, laneBit, bLow, bHigh);
            if (sub + 1 < kStepTiles) {
                fetchLaneWords<K2>(sW[now][sub + 1][warp], laneWord, words);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                tensorMma(acc[mt][0], a[mt], bLow);
                tensorMma(acc[mt][1], a[mt], bHigh);
            }
        }
        __syncthreads();
    }

    const int colBase = tileBaseN * 16 + warp * 16 + colGrp * 2;
#pragma unroll
    for (int N_i = 0; N_i < 2; ++N_i) {
        const int col0 = colBase + N_i * 8;
        const int col1 = col0 + 1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r0 = rowBase + mt * 16 + rowGrp;
            const int r1 = r0 + 8;
            if (r0 < M) {
                float *line = out + static_cast<size_t>(r0) * N;
                if (col0 < N) line[col0] = acc[mt][N_i][0];
                if (col1 < N) line[col1] = acc[mt][N_i][1];
            }
            if (r1 < M) {
                float *line = out + static_cast<size_t>(r1) * N;
                if (col0 < N) line[col0] = acc[mt][N_i][2];
                if (col1 < N) line[col1] = acc[mt][N_i][3];
            }
        }
    }
}
template <int K2, int CODEC, int MT>
static void launchTiled(
    const int M, const int N, const int K, const uint32_t *packed,
    const float *act, float *out, cudaStream_t stream) {
    constexpr int kNT = 8;
    constexpr int kStages = 3;
    const int nBlocks = ((N >> 4) + kNT - 1) / kNT;
    const int mBlocks = (M + MT * 16 - 1) / (MT * 16);
    const dim3 grid(static_cast<unsigned>(nBlocks), static_cast<unsigned>(mBlocks));
    trellisGemmKernel<K2, CODEC, MT, kNT, kStages>
        <<<grid, kNT * 32, 0, stream>>>(M, N, K, packed, act, out);
}
template <int K2, int CODEC>
static void launchByRows(
    const int M, const int N, const int K, const uint32_t *packed,
    const float *act, float *out, cudaStream_t stream) {
    if (M <= 16) launchTiled<K2, CODEC, 1>(M, N, K, packed, act, out, stream);
    else launchTiled<K2, CODEC, 2>(M, N, K, packed, act, out, stream);
}
template <int K2>
static void launchByCodec(
    const int M, const int N, const int K, const int codec,
    const uint32_t *packed, const float *act, float *out, cudaStream_t stream) {
    if (codec == kInst3) launchByRows<K2, kInst3>(M, N, K, packed, act, out, stream);
    else if (codec == kMcg) launchByRows<K2, kMcg>(M, N, K, packed, act, out, stream);
    else launchByRows<K2, kMul1>(M, N, K, packed, act, out, stream);
}
}  // namespace
extern "C" void exl3_trellis_decode_cuda_launch(
    const int M, const int N, const int K, const int k2, const int codebook,
    const int32_t *trellis, const float *x, float *out, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0
        || codebook < kInst3 || codebook > kMul1
        || trellis == nullptr || x == nullptr || out == nullptr) {
        return;
    }
    const uint32_t *packed = reinterpret_cast<const uint32_t *>(trellis);
    if (k2 == 2) launchByCodec<2>(M, N, K, codebook, packed, x, out, stream);
    else if (k2 == 3) launchByCodec<3>(M, N, K, codebook, packed, x, out, stream);
    else if (k2 == 4) launchByCodec<4>(M, N, K, codebook, packed, x, out, stream);
    else if (k2 == 5) launchByCodec<5>(M, N, K, codebook, packed, x, out, stream);
    else if (k2 == 7) launchByCodec<7>(M, N, K, codebook, packed, x, out, stream);
}
