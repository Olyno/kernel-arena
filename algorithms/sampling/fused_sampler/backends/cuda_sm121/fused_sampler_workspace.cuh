/* Caller-owned, stream-isolated workspace contract for the fused sampler.

   The split-radix single-pass kernel needs per-launch scratch: the per-(row, split)
   candidate lists, the per-split maxima, and the completion counters. All of it lives
   in one caller-owned buffer instead of shared __device__ globals, so two launches on
   two CUDA streams never alias a counter list and never serialize on a shared row.

   Sub-region layout, every region start 256-byte aligned:

     [0, off_maxv)            cand_val     rows * kSplits * kMaxK  float
     [off_maxv, off_maxid)    split_max_v  rows * kSplits          float
     [off_maxid, off_done)    split_max_id rows * kSplits          int
     [off_done, reserved)     row_done     rows                    int

   Reserved is the total rounded up to 256; used ends right after the counters.
   `row_done` must be zero when a workspace is first used; the kernel's completion
   protocol self-resets each counter to zero, so the same buffer serves every later
   launch of any geometry no larger than the one it was sized for, graph replays
   included, without a re-zeroing pass.

   A workspace belongs to exactly one stream while a launch on it is in flight:
   concurrent launches must not share a pointer. Shapes routed to the radix
   fallback need no scratch at all (zero bytes, a null pointer is accepted).
*/
#ifndef FUSED_SAMPLER_WORKSPACE_CUH
#define FUSED_SAMPLER_WORKSPACE_CUH

#include <stddef.h>
#include <cstdint>

namespace fs {

static constexpr int kMaxRows = 64;
static constexpr int kSplits = 24;
static constexpr int kMaxK = 64;
static constexpr unsigned kWsAlign = 256u;

/* The fused single-pass kernel serves these shapes; everything else uses the
   radix fallback, which needs no workspace. The launcher and the sizing entry
   point consult the same predicate, so requirement and launch never diverge. */
__host__ __device__ inline bool fs_single_path(int rows, int vocab) {
    return rows >= 1 && rows <= kMaxRows && (vocab & 3) == 0 &&
           vocab >= 256 && vocab <= 196608;
}

__host__ __device__ inline size_t fs_align256(size_t v) {
    return (v + (size_t)(kWsAlign - 1u)) & ~(size_t)(kWsAlign - 1u);
}

__host__ __device__ inline size_t fs_ws_cand_bytes(int rows) {
    return (size_t)rows * kSplits * kMaxK * sizeof(float);
}

__host__ __device__ inline size_t fs_ws_off_maxv(int rows) {
    return fs_align256(fs_ws_cand_bytes(rows));
}

__host__ __device__ inline size_t fs_ws_off_maxid(int rows) {
    return fs_ws_off_maxv(rows) + fs_align256((size_t)rows * kSplits * sizeof(float));
}

__host__ __device__ inline size_t fs_ws_off_done(int rows) {
    return fs_ws_off_maxid(rows) + fs_align256((size_t)rows * kSplits * sizeof(int));
}

/* Bytes the launch actually touches: candidate slots, both split-max arrays and
   the row counters, without the inter-region padding. */
__host__ __device__ inline size_t fs_ws_used(int rows) {
    return fs_ws_off_done(rows) + (size_t)rows * sizeof(int);
}

/* Bytes a caller must own for the shape: zero when the shape uses the radix
   fallback. Sized by geometry alone, so it is available before any launch or
   graph capture. */
__host__ __device__ inline unsigned long long fs_ws_bytes(int rows, int vocab) {
    if (!fs_single_path(rows, vocab)) return 0ull;
    return (unsigned long long)fs_align256(fs_ws_used(rows));
}

struct FsWsView {
    float* cand_val;
    float* split_max_v;
    int* split_max_id;
    int* row_done;
};

/* Unpacks the sub-regions of a 256-byte-aligned base pointer. Indexing is
   identical to the geometry layout above on both host and device. */
__host__ __device__ inline FsWsView fs_ws_view(char* base, int rows) {
    FsWsView v;
    v.cand_val = reinterpret_cast<float*>(base);
    v.split_max_v = reinterpret_cast<float*>(base + fs_ws_off_maxv(rows));
    v.split_max_id = reinterpret_cast<int*>(base + fs_ws_off_maxid(rows));
    v.row_done = reinterpret_cast<int*>(base + fs_ws_off_done(rows));
    return v;
}

}  // namespace fs

#endif  // FUSED_SAMPLER_WORKSPACE_CUH
