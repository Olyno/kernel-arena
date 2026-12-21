/* Single-pass bounded-heap CPU challenger for the fused temperature + Top-K sampler.
 *
 * Replaces the oracle's K full-row argmax passes and per-vocabulary byte array
 * with one scan per row feeding a fixed, stack-only min-heap of at most 64
 * entries (root = worst currently selected token under "higher logit wins,
 * smaller token ID breaks ties"). Scratch is O(K) and heap-allocation-free.
 *
 * Bit-for-bit parity with the C99 oracle is preserved by reproducing, in the
 * exact same order and with the same operations:
 *   - the "K >= 64 saturates to 64" clamp,
 *   - the -1e30f argmax floor (a token at or below the floor, and NaN, can
 *     never be selected, mirroring the oracle's strict "> floor" scan),
 *   - the (id 0, floor value) default entries the oracle emits whenever a row
 *     holds fewer selectable tokens than K,
 *   - the selection order (logit descending, token ID ascending on ties),
 *   - temperature scaling, expf(top_vals[k] - top_vals[0]) and the softmax
 *     accumulation, performed element-by-element in selection order.
 * Identical (id, raw logit) sequences feed identical arithmetic, so the
 * emitted winner ID and probability float bits are identical.
 */

#include <math.h>
#include <stddef.h>

#define FS_K_MAX 64
#define FS_ARGMAX_FLOOR (-1e30f)

/* Non-zero when (av, aid) outranks (bv, bid): higher raw logit first, smaller token ID breaks ties. */
static int fs_outranks(float av, int aid, float bv, int bid)
{
    return (av > bv) || (av == bv && aid < bid);
}

/* Restore the min-heap invariant (root = worst entry) after the entry at index i changed. */
static void fs_heap_up(float* hv, int* hi, int i)
{
    const float v = hv[i];
    const int id = hi[i];
    while (i > 0) {
        const int p = (i - 1) >> 1;
        if (!fs_outranks(hv[p], hi[p], v, id)) break;
        hv[i] = hv[p];
        hi[i] = hi[p];
        i = p;
    }
    hv[i] = v;
    hi[i] = id;
}

/* Restore the min-heap invariant after the root was replaced or shrank the heap. */
static void fs_heap_down(float* hv, int* hi, int size, int i)
{
    const float v = hv[i];
    const int id = hi[i];
    for (;;) {
        int c = 2 * i + 1;
        if (c >= size) break;
        if (c + 1 < size && fs_outranks(hv[c], hi[c], hv[c + 1], hi[c + 1])) c = c + 1;
        if (!fs_outranks(v, id, hv[c], hi[c])) break;
        hv[i] = hv[c];
        hi[i] = hi[c];
        i = c;
    }
    hv[i] = v;
    hi[i] = id;
}

void fused_sampler_run(
    int rows,
    int vocab,
    int top_k,
    float temp,
    const float* logits,
    float* out
) {
    if (rows <= 0 || vocab <= 0) return;

    /* Oracle clamp: any K at or above 64 saturates at 64. */
    const int k_cap = (top_k < FS_K_MAX) ? top_k : FS_K_MAX;
    if (k_cap <= 0) return;

    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    float heap_v[FS_K_MAX];
    int heap_i[FS_K_MAX];
    int sel_i[FS_K_MAX];
    float top_vals[FS_K_MAX];

    for (int r = 0; r < rows; ++r) {
        const float* row = logits + (size_t)r * (size_t)vocab;

        /* Pass: single scan, bounded top-k under (logit desc, id asc). */
        int size = 0;
        for (int v = 0; v < vocab; ++v) {
            const float lv = row[v];
            /* Mirror the oracle argmax floor: values at/below -1e30f, and NaN,
               never beat its scan seed, so they are never selectable. */
            if (!(lv > FS_ARGMAX_FLOOR)) continue;
            if (size < k_cap) {
                heap_v[size] = lv;
                heap_i[size] = v;
                fs_heap_up(heap_v, heap_i, size);
                ++size;
            } else if (fs_outranks(lv, v, heap_v[0], heap_i[0])) {
                heap_v[0] = lv;
                heap_i[0] = v;
                fs_heap_down(heap_v, heap_i, size, 0);
            }
        }

        /* Heap-sort, popping the worst entry into the tail: slots end up in the
           oracle's exact selection order (logit descending, smallest ID first
           on equal logits). */
        for (int slot = size - 1; slot >= 0; --slot) {
            sel_i[slot] = heap_i[0];
            top_vals[slot] = heap_v[0] * inv_temp;
            /* The heap currently holds slot+1 entries (indices 0..slot); after
               popping the root, fold the last entry in before sifting. */
            if (slot > 0) {
                heap_v[0] = heap_v[slot];
                heap_i[0] = heap_i[slot];
                fs_heap_down(heap_v, heap_i, slot, 0);
            }
        }

        /* Slots the oracle fills with its empty-argmax default: token 0 at the floor. */
        for (int k = size; k < k_cap; ++k) {
            sel_i[k] = 0;
            top_vals[k] = FS_ARGMAX_FLOOR * inv_temp;
        }

        /* Softmax tail, byte-identical to the oracle: same array, same in-place
           exp, same accumulation order over selection order. */
        const float m = top_vals[0];
        float sum_e = 0.0f;
        for (int k = 0; k < k_cap; ++k) {
            top_vals[k] = expf(top_vals[k] - m);
            sum_e += top_vals[k];
        }
        out[r * 2 + 0] = (float)sel_i[0];
        out[r * 2 + 1] = top_vals[0] / sum_e;
    }
}
