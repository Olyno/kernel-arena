#pragma once

// SM121a m16n8k16 Flash-Decode BF16/FP16 KV tree-verify GQA kernel (D=128).
// Packs sibling GQA heads and query tokens into 16-row Tensor-Core tiles so one
// coalesced 16B cp.async KV load feeds up to 16 Q-heads simultaneously.
// Uses 2-phase merge reusing KV shared memory (17.2 KiB -> 3 CTAs/SM, 0 spills).

#include "gvt_tc_kv16_ops.cuh"

namespace gvt_tc16 {

template <typename KvT, int D, bool SPLIT_OUT, int RING_MODE>
__global__ void __launch_bounds__(128, 3)
gvt_tc_kv16_kernel(
    const int q_tokens,
    const int q_heads,
    const int kv_heads,
    const int prefix_len_arg,
    const int32_t* __restrict__ pos_d,
    const int ring_cap,
    const int window_left,
    const int gqa_blk,
    const int qt_blk,
    const int split_kv,
    const float scale_log2e,
    const float* __restrict__ q,
    const KvT* __restrict__ k_prefix,
    const KvT* __restrict__ v_prefix,
    const KvT* __restrict__ k_draft,
    const KvT* __restrict__ v_draft,
    const int32_t* __restrict__ tree_remap,
    float* __restrict__ pm,
    float* __restrict__ pl,
    float* __restrict__ po,
    float* __restrict__ out
) {
    using Ops = TcOps<KvT>;
    constexpr int kKSteps = D / 16;
    constexpr int kNTiles = D / 8;
    constexpr int kVecPerRow = D / 8;

    union SmemBuf {
        KvT kv[kWarps][kTileN][D];
        float o_half[2][kTileM][D];
    };
    __shared__ __align__(16) SmemBuf s_buf;
    __shared__ float s_m[kWarps][kTileM];
    __shared__ float s_l[kWarps][kTileM];
    __shared__ int s_pstart[kTileM];
    __shared__ int s_pos_q[kTileM];
    __shared__ uint32_t s_anc_mask[kTileM];
    __shared__ int s_slot_depth[kGvtMaxQ];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int kvh = static_cast<int>(blockIdx.y);

    const int raw_pos_in = (pos_d != nullptr) ? __ldg(pos_d) : prefix_len_arg;
    const int raw_pos = (raw_pos_in > 0) ? raw_pos_in : 0;
    const int eff_prefix = (RING_MODE > 0 && raw_pos >= ring_cap) ? (ring_cap - 1) : raw_pos;
    const int ring_lo = (RING_MODE > 0 && raw_pos >= ring_cap) ? (raw_pos - (ring_cap - 1)) : 0;

    const int gqa_ratio = q_heads / kv_heads;
    const int gqa_groups = (gqa_ratio + gqa_blk - 1) / gqa_blk;
    const int qt_base = (static_cast<int>(blockIdx.x) / gqa_groups) * qt_blk;
    const int qh_base = kvh * gqa_ratio + (static_cast<int>(blockIdx.x) % gqa_groups) * gqa_blk;

    build_tree_meta(
        tid, q_tokens, qt_base, qt_blk, eff_prefix, window_left, tree_remap,
        s_pstart, s_pos_q, s_anc_mask, s_slot_depth
    );
    __syncthreads();

    unsigned q_reg[kKSteps][4];
    const int qr0 = gid / gqa_blk;
    const int qr1 = (gid + 8) / gqa_blk;
    {
        const int qh0 = qh_base + (gid % gqa_blk);
        const int qh1 = qh_base + ((gid + 8) % gqa_blk);
        const int qt0 = qt_base + qr0;
        const int qt1 = qt_base + qr1;
        const bool v0 = (qt0 < q_tokens && qh0 < (kvh + 1) * gqa_ratio);
        const bool v1 = (qt1 < q_tokens && qh1 < (kvh + 1) * gqa_ratio);
        const float* const qp0 = q + (static_cast<size_t>(v0 ? qt0 : 0) * q_heads + (v0 ? qh0 : 0)) * D;
        const float* const qp1 = q + (static_cast<size_t>(v1 ? qt1 : 0) * q_heads + (v1 ? qh1 : 0)) * D;
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int c0 = ks * 16 + t4 * 2;
            const int c1 = c0 + 8;
            q_reg[ks][0] = v0 ? Ops::pack_f2(__ldg(qp0 + c0), __ldg(qp0 + c0 + 1)) : 0u;
            q_reg[ks][2] = v0 ? Ops::pack_f2(__ldg(qp0 + c1), __ldg(qp0 + c1 + 1)) : 0u;
            q_reg[ks][1] = v1 ? Ops::pack_f2(__ldg(qp1 + c0), __ldg(qp1 + c0 + 1)) : 0u;
            q_reg[ks][3] = v1 ? Ops::pack_f2(__ldg(qp1 + c1), __ldg(qp1 + c1 + 1)) : 0u;
        }
    }

    int min_pstart = eff_prefix;
    for (int i = 0; i < qt_blk; ++i) {
        if ((qt_base + i) < q_tokens && s_pstart[i] < min_pstart) min_pstart = s_pstart[i];
    }

    const int p_span = eff_prefix - min_pstart;
    const int p_beg = min_pstart + (SPLIT_OUT ? ((static_cast<int>(blockIdx.z) * p_span) / split_kv) : 0);
    const int p_end = SPLIT_OUT ? (min_pstart + (((static_cast<int>(blockIdx.z) + 1) * p_span) / split_kv)) : eff_prefix;
    const size_t kv_stride = static_cast<size_t>(kv_heads) * D;
    const size_t kvh_off = static_cast<size_t>(kvh) * D;
    const int br0 = lane & 7;
    const int br1 = br0 + 8;
    const int bc = (lane >> 3) & 1;
    const int vr_ld = lane & 15;

    float o_acc[kNTiles][4] = {};
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    auto run_tile = [&](const bool is_draft, const int base_tok, const int limit_tok) {
        const int valid_k = ((limit_tok - base_tok) < kTileN) ? (limit_tok - base_tok) : kTileN;
        const KvT* const k_src_base = is_draft ? k_draft : k_prefix;
        const KvT* const v_src_base = is_draft ? v_draft : v_prefix;
        int tile_ring_base = 0;
        if constexpr (RING_MODE == 2) {
            if (!is_draft) {
                tile_ring_base = static_cast<int>(static_cast<uint32_t>(ring_lo + base_tok) % static_cast<uint32_t>(ring_cap));
            }
        }
        auto map_row = [&](const int kr) -> int {
            if (is_draft || RING_MODE == 0) return base_tok + kr;
            if constexpr (RING_MODE == 1) return (ring_lo + base_tok + kr) & (ring_cap - 1);
            const int s = tile_ring_base + kr;
            return (s >= ring_cap) ? (s - ring_cap) : s;
        };

#pragma unroll
        for (int idx = lane; idx < kTileN * kVecPerRow; idx += 32) {
            const int kr = idx / kVecPerRow;
            const int kc = (idx % kVecPerRow) * 8;
            const bool ok = (kr < valid_k);
            const int slot = ok ? map_row(kr) : 0;
            cp_kv16(&s_buf.kv[wid][kr][swz128b(kr, kc)], k_src_base + static_cast<size_t>(slot) * kv_stride + kvh_off + kc, ok);
        }
        gvt_cp_commit();
        gvt_cp_wait<0>();
        __syncwarp();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            unsigned bk0, bk1, bk2, bk3;
            ldmatrix_x2(&s_buf.kv[wid][br0][swz128b(br0, ks * 16 + bc * 8)], bk0, bk1);
            ldmatrix_x2(&s_buf.kv[wid][br1][swz128b(br1, ks * 16 + bc * 8)], bk2, bk3);
            Ops::mma(s00, s01, s02, s03, q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], bk0, bk1);
            Ops::mma(s10, s11, s12, s13, q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], bk2, bk3);
        }

        s00 *= scale_log2e; s01 *= scale_log2e; s02 *= scale_log2e; s03 *= scale_log2e;
        s10 *= scale_log2e; s11 *= scale_log2e; s12 *= scale_log2e; s13 *= scale_log2e;

        const int ps0 = s_pstart[qr0];
        const int ps1 = s_pstart[qr1];
        if (is_draft || valid_k < kTileN || base_tok < ps0 || base_tok < ps1) {
            const uint32_t am0 = s_anc_mask[qr0];
            const uint32_t am1 = s_anc_mask[qr1];
            const int pq0 = s_pos_q[qr0];
            const int pq1 = s_pos_q[qr1];
            auto is_masked = [&](const int col, const bool top) -> bool {
                if (col >= valid_k) return true;
                const int tok = base_tok + col;
                if (!is_draft) return tok < (top ? ps0 : ps1);
                if (((top ? am0 : am1) & (1u << tok)) == 0u) return true;
                return window_left >= 0 && (eff_prefix + s_slot_depth[tok]) < ((top ? pq0 : pq1) - window_left);
            };
            const int n0 = t4 * 2;
            if (is_masked(n0, true)) s00 = -1e30f;
            if (is_masked(n0 + 1, true)) s01 = -1e30f;
            if (is_masked(n0 + 8, true)) s10 = -1e30f;
            if (is_masked(n0 + 9, true)) s11 = -1e30f;
            if (is_masked(n0, false)) s02 = -1e30f;
            if (is_masked(n0 + 1, false)) s03 = -1e30f;
            if (is_masked(n0 + 8, false)) s12 = -1e30f;
            if (is_masked(n0 + 9, false)) s13 = -1e30f;
        }

        __syncwarp();
#pragma unroll
        for (int idx = lane; idx < kTileN * kVecPerRow; idx += 32) {
            const int vr = idx / kVecPerRow;
            const int vc = (idx % kVecPerRow) * 8;
            const bool ok = (vr < valid_k);
            const int slot = ok ? map_row(vr) : 0;
            cp_kv16(&s_buf.kv[wid][vr][swz128b(vr, vc)], v_src_base + static_cast<size_t>(slot) * kv_stride + kvh_off + vc, ok);
        }
        gvt_cp_commit();

        const float rmax0 = reduce4_max(fmaxf(fmaxf(s00, s01), fmaxf(s10, s11)));
        const float rmax1 = reduce4_max(fmaxf(fmaxf(s02, s03), fmaxf(s12, s13)));
        const float mn0 = fmaxf(m0, rmax0);
        const float mn1 = fmaxf(m1, rmax1);
        const float al0 = (l0 > 0.0f) ? fast_exp2(m0 - mn0) : 0.0f;
        const float al1 = (l1 > 0.0f) ? fast_exp2(m1 - mn1) : 0.0f;
        const float p00 = (s00 > -1e29f) ? fast_exp2(s00 - mn0) : 0.0f;
        const float p01 = (s01 > -1e29f) ? fast_exp2(s01 - mn0) : 0.0f;
        const float p10 = (s10 > -1e29f) ? fast_exp2(s10 - mn0) : 0.0f;
        const float p11 = (s11 > -1e29f) ? fast_exp2(s11 - mn0) : 0.0f;
        const float p02 = (s02 > -1e29f) ? fast_exp2(s02 - mn1) : 0.0f;
        const float p03 = (s03 > -1e29f) ? fast_exp2(s03 - mn1) : 0.0f;
        const float p12 = (s12 > -1e29f) ? fast_exp2(s12 - mn1) : 0.0f;
        const float p13 = (s13 > -1e29f) ? fast_exp2(s13 - mn1) : 0.0f;
        l0 = fmaf(l0, al0, reduce4_sum((p00 + p01) + (p10 + p11)));
        l1 = fmaf(l1, al1, reduce4_sum((p02 + p03) + (p12 + p13)));
        m0 = mn0;
        m1 = mn1;

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
        }
        const unsigned pa0 = Ops::pack_f2(p00, p01);
        const unsigned pa1 = Ops::pack_f2(p02, p03);
        const unsigned pa2 = Ops::pack_f2(p10, p11);
        const unsigned pa3 = Ops::pack_f2(p12, p13);
        gvt_cp_wait<0>();
        __syncwarp();

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            unsigned bv0, bv1;
            ldmatrix_x2_t(&s_buf.kv[wid][vr_ld][swz128b(vr_ld, nt * 8)], bv0, bv1);
            Ops::mma(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3], pa0, pa1, pa2, pa3, bv0, bv1);
        }
        __syncwarp();
    };

    for (int base_k = p_beg + wid * kTileN; base_k < p_end; base_k += kWarps * kTileN) {
        run_tile(false, base_k, p_end);
    }
    if (!SPLIT_OUT || blockIdx.z == 0) {
        for (int base_d = wid * kTileN; base_d < q_tokens; base_d += kWarps * kTileN) {
            run_tile(true, base_d, q_tokens);
        }
    }

    if (t4 == 0) {
        s_m[wid][gid] = m0;
        s_m[wid][gid + 8] = m1;
        s_l[wid][gid] = l0;
        s_l[wid][gid + 8] = l1;
    }
    __syncthreads();

    float ma_r[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float la_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 ov_r[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int row = wid + ri * kWarps;
        ov_r[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w][row] > 0.0f) ma_r[ri] = fmaxf(ma_r[ri], s_m[w][row]);
        }
    }

    for (int phase = 0; phase < 2; ++phase) {
        if (wid >= phase * 2 && wid < phase * 2 + 2) {
            const int slot_w = wid - phase * 2;
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int c0 = nt * 8 + t4 * 2;
                s_buf.o_half[slot_w][gid][c0] = o_acc[nt][0];
                s_buf.o_half[slot_w][gid][c0 + 1] = o_acc[nt][1];
                s_buf.o_half[slot_w][gid + 8][c0] = o_acc[nt][2];
                s_buf.o_half[slot_w][gid + 8][c0 + 1] = o_acc[nt][3];
            }
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int row = wid + ri * kWarps;
#pragma unroll
            for (int sw = 0; sw < 2; ++sw) {
                const int w = phase * 2 + sw;
                const float lw = s_l[w][row];
                if (lw <= 0.0f) continue;
                const float fac = fast_exp2(s_m[w][row] - ma_r[ri]);
                la_r[ri] = fmaf(lw, fac, la_r[ri]);
                const float4 av = reinterpret_cast<const float4*>(&s_buf.o_half[sw][row][lane * 4])[0];
                ov_r[ri].x = fmaf(fac, av.x, ov_r[ri].x);
                ov_r[ri].y = fmaf(fac, av.y, ov_r[ri].y);
                ov_r[ri].z = fmaf(fac, av.z, ov_r[ri].z);
                ov_r[ri].w = fmaf(fac, av.w, ov_r[ri].w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int row = wid + ri * kWarps;
        const int qt = qt_base + (row / gqa_blk);
        const int qh = qh_base + (row % gqa_blk);
        if (qt >= q_tokens || qh >= (kvh + 1) * gqa_ratio) continue;
        const size_t slot = static_cast<size_t>(qt) * q_heads + qh;
        if constexpr (SPLIT_OUT) {
            const size_t ps = static_cast<size_t>(blockIdx.z) * q_tokens * q_heads + slot;
            if (lane == 0) {
                pm[ps] = ma_r[ri];
                pl[ps] = la_r[ri];
            }
            reinterpret_cast<float4*>(po + ps * D)[lane] = ov_r[ri];
        } else {
            const float inv = (la_r[ri] > 0.0f) ? (1.0f / la_r[ri]) : 0.0f;
            reinterpret_cast<float4*>(out + slot * D)[lane] = make_float4(
                ov_r[ri].x * inv, ov_r[ri].y * inv, ov_r[ri].z * inv, ov_r[ri].w * inv
            );
        }
    }
}

}  // namespace gvt_tc16
