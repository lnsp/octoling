#pragma STDC FP_CONTRACT OFF

// =============================================================================
// shaders/safe/inkling_safe.metal
// Strictly FP32, No-FMA Control Plane Shaders for Inkling 2 Mini on M5 Max
//
// Compilation Contract (docs/env_capabilities.md):
//   - Compiled at runtime via MTL4Compiler (MTLLanguageVersion4_1 / 4_0)
//   - MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise + SAFE_MATH_BUILD=1
//   - #pragma STDC FP_CONTRACT OFF enforced at top of translation unit
//   - Zero-ULP deterministic reductions (fixed tree order, lowest-ID tie-break)
//
// Kernel Entry Points & Recommended / Required Threadgroup Sizes:
//   (No matmul2d / CooperativeTensor in this file -> requiredTG = {0,0,0};
//    recommended dispatch TG sizes documented per kernel below)
//
//   1. inkling_embed_lookup_norm / embed_and_norm
//        Grid: {M, 1, 1}          TG: {256, 1, 1}
//   2. inkling_attn_res_1in / attnres_mix_1in
//        Grid: {M, 1, 1}          TG: {256, 1, 1}
//   3. inkling_attn_res_3in / attnres_mix_3in
//        Grid: {M, 1, 1}          TG: {256, 1, 1}
//   4. inkling_pass_gate_3in / inkling_pass_gate_mlp / pass_gate_controller
//        Grid: {M * 3, 1, 1} (3in) or {M, 1, 1} (mlp)   TG: {256, 1, 1}
//   5. inkling_sconv_attn / inkling_sconv_mlp / sconv_k4_static_48tg
//        Grid: {48, M_or_B, 1}    TG: {128, 1, 1} (48 active ch/TG)
//   6. inkling_sconv_kv_static_vnorm
//        Grid: {16..48, M_or_B, 1} TG: {128, 1, 1} (1 thread / head_dim)
//   7. inkling_sconv_kv_dynamic_vnorm / sconv_k4_dynamic_kv
//        Grid: {16..48, M_or_B, 1} TG: {128, 1, 1} (4 SGs = 4 lags, 128 ch)
//   8. inkling_relpos_clip_sink / qkv_prep_valuenorm_kv_store
//        Grid: {M, 24, 1} (relpos) or {40, M, 1} (40-TG qkv_prep)  TG: {128,1,1}
//   9. inkling_router_top8 / inkling_moe_build_plan / router_top8_and_indirect_plan
//        Grid: {M, 1, 1} + {1, 1, 1} (split) or {1, 1, 1} (fused)  TG: {128..256, 1, 1}
//  10. inkling_residual_add_commit_attn / inkling_residual_add_commit_mlp / residual_commit_and_tap
//        Grid: {M, 1, 1}          TG: {256, 1, 1}
//  11. inkling_final_norm_tap / final_norm_softcap_mask_sample
//        Grid: {B_log, 1, 1}      TG: {256, 1, 1}
//
// AttnRes Block Slot Convention inside args.va_attn_res_blocks ([max_blocks, M, 2304] FP32):
//   Slot 0: embed block       (committed at L0 post-attn)
//   Slot 1: prelude_hidden    (committed at L6 post-attn)
//   Slot 2: L11 block         (committed at L12 post-attn)
//   Slot 3: L17 block         (committed at L18 post-attn)
//   Slot 4: L23 final mirror  (fallback for FinalNormAndTap)
//   Slot 7: FP32 pre-gate tmp (Local Core P2/P3 AttnRes staging)
// Dedicated args.va_prev_pass_blocks ([2, M, 2304] FP32):
//   Slot 0: prior-pass L11 block, Slot 1: prior-pass L17 output
// Dedicated prelude_hidden (buffer(3) on inkling_residual_add_commit_mlp): [M, 2304] FP32
//
// SConv(k=4) Per-Sequence State Layout inside kv_meta.va_sconv_states:
//   Stride per seq:   1,916,928 B = 958,464 BF16 (117 * 16 KiB)
//   Stride per visit:    39,936 B =  19,968 BF16 (v in 0..47)
//   Within visit v (channel-major [C][3], idx 0=t-3 oldest, 2=t-1 newest):
//     conv_idx=0 (k_sconv):    offset     0, [1024][3] BF16 ( 3,072 elems)
//     conv_idx=1 (v_sconv):    offset  3072, [1024][3] BF16 ( 3,072 elems)
//     conv_idx=2 (attn_sconv): offset  6144, [2304][3] BF16 ( 6,912 elems)
//     conv_idx=3 (mlp_sconv):  offset 13056, [2304][3] BF16 ( 6,912 elems)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include "octoling/ink5_gpu_defs.h"
#include "common/ink5_math.metal"
#include "common/ink5_pass_gate_ptrs.metal"

using namespace metal;

// -----------------------------------------------------------------------------
// Internal Constants & Helpers (Strictly FP32, No-FMA)
// -----------------------------------------------------------------------------

constant static constexpr float INK5_INV_SQRT_D_MODEL = 1.0f / 48.0f;            // 1 / sqrt(2304) exact
constant static constexpr float INK5_INV_SQRT_5       = 0.44721359549995793f;    // 1 / sqrt(4 + 1) static SConv
constant static constexpr float INK5_INV_3            = 0.33333333333333331f;    // 1 / sqrt(2*4 + 1) dynamic SConv

constant static constexpr uint32_t INK5_SCONV_VISIT_BF16_STRIDE = 19968u;        // 6656 * 3
constant static constexpr uint32_t INK5_SCONV_SEQ_BF16_STRIDE   = 958464u;       // 48 * 19968
constant static constexpr uint32_t INK5_SCONV_OFF_K             = 0u;
constant static constexpr uint32_t INK5_SCONV_OFF_V             = 3072u;
constant static constexpr uint32_t INK5_SCONV_OFF_ATTN          = 6144u;
constant static constexpr uint32_t INK5_SCONV_OFF_MLP           = 13056u;

// Optional sub-stage flag bit in Ink5VisitArgs::flags for post-MLP SConv / Residual
constant static constexpr uint32_t INK5_ARGS_FLAG_SUBSTAGE_MLP  = (1u << 16);
// Local Exp #58/#59 flag bit: 36-core M==1 Post-Attn/Post-MLP & PassGateNorm reduction via dead Zone 3 (va_q_buf + 32 KiB)
constant static constexpr uint32_t INK5_ARGS_FLAG_MC_RESIDUAL       = (1u << 13);
// Local Exp #63 flag bit: fuse M >= 2 parallel SConvAttn directly into ResidualAddCommitAttn (0 ULP, -48 disp/bar)
constant static constexpr uint32_t INK5_ARGS_FLAG_FUSE_PAR_SCONV_ATTN = (1u << 14);
// Local Exp #72 flag bits: race-free fused M > 16 SConvMlp via dead off_router_logits (0 ULP, -23 disp/bar)
constant static constexpr uint32_t INK5_ARGS_FLAG_FUSE_PAR_SCONV_MLP    = (1u << 17);
constant static constexpr uint32_t INK5_ARGS_FLAG_COMMIT_PREV_SCONV_MLP = (1u << 18);

inline device float* ink5_mc_part1_ptr(constant Ink5VisitArgs& args) {
    return reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(args.va_q_buf) + 32768ull);
}
inline device float* ink5_mc_part2_ptr(constant Ink5VisitArgs& args) {
    return reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(args.va_q_buf) + 37888ull);
}
inline device float* ink5_mc_pg_sq_ptr(constant Ink5VisitArgs& args) {
    return reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(args.va_q_buf) + 39936ull);
}

// Strictly FP32, no-FMA 4-wide dot product (deterministic tree reduction under FP_CONTRACT OFF)
inline float ink5_dot4_nofma(float4 a, float4 b) {
    return ((a.x * b.x) + (a.y * b.y)) + ((a.z * b.z) + (a.w * b.w));
}

// Completed AttnRes block count visible BEFORE attention at physical layer `phys` (0..23):
//   L0 -> 0 (skip), L1..L6 -> 1, L7..L12 -> 2, L13..L18 -> 3, L19..L23 -> 4
inline uint32_t ink5_pre_attn_num_blocks(uint32_t phys_layer) {
    if (phys_layer == 0u) return 0u;
    return ((phys_layer - 1u) / INK5_ATTNRES_BLOCK_LAYERS) + 1u;
}

// Completed AttnRes block count visible BEFORE MLP at physical layer `phys` (0..23):
//   L0..L5 -> 1, L6..L11 -> 2, L12..L17 -> 3, L18..L23 -> 4
inline uint32_t ink5_pre_mlp_num_blocks(uint32_t phys_layer) {
    return (phys_layer / INK5_ATTNRES_BLOCK_LAYERS) + 1u;
}

// Pointer to per-(seq, visit, conv_idx) BF16 SConv history state [C][3],
// honoring dynamic kv_meta->sconv_seq_stride_bytes and guarding varloop N > 3 visits.
inline device bfloat* ink5_sconv_state_ptr(
    device const KvPageMeta* kv_meta,
    uint32_t seq_id,
    uint32_t visit_idx,
    uint32_t conv_idx)
{
    if (kv_meta == nullptr || kv_meta->va_sconv_states == nullptr) return nullptr;
    const uint64_t seq_stride_bf16 = (kv_meta->sconv_seq_stride_bytes > 0u)
        ? (uint64_t(kv_meta->sconv_seq_stride_bytes) >> 1)
        : uint64_t(INK5_SCONV_SEQ_BF16_STRIDE);
    if ((uint64_t(visit_idx) + 1u) * uint64_t(INK5_SCONV_VISIT_BF16_STRIDE) > seq_stride_bf16) {
        return nullptr;
    }

    uint32_t sub_off = 0u;
    if      (conv_idx == 0u) sub_off = INK5_SCONV_OFF_K;
    else if (conv_idx == 1u) sub_off = INK5_SCONV_OFF_V;
    else if (conv_idx == 2u) sub_off = INK5_SCONV_OFF_ATTN;
    else                     sub_off = INK5_SCONV_OFF_MLP;

    device bfloat* states_base = ink5_as_ptr<bfloat>(kv_meta->va_sconv_states);
    uint64_t offset = uint64_t(seq_id) * seq_stride_bf16
                    + uint64_t(visit_idx) * uint64_t(INK5_SCONV_VISIT_BF16_STRIDE)
                    + uint64_t(sub_off);
    return states_base + offset;
}

// Round positive FP32 scale UP to nearest representable FP16 so max(|x|/scale) <= limit strictly
inline half ink5_fp16_scale_round_up(float req_scale) {
    float clamped = max(req_scale, 1e-7f);
    half h = half(clamped);
    ushort bits = as_type<ushort>(h);
    if (float(h) < req_scale && bits < 0x7BFFu) {
        h = as_type<half>(ushort(bits + 1u));
    }
    return h;
}

// Resolve contiguous token span [tok_start, tok_end) owned by this TG's `tgid_y`
// Works race-free for BOTH grid.y == M (decode & prefill) AND grid.y == num_seqs!
inline bool ink5_resolve_seq_token_span(
    device const uint32_t* token_seq_ids,
    uint32_t M,
    uint32_t num_seqs,
    uint32_t tgid_y,
    uint32_t grid_y,
    thread uint32_t& out_seq_id,
    thread uint32_t& out_tok_start,
    thread uint32_t& out_tok_end)
{
    if (M == 0u) return false;

    if (grid_y == M) {
        if (tgid_y >= M) return false;
        uint32_t seq = (token_seq_ids != nullptr) ? token_seq_ids[tgid_y] : 0u;
        // Only the FIRST token of a contiguous sequence run executes the causal scan
        if (tgid_y > 0u) {
            uint32_t prev_seq = (token_seq_ids != nullptr) ? token_seq_ids[tgid_y - 1u] : 0u;
            if (prev_seq == seq) {
                return false;
            }
        }
        uint32_t end = tgid_y + 1u;
        if (token_seq_ids != nullptr) {
            while (end < M && token_seq_ids[end] == seq) {
                ++end;
            }
        } else {
            end = M;
        }
        out_seq_id    = seq;
        out_tok_start = tgid_y;
        out_tok_end   = end;
        return true;
    }

    // grid_y == num_seqs: find the tgid_y-th sequence run
    if (tgid_y >= num_seqs) return false;
    if (token_seq_ids == nullptr) {
        if (tgid_y != 0u) return false;
        out_seq_id    = 0u;
        out_tok_start = 0u;
        out_tok_end   = M;
        return true;
    }
    uint32_t run_idx = 0u;
    uint32_t pos = 0u;
    while (pos < M) {
        uint32_t seq = token_seq_ids[pos];
        uint32_t end = pos + 1u;
        while (end < M && token_seq_ids[end] == seq) {
            ++end;
        }
        if (run_idx == tgid_y) {
            out_seq_id    = seq;
            out_tok_start = pos;
            out_tok_end   = end;
            return true;
        }
        ++run_idx;
        pos = end;
    }
    return false;
}

// Helper: store 128-dim K or V head into SWA ring or Global paged KV cache (T1 or BF16),
// with optional direct-SLC linear half staging (linear_dst != nullptr) and ring-skip for
// non-trailing SWA tokens (write_ring == false -> zero ring WAW race when M > swa_window!).
// Called by 128 threads (d = tid in 0..127), 4 simdgroups, smem_red[4]
inline void ink5_store_kv_head_128t(
    float val_d,
    bool is_k,
    uint32_t h_kv,
    uint32_t pos,
    uint32_t seq_id,
    constant LayerDescriptor& desc,
    device const KvPageMeta* kv_meta,
    threadgroup float* smem_red,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    bool write_ring = true,
    device half* linear_dst = nullptr)
{
    if (kv_meta == nullptr) return;

    const bool is_global = (desc.is_global != 0u);
    const bool is_t1     = (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V);
    const uint32_t d     = uint32_t(tid);

    if (is_global) {
        device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
        if (page_tables == nullptr) return;
        const uint32_t page_tokens = max(kv_meta->page_tokens, 1u);
        const uint32_t logical_pg  = pos / page_tokens;
        if (logical_pg >= kv_meta->max_pages_per_seq) return;
        const uint32_t slot        = pos % page_tokens;
        const uint32_t g_idx       = uint32_t(desc.kv_cache_idx);
        const uint64_t pt_idx      = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(g_idx))
                                   * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
        const int32_t phys_pg      = page_tables[pt_idx];
        if (phys_pg < 0) return;

        const uint64_t tok_head_in_pg = uint64_t(slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);

        if (is_t1) {
            float amax = ink5_tg_max_f32(fabs(val_d), smem_red, sg_id, lane_id, 4u);
            if (is_k) {
                // T1 K-FP8 E4M3FN: round FP16 scale UP so |k|/scale <= 448.0 strictly (zero 0x7F NaN!)
                half h_scale = ink5_fp16_scale_round_up(amax / 448.0f);
                float inv_s  = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                uchar qk     = float_to_e4m3fn_clamped(val_d * inv_s);

                device uchar* k_pool = ink5_as_ptr<uchar>(kv_meta->va_global_k_pool);
                device half*  k_scl  = ink5_as_ptr<half>(kv_meta->va_global_k_scales);
                if (k_pool != nullptr) {
                    uint64_t byte_off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                                      + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d);
                    k_pool[byte_off] = qk;
                }
                if (d == 0u && k_scl != nullptr) {
                    uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1)
                                     + tok_head_in_pg;
                    k_scl[scl_off] = h_scale;
                }
            } else {
                // T1 V-INT8 symmetric [-127, 127]
                half h_scale = ink5_fp16_scale_round_up(amax / 127.0f);
                float inv_s  = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                int8_t qv    = ink5_quant_int8_sym(val_d, inv_s);

                device int8_t* v_pool = ink5_as_ptr<int8_t>(kv_meta->va_global_v_pool);
                device half*   v_scl  = ink5_as_ptr<half>(kv_meta->va_global_v_scales);
                if (v_pool != nullptr) {
                    uint64_t byte_off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                                      + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d);
                    v_pool[byte_off] = qv;
                }
                if (d == 0u && v_scl != nullptr) {
                    uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1)
                                     + tok_head_in_pg;
                    v_scl[scl_off] = h_scale;
                }
            }
        } else {
            // BF16 Reference Global KV (128 KiB/page)
            device bfloat* pool = is_k ? ink5_as_ptr<bfloat>(kv_meta->va_global_k_pool)
                                       : ink5_as_ptr<bfloat>(kv_meta->va_global_v_pool);
            if (pool != nullptr) {
                uint64_t stride_elems = uint64_t(is_k ? kv_meta->page_stride_k_bytes : kv_meta->page_stride_v_bytes) >> 1;
                uint64_t elem_off     = uint64_t(phys_pg) * stride_elems
                                      + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d);
                pool[elem_off] = bfloat(val_d);
            }
        }
    } else {
        // Pinned SWA Ring: [max_seqs][40][swa_window][8][128]
        const uint32_t swa_w     = max(kv_meta->swa_window, 1u);
        const uint32_t ring_slot = pos % swa_w;
        const uint32_t swa_idx   = uint32_t(desc.kv_cache_idx);
        const uint64_t tok_head  = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(swa_idx))
                                  * uint64_t(swa_w) + uint64_t(ring_slot))
                                  * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);

        if (is_t1) {
            float amax = ink5_tg_max_f32(fabs(val_d), smem_red, sg_id, lane_id, 4u);
            if (is_k) {
                half h_scale = ink5_fp16_scale_round_up(amax / 448.0f);
                float inv_s  = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                uchar qk     = float_to_e4m3fn_clamped(val_d * inv_s);

                device uchar* k_ring = ink5_as_ptr<uchar>(kv_meta->va_swa_k_rings);
                device half*  k_scl  = ink5_as_ptr<half>(kv_meta->va_swa_k_scales);
                if (write_ring) {
                    if (k_ring != nullptr) k_ring[tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d)] = qk;
                    if (d == 0u && k_scl != nullptr) k_scl[tok_head] = h_scale;
                }
                if (linear_dst != nullptr) {
                    const float sk = (k_scl != nullptr) ? float(h_scale) : 1.0f;
                    linear_dst[d] = half(ink5_e4m3_to_float_2m8(qk) * (sk * 256.0f));
                }
            } else {
                half h_scale = ink5_fp16_scale_round_up(amax / 127.0f);
                float inv_s  = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                int8_t qv    = ink5_quant_int8_sym(val_d, inv_s);

                device int8_t* v_ring = ink5_as_ptr<int8_t>(kv_meta->va_swa_v_rings);
                device half*   v_scl  = ink5_as_ptr<half>(kv_meta->va_swa_v_scales);
                if (write_ring) {
                    if (v_ring != nullptr) v_ring[tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d)] = qv;
                    if (d == 0u && v_scl != nullptr) v_scl[tok_head] = h_scale;
                }
                if (linear_dst != nullptr) {
                    const float sv = (v_scl != nullptr) ? float(h_scale) : 1.0f;
                    linear_dst[d] = half(float(qv) * sv);
                }
            }
        } else {
            const bfloat bf_val = bfloat(val_d);
            if (write_ring) {
                device bfloat* ring = is_k ? ink5_as_ptr<bfloat>(kv_meta->va_swa_k_rings)
                                           : ink5_as_ptr<bfloat>(kv_meta->va_swa_v_rings);
                if (ring != nullptr) {
                    ring[tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d)] = bf_val;
                }
            }
            if (linear_dst != nullptr) {
                linear_dst[d] = half(float(bf_val));
            }
        }
    }
}

// Barrier-free 1-warp (32-lane x 4 strided dims) KV store helper for all-8-head {2, M, 1} x {256} SConvKvStore
// Exact 4-SG IEEE-754 max reduction -> 0.000000 ULP bit-identical to ink5_store_kv_head_128t!
inline void ink5_store_kv_head_1sg(
    thread const float (&val4)[4],
    bool is_k,
    uint32_t h_kv,
    uint32_t pos,
    uint32_t seq_id,
    constant LayerDescriptor& desc,
    device const KvPageMeta* kv_meta,
    ushort lane_id,
    bool write_ring = true,
    device half* linear_dst = nullptr)
{
    if (kv_meta == nullptr) return;

    const bool is_global = (desc.is_global != 0u);
    const bool is_t1     = (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V);

    if (is_global) {
        device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
        if (page_tables == nullptr) return;
        const uint32_t page_tokens = max(kv_meta->page_tokens, 1u);
        const uint32_t logical_pg  = pos / page_tokens;
        if (logical_pg >= kv_meta->max_pages_per_seq) return;
        const uint32_t slot        = pos % page_tokens;
        const uint32_t g_idx       = uint32_t(desc.kv_cache_idx);
        const uint64_t pt_idx      = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(g_idx))
                                   * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
        const int32_t phys_pg      = page_tables[pt_idx];
        if (phys_pg < 0) return;

        const uint64_t tok_head_in_pg = uint64_t(slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);

        if (is_t1) {
            const float a0   = simd_max(fabs(val4[0]));
            const float a1   = simd_max(fabs(val4[1]));
            const float a2   = simd_max(fabs(val4[2]));
            const float a3   = simd_max(fabs(val4[3]));
            const float amax = max(max(a0, a1), max(a2, a3));
            if (is_k) {
                const half  h_scale = ink5_fp16_scale_round_up(amax / 448.0f);
                const float inv_s   = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                device uchar* k_pool = ink5_as_ptr<uchar>(kv_meta->va_global_k_pool);
                device half*  k_scl  = ink5_as_ptr<half>(kv_meta->va_global_k_scales);
                if (k_pool != nullptr) {
                    const uint64_t base_off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                                            + tok_head_in_pg * uint64_t(INK5_HEAD_DIM);
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t d = uint32_t(lane_id) + s * 32u;
                        k_pool[base_off + uint64_t(d)] = float_to_e4m3fn_clamped(val4[s] * inv_s);
                    }
                }
                if (lane_id == 0u && k_scl != nullptr) {
                    const uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1)
                                           + tok_head_in_pg;
                    k_scl[scl_off] = h_scale;
                }
            } else {
                const half  h_scale = ink5_fp16_scale_round_up(amax / 127.0f);
                const float inv_s   = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                device int8_t* v_pool = ink5_as_ptr<int8_t>(kv_meta->va_global_v_pool);
                device half*   v_scl  = ink5_as_ptr<half>(kv_meta->va_global_v_scales);
                if (v_pool != nullptr) {
                    const uint64_t base_off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                                            + tok_head_in_pg * uint64_t(INK5_HEAD_DIM);
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t d = uint32_t(lane_id) + s * 32u;
                        v_pool[base_off + uint64_t(d)] = ink5_quant_int8_sym(val4[s], inv_s);
                    }
                }
                if (lane_id == 0u && v_scl != nullptr) {
                    const uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1)
                                           + tok_head_in_pg;
                    v_scl[scl_off] = h_scale;
                }
            }
        } else {
            device bfloat* pool = is_k ? ink5_as_ptr<bfloat>(kv_meta->va_global_k_pool)
                                       : ink5_as_ptr<bfloat>(kv_meta->va_global_v_pool);
            if (pool != nullptr) {
                const uint64_t stride_elems = uint64_t(is_k ? kv_meta->page_stride_k_bytes : kv_meta->page_stride_v_bytes) >> 1;
                const uint64_t base_off     = uint64_t(phys_pg) * stride_elems
                                            + tok_head_in_pg * uint64_t(INK5_HEAD_DIM);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t d = uint32_t(lane_id) + s * 32u;
                    pool[base_off + uint64_t(d)] = bfloat(val4[s]);
                }
            }
        }
    } else {
        const uint32_t swa_w     = max(kv_meta->swa_window, 1u);
        const uint32_t ring_slot = pos % swa_w;
        const uint32_t swa_idx   = uint32_t(desc.kv_cache_idx);
        const uint64_t tok_head  = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(swa_idx))
                                  * uint64_t(swa_w) + uint64_t(ring_slot))
                                  * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);

        if (is_t1) {
            const float a0   = simd_max(fabs(val4[0]));
            const float a1   = simd_max(fabs(val4[1]));
            const float a2   = simd_max(fabs(val4[2]));
            const float a3   = simd_max(fabs(val4[3]));
            const float amax = max(max(a0, a1), max(a2, a3));
            if (is_k) {
                const half  h_scale = ink5_fp16_scale_round_up(amax / 448.0f);
                const float inv_s   = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                device uchar* k_ring = ink5_as_ptr<uchar>(kv_meta->va_swa_k_rings);
                device half*  k_scl  = ink5_as_ptr<half>(kv_meta->va_swa_k_scales);
                const float sk256    = ((k_scl != nullptr) ? float(h_scale) : 1.0f) * 256.0f;
                const uint64_t base  = tok_head * uint64_t(INK5_HEAD_DIM);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t d = uint32_t(lane_id) + s * 32u;
                    const uchar qk   = float_to_e4m3fn_clamped(val4[s] * inv_s);
                    if (write_ring && k_ring != nullptr) {
                        k_ring[base + uint64_t(d)] = qk;
                    }
                    if (linear_dst != nullptr) {
                        linear_dst[d] = half(ink5_e4m3_to_float_2m8(qk) * sk256);
                    }
                }
                if (write_ring && lane_id == 0u && k_scl != nullptr) {
                    k_scl[tok_head] = h_scale;
                }
            } else {
                const half  h_scale = ink5_fp16_scale_round_up(amax / 127.0f);
                const float inv_s   = (float(h_scale) > 0.0f) ? (1.0f / float(h_scale)) : 0.0f;
                device int8_t* v_ring = ink5_as_ptr<int8_t>(kv_meta->va_swa_v_rings);
                device half*   v_scl  = ink5_as_ptr<half>(kv_meta->va_swa_v_scales);
                const float sv        = (v_scl != nullptr) ? float(h_scale) : 1.0f;
                const uint64_t base   = tok_head * uint64_t(INK5_HEAD_DIM);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t d = uint32_t(lane_id) + s * 32u;
                    const int8_t qv  = ink5_quant_int8_sym(val4[s], inv_s);
                    if (write_ring && v_ring != nullptr) {
                        v_ring[base + uint64_t(d)] = qv;
                    }
                    if (linear_dst != nullptr) {
                        linear_dst[d] = half(float(qv) * sv);
                    }
                }
                if (write_ring && lane_id == 0u && v_scl != nullptr) {
                    v_scl[tok_head] = h_scale;
                }
            }
        } else {
            device bfloat* ring = is_k ? ink5_as_ptr<bfloat>(kv_meta->va_swa_k_rings)
                                       : ink5_as_ptr<bfloat>(kv_meta->va_swa_v_rings);
            const uint64_t base = tok_head * uint64_t(INK5_HEAD_DIM);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t d    = uint32_t(lane_id) + s * 32u;
                const bfloat bf_val = bfloat(val4[s]);
                if (write_ring && ring != nullptr) {
                    ring[base + uint64_t(d)] = bf_val;
                }
                if (linear_dst != nullptr) {
                    linear_dst[d] = half(float(bf_val));
                }
            }
        }
    }
}

// =============================================================================
// 1. embed_and_norm / inkling_embed_lookup_norm
//    embed_tokens lookup + embed_norm RMSNorm (FP32 no-FMA) with optional ViT splice
// =============================================================================

inline void ink5_embed_lookup_norm_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device const int32_t* token_ids,
    device float* out_hidden,
    device const bfloat* vision_embeds,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread float* out_cur_x = nullptr)
{
    device const bfloat* embed_w = ink5_as_cptr<bfloat>(gdesc.va_embed);
    device const bfloat* norm_w  = ink5_as_cptr<bfloat>(gdesc.va_embed_norm);

    int32_t raw_id = token_ids[tok];
    uint32_t tid_clamped = (raw_id < 0) ? 0u : min(uint32_t(raw_id), INK5_VOCAB_SIZE - 1u);

    // Optional ANE ViT multimodal embedding splice when token == 200054 (<|unused_200054|>)
    bool use_vision = (vision_embeds != nullptr) && (tid_clamped == INK5_IMAGE_TOKEN_ID);
    uint32_t vis_idx = 0u;
    if (use_vision) {
        // Count preceding image tokens in batch [0..tok-1] for deterministic vision row index
        for (uint32_t p = 0u; p < tok; ++p) {
            if (uint32_t(max(token_ids[p], 0)) == INK5_IMAGE_TOKEN_ID) {
                ++vis_idx;
            }
        }
    }

    device const bfloat* src_row = use_vision
        ? (vision_embeds + uint64_t(vis_idx) * uint64_t(INK5_D_MODEL))
        : (embed_w       + uint64_t(tid_clamped) * uint64_t(INK5_D_MODEL));

    // 256 threads x 9 elements = 2304 exact
    float vals[9];
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < 9u; ++i) {
        uint32_t d = uint32_t(tid) + i * 256u;
        float v = float(src_row[d]);
        vals[i] = v;
        float sq = v * v;
        sum_sq = sum_sq + sq;
    }

    float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);

    device float* dst_row = out_hidden + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    for (uint32_t i = 0u; i < 9u; ++i) {
        uint32_t d = uint32_t(tid) + i * 256u;
        float nw = float(norm_w[d]);
        float normed = vals[i] * inv_rms;
        float y = normed * nw;
        // Match ref/inkling_ref.py:572 BF16 output rounding stored in FP32 residual spine
        float out_v = float(bfloat(y));
        dst_row[d] = out_v;
        if (out_cur_x != nullptr) {
            out_cur_x[i] = out_v;
        }
    }
}

template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_fused_pre_attn_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread const float* cur_x_regs = nullptr);

kernel void inkling_embed_lookup_norm(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const int32_t* token_ids      [[buffer(1)]],
    device float* out_hidden             [[buffer(2)]],
    device const bfloat* vision_embeds   [[buffer(3)]],
    constant LayerDescriptor* desc0      [[buffer(4)]],
    constant Ink5VisitArgs* args0        [[buffer(5)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    threadgroup float smem_red[8];
    float cur_x[9];
    ink5_embed_lookup_norm_impl(gdesc, token_ids, out_hidden, vision_embeds, tgid, tid, sg_id, lane_id, smem_red, cur_x);
    if (desc0 != nullptr && args0 != nullptr && ((args0->flags & INK5_ARGS_FLAG_FUSE_PRE_ATTN) != 0u)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink5_fused_pre_attn_impl(*desc0, *args0, tgid, tid, sg_id, lane_id, smem_red, cur_x);
    }
}

kernel void embed_and_norm(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const int32_t* token_ids      [[buffer(1)]],
    device float* out_hidden             [[buffer(2)]],
    device const bfloat* vision_embeds   [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    threadgroup float smem_red[8];
    ink5_embed_lookup_norm_impl(gdesc, token_ids, out_hidden, vision_embeds, tgid, tid, sg_id, lane_id, smem_red);
}

// =============================================================================
// 2 & 3. AttnRes Mix Helpers: Block Attention Residuals (FP32, Unweighted RMSNorm
//        on BOTH Keys and Values, exact 1/48 dot scale, strictly no-FMA)
// =============================================================================

// Compute 1-query FP32 Block AttnRes over `num_blocks` completed blocks + `partial_state`
// Produces N_ELEMS register elements per thread (tid + i*STRIDE, STRIDE = NUM_SG * 32)
template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_block_attn_res_1q_regs(
    device const float* blocks_base,
    uint32_t num_blocks,
    device const float* partial_row,
    device const float* query_row,
    uint32_t tok,
    uint32_t M,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread float* out_vals,
    thread const float* partial_regs = nullptr)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");
    const uint32_t total_n = num_blocks + 1u; // <= 8
    float inv_rms_s[8];
    float scores[8];

    for (uint32_t n = 0u; n < total_n; ++n) {
        const bool use_regs = (n == num_blocks) && (partial_regs != nullptr);
        device const float* src = (n < num_blocks)
            ? ink5_attnres_block_cptr(blocks_base, n, tok, M)
            : partial_row;

        float sum_sq = 0.0f;
        float dot_q  = 0.0f;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            float v = use_regs ? partial_regs[i] : src[d];
            float q = query_row[d];
            sum_sq = sum_sq + (v * v);
            dot_q  = dot_q  + (q * v);
        }
        float inv_r = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
        float dot_t = ink5_tg_sum_f32(dot_q, smem_red, sg_id, lane_id, NUM_SG);
        inv_rms_s[n] = inv_r;
        float scaled_dot = (dot_t * inv_r) * INK5_INV_SQRT_D_MODEL;
        scores[n] = scaled_dot;
    }

    // Softmax over 0..total_n-1 in FP32
    float m_max = scores[0];
    for (uint32_t n = 1u; n < total_n; ++n) {
        m_max = max(m_max, scores[n]);
    }
    float sum_exp = 0.0f;
    for (uint32_t n = 0u; n < total_n; ++n) {
        float e = ink5_exp(scores[n] - m_max);
        scores[n] = e;
        sum_exp = sum_exp + e;
    }
    float inv_sum = 1.0f / sum_exp;
    for (uint32_t n = 0u; n < total_n; ++n) {
        scores[n] = scores[n] * inv_sum;
    }

    // Weighted combination of RMS-normalized values
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        out_vals[i] = 0.0f;
    }
    for (uint32_t n = 0u; n < total_n; ++n) {
        const bool use_regs = (n == num_blocks) && (partial_regs != nullptr);
        device const float* src = (n < num_blocks)
            ? ink5_attnres_block_cptr(blocks_base, n, tok, M)
            : partial_row;
        float w_eff = scores[n] * inv_rms_s[n];
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            float v = use_regs ? partial_regs[i] : src[d];
            float term = v * w_eff;
            out_vals[i] = out_vals[i] + term;
        }
    }
}

// Compute 2-state Cross-Pass Message Bank AttnRes from args.va_prev_pass_blocks ([2, M, 2304] FP32)
//   Slot 0 = prior-pass L11 block, Slot 1 = prior-pass L17 output
template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_cross_pass_msg_2state_regs(
    device const float* prev_pass_blocks,
    device const float* msg_query_row,
    uint32_t tok,
    uint32_t M,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread float* out_msg)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");
    device const float* s0 = ink5_attnres_block_cptr(prev_pass_blocks, 0u, tok, M);
    device const float* s1 = ink5_attnres_block_cptr(prev_pass_blocks, 1u, tok, M);

    float sq0 = 0.0f, dq0 = 0.0f;
    float sq1 = 0.0f, dq1 = 0.0f;
    float v0[N_ELEMS], v1[N_ELEMS];
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        uint32_t d = uint32_t(tid) + i * STRIDE;
        float q = msg_query_row[d];
        float a = s0[d];
        float b = s1[d];
        v0[i] = a;
        v1[i] = b;
        sq0 = sq0 + (a * a);
        dq0 = dq0 + (q * a);
        sq1 = sq1 + (b * b);
        dq1 = dq1 + (q * b);
    }

    float ir0 = ink5_rmsnorm_inv_rms_tg(sq0, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    float d0  = ink5_tg_sum_f32(dq0, smem_red, sg_id, lane_id, NUM_SG);
    float ir1 = ink5_rmsnorm_inv_rms_tg(sq1, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    float d1  = ink5_tg_sum_f32(dq1, smem_red, sg_id, lane_id, NUM_SG);

    float sc0 = (d0 * ir0) * INK5_INV_SQRT_D_MODEL;
    float sc1 = (d1 * ir1) * INK5_INV_SQRT_D_MODEL;
    float mx  = max(sc0, sc1);
    float e0  = ink5_exp(sc0 - mx);
    float e1  = ink5_exp(sc1 - mx);
    float inv = 1.0f / (e0 + e1);
    float w0  = (e0 * inv) * ir0;
    float w1  = (e1 * inv) * ir1;

    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        out_msg[i] = (v0[i] * w0) + (v1[i] * w1);
    }
}

// --- Kernel: inkling_attn_res_1in / attnres_mix_1in ---
// Local Pass 1 (Prelude L0..L4, Core-P1 L6..L10/L12..L16, Coda L18..L22)
template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_attn_res_1in_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread const float* cur_x_regs = nullptr)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");
    const uint32_t M = args.num_tokens;
    if (tok >= M) return;

    device const float* x_res   = ink5_as_cptr<float>(args.va_x_residual) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const float* blocks  = ink5_as_cptr<float>(args.va_attn_res_blocks);
    device const bfloat* norm_w = ink5_as_cptr<bfloat>(desc.va_attn_norm);
    device bfloat* out_xq       = ink5_as_ptr<bfloat>(args.va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);

    float mixed[N_ELEMS];
    if ((desc.visit_flags & INK5_VFLAG_SKIP_ATTNRES_ATTN) != 0u || desc.physical_layer_id == 0u) {
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            mixed[i] = (cur_x_regs != nullptr) ? cur_x_regs[i] : x_res[uint32_t(tid) + i * STRIDE];
        }
    } else {
        device const float* q_ptr = ink5_as_cptr<float>(desc.va_attn_res_attn_q);
        uint32_t nb = ink5_pre_attn_num_blocks(uint32_t(desc.physical_layer_id));
        ink5_block_attn_res_1q_regs<N_ELEMS, NUM_SG>(blocks, nb, x_res, q_ptr, tok, M, tid, sg_id, lane_id, smem_red, mixed, cur_x_regs);
    }

    // Apply attn_norm RMSNorm -> BF16 va_x_q (shared Q/G/K/V input for 1-in local pass)
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        sum_sq = sum_sq + (mixed[i] * mixed[i]);
    }
    float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        uint32_t d = uint32_t(tid) + i * STRIDE;
        float y = (mixed[i] * inv_rms) * float(norm_w[d]);
        out_xq[d] = bfloat(y);
    }
}

kernel void inkling_attn_res_1in(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    ink5_attn_res_1in_impl(desc, args, tgid, tid, sg_id, lane_id, smem_red);
}

kernel void attnres_mix_1in(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    ink5_attn_res_1in_impl(desc, args, tgid, tid, sg_id, lane_id, smem_red);
}

// --- Kernel: inkling_attn_res_3in / attnres_mix_3in ---
// Handles ALL Global layers (L5, L11, L17, L23: [3, 2304] queries + q/k/v_input_norm
// in ALL passes!) AND Core Passes 2 & 3 (where Pass-Gate runs immediately next).
template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_attn_res_3in_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread const float* cur_x_regs = nullptr)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");
    const uint32_t M = args.num_tokens;
    if (tok >= M) return;

    // When Core Pass-Gate controllers run immediately after (Passes 2 & 3),
    // `inkling_pass_gate_3in` computes exact FP32 AttnRes + Pass-Gate + Output Norm
    // fused in registers with zero BF16 truncation between AttnRes and Pass-Gate.
    // On non-controller Global visits (Prelude L5, Core-P1 L11/L17, Coda L23),
    // compute all 3 AttnRes readouts in a single pass over blocks + apply q/k/v_input_norm!
    if (desc.has_controllers != 0u) {
        // inkling_pass_gate_3in computes exact FP32 AttnRes + Pass-Gate + Output Norm
        // directly from blocks[0..nb-1] in registers (safe for all varloop N in 1..10).
        return;
    }

    // Global Pass 1 / Prelude L5 / Coda L23: 3 distinct queries [3, 2304] + q/k/v_input_norm
    device const float* x_res  = ink5_as_cptr<float>(args.va_x_residual) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const float* blocks = ink5_as_cptr<float>(args.va_attn_res_blocks);
    device const float* q_all  = ink5_as_cptr<float>(desc.va_attn_res_attn_q); // F32 [3, 2304]

    const uint32_t nb      = ink5_pre_attn_num_blocks(uint32_t(desc.physical_layer_id));
    const uint32_t total_n = nb + 1u;

    float inv_rms_s[8];
    float sc_q[8], sc_k[8], sc_v[8];

    // Single pass over block states computes inv_rms + all 3 Q/K/V dot products
    for (uint32_t n = 0u; n < total_n; ++n) {
        const bool use_regs = (n == nb) && (cur_x_regs != nullptr);
        device const float* src = (n < nb)
            ? ink5_attnres_block_cptr(blocks, n, tok, M)
            : x_res;

        float sum_sq = 0.0f, dq = 0.0f, dk = 0.0f, dv = 0.0f;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            float v = use_regs ? cur_x_regs[i] : src[d];
            sum_sq = sum_sq + (v * v);
            dq = dq + (q_all[d]                        * v);
            dk = dk + (q_all[d + INK5_D_MODEL]         * v);
            dv = dv + (q_all[d + 2u * INK5_D_MODEL]    * v);
        }
        float ir  = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
        float tdq = ink5_tg_sum_f32(dq, smem_red, sg_id, lane_id, NUM_SG);
        float tdk = ink5_tg_sum_f32(dk, smem_red, sg_id, lane_id, NUM_SG);
        float tdv = ink5_tg_sum_f32(dv, smem_red, sg_id, lane_id, NUM_SG);
        inv_rms_s[n] = ir;
        float k_s = ir * INK5_INV_SQRT_D_MODEL;
        sc_q[n] = tdq * k_s;
        sc_k[n] = tdk * k_s;
        sc_v[n] = tdv * k_s;
    }

    // 3 independent FP32 softmaxes
    float mq = sc_q[0], mk = sc_k[0], mv = sc_v[0];
    for (uint32_t n = 1u; n < total_n; ++n) {
        mq = max(mq, sc_q[n]);
        mk = max(mk, sc_k[n]);
        mv = max(mv, sc_v[n]);
    }
    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
    for (uint32_t n = 0u; n < total_n; ++n) {
        float eq = ink5_exp(sc_q[n] - mq); sc_q[n] = eq; sq = sq + eq;
        float ek = ink5_exp(sc_k[n] - mk); sc_k[n] = ek; sk = sk + ek;
        float ev = ink5_exp(sc_v[n] - mv); sc_v[n] = ev; sv = sv + ev;
    }
    float isq = 1.0f / sq, isk = 1.0f / sk, isv = 1.0f / sv;
    for (uint32_t n = 0u; n < total_n; ++n) {
        sc_q[n] = (sc_q[n] * isq) * inv_rms_s[n];
        sc_k[n] = (sc_k[n] * isk) * inv_rms_s[n];
        sc_v[n] = (sc_v[n] * isv) * inv_rms_s[n];
    }

    float out_q[N_ELEMS], out_k[N_ELEMS], out_v[N_ELEMS];
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        out_q[i] = 0.0f; out_k[i] = 0.0f; out_v[i] = 0.0f;
    }
    for (uint32_t n = 0u; n < total_n; ++n) {
        const bool use_regs = (n == nb) && (cur_x_regs != nullptr);
        device const float* src = (n < nb)
            ? ink5_attnres_block_cptr(blocks, n, tok, M)
            : x_res;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            float v = use_regs ? cur_x_regs[i] : src[d];
            out_q[i] = out_q[i] + (v * sc_q[n]);
            out_k[i] = out_k[i] + (v * sc_k[n]);
            out_v[i] = out_v[i] + (v * sc_v[n]);
        }
    }

    // Apply 3 distinct Global input RMSNorms: q_input_norm, k_input_norm, v_input_norm
    float ssq_q = 0.0f, ssq_k = 0.0f, ssq_v = 0.0f;
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        ssq_q = ssq_q + (out_q[i] * out_q[i]);
        ssq_k = ssq_k + (out_k[i] * out_k[i]);
        ssq_v = ssq_v + (out_v[i] * out_v[i]);
    }
    float ir_q = ink5_rmsnorm_inv_rms_tg(ssq_q, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    float ir_k = ink5_rmsnorm_inv_rms_tg(ssq_k, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    float ir_v = ink5_rmsnorm_inv_rms_tg(ssq_v, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);

    device const bfloat* nwq = ink5_as_cptr<bfloat>(desc.va_q_input_norm);
    device const bfloat* nwk = ink5_as_cptr<bfloat>(desc.va_k_input_norm);
    device const bfloat* nwv = ink5_as_cptr<bfloat>(desc.va_v_input_norm);
    device bfloat* dst_q = ink5_as_ptr<bfloat>(args.va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device bfloat* dst_k = ink5_as_ptr<bfloat>(args.va_x_k) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device bfloat* dst_v = ink5_as_ptr<bfloat>(args.va_x_v) + uint64_t(tok) * uint64_t(INK5_D_MODEL);

    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        uint32_t d = uint32_t(tid) + i * STRIDE;
        dst_q[d] = bfloat((out_q[i] * ir_q) * float(nwq[d]));
        dst_k[d] = bfloat((out_k[i] * ir_k) * float(nwk[d]));
        dst_v[d] = bfloat((out_v[i] * ir_v) * float(nwv[d]));
    }
}

kernel void inkling_attn_res_3in(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    ink5_attn_res_3in_impl(desc, args, tgid, tid, sg_id, lane_id, smem_red);
}

kernel void attnres_mix_3in(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    ink5_attn_res_3in_impl(desc, args, tgid, tid, sg_id, lane_id, smem_red);
}

// =============================================================================
// 4. pass_gate_controller / inkling_pass_gate_3in / inkling_pass_gate_mlp
//    Exact rank-64 [64, 4608] Pass-Gate (Core Passes 2 & 3, 24 visits, Q/K/V/MoE):
//      h   = W_down * [rms(input), rms(message)]
//      out = (1 - tanh(W_forget * h)) * input + tanh(W_gain * h) * message
//    Strictly FP32, NO FMA contraction, fused with output RMSNorm!
// =============================================================================

// sub_kind: 0 = Q (controllers.attn), 1 = K (controllers.k), 2 = V (controllers.v), 3 = MoE (controllers.mlp)
inline void ink5_pass_gate_core_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    uint32_t sub_kind,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_x_norm,   // [2304]
    threadgroup float* smem_m_norm,   // [2304]
    threadgroup float* smem_h,        // [64]
    threadgroup float* smem_red)      // [8]
{
    const uint32_t M = args.num_tokens;
    if (tok >= M) return;

    device const float* x_res  = ink5_as_cptr<float>(args.va_x_residual) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const float* blocks = ink5_as_cptr<float>(args.va_attn_res_blocks);

    // 1. Obtain exact FP32 `input` stream from Block AttnRes
    float x_vals[9];
    if (sub_kind == 3u) {
        // Pre-MLP AttnRes
        device const float* mlp_q = ink5_as_cptr<float>(desc.va_attn_res_mlp_q);
        uint32_t nb = ink5_pre_mlp_num_blocks(uint32_t(desc.physical_layer_id));
        ink5_block_attn_res_1q_regs(blocks, nb, x_res, mlp_q, tok, M, tid, sg_id, lane_id, smem_red, x_vals);
    } else if (desc.is_global != 0u) {
        // Global layer: distinct query row sub_kind (0=Q, 1=K, 2=V) inside F32 [3, 2304]
        device const float* q_row = ink5_as_cptr<float>(desc.va_attn_res_attn_q) + uint64_t(sub_kind) * uint64_t(INK5_D_MODEL);
        uint32_t nb = ink5_pre_attn_num_blocks(uint32_t(desc.physical_layer_id));
        ink5_block_attn_res_1q_regs(blocks, nb, x_res, q_row, tok, M, tid, sg_id, lane_id, smem_red, x_vals);
    } else {
        // Local Core P2/P3: compute exact FP32 1-input Block AttnRes directly from blocks[0..nb-1]
        // (nb <= 3 -> strictly in-bounds for all varloop N in 1..10, zero dependency on scratch slots).
        device const float* q_row = ink5_as_cptr<float>(desc.va_attn_res_attn_q);
        uint32_t nb = ink5_pre_attn_num_blocks(uint32_t(desc.physical_layer_id));
        ink5_block_attn_res_1q_regs(blocks, nb, x_res, q_row, tok, M, tid, sg_id, lane_id, smem_red, x_vals);
    }

    // 2. Obtain exact FP32 `message` from prior-pass 2-state bank (args.va_prev_pass_blocks [2, M, 2304])
    device const float* msg_q = nullptr;
    if      (sub_kind == 0u) msg_q = ink5_as_cptr<float>(desc.va_cross_pass_attn_mlp_q);
    else if (sub_kind == 1u) msg_q = ink5_as_cptr<float>(desc.va_cross_pass_kv_q);
    else if (sub_kind == 2u) msg_q = ink5_as_cptr<float>(desc.va_cross_pass_kv_q) + INK5_D_MODEL;
    else                     msg_q = ink5_as_cptr<float>(desc.va_cross_pass_attn_mlp_q) + INK5_D_MODEL;

    device const float* prev_blocks = ink5_as_cptr<float>(args.va_prev_pass_blocks);
    float m_vals[9];
    ink5_cross_pass_msg_2state_regs(prev_blocks, msg_q, tok, M, tid, sg_id, lane_id, smem_red, m_vals);

    // 3. Separate unweighted RMSNorm on `input` and `message` -> TGEM [4608]
    float sq_x = 0.0f, sq_m = 0.0f;
    for (uint32_t i = 0u; i < 9u; ++i) {
        sq_x = sq_x + (x_vals[i] * x_vals[i]);
        sq_m = sq_m + (m_vals[i] * m_vals[i]);
    }
    float ir_x = ink5_rmsnorm_inv_rms_tg(sq_x, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);
    float ir_m = ink5_rmsnorm_inv_rms_tg(sq_m, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);

    for (uint32_t i = 0u; i < 9u; ++i) {
        uint32_t d = uint32_t(tid) + i * 256u;
        // Match ref/inkling_ref.py:285 (`cat_norm.to(down_weight.dtype)` -> BF16 input to W_down)
        smem_x_norm[d] = float(bfloat(x_vals[i] * ir_x));
        smem_m_norm[d] = float(bfloat(m_vals[i] * ir_m));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Select controller matrices & output norm / destination
    device const bfloat* w_down   = nullptr;
    device const bfloat* w_forget = nullptr;
    device const bfloat* w_gain   = nullptr;
    device const bfloat* out_norm = nullptr;
    device bfloat*       out_dst  = nullptr;

    if (sub_kind == 0u) {
        w_down   = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_down);
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_gain);
        out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_q_input_norm : desc.va_attn_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    } else if (sub_kind == 1u) {
        w_down   = ink5_as_cptr<bfloat>(desc.va_ctrl_k_down);
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_k_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_k_gain);
        out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_k_input_norm : desc.va_attn_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_x_k) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    } else if (sub_kind == 2u) {
        w_down   = ink5_as_cptr<bfloat>(desc.va_ctrl_v_down);
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_v_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_v_gain);
        out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_v_input_norm : desc.va_attn_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_x_v) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    } else {
        w_down   = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_down);
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_gain);
        out_norm = ink5_as_cptr<bfloat>(desc.va_mlp_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_moe_in) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    }

    // 4. Rank-64 down projection: h = W_down [64, 4608] @ [rms(in), rms(msg)]
    //    8 SGs x 8 rows/SG, 32 lanes coalesced bfloat4 (18 iters) reusing TGEM x/m across all 8 rows!
    const uint32_t r_base = uint32_t(sg_id) * 8u;
    device const bfloat4* w_down4 = reinterpret_cast<device const bfloat4*>(w_down);
    float h_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t kv = uint32_t(lane_id); kv < (INK5_D_MODEL / 4u); kv += 32u) {
        const uint32_t k0 = kv * 4u;
        const float4 xv = float4(smem_x_norm[k0], smem_x_norm[k0 + 1u], smem_x_norm[k0 + 2u], smem_x_norm[k0 + 3u]);
        const float4 mv = float4(smem_m_norm[k0], smem_m_norm[k0 + 1u], smem_m_norm[k0 + 2u], smem_m_norm[k0 + 3u]);
        for (uint32_t j = 0u; j < 8u; ++j) {
            device const bfloat4* row4 = w_down4 + uint64_t(r_base + j) * uint64_t(INK5_GATE_IN_DIM / 4u);
            float dx = ink5_dot4_nofma(float4(row4[kv]), xv);
            float dm = ink5_dot4_nofma(float4(row4[kv + (INK5_D_MODEL / 4u)]), mv);
            h_acc[j] = (h_acc[j] + dx) + dm;
        }
    }
    for (uint32_t j = 0u; j < 8u; ++j) {
        float s = ink5_simd_sum_f32(h_acc[j]);
        if (lane_id == 0u) {
            smem_h[r_base + j] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Up projections (W_forget [2304, 64], W_gain [2304, 64]) + gated residual update:
    //    Reuses dead smem_x_norm / smem_m_norm for coalesced half-warp (16-lane) 128 B cacheline reads!
    //    out = (1 - tanh(W_forget * h)) * input + tanh(W_gain * h) * message (strictly no-FMA!)
    const uint32_t lane16  = uint32_t(lane_id & 15u);
    const uint32_t row_grp = uint32_t(tid >> 4); // 0..15
    const uint32_t h0      = lane16 * 4u;
    const float4 my_h4     = float4(smem_h[h0], smem_h[h0 + 1u], smem_h[h0 + 2u], smem_h[h0 + 3u]);
    device const bfloat4* wf4 = reinterpret_cast<device const bfloat4*>(w_forget);
    device const bfloat4* wg4 = reinterpret_cast<device const bfloat4*>(w_gain);

    for (uint32_t g_step = 0u; g_step < INK5_D_MODEL; g_step += 16u) {
        const uint32_t d_row = g_step + row_grp;
        const uint64_t idx4  = uint64_t(d_row) * uint64_t(INK5_GATE_RANK / 4u) + uint64_t(lane16);
        float pf = ink5_dot4_nofma(float4(wf4[idx4]), my_h4);
        float pg = ink5_dot4_nofma(float4(wg4[idx4]), my_h4);
        pf = pf + simd_shuffle_xor(pf, 8);
        pf = pf + simd_shuffle_xor(pf, 4);
        pf = pf + simd_shuffle_xor(pf, 2);
        pf = pf + simd_shuffle_xor(pf, 1);
        pg = pg + simd_shuffle_xor(pg, 8);
        pg = pg + simd_shuffle_xor(pg, 4);
        pg = pg + simd_shuffle_xor(pg, 2);
        pg = pg + simd_shuffle_xor(pg, 1);
        if (lane16 == 0u) {
            smem_x_norm[d_row] = pf;
            smem_m_norm[d_row] = pg;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gated[9];
    float sq_out = 0.0f;
    for (uint32_t i = 0u; i < 9u; ++i) {
        uint32_t d = uint32_t(tid) + i * 256u;
        float forget  = ink5_tanh(smem_x_norm[d]);
        float gain    = ink5_tanh(smem_m_norm[d]);
        float one_m_f = 1.0f - forget;
        float tx = one_m_f * x_vals[i];
        float tm = gain * m_vals[i];
        float g_out = tx + tm;
        gated[i] = g_out;
        sq_out = sq_out + (g_out * g_out);
    }

    // 6. Fused post-gate RMSNorm -> BF16 (attn_norm / q,k,v_input_norm / mlp_norm)
    float ir_out = ink5_rmsnorm_inv_rms_tg(sq_out, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);
    for (uint32_t i = 0u; i < 9u; ++i) {
        uint32_t d = uint32_t(tid) + i * 256u;
        float y = (gated[i] * ir_out) * float(out_norm[d]);
        out_dst[d] = bfloat(y);
    }
}

// Dispatched with Grid: {M * 3, 1, 1}, TG: {256, 1, 1}
kernel void inkling_pass_gate_3in(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_x_norm[INK5_D_MODEL]; // 9 KiB
    threadgroup float smem_m_norm[INK5_D_MODEL]; // 9 KiB
    threadgroup float smem_h[INK5_GATE_RANK];    // 256 B
    threadgroup float smem_red[8];               // 32 B  (Total = 18.3 KiB <= 32 KiB)

    const uint32_t tok      = tgid / 3u;
    const uint32_t sub_kind = tgid % 3u; // 0=Q, 1=K, 2=V
    ink5_pass_gate_core_impl(desc, args, tok, sub_kind, tid, sg_id, lane_id,
                             smem_x_norm, smem_m_norm, smem_h, smem_red);
}

// Dispatched with Grid: {M, 1, 1}, TG: {256, 1, 1}
kernel void inkling_pass_gate_mlp(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_x_norm[INK5_D_MODEL];
    threadgroup float smem_m_norm[INK5_D_MODEL];
    threadgroup float smem_h[INK5_GATE_RANK];
    threadgroup float smem_red[8];

    ink5_pass_gate_core_impl(desc, args, tgid, 3u, tid, sg_id, lane_id,
                             smem_x_norm, smem_m_norm, smem_h, smem_red);
}

// Brief alias supporting explicit sub_kind (tgid.y in {0=Q, 1=K, 2=V, 3=MoE})
kernel void pass_gate_controller(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_x_norm[INK5_D_MODEL];
    threadgroup float smem_m_norm[INK5_D_MODEL];
    threadgroup float smem_h[INK5_GATE_RANK];
    threadgroup float smem_red[8];

    ink5_pass_gate_core_impl(desc, args, tgid.x, tgid.y, tid, sg_id, lane_id,
                             smem_x_norm, smem_m_norm, smem_h, smem_red);
}

// =============================================================================
// 4b. M <= 8 MULTI-CORE DECOMPOSED PASS-GATE KERNELS (0 ULP BIT-EXACT)
//     Zero extra scratchpad (reuses dead AttnRes slots 5..7, off_moe_slot_buf
//     [0..256 KiB), off_moe_h_ff, va_sublayer_out), tiny TGEM (32 B / 0 B /
//     2.0 KiB / 32 B), strictly SAFE_MATH_BUILD + FP_CONTRACT OFF!
//     (Pointer helpers defined in common/ink5_pass_gate_ptrs.metal)
// =============================================================================

// Stage 1 (3In) Impl: Compute (x_vals, m_vals, cat_norm) for Q/K/V of token `tok` in 1 TG.
template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_pass_gate_prep_3in_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread const float* cur_x_regs = nullptr)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");
    const uint32_t M = args.num_tokens;
    if (tok >= M) return;

    device const float* x_res  = ink5_as_cptr<float>(args.va_x_residual) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const float* blocks = ink5_as_cptr<float>(args.va_attn_res_blocks);
    const uint32_t nb = ink5_pre_attn_num_blocks(uint32_t(desc.physical_layer_id));

    if (desc.is_global == 0u) {
        device const float* q_row = ink5_as_cptr<float>(desc.va_attn_res_attn_q);
        float x_vals[N_ELEMS];
        ink5_block_attn_res_1q_regs<N_ELEMS, NUM_SG>(blocks, nb, x_res, q_row, tok, M, tid, sg_id, lane_id, smem_red, x_vals, cur_x_regs);
        float sq_x = 0.0f;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            sq_x = sq_x + (x_vals[i] * x_vals[i]);
        }
        float ir_x = ink5_rmsnorm_inv_rms_tg(sq_x, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);

        device float*  x0 = ink5_pass_gate_x_ptr(args, 0u, tok, M);
        device float*  x1 = ink5_pass_gate_x_ptr(args, 1u, tok, M);
        device float*  x2 = ink5_pass_gate_x_ptr(args, 2u, tok, M);
        device bfloat* c0 = ink5_pass_gate_cat_ptr(args, 0u, tok, M);
        device bfloat* c1 = ink5_pass_gate_cat_ptr(args, 1u, tok, M);
        device bfloat* c2 = ink5_pass_gate_cat_ptr(args, 2u, tok, M);
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            float  xv = x_vals[i];
            bfloat xn = bfloat(xv * ir_x);
            x0[d] = xv; x1[d] = xv; x2[d] = xv;
            c0[d] = xn; c1[d] = xn; c2[d] = xn;
        }
    } else {
        // Single 2-pass over blocks[0..nb-1] for all 3 Q/K/V queries (3x fewer blocks DRAM reads!)
        device const float* q_all = ink5_as_cptr<float>(desc.va_attn_res_attn_q); // F32 [3, 2304]
        const uint32_t total_n = nb + 1u;

        float inv_rms_s[8];
        float sc_q[8], sc_k[8], sc_v[8];
        for (uint32_t n = 0u; n < total_n; ++n) {
            const bool use_regs = (n == nb) && (cur_x_regs != nullptr);
            device const float* src = (n < nb)
                ? ink5_attnres_block_cptr(blocks, n, tok, M)
                : x_res;

            float sum_sq = 0.0f, dq = 0.0f, dk = 0.0f, dv = 0.0f;
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d = uint32_t(tid) + i * STRIDE;
                float v = use_regs ? cur_x_regs[i] : src[d];
                sum_sq = sum_sq + (v * v);
                dq = dq + (q_all[d]                     * v);
                dk = dk + (q_all[d + INK5_D_MODEL]      * v);
                dv = dv + (q_all[d + 2u * INK5_D_MODEL] * v);
            }
            float ir  = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
            float tdq = ink5_tg_sum_f32(dq, smem_red, sg_id, lane_id, NUM_SG);
            float tdk = ink5_tg_sum_f32(dk, smem_red, sg_id, lane_id, NUM_SG);
            float tdv = ink5_tg_sum_f32(dv, smem_red, sg_id, lane_id, NUM_SG);
            inv_rms_s[n] = ir;
            sc_q[n] = (tdq * ir) * INK5_INV_SQRT_D_MODEL;
            sc_k[n] = (tdk * ir) * INK5_INV_SQRT_D_MODEL;
            sc_v[n] = (tdv * ir) * INK5_INV_SQRT_D_MODEL;
        }

        float mq = sc_q[0], mk = sc_k[0], mv = sc_v[0];
        for (uint32_t n = 1u; n < total_n; ++n) {
            mq = max(mq, sc_q[n]);
            mk = max(mk, sc_k[n]);
            mv = max(mv, sc_v[n]);
        }
        float sq = 0.0f, sk = 0.0f, sv = 0.0f;
        for (uint32_t n = 0u; n < total_n; ++n) {
            float eq = ink5_exp(sc_q[n] - mq); sc_q[n] = eq; sq = sq + eq;
            float ek = ink5_exp(sc_k[n] - mk); sc_k[n] = ek; sk = sk + ek;
            float ev = ink5_exp(sc_v[n] - mv); sc_v[n] = ev; sv = sv + ev;
        }
        float isq = 1.0f / sq, isk = 1.0f / sk, isv = 1.0f / sv;
        for (uint32_t n = 0u; n < total_n; ++n) {
            sc_q[n] = (sc_q[n] * isq) * inv_rms_s[n];
            sc_k[n] = (sc_k[n] * isk) * inv_rms_s[n];
            sc_v[n] = (sc_v[n] * isv) * inv_rms_s[n];
        }

        float out_q[N_ELEMS], out_k[N_ELEMS], out_v[N_ELEMS];
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            out_q[i] = 0.0f; out_k[i] = 0.0f; out_v[i] = 0.0f;
        }
        for (uint32_t n = 0u; n < total_n; ++n) {
            const bool use_regs = (n == nb) && (cur_x_regs != nullptr);
            device const float* src = (n < nb)
                ? ink5_attnres_block_cptr(blocks, n, tok, M)
                : x_res;
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d = uint32_t(tid) + i * STRIDE;
                float v = use_regs ? cur_x_regs[i] : src[d];
                out_q[i] = out_q[i] + (v * sc_q[n]);
                out_k[i] = out_k[i] + (v * sc_k[n]);
                out_v[i] = out_v[i] + (v * sc_v[n]);
            }
        }

        float ssq_q = 0.0f, ssq_k = 0.0f, ssq_v = 0.0f;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            ssq_q = ssq_q + (out_q[i] * out_q[i]);
            ssq_k = ssq_k + (out_k[i] * out_k[i]);
            ssq_v = ssq_v + (out_v[i] * out_v[i]);
        }
        float ir_q = ink5_rmsnorm_inv_rms_tg(ssq_q, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
        float ir_k = ink5_rmsnorm_inv_rms_tg(ssq_k, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
        float ir_v = ink5_rmsnorm_inv_rms_tg(ssq_v, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);

        device float*  x0 = ink5_pass_gate_x_ptr(args, 0u, tok, M);
        device float*  x1 = ink5_pass_gate_x_ptr(args, 1u, tok, M);
        device float*  x2 = ink5_pass_gate_x_ptr(args, 2u, tok, M);
        device bfloat* c0 = ink5_pass_gate_cat_ptr(args, 0u, tok, M);
        device bfloat* c1 = ink5_pass_gate_cat_ptr(args, 1u, tok, M);
        device bfloat* c2 = ink5_pass_gate_cat_ptr(args, 2u, tok, M);
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            x0[d] = out_q[i]; c0[d] = bfloat(out_q[i] * ir_q);
            x1[d] = out_k[i]; c1[d] = bfloat(out_k[i] * ir_k);
            x2[d] = out_v[i]; c2[d] = bfloat(out_v[i] * ir_v);
        }
    }

    device const float* prev_blocks = ink5_as_cptr<float>(args.va_prev_pass_blocks);
    device const float* s0  = ink5_attnres_block_cptr(prev_blocks, 0u, tok, M);
    device const float* s1  = ink5_attnres_block_cptr(prev_blocks, 1u, tok, M);
    device const float* mq0 = ink5_as_cptr<float>(desc.va_cross_pass_attn_mlp_q);
    device const float* mq1 = ink5_as_cptr<float>(desc.va_cross_pass_kv_q);
    device const float* mq2 = mq1 + INK5_D_MODEL;

    float v0[N_ELEMS], v1[N_ELEMS];
    float sq0 = 0.0f, sq1 = 0.0f;
    float dq0[3] = {0.0f, 0.0f, 0.0f};
    float dq1[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        uint32_t d = uint32_t(tid) + i * STRIDE;
        float a = s0[d];
        float b = s1[d];
        v0[i] = a;
        v1[i] = b;
        sq0 = sq0 + (a * a);
        sq1 = sq1 + (b * b);
        float q0 = mq0[d];
        float q1 = mq1[d];
        float q2 = mq2[d];
        dq0[0] = dq0[0] + (q0 * a);
        dq1[0] = dq1[0] + (q0 * b);
        dq0[1] = dq0[1] + (q1 * a);
        dq1[1] = dq1[1] + (q1 * b);
        dq0[2] = dq0[2] + (q2 * a);
        dq1[2] = dq1[2] + (q2 * b);
    }
    float ir0 = ink5_rmsnorm_inv_rms_tg(sq0, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    float ir1 = ink5_rmsnorm_inv_rms_tg(sq1, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);

    for (uint32_t lk = 0u; lk < 3u; ++lk) {
        float d0  = ink5_tg_sum_f32(dq0[lk], smem_red, sg_id, lane_id, NUM_SG);
        float d1  = ink5_tg_sum_f32(dq1[lk], smem_red, sg_id, lane_id, NUM_SG);
        float sc0 = (d0 * ir0) * INK5_INV_SQRT_D_MODEL;
        float sc1 = (d1 * ir1) * INK5_INV_SQRT_D_MODEL;
        float mx  = max(sc0, sc1);
        float e0  = ink5_exp(sc0 - mx);
        float e1  = ink5_exp(sc1 - mx);
        float inv = 1.0f / (e0 + e1);
        float w0  = (e0 * inv) * ir0;
        float w1  = (e1 * inv) * ir1;

        float m_vals[N_ELEMS];
        float sq_m = 0.0f;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            float mv = (v0[i] * w0) + (v1[i] * w1);
            m_vals[i] = mv;
            sq_m = sq_m + (mv * mv);
        }
        float ir_m = ink5_rmsnorm_inv_rms_tg(sq_m, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);

        device float*  md = ink5_pass_gate_m_ptr(args, lk, tok, M);
        device bfloat* cd = ink5_pass_gate_cat_ptr(args, lk, tok, M) + INK5_D_MODEL;
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            md[d] = m_vals[i];
            cd[d] = bfloat(m_vals[i] * ir_m);
        }
    }
}

template <uint32_t N_ELEMS, ushort NUM_SG>
inline void ink5_fused_pre_attn_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread const float* cur_x_regs)
{
    if (desc.has_controllers != 0u) {
        if ((args.flags & INK5_ARGS_FLAG_SPLIT_PASS_GATE) != 0u) {
            ink5_pass_gate_prep_3in_impl<N_ELEMS, NUM_SG>(desc, args, tok, tid, sg_id, lane_id, smem_red, cur_x_regs);
        }
    } else if (desc.is_3_input != 0u) {
        ink5_attn_res_3in_impl<N_ELEMS, NUM_SG>(desc, args, tok, tid, sg_id, lane_id, smem_red, cur_x_regs);
    } else {
        ink5_attn_res_1in_impl<N_ELEMS, NUM_SG>(desc, args, tok, tid, sg_id, lane_id, smem_red, cur_x_regs);
    }
}

// Grid: {M, 1, 1}, TG: {256, 1, 1}
kernel void inkling_pass_gate_prep_3in(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8]; // 32 B TGEM
    ink5_pass_gate_prep_3in_impl(desc, args, tgid, tid, sg_id, lane_id, smem_red);
}

// Stage 2: Multi-Core Coalesced Rank-64 Down Projection (8.0 KiB TGEM, T_M = 8, 0 ULP)
// Grid: {32 * K_sub, ceil(M/8), 1} (32 for MLP, 96 for 3In), TG: {64, 1, 1} (2 SGs x 32 lanes)
kernel void inkling_pass_gate_down(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 tgs                            [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup bfloat4 smem_cat[8][128]; // Exact 8,192 B = 8.0 KiB (4 TGs/core = 160 resident!)

    const uint32_t M        = args.num_tokens;
    const uint32_t m_base   = tgid.y * 8u;
    const bool is_m1_mlp64  = (M == 1u) && (tgs.x == 64u);
    const bool is_mlp       = (tgs.x == 32u) || is_m1_mlp64;
    const uint32_t local_k  = is_mlp ? 0u : (tgid.x / 32u);
    const uint32_t sub_kind = is_mlp ? 3u : local_k;
    const uint32_t row      = is_m1_mlp64
        ? tgid.x
        : ((is_mlp ? tgid.x : (tgid.x % 32u)) * 2u + uint32_t(sg_id));
    if (m_base >= M || row >= INK5_GATE_RANK) return;

    device const bfloat* w_down = nullptr;
    if      (sub_kind == 0u) w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_down);
    else if (sub_kind == 1u) w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_k_down);
    else if (sub_kind == 2u) w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_v_down);
    else                     w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_down);

    constexpr uint32_t D_VEC4          = INK5_D_MODEL / 4u;    // 576
    constexpr uint32_t CAT_VEC4_STRIDE = INK5_GATE_IN_DIM / 4u; // 1152
    device const bfloat4* row4 = reinterpret_cast<device const bfloat4*>(w_down)
                               + uint64_t(row) * uint64_t(CAT_VEC4_STRIDE);

    const uint32_t m_cnt = min(8u, M - m_base);
    if (m_cnt == 1u) {
        if (M == 1u && ((args.flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
            // 36-core MC ResidualAddCommitAttn768 / ResidualAddCommitMlp768 wrote x_ptr(local_k), m_ptr(local_k) & mc_part2[36][6] (0 cat_dst write/read!)
            device const float* mc_part2 = ink5_mc_part2_ptr(args);
            const uint32_t lk_off = local_k * 2u;
            float sq_x = 0.0f, sq_m = 0.0f;
            for (uint32_t g = 0u; g < 36u; ++g) {
                sq_x = sq_x + mc_part2[g * 6u + lk_off + 0u];
                sq_m = sq_m + mc_part2[g * 6u + lk_off + 1u];
            }
            float ir_x = ink5_rsqrt((sq_x / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
            float ir_m = ink5_rsqrt((sq_m / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
            device const float4* x4_ptr = reinterpret_cast<device const float4*>(
                ink5_pass_gate_x_ptr(args, local_k, 0u, 1u));
            device const float4* m4_ptr = reinterpret_cast<device const float4*>(
                ink5_pass_gate_m_ptr(args, local_k, 0u, 1u));
            float acc = 0.0f;
            static_assert((D_VEC4 % 64u) == 0u, "PassGateDown 2-way load-ahead expects D_VEC4 divisible by 64");
            for (uint32_t kv = uint32_t(lane_id); kv < D_VEC4; kv += 64u) {
                const bfloat4 wx0 = row4[kv];
                const bfloat4 wm0 = row4[kv + D_VEC4];
                const bfloat4 wx1 = row4[kv + 32u];
                const bfloat4 wm1 = row4[kv + 32u + D_VEC4];
                const float4  xv0 = float4(bfloat4(x4_ptr[kv] * ir_x));
                const float4  mv0 = float4(bfloat4(m4_ptr[kv] * ir_m));
                const float4  xv1 = float4(bfloat4(x4_ptr[kv + 32u] * ir_x));
                const float4  mv1 = float4(bfloat4(m4_ptr[kv + 32u] * ir_m));
                const float dx0 = ink5_dot4_nofma(float4(wx0), xv0);
                const float dm0 = ink5_dot4_nofma(float4(wm0), mv0);
                const float dx1 = ink5_dot4_nofma(float4(wx1), xv1);
                const float dm1 = ink5_dot4_nofma(float4(wm1), mv1);
                acc = (((acc + dx0) + dm0) + dx1) + dm1;
            }
            float s = ink5_simd_sum_f32(acc);
            if (lane_id == 0u) {
                ink5_pass_gate_h_ptr(args, local_k, 0u, 1u)[row] = s;
            }
            return;
        }
        device const bfloat4* cat4 = reinterpret_cast<device const bfloat4*>(
            ink5_pass_gate_cat_ptr(args, local_k, m_base, M));
        float acc = 0.0f;
        for (uint32_t kv = uint32_t(lane_id); kv < D_VEC4; kv += 32u) {
            float dx = ink5_dot4_nofma(float4(row4[kv]), float4(cat4[kv]));
            float dm = ink5_dot4_nofma(float4(row4[kv + D_VEC4]), float4(cat4[kv + D_VEC4]));
            acc = (acc + dx) + dm;
        }
        float s = ink5_simd_sum_f32(acc);
        if (lane_id == 0u) {
            ink5_pass_gate_h_ptr(args, local_k, m_base, M)[row] = s;
        }
        return;
    }

    device const bfloat4* cat_base4 = reinterpret_cast<device const bfloat4*>(
        ink5_pass_gate_cat_ptr(args, local_k, m_base, M));
    float h_acc[8];
    for (uint32_t t = 0u; t < 8u; ++t) {
        h_acc[t] = 0.0f;
    }
    // 9 coalesced 64-bfloat4 tiles (9 * 64 = 576 exact) -> exact same kv order as serial (0 ULP!)
    for (uint32_t tile = 0u; tile < 9u; ++tile) {
        const uint32_t kv_base = tile * 64u;
        for (uint32_t t = 0u; t < m_cnt; ++t) {
            device const bfloat4* tc4 = cat_base4 + uint64_t(t) * uint64_t(CAT_VEC4_STRIDE);
            smem_cat[t][tid]       = tc4[kv_base + uint32_t(tid)];
            smem_cat[t][64u + tid] = tc4[D_VEC4 + kv_base + uint32_t(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t kv_loc = sub * 32u + uint32_t(lane_id);
            const uint32_t kv     = kv_base + kv_loc;
            const float4 wx = float4(row4[kv]);
            const float4 wm = float4(row4[kv + D_VEC4]);
            for (uint32_t t = 0u; t < m_cnt; ++t) {
                float dx = ink5_dot4_nofma(wx, float4(smem_cat[t][kv_loc]));
                float dm = ink5_dot4_nofma(wm, float4(smem_cat[t][64u + kv_loc]));
                h_acc[t] = (h_acc[t] + dx) + dm;
            }
        }
        if (tile + 1u < 9u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint32_t t = 0u; t < m_cnt; ++t) {
        float s = ink5_simd_sum_f32(h_acc[t]);
        if (lane_id == 0u) {
            ink5_pass_gate_h_ptr(args, local_k, m_base + t, M)[row] = s;
        }
    }
}

// Stage 3: Multi-Core Coalesced Up Projections (W_forget, W_gain) + Gated Update (6.0 KiB TGEM, T_M = 8, 0 ULP)
// Grid: {36 * K_sub, ceil(M/8), 1} (36 for MLP, 108 for 3In), TG: {128, 1, 1} (8 half-warps x 16 lanes)
kernel void inkling_pass_gate_up(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 tgs                            [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]])
{
    (void)gdesc;
    threadgroup float smem_h[8][INK5_GATE_RANK]; // 2,048 B
    threadgroup float smem_pf[8][64];            // 2,048 B
    threadgroup float smem_pg[8][64];            // 2,048 B -> Total 6,144 B = 6.0 KiB (5 TGs/core = 200 resident!)

    const uint32_t M      = args.num_tokens;
    const uint32_t m_base = tgid.y * 8u;
    const bool is_mlp     = (tgs.x == 36u);
    const uint32_t local_k  = is_mlp ? 0u : (tgid.x / 36u);
    const uint32_t sub_kind = is_mlp ? 3u : local_k;
    const uint32_t d_blk    = is_mlp ? tgid.x : (tgid.x % 36u);
    if (m_base >= M || d_blk >= 36u) return;

    const uint32_t m_cnt = min(8u, M - m_base);
    device const float* h_src = ink5_pass_gate_h_ptr(args, local_k, m_base, M);
    const uint32_t h_elems = m_cnt * INK5_GATE_RANK;
    for (uint32_t idx = uint32_t(tid); idx < h_elems; idx += 128u) {
        smem_h[idx >> 6][idx & 63u] = h_src[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* w_forget = nullptr;
    device const bfloat* w_gain   = nullptr;
    if (sub_kind == 0u) {
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_gain);
    } else if (sub_kind == 1u) {
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_k_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_k_gain);
    } else if (sub_kind == 2u) {
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_v_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_v_gain);
    } else {
        w_forget = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_forget);
        w_gain   = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_gain);
    }

    device const bfloat4* wf4 = reinterpret_cast<device const bfloat4*>(w_forget);
    device const bfloat4* wg4 = reinterpret_cast<device const bfloat4*>(w_gain);
    const uint32_t hw_id  = uint32_t(tid >> 4);  // 0..7
    const uint32_t lane16 = uint32_t(tid & 15u); // 0..15
    const uint32_t h0     = lane16 * 4u;

    if (m_cnt == 1u) {
        const float4 my_h4 = float4(smem_h[0][h0], smem_h[0][h0 + 1u], smem_h[0][h0 + 2u], smem_h[0][h0 + 3u]);
        device float*       x_row = ink5_pass_gate_x_ptr(args, local_k, m_base, M);
        device const float* m_row = ink5_pass_gate_m_ptr(args, local_k, m_base, M);
        float my_sq = 0.0f;
        for (uint32_t r_step = 0u; r_step < 64u; r_step += 8u) {
            const uint32_t d_row = d_blk * 64u + r_step + hw_id;
            const uint64_t idx4  = uint64_t(d_row) * uint64_t(INK5_GATE_RANK / 4u) + uint64_t(lane16);
            float pf = ink5_dot4_nofma(float4(wf4[idx4]), my_h4);
            float pg = ink5_dot4_nofma(float4(wg4[idx4]), my_h4);
            pf = pf + simd_shuffle_xor(pf, 8);
            pf = pf + simd_shuffle_xor(pf, 4);
            pf = pf + simd_shuffle_xor(pf, 2);
            pf = pf + simd_shuffle_xor(pf, 1);
            pg = pg + simd_shuffle_xor(pg, 8);
            pg = pg + simd_shuffle_xor(pg, 4);
            pg = pg + simd_shuffle_xor(pg, 2);
            pg = pg + simd_shuffle_xor(pg, 1);
            if (lane16 == 0u) {
                float forget  = ink5_tanh(pf);
                float gain    = ink5_tanh(pg);
                float one_m_f = 1.0f - forget;
                float tx = one_m_f * x_row[d_row];
                float tm = gain * m_row[d_row];
                float g_out = tx + tm;
                x_row[d_row] = g_out;
                my_sq = my_sq + (g_out * g_out);
            }
        }
        if (M == 1u && ((args.flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
            if (lane16 == 0u) {
                smem_pf[0][hw_id] = my_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float blk_sq = 0.0f;
                for (uint32_t h = 0u; h < 8u; ++h) {
                    blk_sq = blk_sq + smem_pf[0][h];
                }
                ink5_mc_pg_sq_ptr(args)[local_k * 36u + d_blk] = blk_sq;
            }
        }
        return;
    }

    for (uint32_t r_step = 0u; r_step < 64u; r_step += 8u) {
        const uint32_t d_row = d_blk * 64u + r_step + hw_id;
        const uint64_t idx4  = uint64_t(d_row) * uint64_t(INK5_GATE_RANK / 4u) + uint64_t(lane16);
        const float4 wf = float4(wf4[idx4]);
        const float4 wg = float4(wg4[idx4]);
        for (uint32_t t = 0u; t < m_cnt; ++t) {
            const float4 my_h4 = float4(smem_h[t][h0], smem_h[t][h0 + 1u], smem_h[t][h0 + 2u], smem_h[t][h0 + 3u]);
            float pf = ink5_dot4_nofma(wf, my_h4);
            float pg = ink5_dot4_nofma(wg, my_h4);
            pf = pf + simd_shuffle_xor(pf, 8);
            pf = pf + simd_shuffle_xor(pf, 4);
            pf = pf + simd_shuffle_xor(pf, 2);
            pf = pf + simd_shuffle_xor(pf, 1);
            pg = pg + simd_shuffle_xor(pg, 8);
            pg = pg + simd_shuffle_xor(pg, 4);
            pg = pg + simd_shuffle_xor(pg, 2);
            pg = pg + simd_shuffle_xor(pg, 1);
            if (lane16 == 0u) {
                smem_pf[t][r_step + hw_id] = pf;
                smem_pg[t][r_step + hw_id] = pg;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% cacheline-coalesced 64-wide epilogue across all 128 threads (2 tokens in parallel, 0 ULP!)
    device float*       x_base     = ink5_pass_gate_x_ptr(args, local_k, m_base, M);
    device const float* m_base_ptr = ink5_pass_gate_m_ptr(args, local_k, m_base, M);
    const uint32_t col   = uint32_t(tid & 63u);
    const uint32_t t_sub = uint32_t(tid >> 6);
    const uint32_t d_col = d_blk * 64u + col;
    for (uint32_t t = t_sub; t < m_cnt; t += 2u) {
        const uint64_t off = uint64_t(t) * uint64_t(INK5_D_MODEL) + uint64_t(d_col);
        float forget  = ink5_tanh(smem_pf[t][col]);
        float gain    = ink5_tanh(smem_pg[t][col]);
        float one_m_f = 1.0f - forget;
        float tx = one_m_f * x_base[off];
        float tm = gain * m_base_ptr[off];
        x_base[off] = tx + tm;
    }
}

// Stage 4: Post-Gate RMSNorm -> BF16
// Dual-PSO occupancy split:
//   - M > 16  : pure <9u, 8u>  ({256, 1, 1}, 32 B TGEM, 4 TGs/core = 32/32 warps/core, 0 ULP!)
//   - M <= 16 : pure <3u, 24u> ({768, 1, 1}, 96 B TGEM, 3x warp MLP & zero spills when grid < 40 cores!)
template <uint32_t N_ELEMS, ushort NUM_SG>
inline void ink5_pass_gate_norm_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 tgs,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");

    const uint32_t M   = args.num_tokens;
    const uint32_t tok = tgid.x;
    if (tok >= M) return;

    const bool is_mlp       = (tgs.y == 1u);
    const uint32_t local_k  = is_mlp ? 0u : tgid.y;
    const uint32_t sub_kind = is_mlp ? 3u : local_k;

    device const bfloat* out_norm = nullptr;
    device bfloat*       out_dst  = nullptr;
    if (sub_kind == 0u) {
        out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_q_input_norm : desc.va_attn_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    } else if (sub_kind == 1u) {
        out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_k_input_norm : desc.va_attn_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_x_k) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    } else if (sub_kind == 2u) {
        out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_v_input_norm : desc.va_attn_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_x_v) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    } else {
        out_norm = ink5_as_cptr<bfloat>(desc.va_mlp_norm);
        out_dst  = ink5_as_ptr<bfloat>(args.va_moe_in) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    }

    device const float* gated_src = ink5_pass_gate_x_ptr(args, local_k, tok, M);
    float gated[N_ELEMS];
    float sq_out = 0.0f;
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        uint32_t d = uint32_t(tid) + i * STRIDE;
        float g_out = gated_src[d];
        gated[i] = g_out;
        sq_out = sq_out + (g_out * g_out);
    }
    float ir_out = ink5_rmsnorm_inv_rms_tg(sq_out, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
    for (uint32_t i = 0u; i < N_ELEMS; ++i) {
        uint32_t d = uint32_t(tid) + i * STRIDE;
        float y = (gated[i] * ir_out) * float(out_norm[d]);
        out_dst[d] = bfloat(y);
    }
}

// Grid: {M, K_sub, 1}, TG: {256, 1, 1} (M > 16)
kernel void inkling_pass_gate_norm(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 tgs                            [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8]; // 32 B TGEM
    ink5_pass_gate_norm_impl<9u, 8u>(desc, args, tgid, tgs, tid, sg_id, lane_id, smem_red);
}

// Grid: {M, K_sub, 1}, TG: {768, 1, 1} (M <= 16, pure <3, 24> zero-spill PSO)
// Or Grid: {36, K_sub, 1}, TG: {64, 1, 1} (M == 1 MC_RESIDUAL: 0-barrier 36/108-core RMSNorm!)
kernel void inkling_pass_gate_norm_768(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 tgs                            [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    if (args.num_tokens == 1u && tgs.x == 36u && ((args.flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
        const uint32_t c = tgid.x * 64u + uint32_t(tid);
        if (c >= INK5_D_MODEL) return;
        const bool is_mlp       = (tgs.y == 1u);
        const uint32_t local_k  = is_mlp ? 0u : tgid.y;
        const uint32_t sub_kind = is_mlp ? 3u : local_k;

        device const bfloat* out_norm = nullptr;
        device bfloat*       out_dst  = nullptr;
        if (sub_kind == 0u) {
            out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_q_input_norm : desc.va_attn_norm);
            out_dst  = ink5_as_ptr<bfloat>(args.va_x_q);
        } else if (sub_kind == 1u) {
            out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_k_input_norm : desc.va_attn_norm);
            out_dst  = ink5_as_ptr<bfloat>(args.va_x_k);
        } else if (sub_kind == 2u) {
            out_norm = ink5_as_cptr<bfloat>(desc.is_global != 0u ? desc.va_v_input_norm : desc.va_attn_norm);
            out_dst  = ink5_as_ptr<bfloat>(args.va_x_v);
        } else {
            out_norm = ink5_as_cptr<bfloat>(desc.va_mlp_norm);
            out_dst  = ink5_as_ptr<bfloat>(args.va_moe_in);
        }

        device const float* mc_pg_sq = ink5_mc_pg_sq_ptr(args) + local_k * 36u;
        float sum_sq = 0.0f;
        for (uint32_t g = 0u; g < 36u; ++g) {
            sum_sq = sum_sq + mc_pg_sq[g];
        }
        float ir_out = ink5_rsqrt((sum_sq / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
        device const float* gated_src = ink5_pass_gate_x_ptr(args, local_k, 0u, 1u);
        out_dst[c] = bfloat((gated_src[c] * ir_out) * float(out_norm[c]));
        return;
    }
    threadgroup float smem_red[24]; // 96 B TGEM
    ink5_pass_gate_norm_impl<3u, 24u>(desc, args, tgid, tgs, tid, sg_id, lane_id, smem_red);
}

// =============================================================================
// 5. sconv_k4_static_48tg / inkling_sconv_residual
//    48-TG Static SConv(k=4) managing all 192 per-visit BF16 states (1,872 KiB/seq)
//    Exact formula (ref/inkling_ref.py:401-404):
//      conv = w[c,0]*x[t-3] + w[c,1]*x[t-2] + w[c,2]*x[t-1] + w[c,3]*x[t]
//      out  = (conv + x[t]) / sqrt(5)
// =============================================================================

inline void ink5_sconv_residual_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    bool is_mlp,
    uint2 tgid,
    uint2 grid_tgs,
    ushort tid)
{
    // Supports both {36, B_seq, 1} x {64, 1, 1} (36*64=2304, 0 idle lanes) and legacy {48, M, 1} x {128, 1, 1}
    const uint32_t ch_per_tg = (grid_tgs.x == 36u) ? 64u : 48u;
    if (tgid.x >= grid_tgs.x || uint32_t(tid) >= ch_per_tg) return;
    const uint32_t c = tgid.x * ch_per_tg + uint32_t(tid);
    if (c >= INK5_D_MODEL) return;

    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    const uint32_t conv_idx = is_mlp ? 3u : 2u;
    device const bfloat* w_ptr = ink5_as_cptr<bfloat>(is_mlp ? desc.va_mlp_sconv : desc.va_attn_sconv);

    const float w0 = float(w_ptr[c * 4u + 0u]);
    const float w1 = float(w_ptr[c * 4u + 1u]);
    const float w2 = float(w_ptr[c * 4u + 2u]);
    const float w3 = float(w_ptr[c * 4u + 3u]);

    device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);

    // Parallel {36, M, 1} O(1) FIR path: keeps args.va_sublayer_out read-only and writes to dead AttnRes slot 6!
    if ((args.flags & INK5_ARGS_FLAG_PARALLEL_SCONV) != 0u) {
        const uint32_t M   = args.num_tokens;
        const uint32_t tok = tgid.y;
        if (tok >= M) return;

        const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
        const bool same1      = (tok >= 1u) && (token_seqs == nullptr || token_seqs[tok - 1u] == seq_id);
        const bool same2      = same1 && (tok >= 2u) && (token_seqs == nullptr || token_seqs[tok - 2u] == seq_id);
        const bool same3      = same2 && (tok >= 3u) && (token_seqs == nullptr || token_seqs[tok - 3u] == seq_id);
        const bool is_run_end = (tok + 1u >= M) || (token_seqs != nullptr && token_seqs[tok + 1u] != seq_id);

        device const float* sub_out = ink5_as_cptr<float>(args.va_sublayer_out);
        device bfloat* state_c = nullptr;
        if (!same3 || (!same1 && is_run_end)) {
            device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx);
            if (state_base != nullptr) {
                state_c = state_base + uint64_t(c) * 3u;
            }
        }

        const uint64_t idx = uint64_t(tok) * uint64_t(INK5_D_MODEL) + uint64_t(c);
        const float xt = sub_out[idx];
        if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
            device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                              + (uint64_t(desc.sconv_state_idx) * uint64_t(M) + uint64_t(tok)) * 6656ull;
            tr[(is_mlp ? 4352u : 2048u) + c] = bfloat(xt);
        }

        const float h2 = same1
            ? sub_out[uint64_t(tok - 1u) * uint64_t(INK5_D_MODEL) + uint64_t(c)]
            : ((state_c != nullptr) ? float(state_c[2]) : 0.0f);
        const float h1 = same2
            ? sub_out[uint64_t(tok - 2u) * uint64_t(INK5_D_MODEL) + uint64_t(c)]
            : (same1
                ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
                : ((state_c != nullptr) ? float(state_c[1]) : 0.0f));
        const float h0 = same3
            ? sub_out[uint64_t(tok - 3u) * uint64_t(INK5_D_MODEL) + uint64_t(c)]
            : (same2
                ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
                : (same1
                    ? ((state_c != nullptr) ? float(state_c[1]) : 0.0f)
                    : ((state_c != nullptr) ? float(state_c[0]) : 0.0f)));

        const float p0 = w0 * h0;
        const float p1 = w1 * h1;
        const float p2 = w2 * h2;
        const float p3 = w3 * xt;
        const float conv_sum = (p0 + p1) + (p2 + p3);
        const float y = (conv_sum + xt) * INK5_INV_SQRT_5;

        device float* blocks = ink5_as_ptr<float>(args.va_attn_res_blocks);
        ink5_attnres_block_ptr(blocks, 6u, tok, M)[c] = float(bfloat(y));

        // Stash run-end tail per-tok into dead blocks[5] & blocks[7] so ResidualAddCommit commits SConv state
        // strictly per-tok without reading va_sublayer_out (enabling fuse_pre_attn at M == max_chunk_tokens!).
        if (same1 && is_run_end) {
            reinterpret_cast<device bfloat2*>(ink5_attnres_block_ptr(blocks, 5u, tok, M))[c] =
                bfloat2(bfloat(h1), bfloat(h2));
            reinterpret_cast<device bfloat*>(ink5_attnres_block_ptr(blocks, 7u, tok, M))[c] = bfloat(xt);
        }

        // Race-free SConv state commit for run_len == 1; run_len >= 2 committed in ResidualAddCommit!
        if (!same1 && is_run_end && state_c != nullptr) {
            state_c[0] = bfloat(h1);
            state_c[1] = bfloat(h2);
            state_c[2] = bfloat(xt);
        }
        return;
    }

    uint32_t seq_id = 0u, tok_start = 0u, tok_end = 0u;
    if (!ink5_resolve_seq_token_span(token_seqs, args.num_tokens, args.num_seqs,
                                     tgid.y, grid_tgs.y, seq_id, tok_start, tok_end)) {
        return;
    }

    device float* sub_out = ink5_as_ptr<float>(args.va_sublayer_out);
    device bfloat* state_c = nullptr;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx);
    if (state_base != nullptr) {
        state_c = state_base + uint64_t(c) * 3u;
        h0 = float(state_c[0]); // x[t - 3]
        h1 = float(state_c[1]); // x[t - 2]
        h2 = float(state_c[2]); // x[t - 1]
    }

    for (uint32_t t = tok_start; t < tok_end; ++t) {
        uint64_t idx = uint64_t(t) * uint64_t(INK5_D_MODEL) + uint64_t(c);
        float xt = sub_out[idx];
        if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
            device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                              + (uint64_t(desc.sconv_state_idx) * uint64_t(args.num_tokens) + uint64_t(t)) * 6656ull;
            tr[(is_mlp ? 4352u : 2048u) + c] = bfloat(xt);
        }
        float p0 = w0 * h0;
        float p1 = w1 * h1;
        float p2 = w2 * h2;
        float p3 = w3 * xt;
        float conv_sum = (p0 + p1) + (p2 + p3);
        float y = (conv_sum + xt) * INK5_INV_SQRT_5;
        sub_out[idx] = float(bfloat(y));
        h0 = h1;
        h1 = h2;
        h2 = xt;
    }

    if (state_c != nullptr) {
        state_c[0] = bfloat(h0);
        state_c[1] = bfloat(h1);
        state_c[2] = bfloat(h2);
    }
}

kernel void inkling_sconv_attn(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    // 36-core M==1 fused SConvAttn + Post-Attn residual commit + Pass-1 AttnRes/MsgBank partial reductions!
    if (args.num_tokens == 1u && grid_tgs.x == 36u && ((args.flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
        threadgroup float smem_mc[2][14]; // 112 B TGEM
        const uint32_t c = tgid.x * 64u + uint32_t(tid);
        if (tgid.x >= 36u || c >= INK5_D_MODEL) return;

        device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
        const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[0] : 0u;
        device const bfloat* w_ptr = ink5_as_cptr<bfloat>(desc.va_attn_sconv);
        const float w0 = float(w_ptr[c * 4u + 0u]);
        const float w1 = float(w_ptr[c * 4u + 1u]);
        const float w2 = float(w_ptr[c * 4u + 2u]);
        const float w3 = float(w_ptr[c * 4u + 3u]);

        device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
        device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), 2u);
        device bfloat* state_c    = (state_base != nullptr) ? (state_base + uint64_t(c) * 3u) : nullptr;
        const float h0 = (state_c != nullptr) ? float(state_c[0]) : 0.0f;
        const float h1 = (state_c != nullptr) ? float(state_c[1]) : 0.0f;
        const float h2 = (state_c != nullptr) ? float(state_c[2]) : 0.0f;

        device float* sub_out = ink5_as_ptr<float>(args.va_sublayer_out);
        const float xt = sub_out[c];
        if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
            device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                              + uint64_t(desc.sconv_state_idx) * 6656ull;
            tr[2048u + c] = bfloat(xt);
        }
        const float conv_sum = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * xt));
        const float d_val    = float(bfloat((conv_sum + xt) * INK5_INV_SQRT_5));
        sub_out[c] = d_val;
        if (state_c != nullptr) {
            state_c[0] = bfloat(h1);
            state_c[1] = bfloat(h2);
            state_c[2] = bfloat(xt);
        }

        // Post-Attn residual commit (matches ink5_residual_add_commit_impl!)
        const uint32_t phys        = uint32_t(desc.physical_layer_id);
        const bool is_boundary     = ((phys % INK5_ATTNRES_BLOCK_LAYERS) == 0u);
        const uint32_t commit_slot = phys / INK5_ATTNRES_BLOCK_LAYERS;
        device float* x_res        = ink5_as_ptr<float>(args.va_x_residual);
        device float* blocks       = ink5_as_ptr<float>(args.va_attn_res_blocks);
        const float old_x = x_res[c];
        float cur_x;
        if (is_boundary) {
            ink5_attnres_block_ptr(blocks, commit_slot, 0u, 1u)[c] = old_x;
            x_res[c] = d_val;
            cur_x    = d_val;
        } else {
            cur_x    = old_x + d_val;
            x_res[c] = cur_x;
        }

        // Pass-1 Pre-MLP Block AttnRes partial sums across the 2 warps of this 64-ch TG
        const uint32_t nb      = ink5_pre_mlp_num_blocks(phys);
        const uint32_t total_n = nb + 1u;
        device const float* mlp_q = ink5_as_cptr<float>(desc.va_attn_res_mlp_q);
        const float qv = mlp_q[c];
        for (uint32_t n = 0u; n < total_n; ++n) {
            float v = (n == nb)
                ? cur_x
                : ((is_boundary && n == commit_slot)
                    ? old_x
                    : ink5_attnres_block_cptr(blocks, n, 0u, 1u)[c]);
            float sg_sq  = ink5_simd_sum_f32(v * v);
            float sg_dot = ink5_simd_sum_f32(qv * v);
            if (lane_id == 0u) {
                smem_mc[sg_id][2u * n + 0u] = sg_sq;
                smem_mc[sg_id][2u * n + 1u] = sg_dot;
            }
        }

        const bool has_ctrl = (desc.has_controllers != 0u) &&
            ((args.flags & INK5_ARGS_FLAG_SPLIT_PASS_GATE) != 0u) &&
            (args.va_moe_slot_buf != nullptr);
        if (has_ctrl) {
            device const float* prev_blocks = ink5_as_cptr<float>(args.va_prev_pass_blocks);
            device const float* msg_q = ink5_as_cptr<float>(desc.va_cross_pass_attn_mlp_q) + INK5_D_MODEL;
            const float qm = msg_q[c];
            const float a  = ink5_attnres_block_cptr(prev_blocks, 0u, 0u, 1u)[c];
            const float b  = ink5_attnres_block_cptr(prev_blocks, 1u, 0u, 1u)[c];
            float sg_sq0 = ink5_simd_sum_f32(a * a);
            float sg_d0  = ink5_simd_sum_f32(qm * a);
            float sg_sq1 = ink5_simd_sum_f32(b * b);
            float sg_d1  = ink5_simd_sum_f32(qm * b);
            if (lane_id == 0u) {
                const uint32_t m_off = 2u * total_n;
                smem_mc[sg_id][m_off + 0u] = sg_sq0;
                smem_mc[sg_id][m_off + 1u] = sg_d0;
                smem_mc[sg_id][m_off + 2u] = sg_sq1;
                smem_mc[sg_id][m_off + 3u] = sg_d1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t n_reds = 2u * total_n + (has_ctrl ? 4u : 0u);
        if (uint32_t(tid) < n_reds) {
            ink5_mc_part1_ptr(args)[tgid.x * 32u + uint32_t(tid)] = smem_mc[0][tid] + smem_mc[1][tid];
        }
        return;
    }
    ink5_sconv_residual_impl(desc, args, false, tgid, grid_tgs, tid);
}

kernel void inkling_sconv_mlp(
    constant LayerDescriptor* desc_arr   [[buffer(0)]],
    constant Ink5VisitArgs* args_arr     [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    device float* prelude_hidden         [[buffer(3)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    // 36-core M==1 fused SConvMlp + Post-MLP residual commit + next Pre-Attn Pass-1 AttnRes/MsgBank partial reductions!
    if (args_arr[0].num_tokens == 1u && grid_tgs.x == 36u && ((args_arr[0].flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
        threadgroup float smem_mc[2][28]; // 224 B TGEM
        const uint32_t c = tgid.x * 64u + uint32_t(tid);
        if (tgid.x >= 36u || c >= INK5_D_MODEL) return;

        constant LayerDescriptor& desc = desc_arr[0];
        constant Ink5VisitArgs&   args = args_arr[0];

        device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
        const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[0] : 0u;
        device const bfloat* w_ptr = ink5_as_cptr<bfloat>(desc.va_mlp_sconv);
        const float w0 = float(w_ptr[c * 4u + 0u]);
        const float w1 = float(w_ptr[c * 4u + 1u]);
        const float w2 = float(w_ptr[c * 4u + 2u]);
        const float w3 = float(w_ptr[c * 4u + 3u]);

        device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
        device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), 3u);
        device bfloat* state_c    = (state_base != nullptr) ? (state_base + uint64_t(c) * 3u) : nullptr;
        const float h0 = (state_c != nullptr) ? float(state_c[0]) : 0.0f;
        const float h1 = (state_c != nullptr) ? float(state_c[1]) : 0.0f;
        const float h2 = (state_c != nullptr) ? float(state_c[2]) : 0.0f;

        device float* sub_out = ink5_as_ptr<float>(args.va_sublayer_out);
        const float xt = sub_out[c];
        if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
            device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                              + uint64_t(desc.sconv_state_idx) * 6656ull;
            tr[4352u + c] = bfloat(xt);
        }
        const float conv_sum = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * xt));
        const float d_val    = float(bfloat((conv_sum + xt) * INK5_INV_SQRT_5));
        sub_out[c] = d_val;
        if (state_c != nullptr) {
            state_c[0] = bfloat(h1);
            state_c[1] = bfloat(h2);
            state_c[2] = bfloat(xt);
        }

        // Exact Post-MLP residual commit (matches ink5_residual_add_commit_impl for tok=0, M=1)
        const uint32_t phys  = uint32_t(desc.physical_layer_id);
        device float* x_res  = ink5_as_ptr<float>(args.va_x_residual);
        device float* blocks = ink5_as_ptr<float>(args.va_attn_res_blocks);
        const float nh = float(bfloat(x_res[c] + d_val));
        x_res[c] = nh;
        float cur_x = nh;

        if (desc.dspark_tap_slot >= 0 && ((args.flags & INK5_ARGS_FLAG_CAPTURE_TAPS) != 0u) &&
            args.va_dspark_tap_buf != nullptr)
        {
            device bfloat* tap_dst = ink5_as_ptr<bfloat>(args.va_dspark_tap_buf)
                                   + uint64_t(desc.dspark_tap_slot) * uint64_t(INK5_D_MODEL);
            tap_dst[c] = bfloat(nh);
        }

        if (phys == (INK5_CORE_START - 1u)) {
            if (prelude_hidden != nullptr) {
                prelude_hidden[c] = nh;
            } else if (args.active_num_passes >= 2u) {
                ink5_attnres_block_ptr(blocks, 4u, 0u, 1u)[c] = nh;
            }
        }

        bool did_core_reset = false;
        float a_prev = 0.0f;
        if (desc.stage == INK5_STAGE_CORE && phys == (INK5_CORE_END - 1u) &&
            (uint32_t(desc.pass_idx) + 1u) < args.active_num_passes)
        {
            device const float* blk_l11  = ink5_attnres_block_cptr(blocks, 2u, 0u, 1u);
            device const float* prel_src = (prelude_hidden != nullptr)
                ? prelude_hidden
                : ink5_attnres_block_cptr(blocks, 4u, 0u, 1u);
            device float* prev_blocks    = ink5_as_ptr<float>(args.va_prev_pass_blocks);
            const float px = prel_src[c];
            a_prev = blk_l11[c];
            ink5_attnres_block_ptr(prev_blocks, 0u, 0u, 1u)[c] = a_prev;
            ink5_attnres_block_ptr(prev_blocks, 1u, 0u, 1u)[c] = nh;
            x_res[c] = px;
            cur_x    = px;
            did_core_reset = true;
        }

        if (phys == (INK5_N_PHYSICAL_LAYERS - 1u) && args.active_num_passes >= 2u) {
            ink5_attnres_block_ptr(blocks, 4u, 0u, 1u)[c] = nh;
        }

        // Fused next-visit Pre-Attn Pass-1 Block AttnRes + MsgBank partial reductions
        if ((args.flags & INK5_ARGS_FLAG_FUSE_NEXT_PRE_ATTN) != 0u) {
            constant LayerDescriptor& ndesc = desc_arr[1];
            constant Ink5VisitArgs&   nargs = args_arr[1];
            const uint32_t nphys   = uint32_t(ndesc.physical_layer_id);
            const uint32_t nb      = ink5_pre_attn_num_blocks(nphys);
            const uint32_t total_n = nb + 1u;
            const bool has_ctrl = (ndesc.has_controllers != 0u) &&
                ((nargs.flags & INK5_ARGS_FLAG_SPLIT_PASS_GATE) != 0u) &&
                (nargs.va_moe_slot_buf != nullptr);
            const bool is_3q = (ndesc.has_controllers != 0u)
                ? (ndesc.is_global != 0u)
                : (ndesc.is_3_input != 0u);

            device const float* q_all = ink5_as_cptr<float>(ndesc.va_attn_res_attn_q);
            if (!is_3q) {
                const float q0 = q_all[c];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    const float v = (n == nb) ? cur_x : ink5_attnres_block_cptr(blocks, n, 0u, 1u)[c];
                    const float sg_sq = ink5_simd_sum_f32(v * v);
                    const float sg_d0 = ink5_simd_sum_f32(q0 * v);
                    if (lane_id == 0u) {
                        smem_mc[sg_id][2u * n + 0u] = sg_sq;
                        smem_mc[sg_id][2u * n + 1u] = sg_d0;
                    }
                }
            } else {
                const float q0 = q_all[c];
                const float q1 = q_all[c + INK5_D_MODEL];
                const float q2 = q_all[c + 2u * INK5_D_MODEL];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    const float v = (n == nb) ? cur_x : ink5_attnres_block_cptr(blocks, n, 0u, 1u)[c];
                    const float sg_sq = ink5_simd_sum_f32(v * v);
                    const float sg_d0 = ink5_simd_sum_f32(q0 * v);
                    const float sg_d1 = ink5_simd_sum_f32(q1 * v);
                    const float sg_d2 = ink5_simd_sum_f32(q2 * v);
                    if (lane_id == 0u) {
                        smem_mc[sg_id][4u * n + 0u] = sg_sq;
                        smem_mc[sg_id][4u * n + 1u] = sg_d0;
                        smem_mc[sg_id][4u * n + 2u] = sg_d1;
                        smem_mc[sg_id][4u * n + 3u] = sg_d2;
                    }
                }
            }

            const uint32_t m_off = (is_3q ? 4u : 2u) * total_n;
            if (has_ctrl) {
                device const float* prev_blocks = ink5_as_cptr<float>(nargs.va_prev_pass_blocks);
                const float a = did_core_reset ? a_prev : ink5_attnres_block_cptr(prev_blocks, 0u, 0u, 1u)[c];
                const float b = did_core_reset ? nh     : ink5_attnres_block_cptr(prev_blocks, 1u, 0u, 1u)[c];
                device const float* mq0 = ink5_as_cptr<float>(ndesc.va_cross_pass_attn_mlp_q);
                device const float* mq1 = ink5_as_cptr<float>(ndesc.va_cross_pass_kv_q);
                device const float* mq2 = mq1 + INK5_D_MODEL;
                const float qm0 = mq0[c];
                const float qm1 = mq1[c];
                const float qm2 = mq2[c];
                const float sg_sq0 = ink5_simd_sum_f32(a * a);
                const float sg_sq1 = ink5_simd_sum_f32(b * b);
                const float sg_d0a = ink5_simd_sum_f32(qm0 * a);
                const float sg_d0b = ink5_simd_sum_f32(qm0 * b);
                const float sg_d1a = ink5_simd_sum_f32(qm1 * a);
                const float sg_d1b = ink5_simd_sum_f32(qm1 * b);
                const float sg_d2a = ink5_simd_sum_f32(qm2 * a);
                const float sg_d2b = ink5_simd_sum_f32(qm2 * b);
                if (lane_id == 0u) {
                    smem_mc[sg_id][m_off + 0u] = sg_sq0;
                    smem_mc[sg_id][m_off + 1u] = sg_sq1;
                    smem_mc[sg_id][m_off + 2u] = sg_d0a;
                    smem_mc[sg_id][m_off + 3u] = sg_d0b;
                    smem_mc[sg_id][m_off + 4u] = sg_d1a;
                    smem_mc[sg_id][m_off + 5u] = sg_d1b;
                    smem_mc[sg_id][m_off + 6u] = sg_d2a;
                    smem_mc[sg_id][m_off + 7u] = sg_d2b;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint32_t n_reds = m_off + (has_ctrl ? 8u : 0u);
            if (uint32_t(tid) < n_reds) {
                ink5_mc_part1_ptr(nargs)[tgid.x * 32u + uint32_t(tid)] = smem_mc[0][tid] + smem_mc[1][tid];
            }
        }
        return;
    }
    ink5_sconv_residual_impl(desc_arr[0], args_arr[0], true, tgid, grid_tgs, tid);
}

kernel void sconv_k4_static_48tg(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]])
{
    (void)gdesc;
    bool is_mlp = (args.flags & INK5_ARGS_FLAG_SUBSTAGE_MLP) != 0u;
    ink5_sconv_residual_impl(desc, args, is_mlp, tgid, grid_tgs, tid);
}

// =============================================================================
// 6. inkling_sconv_kv_static_vnorm (Local SWA Layers: Static k/v_sconv +
//    K L2-Clip + Gamma-Free ValueNorm + T1/BF16 SWA Ring KV Store)
//    Grid: {16..48, M_or_B, 1}, TG: {128, 1, 1}
//    tgid.x in 0..7 -> K head h_kv; tgid.x in 8..15 -> V head h_kv
// =============================================================================

inline void ink5_sconv_kv_static_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 grid_tgs,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red)
{
    (void)grid_tgs;
    const uint32_t M   = args.num_tokens;
    const uint32_t tok = tgid.y;
    if (tgid.x >= 16u || tok >= M || tid >= INK5_HEAD_DIM) return;

    const bool is_k         = (tgid.x < 8u);
    const uint32_t h_kv     = is_k ? tgid.x : (tgid.x - 8u);
    const uint32_t conv_idx = is_k ? 0u : 1u;
    const uint32_t c        = h_kv * INK5_HEAD_DIM + uint32_t(tid);

    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
    const bool same1      = (tok >= 1u) && (token_seqs == nullptr || token_seqs[tok - 1u] == seq_id);
    const bool same2      = same1 && (tok >= 2u) && (token_seqs == nullptr || token_seqs[tok - 2u] == seq_id);
    const bool same3      = same2 && (tok >= 3u) && (token_seqs == nullptr || token_seqs[tok - 3u] == seq_id);
    const bool is_run_end = (tok + 1u >= M) || (token_seqs != nullptr && token_seqs[tok + 1u] != seq_id);

    device const bfloat* w_ptr = ink5_as_cptr<bfloat>(is_k ? desc.va_k_sconv_w : desc.va_v_sconv_w);
    device bfloat* kv_buf      = ink5_as_ptr<bfloat>(is_k ? args.va_k_buf : args.va_v_buf);

    const float w0 = float(w_ptr[c * 4u + 0u]);
    const float w1 = float(w_ptr[c * 4u + 1u]);
    const float w2 = float(w_ptr[c * 4u + 2u]);
    const float w3 = float(w_ptr[c * 4u + 3u]);

    device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
    device bfloat* state_c = nullptr;
    if (!same3 || (!same1 && is_run_end)) {
        device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx);
        if (state_base != nullptr) {
            state_c = state_base + uint64_t(c) * 3u;
        }
    }

    const uint64_t idx = uint64_t(tok) * uint64_t(INK5_KV_DIM) + uint64_t(c);
    const float xt = float(kv_buf[idx]);
    const float h2 = same1
        ? float(kv_buf[uint64_t(tok - 1u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
        : ((state_c != nullptr) ? float(state_c[2]) : 0.0f);
    const float h1 = same2
        ? float(kv_buf[uint64_t(tok - 2u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
        : (same1
            ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
            : ((state_c != nullptr) ? float(state_c[1]) : 0.0f));
    const float h0 = same3
        ? float(kv_buf[uint64_t(tok - 3u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
        : (same2
            ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
            : (same1
                ? ((state_c != nullptr) ? float(state_c[1]) : 0.0f)
                : ((state_c != nullptr) ? float(state_c[0]) : 0.0f)));

    float conv_sum = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * xt));
    float y_conv   = float(bfloat((conv_sum + xt) * INK5_INV_SQRT_5));

    // Post-SConv per-head normalization:
    //   K: unweighted L2-Clip (threshold = 16*sqrt(2) = 22.627416997969522)
    //   V: Gamma-free ValueNorm (unweighted RMSNorm, eps = 1e-6)
    float sum_sq = ink5_tg_sum_f32(y_conv * y_conv, smem_red, sg_id, lane_id, 4u);
    float y_norm = 0.0f;
    if (is_k) {
        float clip = ink5_l2_clip_scale(sum_sq, INK5_QK_L2_CLIP_THRESH);
        y_norm = y_conv * clip;
    } else {
        float inv_rms = ink5_rsqrt((sum_sq / float(INK5_HEAD_DIM)) + INK5_RMS_NORM_EPS);
        y_norm = y_conv * inv_rms;
    }
    float y_bf16 = float(bfloat(y_norm));
    if (kv_meta == nullptr && M == 1u) {
        kv_buf[idx] = bfloat(y_bf16);
    }

    uint32_t pos = (token_pos != nullptr) ? token_pos[tok] : tok;
    const bool linear_swa = (desc.is_global == 0u) &&
                            ((args.flags & INK5_ARGS_FLAG_LINEAR_SWA_KV) != 0u) &&
                            (args.va_moe_slot_buf != nullptr);
    bool write_ring = true;
    device half* linear_dst = nullptr;
    if (linear_swa) {
        const uint32_t swa_w     = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
        const uint32_t pos0      = (token_pos != nullptr) ? token_pos[0] : 0u;
        const uint32_t prior_swa = min(pos0, swa_w);
        const uint32_t kv_stride = (prior_swa + M + 31u) & ~31u;
        write_ring = (tok + swa_w >= M);
        device half* k_base = ink5_as_ptr<half>(args.va_moe_slot_buf);
        device half* v_base = k_base + 8ull * uint64_t(kv_stride) * uint64_t(INK5_HEAD_DIM);
        linear_dst = (is_k ? k_base : v_base) +
                     (uint64_t(h_kv) * uint64_t(kv_stride) + uint64_t(prior_swa + tok)) * uint64_t(INK5_HEAD_DIM);
    }
    ink5_store_kv_head_128t(y_bf16, is_k, h_kv, pos, seq_id, desc, kv_meta, smem_red, tid, sg_id, lane_id, write_ring, linear_dst);

    // Race-free SConv state commit for run_len == 1 (B=1, B=16); run_len >= 2 committed in ResidualAddCommitAttn!
    if (!same1 && is_run_end && state_c != nullptr) {
        state_c[0] = bfloat(h1);
        state_c[1] = bfloat(h2);
        state_c[2] = bfloat(xt);
    }
}

kernel void inkling_sconv_kv_static_vnorm(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    // All-8-head {2, M, 1} x {256, 1, 1} barrier-free fast path (8x fewer TGs, 0 TG barriers, 0.000000 ULP!)
    if (grid_tgs.x == 2u) {
        const uint32_t M   = args.num_tokens;
        const uint32_t tok = tgid.y;
        if (tok >= M || sg_id >= 8u) return;

        const bool     is_k     = (tgid.x == 0u);
        const uint32_t h_kv     = uint32_t(sg_id);
        const uint32_t conv_idx = is_k ? 0u : 1u;

        device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
        device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
        const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
        const bool same1      = (tok >= 1u) && (token_seqs == nullptr || token_seqs[tok - 1u] == seq_id);
        const bool same2      = same1 && (tok >= 2u) && (token_seqs == nullptr || token_seqs[tok - 2u] == seq_id);
        const bool same3      = same2 && (tok >= 3u) && (token_seqs == nullptr || token_seqs[tok - 3u] == seq_id);
        const bool is_run_end = (tok + 1u >= M) || (token_seqs != nullptr && token_seqs[tok + 1u] != seq_id);

        device const bfloat* w_ptr = ink5_as_cptr<bfloat>(is_k ? desc.va_k_sconv_w : desc.va_v_sconv_w);
        device bfloat* kv_buf      = ink5_as_ptr<bfloat>(is_k ? args.va_k_buf : args.va_v_buf);
        device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
        device bfloat* state_base = (!same3 || (!same1 && is_run_end))
            ? ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx)
            : nullptr;

        float y_conv[4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t d_loc = uint32_t(lane_id) + s * 32u;
            const uint32_t c     = h_kv * INK5_HEAD_DIM + d_loc;
            const float w0 = float(w_ptr[c * 4u + 0u]);
            const float w1 = float(w_ptr[c * 4u + 1u]);
            const float w2 = float(w_ptr[c * 4u + 2u]);
            const float w3 = float(w_ptr[c * 4u + 3u]);

            device bfloat* state_c = (state_base != nullptr) ? (state_base + uint64_t(c) * 3u) : nullptr;
            const uint64_t idx = uint64_t(tok) * uint64_t(INK5_KV_DIM) + uint64_t(c);
            const float xt = float(kv_buf[idx]);
            const float h2 = same1
                ? float(kv_buf[uint64_t(tok - 1u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
                : ((state_c != nullptr) ? float(state_c[2]) : 0.0f);
            const float h1 = same2
                ? float(kv_buf[uint64_t(tok - 2u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
                : (same1
                    ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
                    : ((state_c != nullptr) ? float(state_c[1]) : 0.0f));
            const float h0 = same3
                ? float(kv_buf[uint64_t(tok - 3u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
                : (same2
                    ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
                    : (same1
                        ? ((state_c != nullptr) ? float(state_c[1]) : 0.0f)
                        : ((state_c != nullptr) ? float(state_c[0]) : 0.0f)));

            const float conv_sum = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * xt));
            y_conv[s] = float(bfloat((conv_sum + xt) * INK5_INV_SQRT_5));

            if (!same1 && is_run_end && state_c != nullptr) {
                state_c[0] = bfloat(h1);
                state_c[1] = bfloat(h2);
                state_c[2] = bfloat(xt);
            }
        }

        // Exact 4-SG IEEE-754 left-to-right sum order -> 0.000000 ULP identical to ink5_tg_sum_f32(..., 4u)!
        const float s0     = ink5_simd_sum_f32(y_conv[0] * y_conv[0]);
        const float s1     = ink5_simd_sum_f32(y_conv[1] * y_conv[1]);
        const float s2     = ink5_simd_sum_f32(y_conv[2] * y_conv[2]);
        const float s3     = ink5_simd_sum_f32(y_conv[3] * y_conv[3]);
        const float sum_sq = (((0.0f + s0) + s1) + s2) + s3;
        const float scale  = is_k
            ? ink5_l2_clip_scale(sum_sq, INK5_QK_L2_CLIP_THRESH)
            : ink5_rsqrt((sum_sq / float(INK5_HEAD_DIM)) + INK5_RMS_NORM_EPS);

        float y_bf16[4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            y_bf16[s] = float(bfloat(y_conv[s] * scale));
        }

        const uint32_t pos = (token_pos != nullptr) ? token_pos[tok] : tok;
        const bool linear_swa = (desc.is_global == 0u) &&
                                ((args.flags & INK5_ARGS_FLAG_LINEAR_SWA_KV) != 0u) &&
                                (args.va_moe_slot_buf != nullptr);
        bool write_ring = true;
        device half* linear_dst = nullptr;
        if (linear_swa) {
            const uint32_t swa_w     = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
            const uint32_t pos0      = (token_pos != nullptr) ? token_pos[0] : 0u;
            const uint32_t prior_swa = min(pos0, swa_w);
            const uint32_t kv_stride = (prior_swa + M + 31u) & ~31u;
            write_ring = (tok + swa_w >= M);
            device half* k_base = ink5_as_ptr<half>(args.va_moe_slot_buf);
            device half* v_base = k_base + 8ull * uint64_t(kv_stride) * uint64_t(INK5_HEAD_DIM);
            linear_dst = (is_k ? k_base : v_base) +
                         (uint64_t(h_kv) * uint64_t(kv_stride) + uint64_t(prior_swa + tok)) * uint64_t(INK5_HEAD_DIM);
        }
        ink5_store_kv_head_1sg(y_bf16, is_k, h_kv, pos, seq_id, desc, kv_meta, lane_id, write_ring, linear_dst);
        return;
    }
    threadgroup float smem_red[4];
    ink5_sconv_kv_static_impl(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_red);
}

// =============================================================================
// 7. sconv_k4_dynamic_kv / inkling_sconv_kv_dynamic_vnorm
//    Global L5/11/17/23 Dynamic k/v_sconv + K L2-Clip + Gamma-Free ValueNorm +
//    T1/BF16 Global Paged KV Store!
//    Exact lag-indexed tap order (docs/model_ground_truth.md, ref/inkling_ref.py:429-446):
//      static_w [4, 1024]: lag 0 = x[t], lag 1 = x[t-1], lag 2 = x[t-2], lag 3 = x[t-3]
//      weight_proj [32, 2304]: row (h_kv * 4 + lag) dotted with k_in / v_in [2304]
//      out = (sum_{lag=0..3} (static_w[lag, c] + dyn_w[h_kv, lag]) * x[t - lag] + x[t]) / 3.0
//    Grid: {16, M, 1}, TG: {128, 1, 1} (O(1) parallel FIR per token, 4 SGs = 4 lags!)
// =============================================================================

inline void ink5_sconv_kv_dynamic_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 grid_tgs,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_dyn_w,
    threadgroup float* smem_red)
{
    (void)grid_tgs;
    const uint32_t M   = args.num_tokens;
    const uint32_t tok = tgid.y;
    if (tgid.x >= 16u || tok >= M || tid >= INK5_HEAD_DIM) return;

    const bool is_k         = (tgid.x < 8u);
    const uint32_t h_kv     = is_k ? tgid.x : (tgid.x - 8u);
    const uint32_t conv_idx = is_k ? 0u : 1u;
    const uint32_t c        = h_kv * INK5_HEAD_DIM + uint32_t(tid);

    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
    const bool same1      = (tok >= 1u) && (token_seqs == nullptr || token_seqs[tok - 1u] == seq_id);
    const bool same2      = same1 && (tok >= 2u) && (token_seqs == nullptr || token_seqs[tok - 2u] == seq_id);
    const bool same3      = same2 && (tok >= 3u) && (token_seqs == nullptr || token_seqs[tok - 3u] == seq_id);
    const bool is_run_end = (tok + 1u >= M) || (token_seqs != nullptr && token_seqs[tok + 1u] != seq_id);

    device const bfloat* static_w  = ink5_as_cptr<bfloat>(is_k ? desc.va_k_sconv_w    : desc.va_v_sconv_w);
    device const bfloat* w_proj    = ink5_as_cptr<bfloat>(is_k ? desc.va_k_sconv_proj : desc.va_v_sconv_proj);
    device const bfloat* dyn_in    = ink5_as_cptr<bfloat>(is_k ? args.va_x_k          : args.va_x_v);
    device bfloat*       kv_buf    = ink5_as_ptr<bfloat>(is_k ? args.va_k_buf         : args.va_v_buf);

    // Preload lag-indexed static weights [4, 1024]: lag 0 = current token!
    const float sw0 = float(static_w[0u * INK5_KV_DIM + c]);
    const float sw1 = float(static_w[1u * INK5_KV_DIM + c]);
    const float sw2 = float(static_w[2u * INK5_KV_DIM + c]);
    const float sw3 = float(static_w[3u * INK5_KV_DIM + c]);

    // Step 1: 4 simdgroups compute dyn_w[h_kv, 0..3] = weight_proj[h_kv*4 + lag] @ dyn_in[tok] (coalesced bfloat4!)
    device const bfloat4* proj_row4 = reinterpret_cast<device const bfloat4*>(
        w_proj + uint64_t(h_kv * 4u + uint32_t(sg_id)) * uint64_t(INK5_D_MODEL));
    device const bfloat4* x_dyn4 = reinterpret_cast<device const bfloat4*>(
        dyn_in + uint64_t(tok) * uint64_t(INK5_D_MODEL));
    float acc = 0.0f;
    for (uint32_t kv = uint32_t(lane_id); kv < (INK5_D_MODEL / 4u); kv += 32u) {
        acc = acc + ink5_dot4_nofma(float4(proj_row4[kv]), float4(x_dyn4[kv]));
    }
    float dw = ink5_simd_sum_f32(acc);
    if (lane_id == 0u) {
        smem_dyn_w[sg_id] = dw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
    device bfloat* state_c = nullptr;
    if (!same3 || (!same1 && is_run_end)) {
        device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx);
        if (state_base != nullptr) {
            state_c = state_base + uint64_t(c) * 3u;
        }
    }

    // Step 2: Lag-indexed dynamic causal FIR conv + 1/3 residual normalization
    const float w0 = sw0 + smem_dyn_w[0]; // lag 0 -> x[t]
    const float w1 = sw1 + smem_dyn_w[1]; // lag 1 -> x[t-1] = h2
    const float w2 = sw2 + smem_dyn_w[2]; // lag 2 -> x[t-2] = h1
    const float w3 = sw3 + smem_dyn_w[3]; // lag 3 -> x[t-3] = h0

    const uint64_t idx = uint64_t(tok) * uint64_t(INK5_KV_DIM) + uint64_t(c);
    const float xt = float(kv_buf[idx]);
    const float h2 = same1
        ? float(kv_buf[uint64_t(tok - 1u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
        : ((state_c != nullptr) ? float(state_c[2]) : 0.0f);
    const float h1 = same2
        ? float(kv_buf[uint64_t(tok - 2u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
        : (same1
            ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
            : ((state_c != nullptr) ? float(state_c[1]) : 0.0f));
    const float h0 = same3
        ? float(kv_buf[uint64_t(tok - 3u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
        : (same2
            ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
            : (same1
                ? ((state_c != nullptr) ? float(state_c[1]) : 0.0f)
                : ((state_c != nullptr) ? float(state_c[0]) : 0.0f)));

    float conv_sum = ((w0 * xt) + (w1 * h2)) + ((w2 * h1) + (w3 * h0));
    float y_conv   = float(bfloat((conv_sum + xt) * INK5_INV_3));

    // Step 3: Post-SConv K L2-Clip or V Gamma-Free ValueNorm + Global Paged KV Store
    float sum_sq = ink5_tg_sum_f32(y_conv * y_conv, smem_red, sg_id, lane_id, 4u);
    float y_norm = 0.0f;
    if (is_k) {
        float clip = ink5_l2_clip_scale(sum_sq, INK5_QK_L2_CLIP_THRESH);
        y_norm = y_conv * clip;
    } else {
        float inv_rms = ink5_rsqrt((sum_sq / float(INK5_HEAD_DIM)) + INK5_RMS_NORM_EPS);
        y_norm = y_conv * inv_rms;
    }
    float y_bf16 = float(bfloat(y_norm));
    if (kv_meta == nullptr && M == 1u) {
        kv_buf[idx] = bfloat(y_bf16);
    }

    uint32_t pos = (token_pos != nullptr) ? token_pos[tok] : tok;
    ink5_store_kv_head_128t(y_bf16, is_k, h_kv, pos, seq_id, desc, kv_meta, smem_red, tid, sg_id, lane_id);

    // Race-free SConv state commit for run_len == 1 (B=1, B=16); run_len >= 2 committed in ResidualAddCommitAttn!
    if (!same1 && is_run_end && state_c != nullptr) {
        state_c[0] = bfloat(h1);
        state_c[1] = bfloat(h2);
        state_c[2] = bfloat(xt);
    }
}

kernel void inkling_sconv_kv_dynamic_vnorm(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    // All-8-head {2, M, 1} x {256, 1, 1} fast path: stages x_k/x_v ONCE into 4.5 KiB TGEM (-87.5% DRAM reads, 1 barrier, 0.000000 ULP!)
    if (grid_tgs.x == 2u) {
        threadgroup bfloat4 smem_x[INK5_D_MODEL / 4u]; // Exact 4,608 B = 4.5 KiB (6 TGs/core!)
        const uint32_t M   = args.num_tokens;
        const uint32_t tok = tgid.y;
        if (tok >= M || sg_id >= 8u) return;

        const bool     is_k     = (tgid.x == 0u);
        const uint32_t h_kv     = uint32_t(sg_id);
        const uint32_t conv_idx = is_k ? 0u : 1u;

        device const bfloat* dyn_in  = ink5_as_cptr<bfloat>(is_k ? args.va_x_k : args.va_x_v);
        device const bfloat4* x_dyn4 = reinterpret_cast<device const bfloat4*>(
            dyn_in + uint64_t(tok) * uint64_t(INK5_D_MODEL));
        for (uint32_t kv = uint32_t(tid); kv < (INK5_D_MODEL / 4u); kv += 256u) {
            smem_x[kv] = x_dyn4[kv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Warp sg_id (h_kv) dots all 4 lag rows against TGEM smem_x in 1 single pass (0 extra barriers, 0.000000 ULP!)
        device const bfloat* w_proj = ink5_as_cptr<bfloat>(is_k ? desc.va_k_sconv_proj : desc.va_v_sconv_proj);
        device const bfloat4* p0 = reinterpret_cast<device const bfloat4*>(w_proj + uint64_t(h_kv * 4u + 0u) * uint64_t(INK5_D_MODEL));
        device const bfloat4* p1 = reinterpret_cast<device const bfloat4*>(w_proj + uint64_t(h_kv * 4u + 1u) * uint64_t(INK5_D_MODEL));
        device const bfloat4* p2 = reinterpret_cast<device const bfloat4*>(w_proj + uint64_t(h_kv * 4u + 2u) * uint64_t(INK5_D_MODEL));
        device const bfloat4* p3 = reinterpret_cast<device const bfloat4*>(w_proj + uint64_t(h_kv * 4u + 3u) * uint64_t(INK5_D_MODEL));

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint32_t kv = uint32_t(lane_id); kv < (INK5_D_MODEL / 4u); kv += 32u) {
            const float4 xv = float4(smem_x[kv]);
            acc0 = acc0 + ink5_dot4_nofma(float4(p0[kv]), xv);
            acc1 = acc1 + ink5_dot4_nofma(float4(p1[kv]), xv);
            acc2 = acc2 + ink5_dot4_nofma(float4(p2[kv]), xv);
            acc3 = acc3 + ink5_dot4_nofma(float4(p3[kv]), xv);
        }
        const float dw0 = ink5_simd_sum_f32(acc0);
        const float dw1 = ink5_simd_sum_f32(acc1);
        const float dw2 = ink5_simd_sum_f32(acc2);
        const float dw3 = ink5_simd_sum_f32(acc3);

        device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
        device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
        const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
        const bool same1      = (tok >= 1u) && (token_seqs == nullptr || token_seqs[tok - 1u] == seq_id);
        const bool same2      = same1 && (tok >= 2u) && (token_seqs == nullptr || token_seqs[tok - 2u] == seq_id);
        const bool same3      = same2 && (tok >= 3u) && (token_seqs == nullptr || token_seqs[tok - 3u] == seq_id);
        const bool is_run_end = (tok + 1u >= M) || (token_seqs != nullptr && token_seqs[tok + 1u] != seq_id);

        device const bfloat* static_w = ink5_as_cptr<bfloat>(is_k ? desc.va_k_sconv_w : desc.va_v_sconv_w);
        device bfloat* kv_buf         = ink5_as_ptr<bfloat>(is_k ? args.va_k_buf : args.va_v_buf);
        device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
        device bfloat* state_base = (!same3 || (!same1 && is_run_end))
            ? ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx)
            : nullptr;

        float y_conv[4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t d_loc = uint32_t(lane_id) + s * 32u;
            const uint32_t c     = h_kv * INK5_HEAD_DIM + d_loc;
            const float w0 = float(static_w[0u * INK5_KV_DIM + c]) + dw0;
            const float w1 = float(static_w[1u * INK5_KV_DIM + c]) + dw1;
            const float w2 = float(static_w[2u * INK5_KV_DIM + c]) + dw2;
            const float w3 = float(static_w[3u * INK5_KV_DIM + c]) + dw3;

            device bfloat* state_c = (state_base != nullptr) ? (state_base + uint64_t(c) * 3u) : nullptr;
            const uint64_t idx = uint64_t(tok) * uint64_t(INK5_KV_DIM) + uint64_t(c);
            const float xt = float(kv_buf[idx]);
            const float h2 = same1
                ? float(kv_buf[uint64_t(tok - 1u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
                : ((state_c != nullptr) ? float(state_c[2]) : 0.0f);
            const float h1 = same2
                ? float(kv_buf[uint64_t(tok - 2u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
                : (same1
                    ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
                    : ((state_c != nullptr) ? float(state_c[1]) : 0.0f));
            const float h0 = same3
                ? float(kv_buf[uint64_t(tok - 3u) * uint64_t(INK5_KV_DIM) + uint64_t(c)])
                : (same2
                    ? ((state_c != nullptr) ? float(state_c[2]) : 0.0f)
                    : (same1
                        ? ((state_c != nullptr) ? float(state_c[1]) : 0.0f)
                        : ((state_c != nullptr) ? float(state_c[0]) : 0.0f)));

            const float conv_sum = ((w0 * xt) + (w1 * h2)) + ((w2 * h1) + (w3 * h0));
            y_conv[s] = float(bfloat((conv_sum + xt) * INK5_INV_3));

            if (!same1 && is_run_end && state_c != nullptr) {
                state_c[0] = bfloat(h1);
                state_c[1] = bfloat(h2);
                state_c[2] = bfloat(xt);
            }
        }

        const float s0     = ink5_simd_sum_f32(y_conv[0] * y_conv[0]);
        const float s1     = ink5_simd_sum_f32(y_conv[1] * y_conv[1]);
        const float s2     = ink5_simd_sum_f32(y_conv[2] * y_conv[2]);
        const float s3     = ink5_simd_sum_f32(y_conv[3] * y_conv[3]);
        const float sum_sq = (((0.0f + s0) + s1) + s2) + s3;
        const float scale  = is_k
            ? ink5_l2_clip_scale(sum_sq, INK5_QK_L2_CLIP_THRESH)
            : ink5_rsqrt((sum_sq / float(INK5_HEAD_DIM)) + INK5_RMS_NORM_EPS);

        float y_bf16[4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            y_bf16[s] = float(bfloat(y_conv[s] * scale));
        }

        const uint32_t pos = (token_pos != nullptr) ? token_pos[tok] : tok;
        ink5_store_kv_head_1sg(y_bf16, is_k, h_kv, pos, seq_id, desc, kv_meta, lane_id);
        return;
    }
    threadgroup float smem_dyn_w[4];
    threadgroup float smem_red[4];
    ink5_sconv_kv_dynamic_impl(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_dyn_w, smem_red);
}

kernel void sconv_k4_dynamic_kv(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_dyn_w[4];
    threadgroup float smem_red[4];
    ink5_sconv_kv_dynamic_impl(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_dyn_w, smem_red);
}

// =============================================================================
// 8. inkling_relpos_clip_sink & qkv_prep_valuenorm_kv_store
//    - inkling_relpos_clip_sink (Grid: {M, 24, 1}, TG: {128, 1, 1}):
//        Q scaled L2-clip (q_l2_clip.scale [24,128], thresh=16*sqrt(2)) + Global log_scaling
//        wr_du [384,2304] + rel_l2_clip.scale [24,16] (thresh=8.0) + Global log_scaling
//        attn_sink_proj [24,2304] -> va_sink_buf [M, 24] FP32
//    - qkv_prep_valuenorm_kv_store (Grid: {40, M, 1}, TG: {128, 1, 1}):
//        Standalone 40-TG (exact M5 Max 40-core!) Q+R clip/log_scale + K L2-clip +
//        Gamma-free ValueNorm + T1/BF16 paged/SWA KV store
// =============================================================================

inline void ink5_q_rel_sink_head_128t(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    uint32_t h_q,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup bfloat4* x_q_sh4,
    threadgroup float* smem_r,
    threadgroup float* smem_red)
{
    device const uint32_t* token_pos = ink5_as_cptr<uint32_t>(args.va_token_positions);
    const uint32_t pos = (token_pos != nullptr) ? token_pos[tok] : tok;
    const float log_s  = (desc.is_global != 0u)
        ? ink5_log_scale_factor(pos, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
        : 1.0f;

    // 1. Q Scaled L2-Clip + Global log_scaling (128 threads = 128 head dims)
    device bfloat*       q_buf     = ink5_as_ptr<bfloat>(args.va_q_buf) + (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM);
    device const bfloat* q_scale_w = ink5_as_cptr<bfloat>(desc.va_q_l2_clip_scale) + uint64_t(h_q) * uint64_t(INK5_HEAD_DIM);

    float q_scaled = float(q_buf[tid]) * float(q_scale_w[tid]);
    float q_sum_sq = ink5_tg_sum_f32(q_scaled * q_scaled, smem_red, sg_id, lane_id, 4u);
    float q_clip   = ink5_l2_clip_scale(q_sum_sq, INK5_QK_L2_CLIP_THRESH);
    float q_final  = (q_scaled * q_clip) * log_s;
    q_buf[tid]     = bfloat(q_final);

    // Stage x_q[tok] into 4.5 KiB TGEM via coalesced bfloat4 (shared across wr_du + attn_sink_proj)
    device const bfloat*  x_q  = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const bfloat4* x_q4 = reinterpret_cast<device const bfloat4*>(x_q);
    for (uint32_t kv = uint32_t(tid); kv < (INK5_D_MODEL / 4u); kv += 128u) {
        x_q_sh4[kv] = x_q4[kv];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. wr_du [24, 16, 2304] projection + rel_l2_clip.scale [24, 16] + Global log_scaling
    //    4 SGs x 4 rows/SG, 32 lanes coalesced bfloat4 (18 iters) against TGEM x_q_sh4!
    device const bfloat4* wr_du4  = reinterpret_cast<device const bfloat4*>(desc.va_wr_du);
    device const bfloat*  rel_scl = ink5_as_cptr<bfloat>(desc.va_rel_l2_clip_scale) + uint64_t(h_q) * uint64_t(INK5_D_REL);

    const uint32_t r_base = uint32_t(sg_id) * 4u; // 0, 4, 8, 12
    float r_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t kv = uint32_t(lane_id); kv < (INK5_D_MODEL / 4u); kv += 32u) {
        const float4 xv = float4(x_q_sh4[kv]);
        for (uint32_t j = 0u; j < 4u; ++j) {
            device const bfloat4* row4 = wr_du4 + uint64_t(h_q * INK5_D_REL + r_base + j) * uint64_t(INK5_D_MODEL / 4u);
            r_acc[j] = r_acc[j] + ink5_dot4_nofma(float4(row4[kv]), xv);
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        float s = ink5_simd_sum_f32(r_acc[j]);
        if (lane_id == 0u) {
            uint32_t r_dim = r_base + j;
            // Match ref/inkling_ref.py:672 BF16 linear output -> FP32 * rel_l2_clip.scale
            smem_r[r_dim] = float(bfloat(s)) * float(rel_scl[r_dim]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < INK5_D_REL) {
        // Deterministic sum over 16 dims (fixed ascending loop = 0-ULP exact)
        float r_sum_sq = 0.0f;
        for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
            float rv = smem_r[j];
            r_sum_sq = r_sum_sq + (rv * rv);
        }
        float r_clip  = ink5_l2_clip_scale(r_sum_sq, INK5_REL_L2_CLIP_THRESH);
        float r_final = (smem_r[tid] * r_clip) * log_s;
        device float* r_buf = ink5_as_ptr<float>(args.va_r_buf)
                            + (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL);
        r_buf[tid] = float(bfloat(r_final));
    }

    // 3. Token-dependent attn_sink_proj [24, 2304] -> va_sink_buf [M, 24] FP32 (coalesced bfloat4 vs x_q_sh4)
    device const bfloat4* sink_row4 = reinterpret_cast<device const bfloat4*>(
        ink5_as_cptr<bfloat>(desc.va_attn_sink_proj) + uint64_t(h_q) * uint64_t(INK5_D_MODEL));
    float s_acc = 0.0f;
    for (uint32_t kv = uint32_t(tid); kv < (INK5_D_MODEL / 4u); kv += 128u) {
        s_acc = s_acc + ink5_dot4_nofma(float4(sink_row4[kv]), float4(x_q_sh4[kv]));
    }
    float sink_total = ink5_tg_sum_f32(s_acc, smem_red, sg_id, lane_id, 4u);
    if (tid == 0u) {
        device float* sink_buf = ink5_as_ptr<float>(args.va_sink_buf);
        sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)] = float(bfloat(sink_total));
    }
}

// 8-warp (256-thread) 4.5 KiB dual-prefetch Q+Rel+Sink head helper (ONLY 2 uniform TG barriers, 0.000000 ULP!)
inline void ink5_q_rel_sink_head_256t(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    uint32_t h_q,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup bfloat4* x_q_sh4,
    threadgroup float* smem_r,
    threadgroup float* smem_red8,
    threadgroup float* smem_sink)
{
    device const uint32_t* token_pos = ink5_as_cptr<uint32_t>(args.va_token_positions);
    const uint32_t pos = (token_pos != nullptr) ? token_pos[tok] : tok;
    const float log_s  = (desc.is_global != 0u)
        ? ink5_log_scale_factor(pos, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
        : 1.0f;

    // Before Barrier 1: all 256 threads stage x_q[tok] into 4.5 KiB TGEM + warps 0..3 compute Q partial sum_sq
    device const bfloat*  x_q  = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const bfloat4* x_q4 = reinterpret_cast<device const bfloat4*>(x_q);
    for (uint32_t kv = uint32_t(tid); kv < (INK5_D_MODEL / 4u); kv += 256u) {
        x_q_sh4[kv] = x_q4[kv];
    }

    device bfloat* q_buf = ink5_as_ptr<bfloat>(args.va_q_buf) + (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM);
    float q_scaled = 0.0f;
    if (tid < INK5_HEAD_DIM) {
        device const bfloat* q_scale_w = ink5_as_cptr<bfloat>(desc.va_q_l2_clip_scale) + uint64_t(h_q) * uint64_t(INK5_HEAD_DIM);
        q_scaled = float(q_buf[tid]) * float(q_scale_w[tid]);
        float q_sg = ink5_simd_sum_f32(q_scaled * q_scaled);
        if (lane_id == 0u) {
            smem_red8[sg_id] = q_sg;
        }
    }
    // Uniform Barrier 1 (all 256 threads): publishes x_q_sh4[0..575] and smem_red8[0..3]
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < INK5_HEAD_DIM) {
        float q_sum_sq = 0.0f;
        for (ushort s = 0u; s < 4u; ++s) {
            q_sum_sq = q_sum_sq + smem_red8[s];
        }
        float q_clip  = ink5_l2_clip_scale(q_sum_sq, INK5_QK_L2_CLIP_THRESH);
        float q_final = (q_scaled * q_clip) * log_s;
        q_buf[tid]    = bfloat(q_final);
    }

    // All 8 warps (sg_id = 0..7) compute wr_du (2 rows/warp, 9 exact dual-prefetch iters -> 64 CL/core, 0.000000 ULP!)
    device const bfloat4* wr_du4  = reinterpret_cast<device const bfloat4*>(desc.va_wr_du);
    device const bfloat*  rel_scl = ink5_as_cptr<bfloat>(desc.va_rel_l2_clip_scale) + uint64_t(h_q) * uint64_t(INK5_D_REL);
    const uint32_t r_base = uint32_t(sg_id) * 2u; // 0, 2, 4, 6, 8, 10, 12, 14
    device const bfloat4* row0 = wr_du4 + uint64_t(h_q * INK5_D_REL + r_base + 0u) * uint64_t(INK5_D_MODEL / 4u);
    device const bfloat4* row1 = wr_du4 + uint64_t(h_q * INK5_D_REL + r_base + 1u) * uint64_t(INK5_D_MODEL / 4u);

    float r_acc0 = 0.0f;
    float r_acc1 = 0.0f;
    static_assert(((INK5_D_MODEL / 4u) % 64u) == 0u, "INK5_D_MODEL/4 must be divisible by 64");
    for (uint32_t kv = uint32_t(lane_id); kv < (INK5_D_MODEL / 4u); kv += 64u) {
        const bfloat4 w0a = row0[kv];
        const bfloat4 w1a = row1[kv];
        const bfloat4 w0b = row0[kv + 32u];
        const bfloat4 w1b = row1[kv + 32u];
        const float4  xva = float4(x_q_sh4[kv]);
        const float4  xvb = float4(x_q_sh4[kv + 32u]);
        r_acc0 = (r_acc0 + ink5_dot4_nofma(float4(w0a), xva)) + ink5_dot4_nofma(float4(w0b), xvb);
        r_acc1 = (r_acc1 + ink5_dot4_nofma(float4(w1a), xva)) + ink5_dot4_nofma(float4(w1b), xvb);
    }
    float s0 = ink5_simd_sum_f32(r_acc0);
    float s1 = ink5_simd_sum_f32(r_acc1);
    if (lane_id == 0u) {
        smem_r[r_base + 0u] = float(bfloat(s0)) * float(rel_scl[r_base + 0u]);
        smem_r[r_base + 1u] = float(bfloat(s1)) * float(rel_scl[r_base + 1u]);
    }

    // Warps 0..3 compute attn_sink_proj into dedicated smem_sink[0..3] before Barrier 2 (zero race with smem_red8!)
    if (tid < INK5_HEAD_DIM) {
        device const bfloat4* sink_row4 = reinterpret_cast<device const bfloat4*>(
            ink5_as_cptr<bfloat>(desc.va_attn_sink_proj) + uint64_t(h_q) * uint64_t(INK5_D_MODEL));
        float s_acc = 0.0f;
        for (uint32_t kv = uint32_t(tid); kv < (INK5_D_MODEL / 4u); kv += 128u) {
            s_acc = s_acc + ink5_dot4_nofma(float4(sink_row4[kv]), float4(x_q_sh4[kv]));
        }
        float s_sg = ink5_simd_sum_f32(s_acc);
        if (lane_id == 0u) {
            smem_sink[sg_id] = s_sg;
        }
    }
    // Uniform Barrier 2 (all 256 threads): publishes smem_r[0..15] and smem_sink[0..3]
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < INK5_D_REL) {
        float r_sum_sq = 0.0f;
        for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
            float rv = smem_r[j];
            r_sum_sq = r_sum_sq + (rv * rv);
        }
        float r_clip  = ink5_l2_clip_scale(r_sum_sq, INK5_REL_L2_CLIP_THRESH);
        float r_final = (smem_r[tid] * r_clip) * log_s;
        device float* r_buf = ink5_as_ptr<float>(args.va_r_buf)
                            + (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL);
        r_buf[tid] = float(bfloat(r_final));
    }
    if (tid == 0u) {
        float sink_total = 0.0f;
        for (ushort s = 0u; s < 4u; ++s) {
            sink_total = sink_total + smem_sink[s];
        }
        device float* sink_buf = ink5_as_ptr<float>(args.va_sink_buf);
        sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)] = float(bfloat(sink_total));
    }
}

kernel void inkling_relpos_clip_sink(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup bfloat4 x_q_sh4[INK5_D_MODEL / 4u]; // 4,608 B = 4.5 KiB
    threadgroup float   smem_r[INK5_D_REL];         //    64 B
    threadgroup float   smem_red8[8];               //    32 B
    threadgroup float   smem_sink[4];               //    16 B -> Total 4,720 B (<= 32 KiB, 100% max warp occ!)

    if (grid_tgs.x == 32u && grid_tgs.y == args.num_tokens && args.num_tokens <= 16u) {
        const uint32_t tok = tgid.y;
        if (tok >= args.num_tokens || tid >= 256u) return;
        if (tgid.x < INK5_N_HEADS) {
            ink5_q_rel_sink_head_256t(desc, args, tok, tgid.x, tid, sg_id, lane_id, x_q_sh4, smem_r, smem_red8, smem_sink);
        } else {
            // 8 TGs x 2 K/V heads/TG (sub 0 = K, sub 1 = V; every barrier inside static/dynamic/store is 100% uniform!)
            const ushort sub       = ushort(tid >> 7);
            const ushort local_tid = ushort(tid & 127u);
            const ushort local_sg  = ushort(sg_id & 3u);
            const uint2  kv_tgid   = uint2(uint32_t(sub) * 8u + (tgid.x - INK5_N_HEADS), tok);
            const uint2  kv_tgs    = uint2(16u, grid_tgs.y);
            if (desc.is_global != 0u && desc.va_k_sconv_proj != 0ull) {
                ink5_sconv_kv_dynamic_impl(desc, args, kv_tgid, kv_tgs, local_tid, local_sg, lane_id,
                                           smem_r + uint32_t(sub) * 4u, smem_red8 + uint32_t(sub) * 4u);
            } else {
                ink5_sconv_kv_static_impl(desc, args, kv_tgid, kv_tgs, local_tid, local_sg, lane_id,
                                          smem_red8 + uint32_t(sub) * 4u);
            }
        }
        return;
    }
    if (grid_tgs.x == 40u && grid_tgs.y == args.num_tokens && args.num_tokens <= 16u) {
        const uint32_t tok = tgid.y;
        if (tok >= args.num_tokens || tid >= INK5_HEAD_DIM) return;
        if (tgid.x < INK5_N_HEADS) {
            ink5_q_rel_sink_head_128t(desc, args, tok, tgid.x, tid, sg_id, lane_id, x_q_sh4, smem_r, smem_red8);
        } else {
            const uint2 kv_tgid = uint2(tgid.x - INK5_N_HEADS, tok);
            const uint2 kv_tgs  = uint2(16u, grid_tgs.y);
            if (desc.is_global != 0u && desc.va_k_sconv_proj != 0ull) {
                ink5_sconv_kv_dynamic_impl(desc, args, kv_tgid, kv_tgs, tid, sg_id, lane_id, smem_r, smem_red8);
            } else {
                ink5_sconv_kv_static_impl(desc, args, kv_tgid, kv_tgs, tid, sg_id, lane_id, smem_red8);
            }
        }
        return;
    }
    const uint32_t tok = tgid.x;
    const uint32_t h_q = tgid.y;
    if (tok >= args.num_tokens || h_q >= INK5_N_HEADS || tid >= INK5_HEAD_DIM) return;
    ink5_q_rel_sink_head_128t(desc, args, tok, h_q, tid, sg_id, lane_id, x_q_sh4, smem_r, smem_red8);
}

// Standalone 40-TG Q+Rel+Sink + K L2-Clip + Gamma-Free ValueNorm + T1/BF16 KV Store
// Grid: {40, M, 1}, TG: {128, 1, 1}:
//   tgid.x in  0..23 -> Q scaled L2-clip + wr_du/rel_l2_clip + log_scaling + attn_sink_proj
//   tgid.x in 24..31 -> K unweighted L2-clip + T1 FP8-E4M3/BF16 KV store
//   tgid.x in 32..39 -> V Gamma-free ValueNorm + T1 INT8/BF16 KV store
kernel void qkv_prep_valuenorm_kv_store(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    const uint32_t tok = tgid.y;
    if (tok >= args.num_tokens || tid >= INK5_HEAD_DIM) return;

    threadgroup bfloat4 x_q_sh4[INK5_D_MODEL / 4u];
    threadgroup float   smem_r[INK5_D_REL];
    threadgroup float   smem_red[4];

    if (tgid.x < 24u) {
        ink5_q_rel_sink_head_128t(desc, args, tok, tgid.x, tid, sg_id, lane_id, x_q_sh4, smem_r, smem_red);
        return;
    }

    const bool is_k     = (tgid.x < 32u);
    const uint32_t h_kv = is_k ? (tgid.x - 24u) : (tgid.x - 32u);
    if (h_kv >= INK5_N_KV_HEADS) return;

    device bfloat* kv_buf = ink5_as_ptr<bfloat>(is_k ? args.va_k_buf : args.va_v_buf);
    uint64_t idx = (uint64_t(tok) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv)) * uint64_t(INK5_HEAD_DIM) + uint64_t(tid);
    float v = float(kv_buf[idx]);
    float sum_sq = ink5_tg_sum_f32(v * v, smem_red, sg_id, lane_id, 4u);

    float y_norm = 0.0f;
    if (is_k) {
        y_norm = v * ink5_l2_clip_scale(sum_sq, INK5_QK_L2_CLIP_THRESH);
    } else {
        y_norm = v * ink5_rsqrt((sum_sq / float(INK5_HEAD_DIM)) + INK5_RMS_NORM_EPS);
    }
    float y_bf16 = float(bfloat(y_norm));
    kv_buf[idx]  = bfloat(y_bf16);

    device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    device const KvPageMeta* kv_meta  = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
    uint32_t pos    = (token_pos  != nullptr) ? token_pos[tok]  : tok;
    uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;

    ink5_store_kv_head_128t(y_bf16, is_k, h_kv, pos, seq_id, desc, kv_meta, smem_red, tid, sg_id, lane_id);
}

// =============================================================================
// 9. router_top8_and_indirect_plan / inkling_router_top8_plan / inkling_moe_build_plan
//    Exact FP32 router (ref/inkling_ref.py:727-737):
//      logits[e] = dot(x_moe_fp32, gate.weight[e])
//      scores[e] = sigmoid(logits[e])
//      biased[e] = scores[e] + gate.bias[e]
//      Top-8 on biased[e] with deterministic lowest-ID tie-break
//      topk_w[k] = (scores[id_k] / (sum_j scores[id_j] + 1e-20f)) * 8.0f
//    Plus deterministic GPU Indirect Dispatch Planner (MoePlanHeader) splitting:
//      B=1..5: Decode 2-pass coalesced 40-80 TG
//      B>=6:   Hot (m_e >= 9, LPT-sorted desc) | Med (4..8) | Cold (1..3)
// =============================================================================

// Compute FP32 router Top-8 for a single token `tok` across 128 threads (1 thread/expert)
inline void ink5_router_top8_single_tok_128t(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx,
    threadgroup float* s_scores)
{
    device const bfloat* x_moe   = ink5_as_cptr<bfloat>(args.va_moe_in) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device const bfloat* gate_w  = ink5_as_cptr<bfloat>(desc.va_router_weight) + uint64_t(tid) * uint64_t(INK5_D_MODEL);
    device const float*  gate_b  = ink5_as_cptr<float>(desc.va_router_bias);

    float logit = 0.0f;
    for (uint32_t k = 0u; k < INK5_D_MODEL; ++k) {
        float p = float(x_moe[k]) * float(gate_w[k]);
        logit = logit + p;
    }

    float score  = ink5_sigmoid(logit);
    if (isnan(score)) score = 0.0f;
    float biased = score + gate_b[tid];
    if (isnan(biased)) biased = -INFINITY;
    s_scores[tid] = score;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 deterministic argmax rounds with strict lowest-ID tie-break
    uint32_t top_ids[INK5_TOP_K];
    float    top_raw[INK5_TOP_K];
    bool     picked = false;

    for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
        float cand_v = picked ? -INFINITY : biased;
        Ink5ValIdx best = ink5_tg_argmax_f32(cand_v, uint32_t(tid), s_val, s_idx, sg_id, lane_id, 4u);
        top_ids[k] = best.idx;
        top_raw[k] = (best.idx < INK5_N_EXPERTS) ? s_scores[best.idx] : 0.0f;
        if (uint32_t(tid) == best.idx) {
            picked = true;
        }
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
            denom = denom + top_raw[k];
        }
        denom = denom + 1e-20f;
        float inv_d = 1.0f / denom;

        device uint32_t* out_ids = ink5_as_ptr<uint32_t>(args.va_router_topk_ids)     + uint64_t(tok) * uint64_t(INK5_TOP_K);
        device float*    out_w   = ink5_as_ptr<float>(args.va_router_topk_weights)    + uint64_t(tok) * uint64_t(INK5_TOP_K);
        for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
            out_ids[k] = top_ids[k];
            out_w[k]   = (top_raw[k] * inv_d) * INK5_ROUTE_SCALE;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Build complete MoePlanHeader + sorted token slots + LPT-sorted Hot/Med/Cold buckets
// Executed by a single TG of 128 threads (1 thread per expert 0..127; also safe if launched with 256 threads)
constant constexpr uint32_t INK5_MOE_HIST_STRIDE = INK5_N_EXPERTS + 2u;

// Build complete MoePlanHeader + sorted token slots + LPT-sorted Hot/Med/Cold buckets
// Executed by a single TG of 128..512 threads (4..16 warps for 1-warp/tok Top-8 when M <= 16; 128t expert scan)
inline void ink5_build_moe_plan_128t(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    bool compute_topk_from_logits,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup uint32_t* s_counts,
    threadgroup uint32_t* s_offsets,
    threadgroup uint32_t* s_sort_cnt,
    threadgroup uint32_t* s_sort_id,
    threadgroup uint16_t* s_chunk_cnt,
    threadgroup uint32_t* s_topk_ids = nullptr,
    ushort num_sgs = 4u)
{
    if (args.va_moe_plan == nullptr) return;
    device MoePlanHeader* plan = ink5_as_ptr<MoePlanHeader>(args.va_moe_plan);
    const uint32_t M = args.num_tokens;
    bool use_sh_topk = false;

    // 0. When multi-TG RouterTop8 staged FP32 router_logits (M <= 16), run barrier-free 1-warp/tok Top-8!
    //    Up to 16 simdgroups (512 threads) process all M <= 16 tokens in parallel -> 0 serial loop, 0 barriers!
    if (compute_topk_from_logits && args.va_router_logits != nullptr && M <= 16u) {
        const uint32_t active_sgs = max(uint32_t(num_sgs), 4u);
        if (uint32_t(sg_id) < active_sgs) {
            device const float* router_logits = ink5_as_cptr<float>(args.va_router_logits);
            device const float* gate_b        = ink5_as_cptr<float>(desc.va_router_bias);
            for (uint32_t tok = uint32_t(sg_id); tok < M; tok += active_sgs) {
                device const float* row_logits = router_logits + uint64_t(tok) * uint64_t(INK5_N_EXPERTS);
                float sc0, sc1, sc2, sc3;
                float bi0, bi1, bi2, bi3;
                bool  pk0 = false, pk1 = false, pk2 = false, pk3 = false;

                {
                    uint32_t e0 = uint32_t(lane_id);
                    float s0 = ink5_sigmoid(row_logits[e0]); if (isnan(s0)) s0 = 0.0f;
                    float b0 = s0 + gate_b[e0];              if (isnan(b0)) b0 = -INFINITY;
                    sc0 = s0; bi0 = b0;

                    uint32_t e1 = uint32_t(lane_id) + 32u;
                    float s1 = ink5_sigmoid(row_logits[e1]); if (isnan(s1)) s1 = 0.0f;
                    float b1 = s1 + gate_b[e1];              if (isnan(b1)) b1 = -INFINITY;
                    sc1 = s1; bi1 = b1;

                    uint32_t e2 = uint32_t(lane_id) + 64u;
                    float s2 = ink5_sigmoid(row_logits[e2]); if (isnan(s2)) s2 = 0.0f;
                    float b2 = s2 + gate_b[e2];              if (isnan(b2)) b2 = -INFINITY;
                    sc2 = s2; bi2 = b2;

                    uint32_t e3 = uint32_t(lane_id) + 96u;
                    float s3 = ink5_sigmoid(row_logits[e3]); if (isnan(s3)) s3 = 0.0f;
                    float b3 = s3 + gate_b[e3];              if (isnan(b3)) b3 = -INFINITY;
                    sc3 = s3; bi3 = b3;
                }

                uint32_t top_ids[INK5_TOP_K];
                float    top_raw[INK5_TOP_K];

                for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
                    float    best_v = -INFINITY;
                    uint32_t best_i = 0xFFFFFFFFu;
                    if (!pk0 && ink5_better_val_idx(bi0, uint32_t(lane_id),        best_v, best_i)) { best_v = bi0; best_i = uint32_t(lane_id); }
                    if (!pk1 && ink5_better_val_idx(bi1, uint32_t(lane_id) + 32u,  best_v, best_i)) { best_v = bi1; best_i = uint32_t(lane_id) + 32u; }
                    if (!pk2 && ink5_better_val_idx(bi2, uint32_t(lane_id) + 64u,  best_v, best_i)) { best_v = bi2; best_i = uint32_t(lane_id) + 64u; }
                    if (!pk3 && ink5_better_val_idx(bi3, uint32_t(lane_id) + 96u,  best_v, best_i)) { best_v = bi3; best_i = uint32_t(lane_id) + 96u; }

                    Ink5ValIdx winner = ink5_simd_argmax_f32(best_v, best_i);
                    const uint32_t win_e    = winner.idx;
                    const ushort   win_lane = ushort(win_e & 31u);
                    const uint32_t win_j    = win_e >> 5u;

                    float my_win_sc = (win_j == 0u) ? sc0 : ((win_j == 1u) ? sc1 : ((win_j == 2u) ? sc2 : sc3));
                    float win_sc    = simd_broadcast(my_win_sc, win_lane);

                    top_ids[k] = win_e;
                    top_raw[k] = (win_e < INK5_N_EXPERTS) ? win_sc : 0.0f;

                    if (lane_id == win_lane) {
                        if      (win_j == 0u) pk0 = true;
                        else if (win_j == 1u) pk1 = true;
                        else if (win_j == 2u) pk2 = true;
                        else if (win_j == 3u) pk3 = true;
                    }
                }

                if (lane_id == 0u) {
                    float denom = 0.0f;
                    for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
                        denom = denom + top_raw[k];
                    }
                    denom = denom + 1e-20f;
                    float inv_d = 1.0f / denom;

                    device uint32_t* out_ids = ink5_as_ptr<uint32_t>(args.va_router_topk_ids)  + uint64_t(tok) * uint64_t(INK5_TOP_K);
                    device float*    out_w   = ink5_as_ptr<float>(args.va_router_topk_weights) + uint64_t(tok) * uint64_t(INK5_TOP_K);
                    for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
                        out_ids[k] = top_ids[k];
                        out_w[k]   = (top_raw[k] * inv_d) * INK5_ROUTE_SCALE;
                        if (s_topk_ids != nullptr) {
                            s_topk_ids[tok * INK5_TOP_K + k] = top_ids[k];
                        }
                    }
                }
            }
        }
        if (M == 1u) {
            return;
        }
        // Zero mem_device flush when s_topk_ids stages <= 128 uint32s in TGEM!
        if (s_topk_ids != nullptr) {
            use_sh_topk = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    // Auto-populate companion sub-pointers inside contiguous off_moe_plan buffer if unset by host
    device uint8_t* plan_bytes = ink5_as_ptr<uint8_t>(args.va_moe_plan);
    device uint32_t* expert_counts  = (plan->va_expert_counts != nullptr)
        ? ink5_as_ptr<uint32_t>(plan->va_expert_counts)
        : reinterpret_cast<device uint32_t*>(plan_bytes + 128u);
    device uint32_t* expert_offsets = (plan->va_expert_offsets != nullptr)
        ? ink5_as_ptr<uint32_t>(plan->va_expert_offsets)
        : reinterpret_cast<device uint32_t*>(plan_bytes + 640u);
    device uint32_t* bucket_ids     = (plan->va_bucket_expert_ids != nullptr)
        ? ink5_as_ptr<uint32_t>(plan->va_bucket_expert_ids)
        : reinterpret_cast<device uint32_t*>(plan_bytes + 1280u);
    device uint32_t* sorted_slots   = (plan->va_sorted_token_slots != nullptr)
        ? ink5_as_ptr<uint32_t>(plan->va_sorted_token_slots)
        : reinterpret_cast<device uint32_t*>(plan_bytes + 1792u);

    if (tid == 0u) {
        plan->va_expert_counts      = static_cast<device void*>(expert_counts);
        plan->va_expert_offsets     = static_cast<device void*>(expert_offsets);
        plan->va_bucket_expert_ids  = static_cast<device void*>(bucket_ids);
        plan->va_sorted_token_slots = static_cast<device void*>(sorted_slots);
    }

    device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
    const uint32_t total_slots = M * INK5_TOP_K;
    uint32_t cnt = 0u;

    if (M <= 8u) {
        // Fast Decode2Pass path (total_slots <= 64): 1-barrier 4-warp SIMD prefix scan + direct scatter (0 serial loops!)
        uint32_t off_excl = 0u, act_excl = 0u;
        if (tid < INK5_N_EXPERTS) {
            for (uint32_t s = 0u; s < total_slots; ++s) {
                const uint32_t e_s = use_sh_topk ? s_topk_ids[s] : topk_ids[s];
                if (e_s == uint32_t(tid)) ++cnt;
            }
            expert_counts[tid] = cnt;
            const uint32_t is_act  = (cnt > 0u) ? 1u : 0u;
            const uint32_t is_med  = (cnt >= 4u) ? 1u : 0u;
            const uint32_t is_cold = (cnt >= 1u && cnt < 4u) ? 1u : 0u;
            off_excl = simd_prefix_exclusive_sum(cnt);
            act_excl = simd_prefix_exclusive_sum(is_act);
            const uint32_t med_s  = simd_sum(is_med);
            const uint32_t cold_s = simd_sum(is_cold);
            if (lane_id == 31u) {
                s_offsets[0u  + sg_id] = off_excl + cnt;
                s_offsets[4u  + sg_id] = act_excl + is_act;
                s_offsets[8u  + sg_id] = med_s;
                s_offsets[12u + sg_id] = cold_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < INK5_N_EXPERTS) {
            uint32_t warp_off = 0u, warp_act = 0u;
            for (ushort w = 0u; w < sg_id; ++w) {
                warp_off += s_offsets[0u + w];
                warp_act += s_offsets[4u + w];
            }
            const uint32_t my_off = warp_off + off_excl;
            expert_offsets[tid] = my_off;
            if (tid == 127u) {
                expert_offsets[INK5_N_EXPERTS] = my_off + cnt;
            }
            if (cnt > 0u) {
                bucket_ids[warp_act + act_excl] = uint32_t(tid);
                uint32_t cursor = my_off;
                for (uint32_t s = 0u; s < total_slots; ++s) {
                    const uint32_t e_s = use_sh_topk ? s_topk_ids[s] : topk_ids[s];
                    if (e_s == uint32_t(tid)) sorted_slots[cursor++] = s;
                }
            }
        }
        if (tid == 0u) {
            const uint32_t n_med  = s_offsets[8]  + s_offsets[9]  + s_offsets[10] + s_offsets[11];
            const uint32_t n_cold = s_offsets[12] + s_offsets[13] + s_offsets[14] + s_offsets[15];
            const uint32_t c2a_n_blks = (desc.expert_quant_format == INK5_EXPERT_FMT_NVFP4_32x64) ? 36u : 18u;
            const uint32_t c2b_n_blks = (desc.expert_quant_format == INK5_EXPERT_FMT_NVFP4_32x64) ? 72u : 36u;
            plan->num_tokens         = M;
            plan->regime             = INK5_MOE_REGIME_DECODE_2PASS;
            plan->use_arena3_int8    = 0u;
            plan->num_active_experts = n_med + n_cold;
            plan->num_hot_experts    = 0u;
            plan->num_med_experts    = n_med;
            plan->num_cold_experts   = n_cold;
            plan->total_hot_tiles    = 0u;
            plan->_pad_u32           = 0u;
            plan->decode_c2a_dispatch[0] = n_med + n_cold; plan->decode_c2a_dispatch[1] = c2a_n_blks; plan->decode_c2a_dispatch[2] = 1u;
            plan->decode_c2b_dispatch[0] = n_med + n_cold; plan->decode_c2b_dispatch[1] = c2b_n_blks; plan->decode_c2b_dispatch[2] = 1u;
            plan->cold_dispatch[0] = 0u; plan->cold_dispatch[1] = 1u; plan->cold_dispatch[2] = 1u;
            plan->med_dispatch[0]  = 0u; plan->med_dispatch[1]  = 1u; plan->med_dispatch[2]  = 1u;
            plan->hot_dispatch[0]  = 0u; plan->hot_dispatch[1]  = 1u; plan->hot_dispatch[2]  = 1u;
        }
        return;
    }

    if (M <= 32u) {
        // Fast Batched path (9 <= M <= 32, total_slots <= 256, n_hot <= 28 <= 32):
        // 4-warp SIMD prefix scan + Warp-0 zero-barrier LPT rank sort (1..2 barriers, 0 serial loops, 0 ULP!)
        threadgroup uint32_t* sh_ids = use_sh_topk
            ? s_topk_ids
            : reinterpret_cast<threadgroup uint32_t*>(s_chunk_cnt);
        if (!use_sh_topk) {
            if (tid < 128u) {
                for (uint32_t s = uint32_t(tid); s < total_slots; s += 128u) {
                    sh_ids[s] = topk_ids[s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint32_t off_excl = 0u, hot_excl = 0u, med_excl = 0u, cold_excl = 0u;
        uint32_t is_hot_u = 0u, is_med_u = 0u, is_cold_u = 0u;
        if (tid < INK5_N_EXPERTS) {
            for (uint32_t s = 0u; s < total_slots; ++s) {
                if (sh_ids[s] == uint32_t(tid)) ++cnt;
            }
            expert_counts[tid] = cnt;
            is_hot_u  = (cnt >= INK5_MOE_HOT_MIN_TOKENS) ? 1u : 0u;
            is_med_u  = (cnt >= 4u && cnt <= INK5_MOE_MED_MAX_TOKENS) ? 1u : 0u;
            is_cold_u = (cnt >= 1u && cnt <= INK5_MOE_COLD_MAX_TOKENS) ? 1u : 0u;
            off_excl  = simd_prefix_exclusive_sum(cnt);
            hot_excl  = simd_prefix_exclusive_sum(is_hot_u);
            med_excl  = simd_prefix_exclusive_sum(is_med_u);
            cold_excl = simd_prefix_exclusive_sum(is_cold_u);
            if (lane_id == 31u) {
                s_offsets[0u  + sg_id] = off_excl  + cnt;
                s_offsets[4u  + sg_id] = hot_excl  + is_hot_u;
                s_offsets[8u  + sg_id] = med_excl  + is_med_u;
                s_offsets[12u + sg_id] = cold_excl + is_cold_u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t n_hot  = s_offsets[4]  + s_offsets[5]  + s_offsets[6]  + s_offsets[7];
        const uint32_t n_med  = s_offsets[8]  + s_offsets[9]  + s_offsets[10] + s_offsets[11];
        const uint32_t n_cold = s_offsets[12] + s_offsets[13] + s_offsets[14] + s_offsets[15];

        if (tid < INK5_N_EXPERTS) {
            uint32_t warp_off = 0u, warp_hot = 0u, warp_med = 0u, warp_cold = 0u;
            for (ushort w = 0u; w < sg_id; ++w) {
                warp_off  += s_offsets[0u  + w];
                warp_hot  += s_offsets[4u  + w];
                warp_med  += s_offsets[8u  + w];
                warp_cold += s_offsets[12u + w];
            }
            const uint32_t my_off = warp_off + off_excl;
            expert_offsets[tid] = my_off;
            if (tid == 127u) {
                expert_offsets[INK5_N_EXPERTS] = my_off + cnt;
            }
            if (cnt > 0u) {
                uint32_t cursor = my_off;
                for (uint32_t s = 0u; s < total_slots; ++s) {
                    if (sh_ids[s] == uint32_t(tid)) sorted_slots[cursor++] = s;
                }
            }
            if (is_hot_u != 0u) {
                const uint32_t hp = warp_hot + hot_excl;
                s_sort_cnt[hp] = cnt;
                s_sort_id[hp]  = uint32_t(tid);
            } else if (is_med_u != 0u) {
                bucket_ids[n_hot + warp_med + med_excl] = uint32_t(tid);
            } else if (is_cold_u != 0u) {
                bucket_ids[n_hot + n_med + warp_cold + cold_excl] = uint32_t(tid);
            }
        }

        uint32_t total_hot_tiles = 0u;
        if (n_hot > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const bool     valid = (uint32_t(lane_id) < n_hot);
                const uint32_t my_c  = valid ? s_sort_cnt[lane_id] : 0u;
                const uint32_t my_e  = valid ? s_sort_id[lane_id]  : 0xFFFFFFFFu;
                uint32_t rank = 0u;
                for (uint32_t j = 0u; j < n_hot; ++j) {
                    const uint32_t cj = simd_broadcast(my_c, ushort(j));
                    const uint32_t ej = simd_broadcast(my_e, ushort(j));
                    if ((cj > my_c) || ((cj == my_c) && (ej < my_e))) {
                        ++rank;
                    }
                }
                if (valid) {
                    bucket_ids[rank] = my_e;
                }
                total_hot_tiles = simd_sum(valid ? ((my_c + 63u) / 64u) : 0u);
            }
        }

        if (tid == 0u) {
            plan->num_tokens         = M;
            plan->regime             = INK5_MOE_REGIME_BATCHED;
            plan->use_arena3_int8    = 0u; // M <= 32 < INK5_ARENA3_MIN_M (64)
            plan->num_active_experts = n_hot + n_med + n_cold;
            plan->num_hot_experts    = n_hot;
            plan->num_med_experts    = n_med;
            plan->num_cold_experts   = n_cold;
            plan->total_hot_tiles    = total_hot_tiles;
            plan->_pad_u32           = 0u;
            const uint32_t n_cm = n_med + n_cold;
            plan->decode_c2a_dispatch[0] = 0u;              plan->decode_c2a_dispatch[1] = 1u;  plan->decode_c2a_dispatch[2] = 1u;
            plan->decode_c2b_dispatch[0] = total_hot_tiles; plan->decode_c2b_dispatch[1] = 36u; plan->decode_c2b_dispatch[2] = 1u;
            plan->cold_dispatch[0] = n_cm;                  plan->cold_dispatch[1] = 18u;       plan->cold_dispatch[2] = 1u;
            plan->med_dispatch[0]  = n_cm;                  plan->med_dispatch[1]  = 36u;       plan->med_dispatch[2] = 1u;
            plan->hot_dispatch[0]  = total_hot_tiles * 2u;  plan->hot_dispatch[1]  = 18u;       plan->hot_dispatch[2] = 1u;
        }
        return;
    }

    // Batched / Prefill path (M > 32): Zero-atomic, zero-bank-conflict 32-chunk TGEM histogram -> 0-ULP identical sorted_slots!
    if (total_slots <= 65535u) {
        if (tid < 128u) {
            for (uint32_t idx = uint32_t(tid); idx < (32u * INK5_MOE_HIST_STRIDE); idx += 128u) {
                s_chunk_cnt[idx] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t chunk_sz = (total_slots + 31u) / 32u;
        if (tid < 32u) {
            const uint32_t c_start = uint32_t(tid) * chunk_sz;
            const uint32_t c_end   = min(c_start + chunk_sz, total_slots);
            threadgroup uint16_t* my_hist = s_chunk_cnt + uint32_t(tid) * INK5_MOE_HIST_STRIDE;
            for (uint32_t s = c_start; s < c_end; ++s) {
                uint32_t e = use_sh_topk ? s_topk_ids[s] : topk_ids[s];
                if (e < INK5_N_EXPERTS) {
                    my_hist[e] = uint16_t(my_hist[e] + 1u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4-warp SIMD exclusive prefix scan over counts[0..127] (-1 barrier, -128 serial tid==0 iters!)
        uint32_t off_excl = 0u;
        if (tid < INK5_N_EXPERTS) {
            for (uint32_t c = 0u; c < 32u; ++c) {
                cnt += uint32_t(s_chunk_cnt[c * INK5_MOE_HIST_STRIDE + uint32_t(tid)]);
            }
            s_counts[tid]      = cnt;
            expert_counts[tid] = cnt;
            off_excl = simd_prefix_exclusive_sum(cnt);
            if (lane_id == 31u) {
                s_offsets[sg_id] = off_excl + cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < INK5_N_EXPERTS) {
            uint32_t warp_off = 0u;
            for (ushort w = 0u; w < sg_id; ++w) {
                warp_off += s_offsets[w];
            }
            const uint32_t my_off = warp_off + off_excl;
            expert_offsets[tid] = my_off;
            if (tid == 127u) {
                expert_offsets[INK5_N_EXPERTS] = my_off + cnt;
            }
            uint32_t run = my_off;
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t idx = c * INK5_MOE_HIST_STRIDE + uint32_t(tid);
                uint32_t v   = uint32_t(s_chunk_cnt[idx]);
                s_chunk_cnt[idx] = uint16_t(run);
                run += v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            const uint32_t c_start = uint32_t(tid) * chunk_sz;
            const uint32_t c_end   = min(c_start + chunk_sz, total_slots);
            threadgroup uint16_t* my_off = s_chunk_cnt + uint32_t(tid) * INK5_MOE_HIST_STRIDE;
            for (uint32_t s = c_start; s < c_end; ++s) {
                uint32_t e = use_sh_topk ? s_topk_ids[s] : topk_ids[s];
                if (e < INK5_N_EXPERTS) {
                    uint32_t dst = uint32_t(my_off[e]);
                    my_off[e] = uint16_t(dst + 1u);
                    sorted_slots[dst] = s; // s == (tok << 3) | sl
                }
            }
        }
    } else {
        // Fallback for hypothetical total_slots > 65535
        if (tid < INK5_N_EXPERTS) {
            for (uint32_t s = 0u; s < total_slots; ++s) {
                if (topk_ids[s] == uint32_t(tid)) ++cnt;
            }
            s_counts[tid]      = cnt;
            expert_counts[tid] = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint32_t running = 0u;
            for (uint32_t e = 0u; e < INK5_N_EXPERTS; ++e) {
                s_offsets[e]      = running;
                expert_offsets[e] = running;
                running += s_counts[e];
            }
            s_offsets[INK5_N_EXPERTS]      = running;
            expert_offsets[INK5_N_EXPERTS] = running;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < INK5_N_EXPERTS && cnt > 0u) {
            uint32_t cursor = s_offsets[tid];
            for (uint32_t s = 0u; s < total_slots; ++s) {
                if (topk_ids[s] == uint32_t(tid)) sorted_slots[cursor++] = s;
            }
        }
    }

    // 4. Parallel 128-element Bitonic Sort for Hot experts (m_e >= 9) in strict LPT-descending
    //    order (descending count, ascending expert_id on ties!)
    if (tid < INK5_N_EXPERTS) {
        const bool is_hot = (cnt >= INK5_MOE_HOT_MIN_TOKENS);
        s_sort_cnt[tid] = is_hot ? cnt : 0u;
        s_sort_id[tid]  = uint32_t(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t k = 2u; k <= INK5_N_EXPERTS; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < INK5_N_EXPERTS) {
                uint32_t ixj = uint32_t(tid) ^ j;
                if (ixj > uint32_t(tid)) {
                    bool want_desc = ((uint32_t(tid) & k) == 0u);
                    uint32_t ca = s_sort_cnt[tid], ia = s_sort_id[tid];
                    uint32_t cb = s_sort_cnt[ixj], ib = s_sort_id[ixj];
                    // Order key: higher count first; on tie, lower expert_id first
                    bool a_before_b = (ca > cb) || ((ca == cb) && (ia < ib));
                    bool do_swap    = want_desc ? (!a_before_b) : a_before_b;
                    if (do_swap) {
                        s_sort_cnt[tid] = cb; s_sort_id[tid] = ib;
                        s_sort_cnt[ixj] = ca; s_sort_id[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5. Parallel 4-warp bucket_expert_ids packing = [hot (LPT-desc) | med (4..8) | cold (1..3)] & indirect grids
    //    Eliminates 384 serial tid==0 iterations while preserving bit-exact bucket order (0.000000 ULP!).
    uint32_t med_excl = 0u, cold_excl = 0u;
    uint32_t is_med_u = 0u, is_cold_u = 0u;
    if (tid < INK5_N_EXPERTS) {
        const uint32_t sc_sorted = s_sort_cnt[tid];
        const uint32_t is_hot_s  = (sc_sorted >= INK5_MOE_HOT_MIN_TOKENS) ? 1u : 0u;
        const uint32_t hot_tiles = (is_hot_s != 0u) ? ((sc_sorted + 63u) / 64u) : 0u;
        if (is_hot_s != 0u) {
            bucket_ids[tid] = s_sort_id[tid];
        }
        is_med_u  = (cnt >= 4u && cnt <= INK5_MOE_MED_MAX_TOKENS) ? 1u : 0u;
        is_cold_u = (cnt >= 1u && cnt <= INK5_MOE_COLD_MAX_TOKENS) ? 1u : 0u;

        const uint32_t hot_s   = simd_sum(is_hot_s);
        const uint32_t tiles_s = simd_sum(hot_tiles);
        med_excl  = simd_prefix_exclusive_sum(is_med_u);
        cold_excl = simd_prefix_exclusive_sum(is_cold_u);
        if (lane_id == 31u) {
            s_offsets[0u  + sg_id] = hot_s;
            s_offsets[4u  + sg_id] = tiles_s;
            s_offsets[8u  + sg_id] = med_excl  + is_med_u;
            s_offsets[12u + sg_id] = cold_excl + is_cold_u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_hot           = s_offsets[0]  + s_offsets[1]  + s_offsets[2]  + s_offsets[3];
    const uint32_t total_hot_tiles = s_offsets[4]  + s_offsets[5]  + s_offsets[6]  + s_offsets[7];
    const uint32_t n_med           = s_offsets[8]  + s_offsets[9]  + s_offsets[10] + s_offsets[11];
    const uint32_t n_cold          = s_offsets[12] + s_offsets[13] + s_offsets[14] + s_offsets[15];

    if (tid < INK5_N_EXPERTS) {
        uint32_t warp_med = 0u, warp_cold = 0u;
        for (ushort w = 0u; w < sg_id; ++w) {
            warp_med  += s_offsets[8u  + w];
            warp_cold += s_offsets[12u + w];
        }
        if (is_med_u != 0u) {
            bucket_ids[n_hot + warp_med + med_excl] = uint32_t(tid);
        } else if (is_cold_u != 0u) {
            bucket_ids[n_hot + n_med + warp_cold + cold_excl] = uint32_t(tid);
        }
    }

    if (tid == 0u) {

        const bool use_arena3 = ((args.flags & INK5_ARGS_FLAG_USE_ARENA3) != 0u) &&
                                (M >= INK5_ARENA3_MIN_M) &&
                                ((desc.visit_flags & INK5_VFLAG_HAS_ARENA3) != 0u);

        plan->num_tokens         = M;
        plan->regime             = INK5_MOE_REGIME_BATCHED;
        plan->use_arena3_int8    = use_arena3 ? 1u : 0u;
        plan->num_active_experts = n_hot + n_med + n_cold;
        plan->num_hot_experts    = n_hot;
        plan->num_med_experts    = n_med;
        plan->num_cold_experts   = n_cold;
        plan->total_hot_tiles    = total_hot_tiles;
        plan->_pad_u32           = 0u;

        // MTLDispatchThreadgroupsIndirectArguments tuples matching inkling_moe.metal (#33)
        plan->decode_c2a_dispatch[0] = 0u;              plan->decode_c2a_dispatch[1] = 1u;  plan->decode_c2a_dispatch[2] = 1u;
        // Reuse decode_c2b_dispatch (unused in BATCHED mode) for Hot Phase 2 Down (36 x 64-col blocks = 2304).
        plan->decode_c2b_dispatch[0] = total_hot_tiles; plan->decode_c2b_dispatch[1] = 36u; plan->decode_c2b_dispatch[2] = 1u;
        const uint32_t n_cm = n_med + n_cold;
        plan->cold_dispatch[0] = n_cm;                  plan->cold_dispatch[1] = 18u;       plan->cold_dispatch[2] = 1u;
        plan->med_dispatch[0]  = n_cm;                  plan->med_dispatch[1]  = 36u;       plan->med_dispatch[2]  = 1u;
        // Hot Phase 1 Gate+Up: Arena 3 processes 64 Gate + 64 Up cols in 1 TG per hot tile; NVFP4/8-bit use 2x X-tiles!
        plan->hot_dispatch[0]  = use_arena3 ? total_hot_tiles : (total_hot_tiles * 2u);
        plan->hot_dispatch[1]  = 18u;
        plan->hot_dispatch[2]  = 1u;
    }
}

union alignas(8) Ink5RouterTg {
    bfloat x_sh[INK5_D_MODEL]; // 4,608 B = 4.5 KiB (8-B aligned for bfloat4 -> 7 TGs/core!)
    struct {
        float    s_val[4];
        uint32_t s_idx[4];
        float    s_scores[INK5_N_EXPERTS];
    } single;
};

// Primary router kernel:
//   - M <= 16: dispatched {M, 64, 1}, {64, 1, 1} (64 TGs/tok -> all 40 cores active, 2 experts/TG, 4-way prefetch!)
//   - Legacy:  dispatched {M, 32, 1}, {128, 1, 1} (32 TGs/tok, 4 experts/TG)
//   - M > 16 / standalone: dispatched {M, 1, 1}, {128, 1, 1} (single-TG/tok Top-8)
kernel void inkling_router_top8(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    const uint32_t tok = tgid.x;
    if (tok >= args.num_tokens) return;

    threadgroup Ink5RouterTg tg;
    if (grid_tgs.y > 1u && args.va_router_logits != nullptr) {
        const uint32_t sgs_per_tg = (grid_tgs.y == 64u) ? 2u : 4u;
        const uint32_t tg_threads = sgs_per_tg * 32u;
        device const bfloat*  x_moe  = ink5_as_cptr<bfloat>(args.va_moe_in) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
        device const bfloat4* x_moe4 = reinterpret_cast<device const bfloat4*>(x_moe);
        threadgroup bfloat4*  x_sh4  = reinterpret_cast<threadgroup bfloat4*>(tg.x_sh);
        for (uint32_t kv = uint32_t(tid); kv < (INK5_D_MODEL / 4u); kv += tg_threads) {
            x_sh4[kv] = x_moe4[kv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t e = tgid.y * sgs_per_tg + uint32_t(sg_id);
        if (e < INK5_N_EXPERTS) {
            device const bfloat4* gate_w4 = reinterpret_cast<device const bfloat4*>(
                ink5_as_cptr<bfloat>(desc.va_router_weight) + uint64_t(e) * uint64_t(INK5_D_MODEL));
            float acc = 0.0f;
            // 4-way upfront DRAM prefetch across 512 bfloat4s + 2-step tail (exact 18-term left-associative sum -> 0 ULP!)
            static_assert((INK5_D_MODEL / 4u) == 576u, "Router 4-way prefetch expects INK5_D_MODEL/4 == 576");
            for (uint32_t kv = uint32_t(lane_id); kv < 512u; kv += 128u) {
                const bfloat4 w0 = gate_w4[kv +  0u];
                const bfloat4 w1 = gate_w4[kv + 32u];
                const bfloat4 w2 = gate_w4[kv + 64u];
                const bfloat4 w3 = gate_w4[kv + 96u];
                const float d0 = ink5_dot4_nofma(float4(x_sh4[kv +  0u]), float4(w0));
                const float d1 = ink5_dot4_nofma(float4(x_sh4[kv + 32u]), float4(w1));
                const float d2 = ink5_dot4_nofma(float4(x_sh4[kv + 64u]), float4(w2));
                const float d3 = ink5_dot4_nofma(float4(x_sh4[kv + 96u]), float4(w3));
                acc = (((acc + d0) + d1) + d2) + d3;
            }
            {
                const uint32_t kv = 512u + uint32_t(lane_id);
                const bfloat4 w0 = gate_w4[kv +  0u];
                const bfloat4 w1 = gate_w4[kv + 32u];
                const float d0 = ink5_dot4_nofma(float4(x_sh4[kv +  0u]), float4(w0));
                const float d1 = ink5_dot4_nofma(float4(x_sh4[kv + 32u]), float4(w1));
                acc = (acc + d0) + d1;
            }
            float logit = ink5_simd_sum_f32(acc);
            if (lane_id == 0u) {
                device float* router_logits = ink5_as_ptr<float>(args.va_router_logits);
                if ((args.flags & INK5_ARGS_FLAG_FUSE_M1_TOPK) != 0u) {
                    device const float* gate_b = ink5_as_cptr<float>(desc.va_router_bias);
                    float sc = ink5_sigmoid(logit); if (isnan(sc)) sc = 0.0f;
                    float bi = sc + gate_b[e];      if (isnan(bi)) bi = -INFINITY;
                    router_logits[uint64_t(e)]          = bi;
                    router_logits[128ull + uint64_t(e)] = sc;
                } else {
                    router_logits[uint64_t(tok) * uint64_t(INK5_N_EXPERTS) + uint64_t(e)] = logit;
                }
            }
        }
        return;
    }

    ink5_router_top8_single_tok_128t(desc, args, tok, tid, sg_id, lane_id,
                                     tg.single.s_val, tg.single.s_idx, tg.single.s_scores);
}

// Standalone single-TG MoePlanHeader builder (dispatched {1, 1, 1}, {128..512, 1, 1} after barrier)
kernel void inkling_moe_build_plan(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint3  tg_sz                         [[threads_per_threadgroup]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup uint32_t s_counts[INK5_N_EXPERTS];
    threadgroup uint32_t s_offsets[INK5_N_EXPERTS + 1u];
    threadgroup uint32_t s_sort_cnt[INK5_N_EXPERTS];
    threadgroup uint32_t s_sort_id[INK5_N_EXPERTS];
    alignas(4) threadgroup uint16_t s_chunk_cnt[32u * INK5_MOE_HIST_STRIDE]; // 8,320 B (0 bank conflicts!)
    threadgroup uint32_t s_topk_ids[16u * INK5_TOP_K];            //   512 B (0 mem_device flushes for M <= 16!)

    const bool   from_logits = (args.va_router_logits != nullptr && args.num_tokens <= 16u);
    const ushort num_sgs     = ushort(max(tg_sz.x >> 5u, 4u));
    ink5_build_moe_plan_128t(desc, args, from_logits, tid, sg_id, lane_id,
                             s_counts, s_offsets, s_sort_cnt, s_sort_id, s_chunk_cnt, s_topk_ids, num_sgs);
}

// Brief alias: fused single-TG router + indirect planner (Grid {1, 1, 1}, TG {128, 1, 1})
kernel void router_top8_and_indirect_plan(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint grid_tgs                        [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float    s_val[4];
    threadgroup uint32_t s_idx[4];
    threadgroup float    s_scores[INK5_N_EXPERTS];
    threadgroup uint32_t s_counts[INK5_N_EXPERTS];
    threadgroup uint32_t s_offsets[INK5_N_EXPERTS + 1u];
    threadgroup uint32_t s_sort_cnt[INK5_N_EXPERTS];
    threadgroup uint32_t s_sort_id[INK5_N_EXPERTS];
    alignas(4) threadgroup uint16_t s_chunk_cnt[32u * INK5_MOE_HIST_STRIDE];
    threadgroup uint32_t s_topk_ids[16u * INK5_TOP_K];

    if (grid_tgs == 1u) {
        for (uint32_t tok = 0u; tok < args.num_tokens; ++tok) {
            ink5_router_top8_single_tok_128t(desc, args, tok, tid, sg_id, lane_id, s_val, s_idx, s_scores);
        }
        ink5_build_moe_plan_128t(desc, args, false, tid, sg_id, lane_id,
                                 s_counts, s_offsets, s_sort_cnt, s_sort_id, s_chunk_cnt, s_topk_ids);
    } else if (tgid < args.num_tokens) {
        ink5_router_top8_single_tok_128t(desc, args, tgid, tid, sg_id, lane_id, s_val, s_idx, s_scores);
    }
}

// =============================================================================
// 10. residual_commit_and_tap / inkling_residual_add_commit_{attn,mlp}
//     Exact FP32 no-FMA residual addition, AttnRes block boundary commit (L0/L6/L12/L18),
//     Pre-MLP AttnRes + mlp_norm (post-Attn stage), Prelude L5 snapshot (prelude_hidden),
//     Core Pass 1/2 prev_pass_blocks save + prelude reset, and conditional dual-write to
//     DSpark tap_buf at target tap visits!
//     Grid: {M, 1, 1}, TG: {256, 1, 1}
// =============================================================================

template <uint32_t N_ELEMS = 9u, ushort NUM_SG = 8u>
inline void ink5_residual_add_commit_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    device float* prelude_hidden,
    bool is_post_mlp,
    uint32_t tok,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_red,
    thread float* out_cur_x = nullptr)
{
    constexpr uint32_t STRIDE = uint32_t(NUM_SG) * 32u;
    static_assert(N_ELEMS * STRIDE == INK5_D_MODEL, "N_ELEMS * NUM_SG * 32 must equal INK5_D_MODEL");
    const uint32_t M = args.num_tokens;
    if (tok >= M) return;

    device float*       x_res   = ink5_as_ptr<float>(args.va_x_residual) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    device float*       blocks  = ink5_as_ptr<float>(args.va_attn_res_blocks);
    const uint32_t phys = uint32_t(desc.physical_layer_id);

    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
    device const KvPageMeta* kv_meta = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);

    const bool same1      = (tok >= 1u) && (token_seqs == nullptr || token_seqs[tok - 1u] == seq_id);
    const bool same2      = same1 && (tok >= 2u) && (token_seqs == nullptr || token_seqs[tok - 2u] == seq_id);
    const bool same3      = same2 && (tok >= 3u) && (token_seqs == nullptr || token_seqs[tok - 3u] == seq_id);
    const bool is_run_end = (tok + 1u >= M) || (token_seqs != nullptr && token_seqs[tok + 1u] != seq_id);

    // Execute K/V trace + deferred k_sconv/v_sconv commit strictly BEFORE fuse_par_attn writes m_ptr(2)
    // (guarantees zero va_k_buf/va_v_buf aliasing for ALL single-seq M in 2..max_chunk_tokens!).
    if (!is_post_mlp) {
        if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
            device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                              + (uint64_t(desc.sconv_state_idx) * uint64_t(M) + uint64_t(tok)) * 6656ull;
            device const bfloat* k_in = ink5_as_cptr<bfloat>(args.va_k_buf) + uint64_t(tok) * uint64_t(INK5_KV_DIM);
            device const bfloat* v_in = ink5_as_cptr<bfloat>(args.va_v_buf) + uint64_t(tok) * uint64_t(INK5_KV_DIM);
            if (k_in != nullptr && v_in != nullptr) {
                for (uint32_t c = uint32_t(tid); c < INK5_KV_DIM; c += STRIDE) {
                    tr[c] = k_in[c];
                    tr[INK5_KV_DIM + c] = v_in[c];
                }
            }
        }
        if (same1 && is_run_end) {
            device bfloat* k_st = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), 0u);
            device bfloat* v_st = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), 1u);
            device const bfloat* k_in = ink5_as_cptr<bfloat>(args.va_k_buf);
            device const bfloat* v_in = ink5_as_cptr<bfloat>(args.va_v_buf);
            if (k_st != nullptr && v_st != nullptr && k_in != nullptr && v_in != nullptr) {
                for (uint32_t c = uint32_t(tid); c < INK5_KV_DIM; c += STRIDE) {
                    device bfloat* kc = k_st + uint64_t(c) * 3u;
                    device bfloat* vc = v_st + uint64_t(c) * 3u;
                    bfloat k0 = same2 ? k_in[uint64_t(tok - 2u) * uint64_t(INK5_KV_DIM) + uint64_t(c)] : kc[2];
                    bfloat k1 =         k_in[uint64_t(tok - 1u) * uint64_t(INK5_KV_DIM) + uint64_t(c)];
                    bfloat k2 =         k_in[uint64_t(tok)      * uint64_t(INK5_KV_DIM) + uint64_t(c)];
                    kc[0] = k0; kc[1] = k1; kc[2] = k2;

                    bfloat v0 = same2 ? v_in[uint64_t(tok - 2u) * uint64_t(INK5_KV_DIM) + uint64_t(c)] : vc[2];
                    bfloat v1 =         v_in[uint64_t(tok - 1u) * uint64_t(INK5_KV_DIM) + uint64_t(c)];
                    bfloat v2 =         v_in[uint64_t(tok)      * uint64_t(INK5_KV_DIM) + uint64_t(c)];
                    vc[0] = v0; vc[1] = v1; vc[2] = v2;
                }
            }
        }
    }

    // Optional fused single-token SConvAttn / SConvMlp OR fused M>=2 parallel SConvAttn / M>16 SConvMlp in registers (0 ULP!)
    const bool fuse_sconv   = ((args.flags & INK5_ARGS_FLAG_FUSE_SCONV_RES) != 0u);
    const bool par_sconv    = (!fuse_sconv) && ((args.flags & INK5_ARGS_FLAG_PARALLEL_SCONV) != 0u);
    const bool fuse_par_cur = par_sconv && (is_post_mlp
        ? (((args.flags & INK5_ARGS_FLAG_FUSE_PAR_SCONV_MLP) != 0u) && (args.va_router_logits != nullptr))
        : ((args.flags & INK5_ARGS_FLAG_FUSE_PAR_SCONV_ATTN) != 0u));
    device const float* delta = par_sconv
        ? ink5_attnres_block_cptr(blocks, 6u, tok, M)
        : (ink5_as_cptr<float>(args.va_sublayer_out) + uint64_t(tok) * uint64_t(INK5_D_MODEL));
    float d_vals[N_ELEMS];
    if (fuse_sconv) {
        const uint32_t conv_idx = is_post_mlp ? 3u : 2u;
        device const bfloat* sconv_w = ink5_as_cptr<bfloat>(is_post_mlp ? desc.va_mlp_sconv : desc.va_attn_sconv);
        device bfloat* state_base = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx);
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d  = uint32_t(tid) + i * STRIDE;
            float xt    = delta[d];
            if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
                device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                                  + (uint64_t(desc.sconv_state_idx) * uint64_t(M) + uint64_t(tok)) * 6656ull;
                tr[(is_post_mlp ? 4352u : 2048u) + d] = bfloat(xt);
            }
            float w0    = float(sconv_w[d * 4u + 0u]);
            float w1    = float(sconv_w[d * 4u + 1u]);
            float w2    = float(sconv_w[d * 4u + 2u]);
            float w3    = float(sconv_w[d * 4u + 3u]);
            float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
            device bfloat* st_d = (state_base != nullptr) ? (state_base + uint64_t(d) * 3u) : nullptr;
            if (st_d != nullptr) {
                h0 = float(st_d[0]);
                h1 = float(st_d[1]);
                h2 = float(st_d[2]);
            }
            float conv_sum = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * xt));
            float y = (conv_sum + xt) * INK5_INV_SQRT_5;
            if (st_d != nullptr) {
                st_d[0] = bfloat(h1);
                st_d[1] = bfloat(h2);
                st_d[2] = bfloat(xt);
            }
            d_vals[i] = float(bfloat(y));
        }
    } else if (fuse_par_cur) {
        const uint32_t conv_idx      = is_post_mlp ? 3u : 2u;
        device const float* sub_out  = ink5_as_cptr<float>(args.va_sublayer_out);
        device const bfloat* sconv_w = ink5_as_cptr<bfloat>(is_post_mlp ? desc.va_mlp_sconv : desc.va_attn_sconv);
        device bfloat* state_base    = (!same3 || (!same1 && is_run_end))
            ? ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx)
            : nullptr;
        device bfloat2* stash01 = (!is_post_mlp && same1 && is_run_end)
            ? reinterpret_cast<device bfloat2*>(ink5_pass_gate_m_ptr(args, 1u, tok, M))
            : nullptr;
        device bfloat* stash2 = (!is_post_mlp && same1 && is_run_end)
            ? reinterpret_cast<device bfloat*>(ink5_pass_gate_m_ptr(args, 2u, tok, M))
            : nullptr;
        device uchar* mlp_stash_raw = (is_post_mlp && same1 && is_run_end)
            ? reinterpret_cast<device uchar*>(ink5_as_ptr<float>(args.va_router_logits))
            : nullptr;
        device uint32_t* mlp_hdr = (mlp_stash_raw != nullptr)
            ? reinterpret_cast<device uint32_t*>(mlp_stash_raw)
            : nullptr;
        device bfloat* mlp_st = (mlp_stash_raw != nullptr)
            ? reinterpret_cast<device bfloat*>(mlp_stash_raw + 16ull)
            : nullptr;
        if (mlp_hdr != nullptr && tid == 0u) {
            mlp_hdr[0] = uint32_t(desc.sconv_state_idx);
            mlp_hdr[1] = same2 ? 1u : 0u;
        }
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            const uint32_t d = uint32_t(tid) + i * STRIDE;
            const float xt   = sub_out[uint64_t(tok) * uint64_t(INK5_D_MODEL) + uint64_t(d)];
            if (args.va_sconv_trace != nullptr && uint32_t(desc.sconv_state_idx) < 48u) {
                device bfloat* tr = ink5_as_ptr<bfloat>(args.va_sconv_trace)
                                  + (uint64_t(desc.sconv_state_idx) * uint64_t(M) + uint64_t(tok)) * 6656ull;
                tr[(is_post_mlp ? 4352u : 2048u) + d] = bfloat(xt);
            }
            const float w0 = float(sconv_w[d * 4u + 0u]);
            const float w1 = float(sconv_w[d * 4u + 1u]);
            const float w2 = float(sconv_w[d * 4u + 2u]);
            const float w3 = float(sconv_w[d * 4u + 3u]);
            device bfloat* st_d = (state_base != nullptr) ? (state_base + uint64_t(d) * 3u) : nullptr;
            const float h2 = same1
                ? sub_out[uint64_t(tok - 1u) * uint64_t(INK5_D_MODEL) + uint64_t(d)]
                : ((st_d != nullptr) ? float(st_d[2]) : 0.0f);
            const float h1 = same2
                ? sub_out[uint64_t(tok - 2u) * uint64_t(INK5_D_MODEL) + uint64_t(d)]
                : (same1
                    ? ((st_d != nullptr) ? float(st_d[2]) : 0.0f)
                    : ((st_d != nullptr) ? float(st_d[1]) : 0.0f));
            const float h0 = same3
                ? sub_out[uint64_t(tok - 3u) * uint64_t(INK5_D_MODEL) + uint64_t(d)]
                : (same2
                    ? ((st_d != nullptr) ? float(st_d[2]) : 0.0f)
                    : (same1
                        ? ((st_d != nullptr) ? float(st_d[1]) : 0.0f)
                        : ((st_d != nullptr) ? float(st_d[0]) : 0.0f)));
            const float conv_sum = ((w0 * h0) + (w1 * h1)) + ((w2 * h2) + (w3 * xt));
            d_vals[i] = float(bfloat((conv_sum + xt) * INK5_INV_SQRT_5));
            if (!same1 && is_run_end && st_d != nullptr) {
                st_d[0] = bfloat(h1);
                st_d[1] = bfloat(h2);
                st_d[2] = bfloat(xt);
            } else if (same1 && is_run_end) {
                if (is_post_mlp) {
                    mlp_st[d]                     = bfloat(h1);
                    mlp_st[INK5_D_MODEL + d]      = bfloat(h2);
                    mlp_st[2u * INK5_D_MODEL + d] = bfloat(xt);
                } else {
                    stash01[d] = bfloat2(bfloat(h1), bfloat(h2));
                    stash2[d]  = bfloat(xt);
                }
            }
        }
    } else {
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            d_vals[i] = delta[d];
        }
    }

    // Race-free deferred attn_sconv/mlp_sconv state commit for multi-token runs (run_len >= 2):
    if (par_sconv && same1 && is_run_end) {
        if (!fuse_par_cur) {
            const uint32_t conv_idx = is_post_mlp ? 3u : 2u;
            device bfloat* st_base  = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), conv_idx);
            device const bfloat2* st01 = reinterpret_cast<device const bfloat2*>(ink5_attnres_block_cptr(blocks, 5u, tok, M));
            device const bfloat*  st2  = reinterpret_cast<device const bfloat*>(ink5_attnres_block_cptr(blocks, 7u, tok, M));
            if (st_base != nullptr) {
                for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                    uint32_t d = uint32_t(tid) + i * STRIDE;
                    device bfloat* st_d = st_base + uint64_t(d) * 3u;
                    bfloat2 p01 = st01[d];
                    st_d[0] = same2 ? p01.x : st_d[2];
                    st_d[1] = p01.y;
                    st_d[2] = st2[d];
                }
            }
        }
        if (is_post_mlp && ((args.flags & INK5_ARGS_FLAG_FUSE_PAR_SCONV_ATTN) != 0u)) {
            device bfloat* st_attn = ink5_sconv_state_ptr(kv_meta, seq_id, uint32_t(desc.sconv_state_idx), 2u);
            device const bfloat2* a01 = reinterpret_cast<device const bfloat2*>(ink5_pass_gate_m_ptr(args, 1u, tok, M));
            device const bfloat*  a2  = reinterpret_cast<device const bfloat*>(ink5_pass_gate_m_ptr(args, 2u, tok, M));
            if (st_attn != nullptr) {
                for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                    uint32_t d = uint32_t(tid) + i * STRIDE;
                    device bfloat* st_d = st_attn + uint64_t(d) * 3u;
                    bfloat2 p01 = a01[d];
                    st_d[0] = p01.x;
                    st_d[1] = p01.y;
                    st_d[2] = a2[d];
                }
            }
        }
        if (!is_post_mlp && ((args.flags & INK5_ARGS_FLAG_COMMIT_PREV_SCONV_MLP) != 0u) &&
            args.va_router_logits != nullptr)
        {
            device const uchar* mlp_stash_raw = reinterpret_cast<device const uchar*>(
                ink5_as_cptr<float>(args.va_router_logits));
            device const uint32_t* mlp_hdr = reinterpret_cast<device const uint32_t*>(mlp_stash_raw);
            device const bfloat*   mlp_st  = reinterpret_cast<device const bfloat*>(mlp_stash_raw + 16ull);
            const uint32_t prev_idx   = mlp_hdr[0];
            const bool     prev_same2 = (mlp_hdr[1] != 0u);
            device bfloat* st_mlp     = ink5_sconv_state_ptr(kv_meta, seq_id, prev_idx, 3u);
            if (st_mlp != nullptr) {
                for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                    uint32_t d = uint32_t(tid) + i * STRIDE;
                    device bfloat* st_d = st_mlp + uint64_t(d) * 3u;
                    st_d[0] = prev_same2 ? mlp_st[d] : st_d[2];
                    st_d[1] = mlp_st[INK5_D_MODEL + d];
                    st_d[2] = mlp_st[2u * INK5_D_MODEL + d];
                }
            }
        }
    }

    if (!is_post_mlp) {
        // --- POST-ATTENTION COMMIT (ref/inkling_ref.py:879-898) ---
        const bool is_boundary = ((phys % INK5_ATTNRES_BLOCK_LAYERS) == 0u);
        const uint32_t commit_slot = phys / INK5_ATTNRES_BLOCK_LAYERS; // 0 (L0), 1 (L6), 2 (L12), 3 (L18)

        // Forward updated partial residual in registers (each thread tid accesses only its own d = tid + i*STRIDE
        // -> 0 cross-thread device reads, eliminating 48 mem_device cache flushes/step!).
        float cur_x_attn[N_ELEMS];
        if (is_boundary) {
            device float* dst_blk = ink5_attnres_block_ptr(blocks, commit_slot, tok, M);
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d    = uint32_t(tid) + i * STRIDE;
                dst_blk[d]    = x_res[d];
                x_res[d]      = d_vals[i];
                cur_x_attn[i] = d_vals[i];
            }
        } else {
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d    = uint32_t(tid) + i * STRIDE;
                float nx      = x_res[d] + d_vals[i];
                x_res[d]      = nx;
                cur_x_attn[i] = nx;
            }
        }

        // If no MLP Pass-Gate follows (!has_controllers), fuse Pre-MLP AttnRes + mlp_norm -> va_moe_in!
        if (desc.has_controllers == 0u) {
            device const float* mlp_q  = ink5_as_cptr<float>(desc.va_attn_res_mlp_q);
            device const bfloat* mlp_n = ink5_as_cptr<bfloat>(desc.va_mlp_norm);
            device bfloat* dst_moe     = ink5_as_ptr<bfloat>(args.va_moe_in) + uint64_t(tok) * uint64_t(INK5_D_MODEL);

            uint32_t nb = ink5_pre_mlp_num_blocks(phys);
            float mlp_h[N_ELEMS];
            ink5_block_attn_res_1q_regs<N_ELEMS, NUM_SG>(blocks, nb, x_res, mlp_q, tok, M, tid, sg_id, lane_id, smem_red, mlp_h, cur_x_attn);

            float sum_sq = 0.0f;
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                sum_sq = sum_sq + (mlp_h[i] * mlp_h[i]);
            }
            float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d = uint32_t(tid) + i * STRIDE;
                dst_moe[d] = bfloat((mlp_h[i] * inv_rms) * float(mlp_n[d]));
            }
        } else if (((args.flags & INK5_ARGS_FLAG_SPLIT_PASS_GATE) != 0u) && args.va_moe_slot_buf != nullptr) {
            // Fuse PassGateMlp prep (all M: x_buf, m_buf, cat_norm for local_k = 0) -> 0 extra dispatches/barriers!
            device const float* mlp_q = ink5_as_cptr<float>(desc.va_attn_res_mlp_q);
            uint32_t nb = ink5_pre_mlp_num_blocks(phys);
            float x_vals[N_ELEMS];
            ink5_block_attn_res_1q_regs<N_ELEMS, NUM_SG>(blocks, nb, x_res, mlp_q, tok, M, tid, sg_id, lane_id, smem_red, x_vals, cur_x_attn);

            device const float* prev_blocks = ink5_as_cptr<float>(args.va_prev_pass_blocks);
            device const float* msg_q = ink5_as_cptr<float>(desc.va_cross_pass_attn_mlp_q) + INK5_D_MODEL;
            float m_vals[N_ELEMS];
            ink5_cross_pass_msg_2state_regs<N_ELEMS, NUM_SG>(prev_blocks, msg_q, tok, M, tid, sg_id, lane_id, smem_red, m_vals);

            float sq_x = 0.0f, sq_m = 0.0f;
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                sq_x = sq_x + (x_vals[i] * x_vals[i]);
                sq_m = sq_m + (m_vals[i] * m_vals[i]);
            }
            float ir_x = ink5_rmsnorm_inv_rms_tg(sq_x, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);
            float ir_m = ink5_rmsnorm_inv_rms_tg(sq_m, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, NUM_SG);

            device float*  x_dst   = ink5_pass_gate_x_ptr(args, 0u, tok, M);
            device float*  m_dst   = ink5_pass_gate_m_ptr(args, 0u, tok, M);
            device bfloat* cat_dst = ink5_pass_gate_cat_ptr(args, 0u, tok, M);
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d = uint32_t(tid) + i * STRIDE;
                x_dst[d]                  = x_vals[i];
                m_dst[d]                  = m_vals[i];
                cat_dst[d]                = bfloat(x_vals[i] * ir_x);
                cat_dst[INK5_D_MODEL + d] = bfloat(m_vals[i] * ir_m);
            }
        }
    } else {
        // --- POST-MLP COMMIT (ref/inkling_ref.py:904, 958-974) ---
        float new_h[N_ELEMS];
        for (uint32_t i = 0u; i < N_ELEMS; ++i) {
            uint32_t d = uint32_t(tid) + i * STRIDE;
            float nh = float(bfloat(x_res[d] + d_vals[i]));
            new_h[i] = nh;
            x_res[d] = nh;
            if (out_cur_x != nullptr) {
                out_cur_x[i] = nh;
            }
        }

        // Conditional dual-write to DSpark tap_buf (strictly when N==3 CAPTURE_TAPS is active!)
        if (desc.dspark_tap_slot >= 0 && ((args.flags & INK5_ARGS_FLAG_CAPTURE_TAPS) != 0u) &&
            args.va_dspark_tap_buf != nullptr)
        {
            device bfloat* tap_dst = ink5_as_ptr<bfloat>(args.va_dspark_tap_buf)
                                   + (uint64_t(desc.dspark_tap_slot) * uint64_t(M) + uint64_t(tok)) * uint64_t(INK5_D_MODEL);
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d = uint32_t(tid) + i * STRIDE;
                tap_dst[d] = bfloat(new_h[i]);
            }
        }

        // End of Prelude (L5): save prelude_hidden into dedicated buffer(3) (fallback slot 4 when N>=2)
        if (phys == (INK5_CORE_START - 1u)) {
            if (prelude_hidden != nullptr) {
                device float* prel_dst = prelude_hidden + uint64_t(tok) * uint64_t(INK5_D_MODEL);
                for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                    prel_dst[uint32_t(tid) + i * STRIDE] = new_h[i];
                }
            } else if (args.active_num_passes >= 2u) {
                device float* prel_dst = ink5_attnres_block_ptr(blocks, 4u, tok, M);
                for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                    prel_dst[uint32_t(tid) + i * STRIDE] = new_h[i];
                }
            }
        }

        // End of Core Pass p < active_num_passes - 1 (L17):
        //   - Save prior-pass bank into args.va_prev_pass_blocks ([2, M, 2304]):
        //       slot 0 <- block[2] (L11_out), slot 1 <- new_h (L17_out)
        //   - Reset x_res <- prelude_hidden to begin next Core pass!
        if (desc.stage == INK5_STAGE_CORE && phys == (INK5_CORE_END - 1u) &&
            (uint32_t(desc.pass_idx) + 1u) < args.active_num_passes)
        {
            device const float* blk_l11  = ink5_attnres_block_cptr(blocks, 2u, tok, M);
            device const float* prel_src = (prelude_hidden != nullptr)
                ? (prelude_hidden + uint64_t(tok) * uint64_t(INK5_D_MODEL))
                : ink5_attnres_block_cptr(blocks, 4u, tok, M);
            device float* prev_blocks    = ink5_as_ptr<float>(args.va_prev_pass_blocks);
            device float* prev_l11       = ink5_attnres_block_ptr(prev_blocks, 0u, tok, M);
            device float* prev_l17       = ink5_attnres_block_ptr(prev_blocks, 1u, tok, M);
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                uint32_t d  = uint32_t(tid) + i * STRIDE;
                float px    = prel_src[d];
                prev_l11[d] = blk_l11[d];
                prev_l17[d] = new_h[i];
                x_res[d]    = px;
                if (out_cur_x != nullptr) {
                    out_cur_x[i] = px;
                }
            }
        }

        // End of Coda (L23): mirror final residual into slot 4 only when N>=2 (max_attn_res_blocks >= 6);
        // FinalNormAndTap reads last_args.va_x_residual directly for all N in 1..10.
        if (phys == (INK5_N_PHYSICAL_LAYERS - 1u) && args.active_num_passes >= 2u) {
            device float* final_mirror = ink5_attnres_block_ptr(blocks, 4u, tok, M);
            for (uint32_t i = 0u; i < N_ELEMS; ++i) {
                final_mirror[uint32_t(tid) + i * STRIDE] = new_h[i];
            }
        }
    }
}

// PURE <9, 8> ({256, 1, 1}) PSO for M > 16 (4 TGs/core = 32/32 warps/core, 0 ULP!)
kernel void inkling_residual_add_commit_attn(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    ink5_residual_add_commit_impl<9u, 8u>(desc, args, nullptr, false, tgid, tid, sg_id, lane_id, smem_red);
}

// PURE <3, 24> ({768, 1, 1}) zero-spill PSO for M <= 16 -> 3x warp MLP & -67% per-thread register arrays!
// Also handles M==1 MC_RESIDUAL:
//   - grid_tgs == 36u (has_controllers, {64,1,1}): 36-core Pre-MLP PassGate mix + mc_part2 partial sum_sq!
//   - grid_tgs == 1u  (!has_controllers, {768,1,1}): 1-pass Pre-MLP mix + 1 RMSNorm reusing mc_part1!
kernel void inkling_residual_add_commit_attn_768(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint grid_tgs                        [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[24];
    if (args.num_tokens == 1u && ((args.flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
        const uint32_t phys    = uint32_t(desc.physical_layer_id);
        const uint32_t nb      = ink5_pre_mlp_num_blocks(phys);
        const uint32_t total_n = nb + 1u;
        device const float* mc_part1 = ink5_mc_part1_ptr(args);

        if (grid_tgs == 36u) {
            const uint32_t c = tgid * 64u + uint32_t(tid);
            if (tgid >= 36u || c >= INK5_D_MODEL) return;
            const uint32_t n_reds = 2u * total_n + 4u;
            if (uint32_t(tid) < n_reds) {
                float s = 0.0f;
                for (uint32_t g = 0u; g < 36u; ++g) {
                    s = s + mc_part1[g * 32u + uint32_t(tid)];
                }
                smem_red[tid] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float inv_rms_s[5];
            float scores[5];
            for (uint32_t n = 0u; n < total_n; ++n) {
                float ir = ink5_rsqrt((smem_red[2u * n + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
                float dt = smem_red[2u * n + 1u];
                inv_rms_s[n] = ir;
                scores[n]    = (dt * ir) * INK5_INV_SQRT_D_MODEL;
            }
            float m_max = scores[0];
            for (uint32_t n = 1u; n < total_n; ++n) {
                m_max = max(m_max, scores[n]);
            }
            float sum_exp = 0.0f;
            for (uint32_t n = 0u; n < total_n; ++n) {
                float e = ink5_exp(scores[n] - m_max);
                scores[n] = e;
                sum_exp = sum_exp + e;
            }
            float inv_sum = 1.0f / sum_exp;
            float w_eff[5];
            for (uint32_t n = 0u; n < total_n; ++n) {
                w_eff[n] = (scores[n] * inv_sum) * inv_rms_s[n];
            }

            const uint32_t m_off = 2u * total_n;
            float ir0 = ink5_rsqrt((smem_red[m_off + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
            float d0  = smem_red[m_off + 1u];
            float ir1 = ink5_rsqrt((smem_red[m_off + 2u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
            float d1  = smem_red[m_off + 3u];
            float sc0 = (d0 * ir0) * INK5_INV_SQRT_D_MODEL;
            float sc1 = (d1 * ir1) * INK5_INV_SQRT_D_MODEL;
            float mx  = max(sc0, sc1);
            float e0  = ink5_exp(sc0 - mx);
            float e1  = ink5_exp(sc1 - mx);
            float inv = 1.0f / (e0 + e1);
            float wm0 = (e0 * inv) * ir0;
            float wm1 = (e1 * inv) * ir1;

            device const float* blocks      = ink5_as_cptr<float>(args.va_attn_res_blocks);
            device const float* x_res       = ink5_as_cptr<float>(args.va_x_residual);
            device const float* prev_blocks = ink5_as_cptr<float>(args.va_prev_pass_blocks);
            float x_val = 0.0f;
            for (uint32_t n = 0u; n < total_n; ++n) {
                device const float* src = (n < nb) ? ink5_attnres_block_cptr(blocks, n, 0u, 1u) : x_res;
                x_val = x_val + (src[c] * w_eff[n]);
            }
            float m_val = (ink5_attnres_block_cptr(prev_blocks, 0u, 0u, 1u)[c] * wm0)
                        + (ink5_attnres_block_cptr(prev_blocks, 1u, 0u, 1u)[c] * wm1);
            ink5_pass_gate_x_ptr(args, 0u, 0u, 1u)[c] = x_val;
            ink5_pass_gate_m_ptr(args, 0u, 0u, 1u)[c] = m_val;

            float sg_sq_x = ink5_simd_sum_f32(x_val * x_val);
            float sg_sq_m = ink5_simd_sum_f32(m_val * m_val);
            if (lane_id == 0u) {
                smem_red[16u + uint32_t(sg_id) * 2u + 0u] = sg_sq_x;
                smem_red[16u + uint32_t(sg_id) * 2u + 1u] = sg_sq_m;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 2u) {
                ink5_mc_part2_ptr(args)[tgid * 6u + uint32_t(tid)] =
                    smem_red[16u + uint32_t(tid)] + smem_red[18u + uint32_t(tid)];
            }
            return;
        } else {
            if (tgid >= 1u) return;
            const uint32_t n_reds = 2u * total_n;
            if (uint32_t(tid) < n_reds) {
                float s = 0.0f;
                for (uint32_t g = 0u; g < 36u; ++g) {
                    s = s + mc_part1[g * 32u + uint32_t(tid)];
                }
                smem_red[tid] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float inv_rms_s[5];
            float scores[5];
            for (uint32_t n = 0u; n < total_n; ++n) {
                float ir = ink5_rsqrt((smem_red[2u * n + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
                float dt = smem_red[2u * n + 1u];
                inv_rms_s[n] = ir;
                scores[n]    = (dt * ir) * INK5_INV_SQRT_D_MODEL;
            }
            float m_max = scores[0];
            for (uint32_t n = 1u; n < total_n; ++n) {
                m_max = max(m_max, scores[n]);
            }
            float sum_exp = 0.0f;
            for (uint32_t n = 0u; n < total_n; ++n) {
                float e = ink5_exp(scores[n] - m_max);
                scores[n] = e;
                sum_exp = sum_exp + e;
            }
            float inv_sum = 1.0f / sum_exp;
            float w_eff[5];
            for (uint32_t n = 0u; n < total_n; ++n) {
                w_eff[n] = (scores[n] * inv_sum) * inv_rms_s[n];
            }
            // Wait for all 24 warps to finish reading smem_red[0..9] before ink5_rmsnorm_inv_rms_tg overwrites it
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const float* blocks = ink5_as_cptr<float>(args.va_attn_res_blocks);
            device const float* x_res  = ink5_as_cptr<float>(args.va_x_residual);
            float mlp_h[3] = {0.0f, 0.0f, 0.0f};
            for (uint32_t n = 0u; n < total_n; ++n) {
                device const float* src = (n < nb) ? ink5_attnres_block_cptr(blocks, n, 0u, 1u) : x_res;
                float wn = w_eff[n];
                for (uint32_t i = 0u; i < 3u; ++i) {
                    uint32_t d = uint32_t(tid) + i * 768u;
                    mlp_h[i] = mlp_h[i] + (src[d] * wn);
                }
            }
            float sum_sq = 0.0f;
            for (uint32_t i = 0u; i < 3u; ++i) {
                sum_sq = sum_sq + (mlp_h[i] * mlp_h[i]);
            }
            float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 24u);
            device const bfloat* mlp_n = ink5_as_cptr<bfloat>(desc.va_mlp_norm);
            device bfloat* dst_moe     = ink5_as_ptr<bfloat>(args.va_moe_in);
            for (uint32_t i = 0u; i < 3u; ++i) {
                uint32_t d = uint32_t(tid) + i * 768u;
                dst_moe[d] = bfloat((mlp_h[i] * inv_rms) * float(mlp_n[d]));
            }
            return;
        }
    }
    ink5_residual_add_commit_impl<3u, 24u>(desc, args, nullptr, false, tgid, tid, sg_id, lane_id, smem_red);
}

// PURE <9, 8> ({256, 1, 1}) PSO for M > 16 (4 TGs/core = 32/32 warps/core, 0 ULP!)
kernel void inkling_residual_add_commit_mlp(
    constant LayerDescriptor* desc_arr   [[buffer(0)]],
    constant Ink5VisitArgs* args_arr     [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    device float* prelude_hidden         [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    float cur_x[9];
    ink5_residual_add_commit_impl<9u, 8u>(desc_arr[0], args_arr[0], prelude_hidden, true, tgid, tid, sg_id, lane_id, smem_red, cur_x);
    if ((args_arr[0].flags & INK5_ARGS_FLAG_FUSE_NEXT_PRE_ATTN) != 0u) {
        ink5_fused_pre_attn_impl<9u, 8u>(desc_arr[1], args_arr[1], tgid, tid, sg_id, lane_id, smem_red, cur_x);
    }
}

// PURE <3, 24> ({768, 1, 1}) zero-spill PSO for M <= 16 -> 3x warp MLP & -67% per-thread register arrays!
// Also handles M==1 MC_RESIDUAL:
//   - FUSE_NEXT_PRE_ATTN == 0 (visit 47): 1-instruction return (SConvMlp already committed Post-MLP!)
//   - grid_tgs == 36u (next has_controllers, {64,1,1}): 36-core 3In PassGate mix + mc_part2[36][6] partial sum_sq!
//   - grid_tgs == 1u  (!next has_controllers, {768,1,1}): 1-pass Pre-Attn mix + RMSNorm reusing mc_part1!
kernel void inkling_residual_add_commit_mlp_768(
    constant LayerDescriptor* desc_arr   [[buffer(0)]],
    constant Ink5VisitArgs* args_arr     [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    device float* prelude_hidden         [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint grid_tgs                        [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[36];
    if (args_arr[0].num_tokens == 1u && ((args_arr[0].flags & INK5_ARGS_FLAG_MC_RESIDUAL) != 0u)) {
        if ((args_arr[0].flags & INK5_ARGS_FLAG_FUSE_NEXT_PRE_ATTN) == 0u) {
            return;
        }
        constant LayerDescriptor& ndesc = desc_arr[1];
        constant Ink5VisitArgs&   nargs = args_arr[1];
        const uint32_t nphys   = uint32_t(ndesc.physical_layer_id);
        const uint32_t nb      = ink5_pre_attn_num_blocks(nphys);
        const uint32_t total_n = nb + 1u;
        device const float* mc_part1 = ink5_mc_part1_ptr(nargs);

        if (grid_tgs == 36u) {
            threadgroup float smem_sq[2][6];
            const uint32_t c = tgid * 64u + uint32_t(tid);
            if (tgid >= 36u || c >= INK5_D_MODEL) return;

            const bool is_3q     = (ndesc.is_global != 0u);
            const uint32_t m_off = (is_3q ? 4u : 2u) * total_n;
            const uint32_t n_reds = m_off + 8u;
            if (uint32_t(tid) < n_reds) {
                float s = 0.0f;
                for (uint32_t g = 0u; g < 36u; ++g) {
                    s = s + mc_part1[g * 32u + uint32_t(tid)];
                }
                smem_red[tid] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const float* blocks = ink5_as_cptr<float>(nargs.va_attn_res_blocks);
            device const float* x_res  = ink5_as_cptr<float>(nargs.va_x_residual);
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
            if (!is_3q) {
                float inv_rms_s[5];
                float scores[5];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float ir = ink5_rsqrt((smem_red[2u * n + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
                    float dt = smem_red[2u * n + 1u];
                    inv_rms_s[n] = ir;
                    scores[n]    = (dt * ir) * INK5_INV_SQRT_D_MODEL;
                }
                float m_max = scores[0];
                for (uint32_t n = 1u; n < total_n; ++n) {
                    m_max = max(m_max, scores[n]);
                }
                float sum_exp = 0.0f;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float e = ink5_exp(scores[n] - m_max);
                    scores[n] = e;
                    sum_exp = sum_exp + e;
                }
                float inv_sum = 1.0f / sum_exp;
                float xv = 0.0f;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float wn = (scores[n] * inv_sum) * inv_rms_s[n];
                    device const float* src = (n < nb) ? ink5_attnres_block_cptr(blocks, n, 0u, 1u) : x_res;
                    xv = xv + (src[c] * wn);
                }
                x0 = xv; x1 = xv; x2 = xv;
            } else {
                float inv_rms_s[5];
                float sc_q[5], sc_k[5], sc_v[5];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float ir = ink5_rsqrt((smem_red[4u * n + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
                    inv_rms_s[n] = ir;
                    sc_q[n] = (smem_red[4u * n + 1u] * ir) * INK5_INV_SQRT_D_MODEL;
                    sc_k[n] = (smem_red[4u * n + 2u] * ir) * INK5_INV_SQRT_D_MODEL;
                    sc_v[n] = (smem_red[4u * n + 3u] * ir) * INK5_INV_SQRT_D_MODEL;
                }
                float mq = sc_q[0], mk = sc_k[0], mv = sc_v[0];
                for (uint32_t n = 1u; n < total_n; ++n) {
                    mq = max(mq, sc_q[n]);
                    mk = max(mk, sc_k[n]);
                    mv = max(mv, sc_v[n]);
                }
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float eq = ink5_exp(sc_q[n] - mq); sc_q[n] = eq; sq = sq + eq;
                    float ek = ink5_exp(sc_k[n] - mk); sc_k[n] = ek; sk = sk + ek;
                    float ev = ink5_exp(sc_v[n] - mv); sc_v[n] = ev; sv = sv + ev;
                }
                float isq = 1.0f / sq, isk = 1.0f / sk, isv = 1.0f / sv;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float wq = (sc_q[n] * isq) * inv_rms_s[n];
                    float wk = (sc_k[n] * isk) * inv_rms_s[n];
                    float wv = (sc_v[n] * isv) * inv_rms_s[n];
                    device const float* src = (n < nb) ? ink5_attnres_block_cptr(blocks, n, 0u, 1u) : x_res;
                    float v = src[c];
                    x0 = x0 + (v * wq);
                    x1 = x1 + (v * wk);
                    x2 = x2 + (v * wv);
                }
            }

            float ir0 = ink5_rsqrt((smem_red[m_off + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
            float ir1 = ink5_rsqrt((smem_red[m_off + 1u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
            float wm0[3], wm1[3];
            for (uint32_t lk = 0u; lk < 3u; ++lk) {
                float d0  = smem_red[m_off + 2u + 2u * lk + 0u];
                float d1  = smem_red[m_off + 2u + 2u * lk + 1u];
                float sc0 = (d0 * ir0) * INK5_INV_SQRT_D_MODEL;
                float sc1 = (d1 * ir1) * INK5_INV_SQRT_D_MODEL;
                float mx  = max(sc0, sc1);
                float e0  = ink5_exp(sc0 - mx);
                float e1  = ink5_exp(sc1 - mx);
                float inv = 1.0f / (e0 + e1);
                wm0[lk] = (e0 * inv) * ir0;
                wm1[lk] = (e1 * inv) * ir1;
            }

            device const float* prev_blocks = ink5_as_cptr<float>(nargs.va_prev_pass_blocks);
            const float a = ink5_attnres_block_cptr(prev_blocks, 0u, 0u, 1u)[c];
            const float b = ink5_attnres_block_cptr(prev_blocks, 1u, 0u, 1u)[c];
            const float m0 = (a * wm0[0]) + (b * wm1[0]);
            const float m1 = (a * wm0[1]) + (b * wm1[1]);
            const float m2 = (a * wm0[2]) + (b * wm1[2]);

            ink5_pass_gate_x_ptr(nargs, 0u, 0u, 1u)[c] = x0;
            ink5_pass_gate_x_ptr(nargs, 1u, 0u, 1u)[c] = x1;
            ink5_pass_gate_x_ptr(nargs, 2u, 0u, 1u)[c] = x2;
            ink5_pass_gate_m_ptr(nargs, 0u, 0u, 1u)[c] = m0;
            ink5_pass_gate_m_ptr(nargs, 1u, 0u, 1u)[c] = m1;
            ink5_pass_gate_m_ptr(nargs, 2u, 0u, 1u)[c] = m2;

            const float sg_sq_x0 = ink5_simd_sum_f32(x0 * x0);
            const float sg_sq_m0 = ink5_simd_sum_f32(m0 * m0);
            const float sg_sq_x1 = is_3q ? ink5_simd_sum_f32(x1 * x1) : sg_sq_x0;
            const float sg_sq_m1 = ink5_simd_sum_f32(m1 * m1);
            const float sg_sq_x2 = is_3q ? ink5_simd_sum_f32(x2 * x2) : sg_sq_x0;
            const float sg_sq_m2 = ink5_simd_sum_f32(m2 * m2);
            if (lane_id == 0u) {
                smem_sq[sg_id][0] = sg_sq_x0;
                smem_sq[sg_id][1] = sg_sq_m0;
                smem_sq[sg_id][2] = sg_sq_x1;
                smem_sq[sg_id][3] = sg_sq_m1;
                smem_sq[sg_id][4] = sg_sq_x2;
                smem_sq[sg_id][5] = sg_sq_m2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 6u) {
                ink5_mc_part2_ptr(nargs)[tgid * 6u + uint32_t(tid)] = smem_sq[0][tid] + smem_sq[1][tid];
            }
            return;
        } else {
            if (tgid >= 1u) return;
            const bool is_3q      = (ndesc.is_3_input != 0u);
            const uint32_t n_reds = (is_3q ? 4u : 2u) * total_n;
            if (uint32_t(tid) < n_reds) {
                float s = 0.0f;
                for (uint32_t g = 0u; g < 36u; ++g) {
                    s = s + mc_part1[g * 32u + uint32_t(tid)];
                }
                smem_red[tid] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const float* blocks = ink5_as_cptr<float>(nargs.va_attn_res_blocks);
            device const float* x_res  = ink5_as_cptr<float>(nargs.va_x_residual);
            if (!is_3q) {
                float inv_rms_s[5];
                float scores[5];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float ir = ink5_rsqrt((smem_red[2u * n + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
                    float dt = smem_red[2u * n + 1u];
                    inv_rms_s[n] = ir;
                    scores[n]    = (dt * ir) * INK5_INV_SQRT_D_MODEL;
                }
                float m_max = scores[0];
                for (uint32_t n = 1u; n < total_n; ++n) {
                    m_max = max(m_max, scores[n]);
                }
                float sum_exp = 0.0f;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float e = ink5_exp(scores[n] - m_max);
                    scores[n] = e;
                    sum_exp = sum_exp + e;
                }
                float inv_sum = 1.0f / sum_exp;
                float w_eff[5];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    w_eff[n] = (scores[n] * inv_sum) * inv_rms_s[n];
                }
                // Wait for all 24 warps to finish reading smem_red[0..n_reds-1] before ink5_rmsnorm_inv_rms_tg overwrites it
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float out_q[3] = {0.0f, 0.0f, 0.0f};
                for (uint32_t n = 0u; n < total_n; ++n) {
                    device const float* src = (n < nb) ? ink5_attnres_block_cptr(blocks, n, 0u, 1u) : x_res;
                    float wn = w_eff[n];
                    for (uint32_t i = 0u; i < 3u; ++i) {
                        uint32_t d = uint32_t(tid) + i * 768u;
                        out_q[i] = out_q[i] + (src[d] * wn);
                    }
                }
                float sum_sq = 0.0f;
                for (uint32_t i = 0u; i < 3u; ++i) {
                    sum_sq = sum_sq + (out_q[i] * out_q[i]);
                }
                float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 24u);
                device const bfloat* norm_w = ink5_as_cptr<bfloat>(ndesc.va_attn_norm);
                device bfloat* dst_q        = ink5_as_ptr<bfloat>(nargs.va_x_q);
                for (uint32_t i = 0u; i < 3u; ++i) {
                    uint32_t d = uint32_t(tid) + i * 768u;
                    dst_q[d] = bfloat((out_q[i] * inv_rms) * float(norm_w[d]));
                }
            } else {
                float inv_rms_s[5];
                float sc_q[5], sc_k[5], sc_v[5];
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float ir  = ink5_rsqrt((smem_red[4u * n + 0u] / float(INK5_D_MODEL)) + INK5_RMS_NORM_EPS);
                    float k_s = ir * INK5_INV_SQRT_D_MODEL;
                    inv_rms_s[n] = ir;
                    sc_q[n] = smem_red[4u * n + 1u] * k_s;
                    sc_k[n] = smem_red[4u * n + 2u] * k_s;
                    sc_v[n] = smem_red[4u * n + 3u] * k_s;
                }
                float mq = sc_q[0], mk = sc_k[0], mv = sc_v[0];
                for (uint32_t n = 1u; n < total_n; ++n) {
                    mq = max(mq, sc_q[n]);
                    mk = max(mk, sc_k[n]);
                    mv = max(mv, sc_v[n]);
                }
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    float eq = ink5_exp(sc_q[n] - mq); sc_q[n] = eq; sq = sq + eq;
                    float ek = ink5_exp(sc_k[n] - mk); sc_k[n] = ek; sk = sk + ek;
                    float ev = ink5_exp(sc_v[n] - mv); sc_v[n] = ev; sv = sv + ev;
                }
                float isq = 1.0f / sq, isk = 1.0f / sk, isv = 1.0f / sv;
                for (uint32_t n = 0u; n < total_n; ++n) {
                    sc_q[n] = (sc_q[n] * isq) * inv_rms_s[n];
                    sc_k[n] = (sc_k[n] * isk) * inv_rms_s[n];
                    sc_v[n] = (sc_v[n] * isv) * inv_rms_s[n];
                }
                // Wait for all 24 warps to finish reading smem_red[0..n_reds-1] before ink5_rmsnorm_inv_rms_tg overwrites it
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float out_q[3] = {0.0f, 0.0f, 0.0f};
                float out_k[3] = {0.0f, 0.0f, 0.0f};
                float out_v[3] = {0.0f, 0.0f, 0.0f};
                for (uint32_t n = 0u; n < total_n; ++n) {
                    device const float* src = (n < nb) ? ink5_attnres_block_cptr(blocks, n, 0u, 1u) : x_res;
                    float wq = sc_q[n], wk = sc_k[n], wv = sc_v[n];
                    for (uint32_t i = 0u; i < 3u; ++i) {
                        uint32_t d = uint32_t(tid) + i * 768u;
                        float v = src[d];
                        out_q[i] = out_q[i] + (v * wq);
                        out_k[i] = out_k[i] + (v * wk);
                        out_v[i] = out_v[i] + (v * wv);
                    }
                }
                float ssq_q = 0.0f, ssq_k = 0.0f, ssq_v = 0.0f;
                for (uint32_t i = 0u; i < 3u; ++i) {
                    ssq_q = ssq_q + (out_q[i] * out_q[i]);
                    ssq_k = ssq_k + (out_k[i] * out_k[i]);
                    ssq_v = ssq_v + (out_v[i] * out_v[i]);
                }
                float ir_q = ink5_rmsnorm_inv_rms_tg(ssq_q, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 24u);
                float ir_k = ink5_rmsnorm_inv_rms_tg(ssq_k, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 24u);
                float ir_v = ink5_rmsnorm_inv_rms_tg(ssq_v, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 24u);

                device const bfloat* nwq = ink5_as_cptr<bfloat>(ndesc.va_q_input_norm);
                device const bfloat* nwk = ink5_as_cptr<bfloat>(ndesc.va_k_input_norm);
                device const bfloat* nwv = ink5_as_cptr<bfloat>(ndesc.va_v_input_norm);
                device bfloat* dst_q     = ink5_as_ptr<bfloat>(nargs.va_x_q);
                device bfloat* dst_k     = ink5_as_ptr<bfloat>(nargs.va_x_k);
                device bfloat* dst_v     = ink5_as_ptr<bfloat>(nargs.va_x_v);
                for (uint32_t i = 0u; i < 3u; ++i) {
                    uint32_t d = uint32_t(tid) + i * 768u;
                    dst_q[d] = bfloat((out_q[i] * ir_q) * float(nwq[d]));
                    dst_k[d] = bfloat((out_k[i] * ir_k) * float(nwk[d]));
                    dst_v[d] = bfloat((out_v[i] * ir_v) * float(nwv[d]));
                }
            }
            return;
        }
    }
    float cur_x[3];
    ink5_residual_add_commit_impl<3u, 24u>(desc_arr[0], args_arr[0], prelude_hidden, true, tgid, tid, sg_id, lane_id, smem_red, cur_x);
    if ((args_arr[0].flags & INK5_ARGS_FLAG_FUSE_NEXT_PRE_ATTN) != 0u) {
        ink5_fused_pre_attn_impl<3u, 24u>(desc_arr[1], args_arr[1], tgid, tid, sg_id, lane_id, smem_red, cur_x);
    }
}

kernel void residual_commit_and_tap(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    device float* prelude_hidden         [[buffer(3)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_red[8];
    bool is_mlp = (args.flags & INK5_ARGS_FLAG_SUBSTAGE_MLP) != 0u;
    ink5_residual_add_commit_impl(desc, args, prelude_hidden, is_mlp, tgid, tid, sg_id, lane_id, smem_red);
}

// =============================================================================
// 11. inkling_final_norm_tap & final_norm_softcap_mask_sample
//     - inkling_final_norm_tap (Grid: {B_log, 1, 1}, TG: {256, 1, 1}):
//         Final block_attn_res(blocks[0..3], L23_out, output_query) -> model.llm.norm
//         -> writes BF16 [B_log, 2304] to out_hidden_bf16 + conditional DSpark Tap Slot 3!
//     - final_norm_softcap_mask_sample (Grid: {B_log, 1, 1}, TG: {256, 1, 1}):
//         Final logit softcapping = 30.0, hard -INFINITY mask for vocab_id >= 200,058,
//         optional xgrammar bitmask with zero-NaN empty-set guard, deterministic greedy
//         argmax (lowest-ID tie-break) & deterministic top-p / rejection sampling!
// =============================================================================

kernel void inkling_final_norm_tap(
    constant Ink5GlobalDescriptor& gdesc  [[buffer(0)]],
    device const float* attn_res_blocks   [[buffer(1)]],
    device bfloat* out_hidden_bf16        [[buffer(2)]],
    device bfloat* dspark_tap_buf         [[buffer(3)]],
    device const uint32_t* logit_tok_idx  [[buffer(4)]],
    constant Ink5VisitArgs& last_args     [[buffer(5)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint grid_tgs                         [[threadgroups_per_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg_id                          [[simdgroup_index_in_threadgroup]],
    ushort lane_id                        [[thread_index_in_simdgroup]])
{
    threadgroup float smem_red[8];

    const uint32_t row   = tgid;
    (void)grid_tgs;
    const uint32_t M     = max(last_args.num_tokens, 1u);
    const uint32_t tok   = (logit_tok_idx != nullptr) ? min(logit_tok_idx[row], M - 1u) : min(row, M - 1u);

    device const float* x_final = (last_args.va_x_residual != nullptr)
        ? (ink5_as_cptr<float>(last_args.va_x_residual) + uint64_t(tok) * uint64_t(INK5_D_MODEL))
        : ink5_attnres_block_cptr(attn_res_blocks, 4u, tok, M);

    device const float*  out_q  = ink5_as_cptr<float>(gdesc.va_attn_res_output_query);
    device const bfloat* norm_w = ink5_as_cptr<bfloat>(gdesc.va_final_norm);

    // 4 completed blocks ([0:embed, 1:L5, 2:L11, 3:L17]) + partial state (L23) = 5 states
    float mixed[9];
    ink5_block_attn_res_1q_regs(attn_res_blocks, 4u, x_final, out_q, tok, M, tid, sg_id, lane_id, smem_red, mixed);

    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < 9u; ++i) {
        sum_sq = sum_sq + (mixed[i] * mixed[i]);
    }
    float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);

    device bfloat* dst = out_hidden_bf16 + uint64_t(row) * uint64_t(INK5_D_MODEL);
    const bool write_tap3 = (gdesc.dspark_post_norm_tap_slot >= 0) &&
                            ((last_args.flags & INK5_ARGS_FLAG_CAPTURE_TAPS) != 0u) &&
                            (dspark_tap_buf != nullptr);
    // Unified [4, M, 2304] BF16 tap layout matching ScratchpadLayout::off_dspark_taps,
    // inkling_residual_add_commit_mlp (slots 0..2), and inkling_dspark.metal (dspark_tap_fuse)
    device bfloat* tap3_dst = write_tap3
        ? (dspark_tap_buf + (uint64_t(gdesc.dspark_post_norm_tap_slot) * uint64_t(M) + uint64_t(tok)) * uint64_t(INK5_D_MODEL))
        : nullptr;

    for (uint32_t i = 0u; i < 9u; ++i) {
        uint32_t d = uint32_t(tid) + i * 256u;
        bfloat y = bfloat((mixed[i] * inv_rms) * float(norm_w[d]));
        dst[d] = y;
        if (write_tap3) {
            tap3_dst[d] = y;
        }
    }
}

// Sampling & Post-Logit Control Parameters (64 B aligned)
struct Ink5SampleParams {
    uint32_t num_rows;               // B_log
    uint32_t vocab_stride;           // 201088 (INK5_PADDED_LM_HEAD_VOCAB)
    uint32_t valid_vocab_limit;      // 200058 (INK5_UNPADDED_VOCAB)
    uint32_t bitmask_u32_stride;     // ceil(200058 / 32) = 6252 (or 6272 CL-aligned)
    float    logit_softcap;          // 30.0f (0.0f if LM head already softcapped)
    float    temperature;            // <= 0.0f -> deterministic greedy argmax
    float    top_p;                  // (0, 1]; 1.0f -> full categorical sampling
    uint32_t flags;                  // b0:apply_softcap, b1:use_xgrammar_mask, b2:write_probs_in_place
};

// Complete Softcap(30.0) + Hard >=200,058 -INF Mask + xgrammar Bitmask (with NaN/Empty-Set Guard)
// + Deterministic Greedy Argmax & Top-p / Rejection Sampling
// Grid: {num_rows, 1, 1}, TG: {256, 1, 1}
kernel void final_norm_softcap_mask_sample(
    constant Ink5GlobalDescriptor& gdesc  [[buffer(0)]],
    device float* logits                  [[buffer(1)]], // [num_rows, vocab_stride] FP32 (updated in-place)
    device const uint32_t* xgrammar_mask  [[buffer(2)]], // Optional [num_rows, bitmask_u32_stride] bitmask
    device const float* uniform_rng       [[buffer(3)]], // Optional [num_rows] uniform u in [0, 1)
    device int32_t* out_tokens            [[buffer(4)]], // [num_rows] sampled token IDs
    device float* out_selected_probs      [[buffer(5)]], // Optional [num_rows] p(sampled_token) for rejection sampling
    constant Ink5SampleParams& sp         [[buffer(6)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg_id                          [[simdgroup_index_in_threadgroup]],
    ushort lane_id                        [[thread_index_in_simdgroup]])
{
    const uint32_t row = tgid;
    if (row >= sp.num_rows) return;

    threadgroup float    s_val[8];
    threadgroup uint32_t s_idx[8];
    threadgroup float    s_red[8];

    const uint32_t stride      = (sp.vocab_stride > 0u) ? sp.vocab_stride : gdesc.lm_head_padded_rows;
    const uint32_t valid_limit = (sp.valid_vocab_limit > 0u) ? min(sp.valid_vocab_limit, INK5_UNPADDED_VOCAB)
                                                             : gdesc.valid_vocab_limit;
    const bool do_softcap      = ((sp.flags & 1u) != 0u) && (sp.logit_softcap > 0.0f);
    const bool use_mask        = ((sp.flags & 2u) != 0u) && (xgrammar_mask != nullptr);
    const bool write_probs     = ((sp.flags & 4u) != 0u);

    device float* row_logits = logits + uint64_t(row) * uint64_t(stride);
    device const uint32_t* row_mask = use_mask
        ? (xgrammar_mask + uint64_t(row) * uint64_t(sp.bitmask_u32_stride))
        : nullptr;

    // Pass 1: Apply final_logit_softcapping (30.0), hard -inf mask for vocab_id >= 200,058,
    //         and optional xgrammar bitmask; track BOTH masked and unmasked argmax for NaN guard!
    float    loc_max_m  = -INFINITY;
    uint32_t loc_idx_m  = 0xFFFFFFFFu;
    float    loc_max_u  = -INFINITY;
    uint32_t loc_idx_u  = 0xFFFFFFFFu;

    for (uint32_t v = uint32_t(tid); v < stride; v += 256u) {
        if (v >= valid_limit) {
            row_logits[v] = -INFINITY;
            continue;
        }
        float z = row_logits[v];
        if (isnan(z)) {
            z = -INFINITY;
        } else if (do_softcap) {
            z = ink5_tanh_softcap(z, sp.logit_softcap);
        }

        if (ink5_better_val_idx(z, v, loc_max_u, loc_idx_u)) {
            loc_max_u = z;
            loc_idx_u = v;
        }

        float zm = z;
        if (use_mask) {
            uint32_t word_idx = v >> 5u;
            uint32_t word = (word_idx < sp.bitmask_u32_stride) ? row_mask[word_idx] : 0u;
            if (((word >> (v & 31u)) & 1u) == 0u) {
                zm = -INFINITY;
            }
        }
        row_logits[v] = zm;

        if (ink5_better_val_idx(zm, v, loc_max_m, loc_idx_m)) {
            loc_max_m = zm;
            loc_idx_m = v;
        }
    }

    Ink5ValIdx best_m = ink5_tg_argmax_f32(loc_max_m, loc_idx_m, s_val, s_idx, sg_id, lane_id, 8u);
    Ink5ValIdx best_u = ink5_tg_argmax_f32(loc_max_u, loc_idx_u, s_val, s_idx, sg_id, lane_id, 8u);

    // NaN / Empty-Grammar-Intersection Guard:
    // If every allowed token was masked to -inf (or all logits NaN), fall back deterministically
    // to unmasked argmax (or EOS = 200006) -> ZERO softmax(-inf)=NaN crashes!
    if (!isfinite(best_m.val) || best_m.idx >= valid_limit) {
        if (tid == 0u) {
            int32_t fb_tok = (isfinite(best_u.val) && best_u.idx < valid_limit)
                           ? int32_t(best_u.idx)
                           : int32_t(INK5_EOS_TOKEN_ID);
            out_tokens[row] = fb_tok;
            if (out_selected_probs != nullptr) {
                out_selected_probs[row] = 1.0f;
            }
        }
        return;
    }

    // Fast path: deterministic greedy argmax (temperature <= 0)
    if (sp.temperature <= 0.0f) {
        if (tid == 0u) {
            out_tokens[row] = int32_t(best_m.idx);
            if (out_selected_probs != nullptr) {
                out_selected_probs[row] = 1.0f;
            }
        }
        return;
    }

    // Pass 2: Numerically stable softmax denominator with temperature
    const float inv_temp  = 1.0f / sp.temperature;
    const float max_logit = best_m.val;
    float loc_sum_exp = 0.0f;
    for (uint32_t v = uint32_t(tid); v < valid_limit; v += 256u) {
        float zm = row_logits[v];
        if (isfinite(zm)) {
            float e = ink5_exp((zm - max_logit) * inv_temp);
            loc_sum_exp = loc_sum_exp + e;
        }
    }
    float total_exp = ink5_tg_sum_f32(loc_sum_exp, s_red, sg_id, lane_id, 8u);
    if (!(total_exp > 0.0f) || !isfinite(total_exp)) {
        if (tid == 0u) {
            out_tokens[row] = int32_t(best_m.idx);
            if (out_selected_probs != nullptr) out_selected_probs[row] = 1.0f;
        }
        return;
    }
    const float inv_total_exp = 1.0f / total_exp;
    const float max_prob      = inv_total_exp; // exp(0) / total_exp

    // Pass 3: Deterministic Top-p (nucleus) probability threshold via 18-step parallel bisection
    //         (zero sorting scratch memory, O(18 * V/256), 0-ULP deterministic!)
    float prob_thresh = 0.0f;
    float mass_above  = 1.0f;
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float lo = 0.0f;
        float hi = max_prob;
        for (uint32_t iter = 0u; iter < 18u; ++iter) {
            float mid = (lo + hi) * 0.5f;
            float loc_mass = 0.0f;
            for (uint32_t v = uint32_t(tid); v < valid_limit; v += 256u) {
                float zm = row_logits[v];
                if (isfinite(zm)) {
                    float p = ink5_exp((zm - max_logit) * inv_temp) * inv_total_exp;
                    if (p >= mid) {
                        loc_mass = loc_mass + p;
                    }
                }
            }
            float tot_mass = ink5_tg_sum_f32(loc_mass, s_red, sg_id, lane_id, 8u);
            if (tot_mass >= sp.top_p) {
                lo = mid;
                mass_above = tot_mass;
            } else {
                hi = mid;
            }
        }
        prob_thresh = lo;
        if (!(mass_above > 0.0f)) {
            prob_thresh = 0.0f;
            mass_above  = 1.0f;
        }
    }

    // Pass 4: Deterministic inverse-CDF categorical sample from uniform_rng[row] in [0, 1)
    //         Uses block-prefix sum across 256 threads in strict ascending vocab_id order!
    const float u_raw  = (uniform_rng != nullptr) ? clamp(uniform_rng[row], 0.0f, 0.99999994f) : 0.0f;
    const float target = u_raw * mass_above;
    const float inv_mass = 1.0f / mass_above;

    // Step 4a: Each thread sums its contiguous chunk of vocab IDs [chunk_start .. chunk_end)
    const uint32_t chunk_sz    = (valid_limit + 255u) / 256u;
    const uint32_t chunk_start = uint32_t(tid) * chunk_sz;
    const uint32_t chunk_end   = min(chunk_start + chunk_sz, valid_limit);

    float my_chunk_sum = 0.0f;
    for (uint32_t v = chunk_start; v < chunk_end; ++v) {
        float zm = row_logits[v];
        float p  = 0.0f;
        if (isfinite(zm)) {
            float pr = ink5_exp((zm - max_logit) * inv_temp) * inv_total_exp;
            if (pr >= prob_thresh) {
                p = pr;
            }
        }
        if (write_probs) {
            row_logits[v] = p * inv_mass;
        }
        my_chunk_sum = my_chunk_sum + p;
    }

    // Store per-thread chunk sums to TGEM and run exact ascending prefix scan
    threadgroup float s_chunk[256];
    s_chunk[tid] = my_chunk_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc = 0.0f;
        uint32_t chosen_t = 0xFFFFFFFFu;
        float prefix_before = 0.0f;
        uint32_t last_nonzero_t = 0u;
        float last_nonzero_prefix = 0.0f;
        for (uint32_t t = 0u; t < 256u; ++t) {
            float c = s_chunk[t];
            if (c > 0.0f) {
                last_nonzero_t      = t;
                last_nonzero_prefix = acc;
                float next_acc      = acc + c;
                if (next_acc >= target) {
                    chosen_t      = t;
                    prefix_before = acc;
                    break;
                }
                acc = next_acc;
            }
        }
        if (chosen_t == 0xFFFFFFFFu) {
            chosen_t      = last_nonzero_t;
            prefix_before = last_nonzero_prefix;
        }
        s_idx[0] = chosen_t;
        s_val[0] = prefix_before;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Only the winning chunk thread scans its ~782 elements to emit exact token + probability
    if (uint32_t(tid) == s_idx[0]) {
        float acc = s_val[0];
        uint32_t sampled_v = best_m.idx;
        float    sampled_p = max_prob * inv_mass;
        for (uint32_t v = chunk_start; v < chunk_end; ++v) {
            float p = 0.0f;
            if (write_probs) {
                p = row_logits[v] * mass_above;
            } else {
                float zm = row_logits[v];
                if (isfinite(zm)) {
                    float pr = ink5_exp((zm - max_logit) * inv_temp) * inv_total_exp;
                    if (pr >= prob_thresh) p = pr;
                }
            }
            if (p > 0.0f) {
                sampled_v = v;
                sampled_p = p * inv_mass;
                acc = acc + p;
                if (acc >= target) {
                    break;
                }
            }
        }
        out_tokens[row] = int32_t(sampled_v);
        if (out_selected_probs != nullptr) {
            out_selected_probs[row] = sampled_p;
        }
    }
}
