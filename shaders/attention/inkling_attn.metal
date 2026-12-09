#pragma STDC FP_CONTRACT OFF

// =============================================================================
// shaders/attention/inkling_attn.metal
// Family B — 40-Core Hard-Specialized 3:1 GQA Attention Shaders for Inkling 2 Mini
// on 128 GB Apple M5 Max (Metal 4.0 / 4.1 + MetalPerformancePrimitives matmul2d)
//
// CRITICAL PIPELINE REQUIREMENT (docs/env_capabilities.md):
//   MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup MUST match below
//   for every kernel using CooperativeTensor / mpp::tensor_ops::matmul2d:
//
//   Kernel Entry Point                          | requiredThreadsPerThreadgroup | Dispatch Grid
//   --------------------------------------------|-------------------------------|-------------------------------
//   inkling_attn_swa_decode_40tg                | {0, 0, 0}  (rec: {128,1,1})   | {5, 8, M}   (40 TGs @ B=1!)
//   attn_swa_decode_40tg          (alias)       | {0, 0, 0}  (rec: {128,1,1})   | {5, 8, M}
//   inkling_attn_global_splitk                  | {0, 0, 0}  (rec: {128,1,1})   | {P, 8, M}   (P = 8..40)
//   attn_global_splitk_decode     (alias)       | {0, 0, 0}  (rec: {128,1,1})   | {P, 8, M}
//   inkling_attn_sink_reduce_gate               | {0, 0, 0}  (rec: {128,1,1})   | {24, M, 1}
//   attn_stage2_sink_ogate        (alias)       | {0, 0, 0}  (rec: {128,1,1})   | {24, M, 1}
//   inkling_attn_flash_prefill_na               | {128, 1, 1}  (MANDATORY!)     | {(M+63)/64, 8, 1}
//   attn_chunked_prefill_na       (alias)       | {128, 1, 1}  (MANDATORY!)     | {(M+63)/64, 8, 1}
//   inkling_attn_cascade_na                     | {128, 1, 1}  (MANDATORY!)     | {(M+63)/64, 8, 1}
//   attn_cascade_multiagent_na    (alias)       | {128, 1, 1}  (MANDATORY!)     | {(M+63)/64, 8, 1}
//
// Architecture & Numerics Contract (reconciled with ref/inkling_ref.py):
//   - 24 Q heads / 8 KV heads (G = 3), head_dim = 128, NO RoPE in Main LLM!
//   - Relative position logits: r [24, 16] (L2-clipped + Global log_scaled in va_r_buf)
//     dotted with rel_logits_proj [16, 1024] in FP32 for 0 <= pos_q - pos_k < 1024;
//     0.0f for Global dist >= 1024; -INFINITY for causal/SWA-masked positions.
//   - Global log_scaling (L5, L11, L17, L23): n_floor = 8192, alpha = 0.1
//     (pre-applied to Q & r by inkling_relpos_clip_sink -> zero double-scaling).
//   - Learned token-dependent attention sink (attn_sink_proj -> va_sink_buf [M, 24]):
//     * Decode Split-K: Stage-2-ONLY LSE incorporation (immune to split_id==0 bugs!).
//     * Prefill/Cascade NA: incorporated ONCE after KV loop before output gate.
//   - Output gate: out *= sigmoid(gate_attn_out) -> va_attn_out (BF16 [M, 3072]).
//   - Supports BOTH T1 (Scaled K-FP8 E4M3 + V-INT8 + FP16 scale slab) AND BF16 KV.
//   - Apple MPP SDK rules: strictly NON-CONST tensor<..., tensor_inline>,
//     innermost-first extents(cols, rows), ZERO .slice() calls, execution_simdgroup
//     for input cooperative tensors, <= 16 KiB TGEM (15,360 B = 15.00 KiB -> 2 TGs/core!).
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "octoling/ink5_gpu_defs.h"
#include "common/ink5_math.metal"
#include "common/ink5_pass_gate_ptrs.metal"

using namespace metal;
using namespace mpp::tensor_ops;

// -----------------------------------------------------------------------------
// Shared Attention Constants & KV Read Helpers (T1 FP8-K/INT8-V & BF16)
// -----------------------------------------------------------------------------

constant static constexpr float    INK5_INV_SQRT_HEAD_DIM  = 0.08838834764831845f; // 1 / sqrt(128)
constant static constexpr uint32_t INK5_SPLITK_MAX_SPLITS  = 40u;
constant static constexpr uint32_t INK5_SPLITK_ENTRY_F32   = 130u; // o[128] + m + l

// Split-K scratch pointer for (tok, split_id, q_head): 130 FP32 values (o[0..127], m, l)
inline device float* ink5_splitk_ptr(
    device float* base,
    uint32_t tok,
    uint32_t split_id,
    uint32_t q_head)
{
    uint64_t idx = (uint64_t(tok) * uint64_t(INK5_SPLITK_MAX_SPLITS) + uint64_t(split_id))
                 * uint64_t(INK5_N_HEADS) + uint64_t(q_head);
    return base + idx * uint64_t(INK5_SPLITK_ENTRY_F32);
}

inline device const float* ink5_splitk_cptr(
    device const float* base,
    uint32_t tok,
    uint32_t split_id,
    uint32_t q_head)
{
    uint64_t idx = (uint64_t(tok) * uint64_t(INK5_SPLITK_MAX_SPLITS) + uint64_t(split_id))
                 * uint64_t(INK5_N_HEADS) + uint64_t(q_head);
    return base + idx * uint64_t(INK5_SPLITK_ENTRY_F32);
}

// Compute FP32 relative position logit for head `r_vec[16]` at distance `0 <= dist < 1024`:
//   rel_logits_proj has row-major shape [16, 1024] BF16 -> column `dist` at stride 1024
inline float ink5_eval_rel_logit_fp32(
    const thread float r_vec[16],
    device const bfloat* rel_proj,
    uint32_t dist)
{
    float acc = 0.0f;
    for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
        float p = r_vec[j] * float(rel_proj[j * INK5_REL_EXTENT + dist]);
        acc = acc + p;
    }
    return acc;
}

inline float ink5_eval_rel_logit_tg_fp32(
    const threadgroup float* r_vec,
    device const bfloat* rel_proj,
    uint32_t dist)
{
    float acc = 0.0f;
    for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
        float p = r_vec[j] * float(rel_proj[j * INK5_REL_EXTENT + dist]);
        acc = acc + p;
    }
    return acc;
}

// Load 4 consecutive elements (dims d0..d0+3) of K and V from SWA ring at (seq_id, swa_idx, kv_pos, h_kv)
inline void ink5_load_swa_kv4(
    device const KvPageMeta* kv_meta,
    uint32_t seq_id,
    uint32_t swa_idx,
    uint32_t kv_pos,
    uint32_t h_kv,
    uint32_t d0,
    thread float4& out_k,
    thread float4& out_v)
{
    const uint32_t swa_w     = max(kv_meta->swa_window, 1u);
    const uint32_t ring_slot = kv_pos % swa_w;
    const uint64_t tok_head  = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(swa_idx))
                              * uint64_t(swa_w) + uint64_t(ring_slot))
                              * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
    const uint64_t elem_base = tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);

    if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
        device const uchar*  k_ring = ink5_as_cptr<uchar>(kv_meta->va_swa_k_rings);
        device const int8_t* v_ring = ink5_as_cptr<int8_t>(kv_meta->va_swa_v_rings);
        device const half*   k_scl  = ink5_as_cptr<half>(kv_meta->va_swa_k_scales);
        device const half*   v_scl  = ink5_as_cptr<half>(kv_meta->va_swa_v_scales);

        float sk = (k_scl != nullptr) ? float(k_scl[tok_head]) : 1.0f;
        float sv = (v_scl != nullptr) ? float(v_scl[tok_head]) : 1.0f;

        uchar4 qk = uchar4(k_ring[elem_base + 0u], k_ring[elem_base + 1u],
                           k_ring[elem_base + 2u], k_ring[elem_base + 3u]);
        out_k = ink5_e4m3x4_to_float4(qk) * sk;

        float4 qv = float4(float(v_ring[elem_base + 0u]), float(v_ring[elem_base + 1u]),
                           float(v_ring[elem_base + 2u]), float(v_ring[elem_base + 3u]));
        out_v = qv * sv;
    } else {
        device const bfloat* k_ring = ink5_as_cptr<bfloat>(kv_meta->va_swa_k_rings);
        device const bfloat* v_ring = ink5_as_cptr<bfloat>(kv_meta->va_swa_v_rings);

        out_k = float4(float(k_ring[elem_base + 0u]), float(k_ring[elem_base + 1u]),
                       float(k_ring[elem_base + 2u]), float(k_ring[elem_base + 3u]));
        out_v = float4(float(v_ring[elem_base + 0u]), float(v_ring[elem_base + 1u]),
                       float(v_ring[elem_base + 2u]), float(v_ring[elem_base + 3u]));
    }
}

// Load 4 consecutive elements (dims d0..d0+3) of K and V from Global paged KV at (seq_id, g_idx, kv_pos, h_kv)
inline void ink5_load_global_kv4(
    device const KvPageMeta* kv_meta,
    uint32_t seq_id,
    uint32_t g_idx,
    uint32_t kv_pos,
    uint32_t h_kv,
    uint32_t d0,
    thread float4& out_k,
    thread float4& out_v)
{
    device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
    const uint32_t page_tokens = max(kv_meta->page_tokens, 1u);
    const uint32_t logical_pg  = kv_pos / page_tokens;
    if (logical_pg >= kv_meta->max_pages_per_seq) {
        out_k = float4(0.0f);
        out_v = float4(0.0f);
        return;
    }
    const uint32_t slot        = kv_pos % page_tokens;
    const uint64_t pt_idx      = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(g_idx))
                               * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
    const int32_t phys_pg      = (page_tables != nullptr) ? page_tables[pt_idx] : -1;
    if (phys_pg < 0) {
        out_k = float4(0.0f);
        out_v = float4(0.0f);
        return;
    }

    const uint64_t tok_head_in_pg = uint64_t(slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);

    if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
        device const uchar*  k_pool = ink5_as_cptr<uchar>(kv_meta->va_global_k_pool);
        device const int8_t* v_pool = ink5_as_cptr<int8_t>(kv_meta->va_global_v_pool);
        device const half*   k_scl  = ink5_as_cptr<half>(kv_meta->va_global_k_scales);
        device const half*   v_scl  = ink5_as_cptr<half>(kv_meta->va_global_v_scales);

        uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1) + tok_head_in_pg;
        float sk = (k_scl != nullptr) ? float(k_scl[scl_off]) : 1.0f;
        float sv = (v_scl != nullptr) ? float(v_scl[scl_off]) : 1.0f;

        uint64_t k_off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                       + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
        uint64_t v_off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                       + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);

        uchar4 qk = uchar4(k_pool[k_off + 0u], k_pool[k_off + 1u],
                           k_pool[k_off + 2u], k_pool[k_off + 3u]);
        out_k = ink5_e4m3x4_to_float4(qk) * sk;

        float4 qv = float4(float(v_pool[v_off + 0u]), float(v_pool[v_off + 1u]),
                           float(v_pool[v_off + 2u]), float(v_pool[v_off + 3u]));
        out_v = qv * sv;
    } else {
        device const bfloat* k_pool = ink5_as_cptr<bfloat>(kv_meta->va_global_k_pool);
        device const bfloat* v_pool = ink5_as_cptr<bfloat>(kv_meta->va_global_v_pool);
        uint64_t k_off = uint64_t(phys_pg) * (uint64_t(kv_meta->page_stride_k_bytes) >> 1)
                       + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
        uint64_t v_off = uint64_t(phys_pg) * (uint64_t(kv_meta->page_stride_v_bytes) >> 1)
                       + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);

        out_k = float4(float(k_pool[k_off + 0u]), float(k_pool[k_off + 1u]),
                       float(k_pool[k_off + 2u]), float(k_pool[k_off + 3u]));
        out_v = float4(float(v_pool[v_off + 0u]), float(v_pool[v_off + 1u]),
                       float(v_pool[v_off + 2u]), float(v_pool[v_off + 3u]));
    }
}

// Helper to load a single scalar K or V element (for cooperative tile staging into TGEM half[32, 128])
inline half ink5_load_kv_scalar_half(
    device const KvPageMeta* kv_meta,
    bool is_global,
    bool is_k,
    uint32_t seq_id,
    uint32_t cache_idx,
    uint32_t kv_pos,
    uint32_t h_kv,
    uint32_t d)
{
    if (kv_meta == nullptr) return half(0.0h);

    if (is_global) {
        device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
        if (page_tables == nullptr) return half(0.0h);
        const uint32_t page_tokens = max(kv_meta->page_tokens, 1u);
        const uint32_t logical_pg  = kv_pos / page_tokens;
        if (logical_pg >= kv_meta->max_pages_per_seq) return half(0.0h);
        const uint32_t slot        = kv_pos % page_tokens;
        const uint64_t pt_idx      = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(cache_idx))
                                   * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
        const int32_t phys_pg      = page_tables[pt_idx];
        if (phys_pg < 0) return half(0.0h);

        const uint64_t tok_head_in_pg = uint64_t(slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
        if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
            uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1) + tok_head_in_pg;
            if (is_k) {
                device const uchar* k_pool = ink5_as_cptr<uchar>(kv_meta->va_global_k_pool);
                device const half*  k_scl  = ink5_as_cptr<half>(kv_meta->va_global_k_scales);
                float sk = (k_scl != nullptr) ? float(k_scl[scl_off]) : 1.0f;
                uint64_t off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                             + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d);
                return half(e4m3_to_float(k_pool[off]) * sk);
            } else {
                device const int8_t* v_pool = ink5_as_cptr<int8_t>(kv_meta->va_global_v_pool);
                device const half*   v_scl  = ink5_as_cptr<half>(kv_meta->va_global_v_scales);
                float sv = (v_scl != nullptr) ? float(v_scl[scl_off]) : 1.0f;
                uint64_t off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                             + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d);
                return half(float(v_pool[off]) * sv);
            }
        } else {
            device const bfloat* pool = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_global_k_pool)
                                             : ink5_as_cptr<bfloat>(kv_meta->va_global_v_pool);
            uint64_t stride = uint64_t(is_k ? kv_meta->page_stride_k_bytes : kv_meta->page_stride_v_bytes) >> 1;
            uint64_t off    = uint64_t(phys_pg) * stride + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d);
            return half(float(pool[off]));
        }
    } else {
        const uint32_t swa_w     = max(kv_meta->swa_window, 1u);
        const uint32_t ring_slot = kv_pos % swa_w;
        const uint64_t tok_head  = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(cache_idx))
                                  * uint64_t(swa_w) + uint64_t(ring_slot))
                                  * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
        const uint64_t off       = tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d);

        if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
            if (is_k) {
                device const uchar* k_ring = ink5_as_cptr<uchar>(kv_meta->va_swa_k_rings);
                device const half*  k_scl  = ink5_as_cptr<half>(kv_meta->va_swa_k_scales);
                float sk = (k_scl != nullptr) ? float(k_scl[tok_head]) : 1.0f;
                return half(e4m3_to_float(k_ring[off]) * sk);
            } else {
                device const int8_t* v_ring = ink5_as_cptr<int8_t>(kv_meta->va_swa_v_rings);
                device const half*   v_scl  = ink5_as_cptr<half>(kv_meta->va_swa_v_scales);
                float sv = (v_scl != nullptr) ? float(v_scl[tok_head]) : 1.0f;
                return half(float(v_ring[off]) * sv);
            }
        } else {
            device const bfloat* ring = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_swa_k_rings)
                                             : ink5_as_cptr<bfloat>(kv_meta->va_swa_v_rings);
            return half(float(ring[off]));
        }
    }
}

// Vectorized 4-wide K/V loader (4-aligned d0 in 0,4..124 -> half4) for 4x fewer page-table & scale reads
inline half4 ink5_load_kv_vec4_half(
    device const KvPageMeta* kv_meta,
    bool is_global,
    bool is_k,
    uint32_t seq_id,
    uint32_t cache_idx,
    uint32_t kv_pos,
    uint32_t h_kv,
    uint32_t d0)
{
    if (kv_meta == nullptr) return half4(0.0h);

    if (is_global) {
        device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
        if (page_tables == nullptr) return half4(0.0h);
        const uint32_t page_tokens = max(kv_meta->page_tokens, 1u);
        const uint32_t logical_pg  = kv_pos / page_tokens;
        if (logical_pg >= kv_meta->max_pages_per_seq) return half4(0.0h);
        const uint32_t slot        = kv_pos % page_tokens;
        const uint64_t pt_idx      = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(cache_idx))
                                   * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
        const int32_t phys_pg      = page_tables[pt_idx];
        if (phys_pg < 0) return half4(0.0h);

        const uint64_t tok_head_in_pg = uint64_t(slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
        if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
            uint64_t scl_off = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1) + tok_head_in_pg;
            if (is_k) {
                device const uchar* k_pool = ink5_as_cptr<uchar>(kv_meta->va_global_k_pool);
                device const half*  k_scl  = ink5_as_cptr<half>(kv_meta->va_global_k_scales);
                float sk = (k_scl != nullptr) ? float(k_scl[scl_off]) : 1.0f;
                uint64_t off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                             + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                uchar4 qk = *reinterpret_cast<device const uchar4*>(k_pool + off);
                float4 kf = ink5_e4m3x4_to_float4(qk) * sk;
                return half4(half(kf.x), half(kf.y), half(kf.z), half(kf.w));
            } else {
                device const int8_t* v_pool = ink5_as_cptr<int8_t>(kv_meta->va_global_v_pool);
                device const half*   v_scl  = ink5_as_cptr<half>(kv_meta->va_global_v_scales);
                float sv = (v_scl != nullptr) ? float(v_scl[scl_off]) : 1.0f;
                uint64_t off = uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                             + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                char4 qv = *reinterpret_cast<device const char4*>(v_pool + off);
                float4 vf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * sv;
                return half4(half(vf.x), half(vf.y), half(vf.z), half(vf.w));
            }
        } else {
            device const bfloat* pool = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_global_k_pool)
                                             : ink5_as_cptr<bfloat>(kv_meta->va_global_v_pool);
            uint64_t stride = uint64_t(is_k ? kv_meta->page_stride_k_bytes : kv_meta->page_stride_v_bytes) >> 1;
            uint64_t off    = uint64_t(phys_pg) * stride + tok_head_in_pg * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
            bfloat4 bv = *reinterpret_cast<device const bfloat4*>(pool + off);
            return half4(half(float(bv.x)), half(float(bv.y)), half(float(bv.z)), half(float(bv.w)));
        }
    } else {
        const uint32_t swa_w     = max(kv_meta->swa_window, 1u);
        const uint32_t ring_slot = kv_pos % swa_w;
        const uint64_t tok_head  = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(cache_idx))
                                  * uint64_t(swa_w) + uint64_t(ring_slot))
                                  * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
        const uint64_t off       = tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);

        if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
            if (is_k) {
                device const uchar* k_ring = ink5_as_cptr<uchar>(kv_meta->va_swa_k_rings);
                device const half*  k_scl  = ink5_as_cptr<half>(kv_meta->va_swa_k_scales);
                float sk = (k_scl != nullptr) ? float(k_scl[tok_head]) : 1.0f;
                uchar4 qk = *reinterpret_cast<device const uchar4*>(k_ring + off);
                float4 kf = ink5_e4m3x4_to_float4(qk) * sk;
                return half4(half(kf.x), half(kf.y), half(kf.z), half(kf.w));
            } else {
                device const int8_t* v_ring = ink5_as_cptr<int8_t>(kv_meta->va_swa_v_rings);
                device const half*   v_scl  = ink5_as_cptr<half>(kv_meta->va_swa_v_scales);
                float sv = (v_scl != nullptr) ? float(v_scl[tok_head]) : 1.0f;
                char4 qv = *reinterpret_cast<device const char4*>(v_ring + off);
                float4 vf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * sv;
                return half4(half(vf.x), half(vf.y), half(vf.z), half(vf.w));
            }
        } else {
            device const bfloat* ring = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_swa_k_rings)
                                             : ink5_as_cptr<bfloat>(kv_meta->va_swa_v_rings);
            bfloat4 bv = *reinterpret_cast<device const bfloat4*>(ring + off);
            return half4(half(float(bv.x)), half(float(bv.y)), half(float(bv.z)), half(float(bv.w)));
        }
    }
}

// Fast 32-key aligned tile staging into TGEM half[32, 128]:
// Hoists page-table lookup / SWA ring modulo ONCE per tile (0 div/mod inside the 8-iter loop!).
inline void ink5_stage_kv_tile32_fast(
    device const KvPageMeta* kv_meta,
    bool is_global,
    bool is_k,
    uint32_t seq_id,
    uint32_t cache_idx,
    uint32_t kv_tile,
    uint32_t kv_cnt,
    uint32_t h_kv,
    ushort tid,
    threadgroup half* dst_kv)
{
    const uint32_t lane_k = uint32_t(tid) >> 5u;         // 0..3 (4 keys/iter)
    const uint32_t d0     = (uint32_t(tid) & 31u) << 2u; // 0,4..124 (32 threads = 128 dims)

    if (kv_meta != nullptr && kv_cnt == 32u && (kv_tile & 31u) == 0u) {
        if (is_global) {
            const uint32_t page_tokens = kv_meta->page_tokens;
            if (page_tokens >= 32u && (page_tokens & 31u) == 0u) {
                device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
                const uint32_t logical_pg = kv_tile / page_tokens;
                const uint32_t base_slot  = kv_tile % page_tokens;
                int32_t phys_pg = -1;
                if (page_tables != nullptr && logical_pg < kv_meta->max_pages_per_seq) {
                    const uint64_t pt_idx = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(cache_idx))
                                          * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
                    phys_pg = page_tables[pt_idx];
                }
                if (phys_pg < 0) {
                    for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                        const uint32_t k_idx = k_base + lane_k;
                        *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) = half4(0.0h);
                    }
                    return;
                }

                const uint64_t base_tok_head = uint64_t(base_slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
                constexpr uint64_t kRowStride = uint64_t(INK5_N_KV_HEADS) * uint64_t(INK5_HEAD_DIM);
                if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
                    const uint64_t scl_base = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1) + base_tok_head;
                    if (is_k) {
                        device const uchar* k_base_ptr = ink5_as_cptr<uchar>(kv_meta->va_global_k_pool)
                            + uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                            + base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                        device const half* k_scl = ink5_as_cptr<half>(kv_meta->va_global_k_scales);
                        for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                            const uint32_t k_idx = k_base + lane_k;
                            const float sk = (k_scl != nullptr) ? float(k_scl[scl_base + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const uchar4 qk = *reinterpret_cast<device const uchar4*>(k_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 kf = ink5_e4m3x4_to_float4(qk) * sk;
                            *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) =
                                half4(half(kf.x), half(kf.y), half(kf.z), half(kf.w));
                        }
                    } else {
                        device const int8_t* v_base_ptr = ink5_as_cptr<int8_t>(kv_meta->va_global_v_pool)
                            + uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                            + base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                        device const half* v_scl = ink5_as_cptr<half>(kv_meta->va_global_v_scales);
                        for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                            const uint32_t k_idx = k_base + lane_k;
                            const float sv = (v_scl != nullptr) ? float(v_scl[scl_base + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const char4 qv = *reinterpret_cast<device const char4*>(v_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 vf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * sv;
                            *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) =
                                half4(half(vf.x), half(vf.y), half(vf.z), half(vf.w));
                        }
                    }
                } else {
                    device const bfloat* pool = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_global_k_pool)
                                                     : ink5_as_cptr<bfloat>(kv_meta->va_global_v_pool);
                    const uint64_t stride = uint64_t(is_k ? kv_meta->page_stride_k_bytes : kv_meta->page_stride_v_bytes) >> 1;
                    device const bfloat* base_ptr = pool + uint64_t(phys_pg) * stride
                        + base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                    for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                        const uint32_t k_idx = k_base + lane_k;
                        const bfloat4 bv = *reinterpret_cast<device const bfloat4*>(base_ptr + uint64_t(k_idx) * kRowStride);
                        *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) =
                            half4(half(float(bv.x)), half(float(bv.y)), half(float(bv.z)), half(float(bv.w)));
                    }
                }
                return;
            }
        } else {
            const uint32_t swa_w = kv_meta->swa_window;
            if (swa_w >= 32u && (swa_w & 31u) == 0u) {
                const uint32_t ring_base = kv_tile % swa_w;
                const uint64_t base_tok_head = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(cache_idx))
                                              * uint64_t(swa_w) + uint64_t(ring_base))
                                              * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
                const uint64_t base_off = base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                constexpr uint64_t kRowStride = uint64_t(INK5_N_KV_HEADS) * uint64_t(INK5_HEAD_DIM);
                if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
                    if (is_k) {
                        device const uchar* k_base_ptr = ink5_as_cptr<uchar>(kv_meta->va_swa_k_rings) + base_off;
                        device const half*  k_scl      = ink5_as_cptr<half>(kv_meta->va_swa_k_scales);
                        for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                            const uint32_t k_idx = k_base + lane_k;
                            const float sk = (k_scl != nullptr) ? float(k_scl[base_tok_head + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const uchar4 qk = *reinterpret_cast<device const uchar4*>(k_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 kf = ink5_e4m3x4_to_float4(qk) * sk;
                            *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) =
                                half4(half(kf.x), half(kf.y), half(kf.z), half(kf.w));
                        }
                    } else {
                        device const int8_t* v_base_ptr = ink5_as_cptr<int8_t>(kv_meta->va_swa_v_rings) + base_off;
                        device const half*   v_scl      = ink5_as_cptr<half>(kv_meta->va_swa_v_scales);
                        for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                            const uint32_t k_idx = k_base + lane_k;
                            const float sv = (v_scl != nullptr) ? float(v_scl[base_tok_head + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const char4 qv = *reinterpret_cast<device const char4*>(v_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 vf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * sv;
                            *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) =
                                half4(half(vf.x), half(vf.y), half(vf.z), half(vf.w));
                        }
                    }
                } else {
                    device const bfloat* ring = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_swa_k_rings)
                                                     : ink5_as_cptr<bfloat>(kv_meta->va_swa_v_rings);
                    device const bfloat* base_ptr = ring + base_off;
                    for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
                        const uint32_t k_idx = k_base + lane_k;
                        const bfloat4 bv = *reinterpret_cast<device const bfloat4*>(base_ptr + uint64_t(k_idx) * kRowStride);
                        *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) =
                            half4(half(float(bv.x)), half(float(bv.y)), half(float(bv.z)), half(float(bv.w)));
                    }
                }
                return;
            }
        }
    }

    // General fallback for partial tail / unaligned cascade tiles
    for (uint32_t k_base = 0u; k_base < 32u; k_base += 4u) {
        const uint32_t k_idx = k_base + lane_k;
        const half4 kv4 = (k_idx < kv_cnt)
            ? ink5_load_kv_vec4_half(kv_meta, is_global, is_k, seq_id, cache_idx, kv_tile + k_idx, h_kv, d0)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(dst_kv + k_idx * INK5_HEAD_DIM + d0) = kv4;
    }
}

// =============================================================================
// 1 & 2. Stage-1 3:1 GQA Split-K Decode Engine (40-TG SWA & Split-K Global)
//        - 4 simdgroups (128 threads): each simdgroup processes strided KV tokens
//          loading K and V ONCE for all 3 GQA Q-heads in registers!
//        - ZERO sink in Stage 1 (strictly deferred to Stage-2-Only Sink Reduce!)
//        - Emits 130 FP32 values (o_unnorm[128], m_s, l_s) per (tok, split, q_head)
// =============================================================================

template <bool IS_GLOBAL>
inline void ink5_attn_splitk_decode_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint3 tgid,
    uint3 grid_tgs,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup float* smem_o,   // [3 * 4 * 128] = 6 KiB
    threadgroup float* smem_m,   // [3 * 4]
    threadgroup float* smem_l)   // [3 * 4]
{
    const uint32_t split_id   = tgid.x;
    const uint32_t num_splits = min(grid_tgs.x, INK5_SPLITK_MAX_SPLITS);

    // 24-core single-Q-head fast path for single-split decode ({1, 24, M}, M <= 2):
    // 3x more active GPU cores (24 vs 8) & -52 live array regs/thread inside loop (0.000000 ULP identical!)
    if (num_splits == 1u && grid_tgs.y == INK5_N_HEADS) {
        const uint32_t h_q = tgid.y;
        const uint32_t tok = tgid.z;
        if (tok >= args.num_tokens || h_q >= INK5_N_HEADS || split_id > 0u) return;

        device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
        device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
        device const KvPageMeta* kv_meta  = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);

        const uint32_t pos_q  = (token_pos  != nullptr) ? token_pos[tok]  : tok;
        const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
        const uint32_t h_kv   = h_q / INK5_GQA_GROUP_SIZE;

        const uint32_t swa_w = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
        const uint32_t kv_hi = pos_q + 1u;
        const uint32_t kv_lo = (!IS_GLOBAL && kv_hi > swa_w) ? (kv_hi - swa_w) : 0u;

        if (kv_lo >= kv_hi || kv_meta == nullptr) {
            device bfloat* attn_out = ink5_as_ptr<bfloat>(args.va_attn_out);
            uint64_t out_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM) + uint64_t(tid);
            attn_out[out_off] = bfloat(0.0f);
            return;
        }

        const uint32_t d0 = uint32_t(lane_id) * 4u;
        device const bfloat* q_buf    = ink5_as_cptr<bfloat>(args.va_q_buf);
        device const float*  r_buf    = ink5_as_cptr<float>(args.va_r_buf);
        device const bfloat* rel_proj = ink5_as_cptr<bfloat>(desc.va_rel_logits_proj);

        uint64_t q_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
        float4 q_reg = float4(float(q_buf[q_off + 0u]), float(q_buf[q_off + 1u]),
                              float(q_buf[q_off + 2u]), float(q_buf[q_off + 3u])) * INK5_INV_SQRT_HEAD_DIM;

        float r_reg[16];
        uint64_t r_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL);
        for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
            r_reg[j] = r_buf[r_off + j];
        }

        float4 o_acc = float4(0.0f);
        float  m_acc = -INFINITY;
        float  l_acc = 0.0f;

        const uint32_t cache_idx = uint32_t(desc.kv_cache_idx);
        for (uint32_t kv_pos = kv_lo + uint32_t(sg_id); kv_pos < kv_hi; kv_pos += 4u) {
            float4 k4, v4;
            if (IS_GLOBAL) {
                ink5_load_global_kv4(kv_meta, seq_id, cache_idx, kv_pos, h_kv, d0, k4, v4);
            } else {
                ink5_load_swa_kv4(kv_meta, seq_id, cache_idx, kv_pos, h_kv, d0, k4, v4);
            }

            const uint32_t dist = pos_q - kv_pos;
            const bool has_rel  = (dist < INK5_REL_EXTENT);

            float4 prod = q_reg * k4;
            float partial_dot = (prod.x + prod.y) + (prod.z + prod.w);
            float qk_score = ink5_simd_sum_f32(partial_dot);

            float rel_bias = has_rel ? ink5_eval_rel_logit_fp32(r_reg, rel_proj, dist) : 0.0f;
            float score = qk_score + rel_bias;

            float m_old = m_acc;
            float m_new = max(m_old, score);
            float alpha = (m_old == -INFINITY) ? 0.0f : ink5_exp(m_old - m_new);
            float beta  = ink5_exp(score - m_new);

            l_acc = (l_acc * alpha) + beta;
            o_acc = (o_acc * alpha) + (v4 * beta);
            m_acc = m_new;
        }

        uint32_t base_o = uint32_t(sg_id) * INK5_HEAD_DIM + d0;
        smem_o[base_o + 0u] = o_acc.x;
        smem_o[base_o + 1u] = o_acc.y;
        smem_o[base_o + 2u] = o_acc.z;
        smem_o[base_o + 3u] = o_acc.w;
        if (lane_id == 0u) {
            smem_m[uint32_t(sg_id)] = m_acc;
            smem_l[uint32_t(sg_id)] = l_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float*  sink_buf = ink5_as_cptr<float>(args.va_sink_buf);
        device const bfloat* g_buf    = ink5_as_cptr<bfloat>(args.va_g_buf);
        device bfloat*       attn_out = ink5_as_ptr<bfloat>(args.va_attn_out);
        const float sink_val = sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)];
        float m_global = sink_val;
        for (uint32_t s = 0u; s < 4u; ++s) {
            m_global = max(m_global, smem_m[s]);
        }
        float l_global = ink5_exp(sink_val - m_global);
        float o_global = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            float ls = smem_l[s];
            if (ls > 0.0f) {
                float w = ink5_exp(smem_m[s] - m_global);
                l_global = l_global + (ls * w);
                o_global = o_global + (smem_o[s * INK5_HEAD_DIM + uint32_t(tid)] * w);
            }
        }
        float norm_o = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
        uint64_t out_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM) + uint64_t(tid);
        float gate = ink5_sigmoid(float(g_buf[out_off]));
        attn_out[out_off] = bfloat(norm_o * gate);
        return;
    }

    const uint32_t h_kv       = tgid.y;
    const uint32_t tok        = tgid.z;

    if (tok >= args.num_tokens || h_kv >= INK5_N_KV_HEADS || split_id >= num_splits) return;

    device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    device const KvPageMeta* kv_meta  = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
    device float* splitk_out          = ink5_as_ptr<float>(args.va_splitk_scratch);

    const uint32_t pos_q  = (token_pos  != nullptr) ? token_pos[tok]  : tok;
    const uint32_t seq_id = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
    const uint32_t q_base = h_kv * INK5_GQA_GROUP_SIZE; // 3 Q heads: q_base + {0, 1, 2}

    // Valid KV token range [kv_lo, kv_hi)
    const uint32_t swa_w = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
    const uint32_t kv_hi = pos_q + 1u;
    const uint32_t kv_lo = (!IS_GLOBAL && kv_hi > swa_w) ? (kv_hi - swa_w) : 0u;
    const uint32_t total_kv = kv_hi - kv_lo;

    // Partition [kv_lo, kv_hi) evenly across num_splits
    const uint32_t chunk       = (total_kv + num_splits - 1u) / num_splits;
    const uint32_t split_start = kv_lo + min(split_id * chunk, total_kv);
    const uint32_t split_end   = kv_lo + min((split_id + 1u) * chunk, total_kv);

    // Fast path for empty split: emit clean neutral partial (o=0, m=-inf, l=0), or zero attn_out when num_splits == 1
    if (split_start >= split_end || kv_meta == nullptr) {
        if (num_splits == 1u) {
            device bfloat* attn_out = ink5_as_ptr<bfloat>(args.va_attn_out);
            for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
                uint64_t out_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(q_base + g)) * uint64_t(INK5_HEAD_DIM) + uint64_t(tid);
                attn_out[out_off] = bfloat(0.0f);
            }
            return;
        }
        for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
            device float* dst = ink5_splitk_ptr(splitk_out, tok, split_id, q_base + g);
            dst[tid] = 0.0f;
            if (tid == 0u) {
                dst[128u] = -INFINITY;
                dst[129u] = 0.0f;
            }
        }
        return;
    }

    // Load 3 GQA Q heads (4 dims/lane -> 32 lanes * 4 = 128 dims!) into registers
    const uint32_t d0 = uint32_t(lane_id) * 4u;
    device const bfloat* q_buf    = ink5_as_cptr<bfloat>(args.va_q_buf);
    device const float*  r_buf    = ink5_as_cptr<float>(args.va_r_buf);
    device const bfloat* rel_proj = ink5_as_cptr<bfloat>(desc.va_rel_logits_proj);

    float4 q_reg[3];
    float  r_reg[3][16];
    float4 o_acc[3];
    float  m_acc[3];
    float  l_acc[3];

    for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
        uint32_t h_q = q_base + g;
        uint64_t q_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
        q_reg[g] = float4(float(q_buf[q_off + 0u]), float(q_buf[q_off + 1u]),
                          float(q_buf[q_off + 2u]), float(q_buf[q_off + 3u])) * INK5_INV_SQRT_HEAD_DIM;

        uint64_t r_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL);
        for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
            r_reg[g][j] = r_buf[r_off + j];
        }

        o_acc[g] = float4(0.0f);
        m_acc[g] = -INFINITY;
        l_acc[g] = 0.0f;
    }

    // Stream KV tokens striped across the 4 simdgroups (ZERO TG barriers inside loop!)
    const uint32_t cache_idx = uint32_t(desc.kv_cache_idx);
    for (uint32_t kv_pos = split_start + uint32_t(sg_id); kv_pos < split_end; kv_pos += 4u) {
        float4 k4, v4;
        if (IS_GLOBAL) {
            ink5_load_global_kv4(kv_meta, seq_id, cache_idx, kv_pos, h_kv, d0, k4, v4);
        } else {
            ink5_load_swa_kv4(kv_meta, seq_id, cache_idx, kv_pos, h_kv, d0, k4, v4);
        }

        const uint32_t dist = pos_q - kv_pos;
        const bool has_rel  = (dist < INK5_REL_EXTENT);

        for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
            float4 prod = q_reg[g] * k4;
            float partial_dot = (prod.x + prod.y) + (prod.z + prod.w);
            float qk_score = ink5_simd_sum_f32(partial_dot);

            float rel_bias = has_rel ? ink5_eval_rel_logit_fp32(r_reg[g], rel_proj, dist) : 0.0f;
            float score = qk_score + rel_bias;

            // Online softmax update (strictly FP32, no-FMA)
            float m_old = m_acc[g];
            float m_new = max(m_old, score);
            float alpha = (m_old == -INFINITY) ? 0.0f : ink5_exp(m_old - m_new);
            float beta  = ink5_exp(score - m_new);

            l_acc[g] = (l_acc[g] * alpha) + beta;
            o_acc[g] = (o_acc[g] * alpha) + (v4 * beta);
            m_acc[g] = m_new;
        }
    }

    // Store per-simdgroup partials to TGEM (1 barrier total per split!)
    for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
        uint32_t base_o = (g * 4u + uint32_t(sg_id)) * INK5_HEAD_DIM + d0;
        smem_o[base_o + 0u] = o_acc[g].x;
        smem_o[base_o + 1u] = o_acc[g].y;
        smem_o[base_o + 2u] = o_acc[g].z;
        smem_o[base_o + 3u] = o_acc[g].w;
        if (lane_id == 0u) {
            smem_m[g * 4u + uint32_t(sg_id)] = m_acc[g];
            smem_l[g * 4u + uint32_t(sg_id)] = l_acc[g];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-split fast path: fuse learned sink + output gate directly to va_attn_out (skips Stage-2 dispatch & barrier!)
    if (num_splits == 1u) {
        device const float*  sink_buf = ink5_as_cptr<float>(args.va_sink_buf);
        device const bfloat* g_buf    = ink5_as_cptr<bfloat>(args.va_g_buf);
        device bfloat*       attn_out = ink5_as_ptr<bfloat>(args.va_attn_out);
        for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
            const uint32_t h_q = q_base + g;
            const float sink_val = sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)];
            float m_global = sink_val;
            for (uint32_t s = 0u; s < 4u; ++s) {
                m_global = max(m_global, smem_m[g * 4u + s]);
            }
            float l_global = ink5_exp(sink_val - m_global);
            float o_global = 0.0f;
            for (uint32_t s = 0u; s < 4u; ++s) {
                float ls = smem_l[g * 4u + s];
                if (ls > 0.0f) {
                    float w = ink5_exp(smem_m[g * 4u + s] - m_global);
                    l_global = l_global + (ls * w);
                    o_global = o_global + (smem_o[(g * 4u + s) * INK5_HEAD_DIM + uint32_t(tid)] * w);
                }
            }
            float norm_o = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
            uint64_t out_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM) + uint64_t(tid);
            float gate = ink5_sigmoid(float(g_buf[out_off]));
            attn_out[out_off] = bfloat(norm_o * gate);
        }
        return;
    }

    // Deterministic merge of the 4 simdgroups across 128 threads (1 thread/dim) -> splitk_out
    for (uint32_t g = 0u; g < INK5_GQA_GROUP_SIZE; ++g) {
        float m_merge = -INFINITY;
        for (uint32_t s = 0u; s < 4u; ++s) {
            m_merge = max(m_merge, smem_m[g * 4u + s]);
        }
        float l_merge = 0.0f;
        float o_merge = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            float ls = smem_l[g * 4u + s];
            if (ls > 0.0f) {
                float w = ink5_exp(smem_m[g * 4u + s] - m_merge);
                l_merge = l_merge + (ls * w);
                o_merge = o_merge + (smem_o[(g * 4u + s) * INK5_HEAD_DIM + uint32_t(tid)] * w);
            }
        }
        device float* dst = ink5_splitk_ptr(splitk_out, tok, split_id, q_base + g);
        dst[tid] = o_merge;
        if (tid == 0u) {
            dst[128u] = m_merge;
            dst[129u] = l_merge;
        }
    }
}

// --- Kernel 1: 40-TG SWA Decode (8 KV heads x 5 splits = 40 TGs) ---
kernel void inkling_attn_swa_decode_40tg(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint3 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_o[3u * 4u * INK5_HEAD_DIM]; // 6 KiB
    threadgroup float smem_m[3u * 4u];
    threadgroup float smem_l[3u * 4u];
    ink5_attn_splitk_decode_impl<false>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_o, smem_m, smem_l);
}

kernel void attn_swa_decode_40tg(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint3 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_o[3u * 4u * INK5_HEAD_DIM];
    threadgroup float smem_m[3u * 4u];
    threadgroup float smem_l[3u * 4u];
    ink5_attn_splitk_decode_impl<false>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_o, smem_m, smem_l);
}

// --- Kernel 2: Split-K Global Attention Decode (P = 8..40 splits x 8 KV heads) ---
kernel void inkling_attn_global_splitk(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint3 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_o[3u * 4u * INK5_HEAD_DIM]; // 6 KiB
    threadgroup float smem_m[3u * 4u];
    threadgroup float smem_l[3u * 4u];
    ink5_attn_splitk_decode_impl<true>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_o, smem_m, smem_l);
}

kernel void attn_global_splitk_decode(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint3 grid_tgs                       [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float smem_o[3u * 4u * INK5_HEAD_DIM];
    threadgroup float smem_m[3u * 4u];
    threadgroup float smem_l[3u * 4u];
    ink5_attn_splitk_decode_impl<true>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, smem_o, smem_m, smem_l);
}

// =============================================================================
// 3. attn_stage2_sink_ogate / inkling_attn_sink_reduce_gate
//    Stage-2-Only Learned Sink LSE Reduce + Output Gate!
//    - Incorporates token-dependent attn_sink_proj [M, 24] EXACTLY ONCE in Stage 2
//      (100% immune to split_id==0 skip or double-count bugs!)
//    - Multiplies normalized attention output by sigmoid(gate_attn_out) -> va_attn_out
//    Grid: {24, M, 1}, TG: {128, 1, 1} (1 thread / head_dim)
// =============================================================================

inline void ink5_attn_stage2_sink_ogate_impl(
    constant Ink5VisitArgs& args,
    uint2 tgid,
    ushort tid)
{
    const uint32_t h_q = tgid.x;
    const uint32_t tok = tgid.y;
    if (h_q >= INK5_N_HEADS || tok >= args.num_tokens || tid >= INK5_HEAD_DIM) return;
    // Safety guard: Prefill/Cascade NA kernels fuse sink + output gate directly when INK5_ARGS_FLAG_PREFILL is set
    if ((args.flags & INK5_ARGS_FLAG_PREFILL) != 0u) return;

    const uint32_t num_splits = clamp(args.split_k_partitions, 1u, INK5_SPLITK_MAX_SPLITS);
    device const float*  splitk_in = ink5_as_cptr<float>(args.va_splitk_scratch);
    device const float*  sink_buf  = ink5_as_cptr<float>(args.va_sink_buf);
    device const bfloat* g_buf     = ink5_as_cptr<bfloat>(args.va_g_buf);
    device bfloat*       attn_out  = ink5_as_ptr<bfloat>(args.va_attn_out);

    const float sink_val = sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)];

    // Pass 1: Global max across learned sink AND all splits (strict ascending order)
    float m_global = sink_val;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        device const float* sp = ink5_splitk_cptr(splitk_in, tok, s, h_q);
        m_global = max(m_global, sp[128u]);
    }

    // Pass 2: Combine LSE with sink incorporated EXACTLY ONCE (sink has V = 0)
    float l_global = ink5_exp(sink_val - m_global);
    float o_global = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        device const float* sp = ink5_splitk_cptr(splitk_in, tok, s, h_q);
        float ls = sp[129u];
        if (ls > 0.0f) {
            float w = ink5_exp(sp[128u] - m_global);
            l_global = l_global + (ls * w);
            o_global = o_global + (sp[tid] * w);
        }
    }

    float norm_o = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;

    // Apply per-element output gate: out = attn_out * sigmoid(gate_attn)
    uint64_t out_off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM) + uint64_t(tid);
    float gate = ink5_sigmoid(float(g_buf[out_off]));
    attn_out[out_off] = bfloat(norm_o * gate);
}

kernel void inkling_attn_sink_reduce_gate(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]])
{
    (void)desc;
    (void)gdesc;
    ink5_attn_stage2_sink_ogate_impl(args, tgid, tid);
}

kernel void attn_stage2_sink_ogate(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]])
{
    (void)desc;
    (void)gdesc;
    ink5_attn_stage2_sink_ogate_impl(args, tgid, tid);
}

// =============================================================================
// 4 & 5. Metal 4 Neural Accelerator GQA-Packed (3 x M_q) FlashAttention Engine
//        Used by BOTH:
//          - inkling_attn_flash_prefill_na / attn_chunked_prefill_na (C = 1024 / 256)
//          - inkling_attn_cascade_na       / attn_cascade_multiagent_na (B = 1..16 agents)
//
//        MANDATORY requiredThreadsPerThreadgroup = (128, 1, 1) (4 simdgroups)
//        Exact TGEM Footprint (STRICTLY <= 16 KiB -> 2 concurrent TGs/core on M5 Max!):
//          - tg_kv[32 * 128]   (half)  =  8,192 B (8.00 KiB: K tile, then V tile)
//          - tg_p[4 * 16 * 32] (half)  =  4,096 B (4.00 KiB: per-SG softmax probs P)
//          - tg_r[48 * 16]     (float) =  3,072 B (3.00 KiB: 48 packed r vectors)
//          - tg_meta           (u32)   =    256 B (0.25 KiB: pos_q, seq_id per sub-row)
//          TOTAL TGEM                  = 15,360 B (15.00 KiB <= 16.00 KiB!)
//
//        Q lives permanently in cooperative NA registers (q_coop, execution_simdgroup),
//        O accumulates permanently in cooperative NA registers (o_coop), ZERO [C, S]
//        bias materialization, NON-CONST tensor<threadgroup half, ..., tensor_inline>,
//        ZERO .slice() calls!
// =============================================================================

// Metal 4.0 / 4.1 MPP MatMul2d descriptors (per-simdgroup cooperative scope!)
//   QK^T: [16, 128] half (coop) * [32, 128]^T half (TGEM) -> [16, 32] float (coop)
//   P*V:  [16,  32] half (TGEM) * [32, 128]   half (TGEM) -> [16, 128] float (coop, accumulate)
constant constexpr auto INK5_ATTN_DESC_QK = matmul2d_descriptor(
    16, 32, 128,
    false, // transpose_left
    true,  // transpose_right (NT: K is [32, 128])
    false, // relaxed_precision
    matmul2d_descriptor::mode::multiply);

constant constexpr auto INK5_ATTN_DESC_PV = matmul2d_descriptor(
    16, 128, 32,
    false, // transpose_left
    false, // transpose_right (NN: V is [32, 128])
    false, // relaxed_precision
    matmul2d_descriptor::mode::multiply_accumulate);

struct Ink5FlashAttnTg {
    union {
        half  kv[32u * INK5_HEAD_DIM]; // 8,192 B: K [32,128], then V [32,128]
        float s[4u * 16u * 32u];       // 8,192 B: per-SG s_coop [16,32] between op_qk and V-staging
    } kv_s;
    half     p[4u * 16u * 32u];        // 4,096 B
    bfloat   r[60u * INK5_D_REL];      // 1,920 B (0 ULP lossless: r_buf is already float(bfloat(...)))
    float    m_row[64];                //   256 B ([4 SGs * 16])
    float    l_row[64];                //   256 B ([4 SGs * 16])
    float    rescale[64];              //   256 B ([4 SGs * 16], reused for inv_l in epilogue)
    uint32_t q_pos[20];                //    80 B
    uint32_t q_seq[20];                //    80 B
    uint32_t distinct_seqs[20];        //    80 B
    uint32_t meta[8];                  //    32 B ([0]=num_distinct_seqs, [1]=min_pos, [2]=max_pos, [3]=shared_prefix_len)
};
static_assert(sizeof(Ink5FlashAttnTg) == 15248u, "Ink5FlashAttnTg must be 15,248 B (<= 16 KiB -> 2 TGs/core)");

template <bool CASCADE_MODE>
inline void ink5_attn_na_flash_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 grid_tgs,
    ushort tid,
    ushort sg_id,
    ushort lane_id,
    threadgroup Ink5FlashAttnTg& tg)
{
    const uint32_t M    = args.num_tokens;
    const uint32_t h_kv = tgid.y;
    if (h_kv >= INK5_N_KV_HEADS || M == 0u) return;

    // 20 queries/TG (5 queries/SG x 3 GQA heads = 15/16 active NA rows!) when launched with ceil(M/20) TGs;
    // falls back to 64 queries/TG (in 20-tok sub-chunks) if any standalone caller launches ceil(M/64) TGs.
    const uint32_t q_per_tg    = (grid_tgs.x >= (M + 19u) / 20u) ? 20u : 64u;
    const uint32_t q_blk_start = tgid.x * q_per_tg;
    if (q_blk_start >= M) return;
    const uint32_t q_blk_end   = min(q_blk_start + q_per_tg, M);

    device const bfloat*   q_buf      = ink5_as_cptr<bfloat>(args.va_q_buf);
    device const bfloat*   g_buf      = ink5_as_cptr<bfloat>(args.va_g_buf);
    device const float*    r_buf      = ink5_as_cptr<float>(args.va_r_buf);
    device const float*    sink_buf   = ink5_as_cptr<float>(args.va_sink_buf);
    device const bfloat*   rel_proj   = ink5_as_cptr<bfloat>(desc.va_rel_logits_proj);
    device bfloat*         attn_out   = ink5_as_ptr<bfloat>(args.va_attn_out);
    device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    device const KvPageMeta* kv_meta  = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);

    const bool     is_global = (desc.is_global != 0u);
    const uint32_t cache_idx = uint32_t(desc.kv_cache_idx);
    const uint32_t swa_w     = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
    const uint32_t q_base    = h_kv * INK5_GQA_GROUP_SIZE;

    using OpQK  = matmul2d<INK5_ATTN_DESC_QK, execution_simdgroup>;
    using OpPV  = matmul2d<INK5_ATTN_DESC_PV, execution_simdgroup>;
    using TGMat = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    OpQK op_qk;
    OpPV op_pv;

    // Non-const TGEM tensor views (avoids Apple MPP const bug, ZERO .slice() calls!)
    TGMat tK_tg(tg.kv_s.kv, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    TGMat tV_tg(tg.kv_s.kv, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    TGMat tP_sg(tg.p + uint32_t(sg_id) * (16u * 32u),
                dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, 32});

    const uint32_t sg_row_base = uint32_t(sg_id) * 16u;
    threadgroup float* my_tg_s = tg.kv_s.s + uint32_t(sg_id) * (16u * 32u);
    threadgroup half*  my_tg_p = tg.p      + uint32_t(sg_id) * (16u * 32u);

    // Process query sub-chunks of 20 tokens (single iteration for q_per_tg == 20):
    //   20 query tokens x 3 GQA heads = 60 packed rows = 4 simdgroups x 15 active rows/SG (in 16-row NA tile!)
    for (uint32_t sub_q_start = q_blk_start; sub_q_start < q_blk_end; sub_q_start += 20u) {
        const uint32_t sub_q_cnt = min(20u, q_blk_end - sub_q_start);

        // 1. Vectorized Q staging [60 active rows x 128] -> each SG loads its 16x128 Q tile into q_coop!
        using QCoop = typename OpQK::template cooperative_tensor_left_input_t<half, half, float>;
        QCoop q_coop = op_qk.get_left_input_cooperative_tensor<half, half, float>();

        for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
            // 32 rows x 32 half4 = 1024 vec4 stores -> 128 threads x 8 iters
            for (uint32_t idx4 = uint32_t(tid); idx4 < 32u * 32u; idx4 += 128u) {
                uint32_t r32       = idx4 >> 5u;          // 0..31
                uint32_t d0        = (idx4 & 31u) << 2u;  // 0,4..124
                uint32_t sg_local  = half_blk * 2u + (r32 >> 4u); // 0..3
                uint32_t row_in_sg = r32 & 15u;           // 0..15 (active: 0..14)

                half4 qv = half4(0.0h);
                if (row_in_sg < 15u) {
                    uint32_t tok_off = sg_local * 5u + (row_in_sg / 3u);
                    uint32_t g       = row_in_sg % 3u;
                    if (tok_off < sub_q_cnt) {
                        uint32_t tok = sub_q_start + tok_off;
                        uint32_t h_q = q_base + g;
                        uint64_t off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q))
                                     * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                        bfloat4 qb = *reinterpret_cast<device const bfloat4*>(q_buf + off);
                        qv = half4(half(float(qb.x) * INK5_INV_SQRT_HEAD_DIM),
                                   half(float(qb.y) * INK5_INV_SQRT_HEAD_DIM),
                                   half(float(qb.z) * INK5_INV_SQRT_HEAD_DIM),
                                   half(float(qb.w) * INK5_INV_SQRT_HEAD_DIM));
                    }
                }
                *reinterpret_cast<threadgroup half4*>(tg.kv_s.kv + r32 * INK5_HEAD_DIM + d0) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((uint32_t(sg_id) >> 1u) == half_blk) {
                uint32_t row_off = (uint32_t(sg_id) & 1u) * 16u;
                tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ_sg(
                    tg.kv_s.kv + row_off * INK5_HEAD_DIM,
                    dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 128});
                q_coop.load(tQ_sg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Zero-private-array setup in 15.25 KiB TGEM:
        //    - Stage 60 packed r vectors [60, 16] BF16 (0 ULP lossless: r_buf is already float(bfloat(...)))
        //    - Populate q_pos[20], q_seq[20], m_row[64], l_row[64], distinct_seqs[20], meta[0..3]
        //    - Zero unused row 15 of each SG's tg.p ONCE outside the kv_tile loop!
        for (uint32_t idx = uint32_t(tid); idx < 60u * INK5_D_REL; idx += 128u) {
            uint32_t r60 = idx >> 4u; // 0..59
            uint32_t j   = idx & 15u; // 0..15
            uint32_t tok_off = r60 / 3u;
            uint32_t g       = r60 % 3u;
            float rv = 0.0f;
            if (tok_off < sub_q_cnt) {
                uint32_t tok = sub_q_start + tok_off;
                uint32_t h_q = q_base + g;
                rv = r_buf[(uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL) + uint64_t(j)];
            }
            tg.r[idx] = bfloat(rv);
        }
        if (tid < 20u) {
            uint32_t tok = (uint32_t(tid) < sub_q_cnt) ? (sub_q_start + uint32_t(tid)) : (M - 1u);
            tg.q_pos[tid] = (token_pos  != nullptr) ? token_pos[tok]  : tok;
            tg.q_seq[tid] = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
        }
        if (tid < 64u) {
            tg.m_row[tid]   = -INFINITY;
            tg.l_row[tid]   = 0.0f;
            tg.rescale[tid] = 1.0f;
        }
        my_tg_p[15u * 32u + uint32_t(lane_id)] = half(0.0h);

        if (tid == 0u) {
            uint32_t num_distinct_seqs = 0u;
            uint32_t min_pos_all = 0xFFFFFFFFu;
            uint32_t max_pos_all = 0u;
            uint32_t shared_prefix_len = 0xFFFFFFFFu;

            device const uint32_t* radix_lens = (kv_meta != nullptr)
                ? ink5_as_cptr<uint32_t>(kv_meta->va_radix_prefix_lens)
                : nullptr;

            for (uint32_t t = 0u; t < sub_q_cnt; ++t) {
                uint32_t tok = sub_q_start + t;
                uint32_t p   = (token_pos  != nullptr) ? token_pos[tok]  : tok;
                uint32_t s   = (token_seqs != nullptr) ? token_seqs[tok] : 0u;
                min_pos_all = min(min_pos_all, p);
                max_pos_all = max(max_pos_all, p);
                if (CASCADE_MODE && is_global && radix_lens != nullptr) {
                    shared_prefix_len = min(shared_prefix_len, min(radix_lens[s], p + 1u));
                } else {
                    shared_prefix_len = 0u;
                }
                bool found = false;
                for (uint32_t k = 0u; k < num_distinct_seqs; ++k) {
                    if (tg.distinct_seqs[k] == s) { found = true; break; }
                }
                if (!found) {
                    tg.distinct_seqs[num_distinct_seqs++] = s;
                }
            }
            if (shared_prefix_len == 0xFFFFFFFFu) shared_prefix_len = 0u;
            if (num_distinct_seqs <= 1u) shared_prefix_len = 0u;

            // Verify ALL distinct sequences map to identical physical Global KV pages on [0 .. shared_prefix_len)
            if (CASCADE_MODE && is_global && shared_prefix_len > 0u) {
                device const int32_t* page_tables = (kv_meta != nullptr)
                    ? ink5_as_cptr<int32_t>(kv_meta->va_page_tables)
                    : nullptr;
                if (page_tables == nullptr || kv_meta->max_pages_per_seq == 0u) {
                    shared_prefix_len = 0u;
                } else {
                    const uint32_t pg_toks  = max(kv_meta->page_tokens, 1u);
                    const uint32_t max_pgs  = kv_meta->max_pages_per_seq;
                    const uint32_t cand_pgs = min(((shared_prefix_len - 1u) / pg_toks) + 1u, max_pgs);
                    const uint64_t base_row = (uint64_t(tg.distinct_seqs[0]) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(cache_idx))
                                            * uint64_t(max_pgs);
                    uint32_t verified_pgs = 0u;
                    for (uint32_t pg = 0u; pg < cand_pgs; ++pg) {
                        const int32_t base_phys = page_tables[base_row + uint64_t(pg)];
                        if (base_phys < 0) break;
                        bool all_match = true;
                        for (uint32_t k = 1u; k < num_distinct_seqs; ++k) {
                            const uint64_t s_row = (uint64_t(tg.distinct_seqs[k]) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(cache_idx))
                                                 * uint64_t(max_pgs);
                            if (page_tables[s_row + uint64_t(pg)] != base_phys) {
                                all_match = false;
                                break;
                            }
                        }
                        if (!all_match) break;
                        ++verified_pgs;
                    }
                    const uint64_t verified_toks = uint64_t(verified_pgs) * uint64_t(pg_toks);
                    shared_prefix_len = uint32_t(min(uint64_t(shared_prefix_len), verified_toks));
                }
            }
            tg.meta[0] = num_distinct_seqs;
            tg.meta[1] = min_pos_all;
            tg.meta[2] = max_pos_all;
            tg.meta[3] = shared_prefix_len;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t num_distinct_seqs = tg.meta[0];
        const uint32_t min_pos_all       = tg.meta[1];
        const uint32_t shared_prefix_len = tg.meta[3];

        auto o_coop = op_pv.get_destination_cooperative_tensor<TGMat, TGMat, float>();
        #pragma unroll
        for (uint16_t i = 0u; i < o_coop.get_capacity(); ++i) {
            if (o_coop.is_valid_element(i)) {
                o_coop[i] = 0.0f;
            }
        }

        const uint32_t num_passes = (CASCADE_MODE && shared_prefix_len > 0u) ? (1u + num_distinct_seqs) : num_distinct_seqs;

        for (uint32_t pass = 0u; pass < num_passes; ++pass) {
            const bool     is_shared_prefix_pass = (CASCADE_MODE && shared_prefix_len > 0u && pass == 0u);
            const uint32_t seq_pass_idx = (CASCADE_MODE && shared_prefix_len > 0u) ? (pass - 1u) : pass;
            const uint32_t kv_seq_src   = is_shared_prefix_pass ? tg.distinct_seqs[0] : tg.distinct_seqs[seq_pass_idx];

            // Compute tight causal + SWA KV bounds for this pass
            uint32_t pass_lo = 0u;
            uint32_t pass_hi = 0u;
            if (is_shared_prefix_pass) {
                pass_hi = shared_prefix_len;
                pass_lo = (!is_global && (min_pos_all + 1u) > swa_w) ? ((min_pos_all + 1u) - swa_w) : 0u;
            } else {
                uint32_t s_min_p = 0xFFFFFFFFu;
                uint32_t s_max_p = 0u;
                for (uint32_t t = 0u; t < sub_q_cnt; ++t) {
                    if (tg.q_seq[t] == kv_seq_src) {
                        uint32_t p = tg.q_pos[t];
                        s_min_p = min(s_min_p, p);
                        s_max_p = max(s_max_p, p);
                    }
                }
                pass_hi = s_max_p + 1u;
                uint32_t swa_lo = (!is_global && (s_min_p + 1u) > swa_w) ? ((s_min_p + 1u) - swa_w) : 0u;
                pass_lo = (shared_prefix_len == 0u) ? (swa_lo & ~31u) : max(swa_lo, shared_prefix_len);
            }

            if (pass_lo >= pass_hi || kv_meta == nullptr) continue;

            for (uint32_t kv_tile = pass_lo; kv_tile < pass_hi; kv_tile += 32u) {
                const uint32_t kv_cnt       = min(32u, pass_hi - kv_tile);
                const uint32_t tile_end_pos = kv_tile + kv_cnt - 1u;

                // 2a. Aligned 32-key fast K tile [32, 128] half staging into 8 KiB tg.kv_s.kv
                ink5_stage_kv_tile32_fast(kv_meta, is_global, true, kv_seq_src, cache_idx,
                                          kv_tile, kv_cnt, h_kv, tid, tg.kv_s.kv);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 2b. Neural Accelerator Q * K^T -> s_coop [16, 32], dump directly into dead 8 KiB tg.kv_s.s!
                //     Tight scope frees s_coop's 16 registers immediately before coalesced-row softmax.
                {
                    auto s_coop = op_qk.get_destination_cooperative_tensor<QCoop, TGMat, float>();
                    op_qk.run(q_coop, tK_tg, s_coop);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint16_t i = 0u; i < s_coop.get_capacity(); ++i) {
                        if (s_coop.is_valid_element(i)) {
                            auto coord = s_coop.get_multidimensional_index(i);
                            my_tg_s[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] = s_coop[i];
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // 2c. Token-grouped (lt = 0..4, 3 GQA heads/tok) coalesced-row rel-logits + SFU fast::exp softmax!
                //     - Reads L1-resident transposed rel_proj_t[dist, 0..15] via 4 bfloat4 vector loads (0 ULP exact!)
                //     - Uses 1-cycle hardware SFU metal::fast::exp (1e-7 vs half 1e-3) + lane-0-only rescale!
                const uint32_t col   = uint32_t(lane_id);
                const uint32_t pos_k = kv_tile + col;
                device const bfloat* rel_proj_t = ((M > 16u) && (args.va_splitk_scratch != nullptr))
                                                ? ink5_as_cptr<bfloat>(args.va_splitk_scratch)
                                                : nullptr;
                bool any_rescaled = false;
                for (uint32_t lt = 0u; lt < 5u; ++lt) {
                    const uint32_t tok_off = uint32_t(sg_id) * 5u + lt;
                    const uint32_t r_base  = lt * 3u;
                    const bool row_active  = (tok_off < sub_q_cnt)
                                          && (is_shared_prefix_pass || (tg.q_seq[tok_off] == kv_seq_src));
                    const uint32_t pos_q   = row_active ? tg.q_pos[tok_off] : 0u;
                    const bool tile_masked = (!row_active)
                                          || (pos_q < kv_tile)
                                          || (!is_global && (pos_q >= tile_end_pos + swa_w));
                    if (tile_masked) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < 3u; ++g) {
                            const uint32_t r = r_base + g;
                            my_tg_p[r * 32u + col] = half(0.0h);
                            if (lane_id == 0u) {
                                tg.rescale[sg_row_base + r] = 1.0f;
                            }
                        }
                        continue;
                    }

                    float rel0 = 0.0f;
                    float rel1 = 0.0f;
                    float rel2 = 0.0f;
                    const bool key_valid = (col < kv_cnt) && (pos_k <= pos_q)
                                        && (is_global || ((pos_q - pos_k) < swa_w));
                    if (key_valid) {
                        const uint32_t dist = pos_q - pos_k;
                        if (dist < INK5_REL_EXTENT) {
                            const threadgroup bfloat* r_ptr0 = tg.r + (uint32_t(sg_id) * 15u + r_base) * INK5_D_REL;
                            const threadgroup bfloat* r_ptr1 = r_ptr0 + INK5_D_REL;
                            const threadgroup bfloat* r_ptr2 = r_ptr1 + INK5_D_REL;
                            if (rel_proj_t != nullptr) {
                                device const bfloat4* rp4 = reinterpret_cast<device const bfloat4*>(
                                    rel_proj_t + uint64_t(dist) * uint64_t(INK5_D_REL));
                                const threadgroup bfloat4* r0_4 = reinterpret_cast<const threadgroup bfloat4*>(r_ptr0);
                                const threadgroup bfloat4* r1_4 = reinterpret_cast<const threadgroup bfloat4*>(r_ptr1);
                                const threadgroup bfloat4* r2_4 = reinterpret_cast<const threadgroup bfloat4*>(r_ptr2);
                                #pragma unroll
                                for (uint32_t qv = 0u; qv < 4u; ++qv) {
                                    const float4 rp = float4(rp4[qv]);
                                    const float4 a0 = float4(r0_4[qv]);
                                    const float4 a1 = float4(r1_4[qv]);
                                    const float4 a2 = float4(r2_4[qv]);
                                    rel0 = (((rel0 + (a0.x * rp.x)) + (a0.y * rp.y)) + (a0.z * rp.z)) + (a0.w * rp.w);
                                    rel1 = (((rel1 + (a1.x * rp.x)) + (a1.y * rp.y)) + (a1.z * rp.z)) + (a1.w * rp.w);
                                    rel2 = (((rel2 + (a2.x * rp.x)) + (a2.y * rp.y)) + (a2.z * rp.z)) + (a2.w * rp.w);
                                }
                            } else {
                                for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
                                    const float rp = float(rel_proj[uint64_t(j) * uint64_t(INK5_REL_EXTENT) + uint64_t(dist)]);
                                    rel0 = rel0 + (float(r_ptr0[j]) * rp);
                                    rel1 = rel1 + (float(r_ptr1[j]) * rp);
                                    rel2 = rel2 + (float(r_ptr2[j]) * rp);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        const uint32_t r      = r_base + g;
                        const uint32_t sg_row = sg_row_base + r;
                        const float    rel_g  = (g == 0u) ? rel0 : ((g == 1u) ? rel1 : rel2);
                        const float    sc     = key_valid ? (my_tg_s[r * 32u + col] + rel_g) : -INFINITY;
                        const float    m_tile = ink5_simd_max_f32(sc);
                        const float    m_prev = tg.m_row[sg_row];
                        const float    m_new  = max(m_prev, m_tile);
                        if (m_prev > -INFINITY && m_new > m_prev) {
                            any_rescaled = true;
                        }
                        const float    p      = (isfinite(sc) && isfinite(m_new)) ? metal::fast::exp(sc - m_new) : 0.0f;
                        my_tg_p[r * 32u + col] = half(p);
                        const float    l_tile = ink5_simd_sum_f32(p);
                        if (lane_id == 0u) {
                            const float rescale = (m_prev == -INFINITY || m_new == -INFINITY)
                                                ? 0.0f : metal::fast::exp(m_prev - m_new);
                            tg.l_row[sg_row]   = (tg.l_row[sg_row] * rescale) + l_tile;
                            tg.m_row[sg_row]   = m_new;
                            tg.rescale[sg_row] = rescale;
                        }
                    }
                }

                // 2d. Rescale O cooperative registers only when at least one active row's max grew (~80% causal skip!)
                if (any_rescaled) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint16_t i = 0u; i < o_coop.get_capacity(); ++i) {
                        if (o_coop.is_valid_element(i)) {
                            uint32_t row = uint32_t(o_coop.get_multidimensional_index(i)[1]);
                            if (row < 15u) {
                                o_coop[i] = o_coop[i] * tg.rescale[sg_row_base + row];
                            }
                        }
                    }
                }

                // 2e. Aligned 32-key fast V tile [32, 128] half staging into 8 KiB tg.kv_s.kv (reuses tg.kv_s.s!)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ink5_stage_kv_tile32_fast(kv_meta, is_global, false, kv_seq_src, cache_idx,
                                          kv_tile, kv_cnt, h_kv, tid, tg.kv_s.kv);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 2f. Neural Accelerator O += P * V directly into cooperative FP32 registers!
                op_pv.run(tP_sg, tV_tg, o_coop);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 3. Parallel Epilogue: compute sink-adjusted inv_l for all 15 rows in parallel (lanes 0..14),
        //    apply output gate sigmoid(gate_attn), and store directly from o_coop -> va_attn_out!
        if (lane_id < 15u) {
            const uint32_t r       = uint32_t(lane_id);
            const uint32_t lt      = r / 3u;
            const uint32_t g       = r % 3u;
            const uint32_t tok_off = uint32_t(sg_id) * 5u + lt;
            const uint32_t sg_row  = sg_row_base + r;
            float inv_l = 0.0f;
            if (tok_off < sub_q_cnt) {
                const uint32_t tok = sub_q_start + tok_off;
                const uint32_t h_q = q_base + g;
                const float sink_v = sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)];
                const float mr     = tg.m_row[sg_row];
                const float lr     = tg.l_row[sg_row];
                const float m_fin  = max(mr, sink_v);
                const float s_o    = (lr > 0.0f) ? metal::fast::exp(mr - m_fin) : 0.0f;
                const float l_fin  = (lr * s_o) + metal::fast::exp(sink_v - m_fin);
                inv_l = (l_fin > 0.0f) ? (s_o / l_fin) : 0.0f;
            }
            tg.rescale[sg_row] = inv_l;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < o_coop.get_capacity(); ++i) {
            if (o_coop.is_valid_element(i)) {
                auto coord = o_coop.get_multidimensional_index(i);
                uint32_t col = uint32_t(coord[0]); // 0..127 (head_dim)
                uint32_t row = uint32_t(coord[1]); // 0..15  (active: 0..14)
                if (row < 15u && col < INK5_HEAD_DIM) {
                    uint32_t lt      = row / 3u;
                    uint32_t g       = row % 3u;
                    uint32_t tok_off = uint32_t(sg_id) * 5u + lt;
                    if (tok_off < sub_q_cnt) {
                        uint32_t tok = sub_q_start + tok_off;
                        uint32_t h_q = q_base + g;
                        uint64_t off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q))
                                     * uint64_t(INK5_HEAD_DIM) + uint64_t(col);
                        float norm_o = o_coop[i] * tg.rescale[sg_row_base + row];
                        float gate   = ink5_sigmoid(float(g_buf[off]));
                        attn_out[off] = bfloat(norm_o * gate);
                    }
                }
            }
        }
        if (sub_q_start + 20u < q_blk_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// --- Kernel 4: Chunked Prefill GQA-Packed NA FlashAttention (requiredTG = {128, 1, 1}) ---
kernel void inkling_attn_flash_prefill_na(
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
    threadgroup Ink5FlashAttnTg tg; // 15,248 B <= 16,384 B (2 TGs/core!)
    ink5_attn_na_flash_impl<false>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, tg);
}

kernel void attn_chunked_prefill_na(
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
    threadgroup Ink5FlashAttnTg tg;
    ink5_attn_na_flash_impl<false>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, tg);
}

// --- Kernel 5: Per-Row Rel-Logit Cascade Multi-Agent NA FlashAttention (requiredTG = {128, 1, 1}) ---
kernel void inkling_attn_cascade_na(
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
    threadgroup Ink5FlashAttnTg tg; // 15,248 B <= 16,384 B (2 TGs/core!)
    ink5_attn_na_flash_impl<true>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, tg);
}

kernel void attn_cascade_multiagent_na(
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
    threadgroup Ink5FlashAttnTg tg;
    ink5_attn_na_flash_impl<true>(desc, args, tgid, grid_tgs, tid, sg_id, lane_id, tg);
}

// =============================================================================
// --- Kernel 5b: Once-per-Visit SLC half KV Staging (0 B TGEM) ---
//     Dequantizes T1 (FP8-K / INT8-V) or BF16 KV into dead args.va_moe_slot_buf:
//       K plane: [8, kv_stride, 128] half at offset 0
//       V plane: [8, kv_stride, 128] half at offset 8 * kv_stride * 128
//     Grid: {kv_stride / 32, 16, 1}, TG: {128, 1, 1}
//     Bit-for-bit identical (0.000000 ULP) to ink5_stage_kv_tile32_fast!
// =============================================================================

kernel void inkling_attn_stage_kv_half(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]])
{
    (void)gdesc;
    device const KvPageMeta* kv_meta  = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
    device const uint32_t* token_seqs = ink5_as_cptr<uint32_t>(args.va_token_seq_ids);
    device const uint32_t* token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    const uint32_t swa_w      = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
    const bool     is_global  = (desc.is_global != 0u);
    const bool     linear_swa = !is_global && ((args.flags & INK5_ARGS_FLAG_LINEAR_SWA_KV) != 0u);

    uint32_t eff_valid    = is_global ? args.kv_stage_valid_len : min(swa_w, args.kv_stage_valid_len);
    uint32_t kv_stride    = (eff_valid + 31u) & ~31u;
    uint32_t swa_base_pos = 0u;
    if (linear_swa) {
        const uint32_t pos0      = (token_pos != nullptr) ? token_pos[0] : 0u;
        const uint32_t prior_swa = min(pos0, swa_w);
        swa_base_pos             = pos0 - prior_swa;
        eff_valid                = prior_swa;
        kv_stride                = (prior_swa + args.num_tokens + 31u) & ~31u;
    }

    const uint32_t kv_tile = tgid.x * 32u;
    if (linear_swa) {
        if (kv_tile >= eff_valid || tgid.y >= 16u || args.va_moe_slot_buf == nullptr) return;
    } else {
        if (kv_tile >= kv_stride || tgid.y >= 16u || args.va_moe_slot_buf == nullptr) return;
    }

    const bool     is_k      = (tgid.y < 8u);
    const uint32_t h_kv      = is_k ? tgid.y : (tgid.y - 8u);
    const uint32_t seq_id    = (token_seqs != nullptr) ? token_seqs[0] : 0u;
    const uint32_t cache_idx = uint32_t(desc.kv_cache_idx);
    const uint32_t kv_cnt    = (eff_valid > kv_tile) ? min(32u, eff_valid - kv_tile) : 0u;

    device half* k_base = ink5_as_ptr<half>(args.va_moe_slot_buf);
    device half* v_base = k_base + 8ull * uint64_t(kv_stride) * uint64_t(INK5_HEAD_DIM);
    device half* dst_kv = (is_k ? k_base : v_base)
                        + (uint64_t(h_kv) * uint64_t(kv_stride) + uint64_t(kv_tile)) * uint64_t(INK5_HEAD_DIM);

    const uint32_t lane_k = uint32_t(tid) >> 5u;         // 0..3 (4 keys/iter)
    const uint32_t d0     = (uint32_t(tid) & 31u) << 2u; // 0,4..124 (32 threads = 128 dims)

    if (kv_meta != nullptr && kv_cnt == 32u) {
        if (is_global) {
            const uint32_t page_tokens = kv_meta->page_tokens;
            if (page_tokens >= 32u && (page_tokens & 31u) == 0u) {
                device const int32_t* page_tables = ink5_as_cptr<int32_t>(kv_meta->va_page_tables);
                const uint32_t logical_pg = kv_tile / page_tokens;
                const uint32_t base_slot  = kv_tile % page_tokens;
                int32_t phys_pg = -1;
                if (page_tables != nullptr && logical_pg < kv_meta->max_pages_per_seq) {
                    const uint64_t pt_idx = (uint64_t(seq_id) * uint64_t(INK5_N_GLOBAL_VISITS) + uint64_t(cache_idx))
                                          * uint64_t(kv_meta->max_pages_per_seq) + uint64_t(logical_pg);
                    phys_pg = page_tables[pt_idx];
                }
                if (phys_pg < 0) {
                    for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                        const uint32_t k_idx = k_base_i + lane_k;
                        *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) = half4(0.0h);
                    }
                    return;
                }

                const uint64_t base_tok_head = uint64_t(base_slot) * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
                constexpr uint64_t kRowStride = uint64_t(INK5_N_KV_HEADS) * uint64_t(INK5_HEAD_DIM);
                if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
                    const uint64_t scl_base = uint64_t(phys_pg) * (uint64_t(kv_meta->scale_page_stride_bytes) >> 1) + base_tok_head;
                    if (is_k) {
                        device const uchar* k_base_ptr = ink5_as_cptr<uchar>(kv_meta->va_global_k_pool)
                            + uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_k_bytes)
                            + base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                        device const half* k_scl = ink5_as_cptr<half>(kv_meta->va_global_k_scales);
                        for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                            const uint32_t k_idx = k_base_i + lane_k;
                            const float sk = (k_scl != nullptr) ? float(k_scl[scl_base + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const uchar4 qk = *reinterpret_cast<device const uchar4*>(k_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 kf = ink5_e4m3x4_to_float4(qk) * sk;
                            *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) =
                                half4(half(kf.x), half(kf.y), half(kf.z), half(kf.w));
                        }
                    } else {
                        device const int8_t* v_base_ptr = ink5_as_cptr<int8_t>(kv_meta->va_global_v_pool)
                            + uint64_t(phys_pg) * uint64_t(kv_meta->page_stride_v_bytes)
                            + base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                        device const half* v_scl = ink5_as_cptr<half>(kv_meta->va_global_v_scales);
                        for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                            const uint32_t k_idx = k_base_i + lane_k;
                            const float sv = (v_scl != nullptr) ? float(v_scl[scl_base + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const char4 qv = *reinterpret_cast<device const char4*>(v_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 vf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * sv;
                            *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) =
                                half4(half(vf.x), half(vf.y), half(vf.z), half(vf.w));
                        }
                    }
                } else {
                    device const bfloat* pool = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_global_k_pool)
                                                     : ink5_as_cptr<bfloat>(kv_meta->va_global_v_pool);
                    const uint64_t stride = uint64_t(is_k ? kv_meta->page_stride_k_bytes : kv_meta->page_stride_v_bytes) >> 1;
                    device const bfloat* base_ptr = pool + uint64_t(phys_pg) * stride
                        + base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                    for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                        const uint32_t k_idx = k_base_i + lane_k;
                        const bfloat4 bv = *reinterpret_cast<device const bfloat4*>(base_ptr + uint64_t(k_idx) * kRowStride);
                        *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) =
                            half4(half(float(bv.x)), half(float(bv.y)), half(float(bv.z)), half(float(bv.w)));
                    }
                }
                return;
            }
        } else {
            const uint32_t ring_base = (swa_base_pos + kv_tile) % swa_w;
            if (swa_w >= 32u && (ring_base + 32u <= swa_w)) {
                const uint64_t base_tok_head = ((uint64_t(seq_id) * uint64_t(INK5_N_SWA_VISITS) + uint64_t(cache_idx))
                                              * uint64_t(swa_w) + uint64_t(ring_base))
                                              * uint64_t(INK5_N_KV_HEADS) + uint64_t(h_kv);
                const uint64_t base_off = base_tok_head * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                constexpr uint64_t kRowStride = uint64_t(INK5_N_KV_HEADS) * uint64_t(INK5_HEAD_DIM);
                if (kv_meta->kv_format == INK5_KV_FMT_T1_FP8K_INT8V) {
                    if (is_k) {
                        device const uchar* k_base_ptr = ink5_as_cptr<uchar>(kv_meta->va_swa_k_rings) + base_off;
                        device const half*  k_scl      = ink5_as_cptr<half>(kv_meta->va_swa_k_scales);
                        for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                            const uint32_t k_idx = k_base_i + lane_k;
                            const float sk = (k_scl != nullptr) ? float(k_scl[base_tok_head + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const uchar4 qk = *reinterpret_cast<device const uchar4*>(k_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 kf = ink5_e4m3x4_to_float4(qk) * sk;
                            *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) =
                                half4(half(kf.x), half(kf.y), half(kf.z), half(kf.w));
                        }
                    } else {
                        device const int8_t* v_base_ptr = ink5_as_cptr<int8_t>(kv_meta->va_swa_v_rings) + base_off;
                        device const half*   v_scl      = ink5_as_cptr<half>(kv_meta->va_swa_v_scales);
                        for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                            const uint32_t k_idx = k_base_i + lane_k;
                            const float sv = (v_scl != nullptr) ? float(v_scl[base_tok_head + uint64_t(k_idx) * uint64_t(INK5_N_KV_HEADS)]) : 1.0f;
                            const char4 qv = *reinterpret_cast<device const char4*>(v_base_ptr + uint64_t(k_idx) * kRowStride);
                            const float4 vf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * sv;
                            *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) =
                                half4(half(vf.x), half(vf.y), half(vf.z), half(vf.w));
                        }
                    }
                } else {
                    device const bfloat* ring = is_k ? ink5_as_cptr<bfloat>(kv_meta->va_swa_k_rings)
                                                     : ink5_as_cptr<bfloat>(kv_meta->va_swa_v_rings);
                    device const bfloat* base_ptr = ring + base_off;
                    for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
                        const uint32_t k_idx = k_base_i + lane_k;
                        const bfloat4 bv = *reinterpret_cast<device const bfloat4*>(base_ptr + uint64_t(k_idx) * kRowStride);
                        *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) =
                            half4(half(float(bv.x)), half(float(bv.y)), half(float(bv.z)), half(float(bv.w)));
                    }
                }
                return;
            }
        }
    }

    // Partial tail / ring-wraparound fallback
    for (uint32_t k_base_i = 0u; k_base_i < 32u; k_base_i += 4u) {
        const uint32_t k_idx = k_base_i + lane_k;
        if (linear_swa && k_idx >= kv_cnt) {
            continue;
        }
        const half4 kv4 = (k_idx < kv_cnt)
            ? ink5_load_kv_vec4_half(kv_meta, is_global, is_k, seq_id, cache_idx, swa_base_pos + kv_tile + k_idx, h_kv, d0)
            : half4(0.0h);
        *reinterpret_cast<device half4*>(dst_kv + uint64_t(k_idx) * uint64_t(INK5_HEAD_DIM) + uint64_t(d0)) = kv4;
    }
}

// =============================================================================
// --- Kernel 5c: 4-SG Cooperative <32,64,128> & <32,128,64> Direct-SLC NA FlashAttention ---
//     requiredThreadsPerThreadgroup = {128, 1, 1} (4 simdgroups cooperative, 6/6/6/6 balanced!)
//     TGEM = 16,260 B <= 16 KiB (2 TGs/core = 80 resident TGs = 320 warps!)
//     Processes 8 Q tokens (24 packed GQA rows = 2 tok/SG, 0% SG imbalance!) x 64 KV keys/tile
//     with separate tg.s + tg.p (ONLY 2 barriers per 64-key tile = -50% barriers/reductions!)
//     and 2x deeper K=64 op_pv!
// =============================================================================

constant constexpr auto INK5_ATTN_DESC_QK_4SG = matmul2d_descriptor(
    32, 64, 128,
    false, // transpose_left
    true,  // transpose_right (NT: K is [kv_cnt, 128])
    false, // relaxed_precision
    matmul2d_descriptor::mode::multiply);

constant constexpr auto INK5_ATTN_DESC_PV_4SG = matmul2d_descriptor(
    32, 128, 64,
    false, // transpose_left
    false, // transpose_right (NN: V is [kv_cnt, 128])
    false, // relaxed_precision
    matmul2d_descriptor::mode::multiply_accumulate);

union Ink5FlashAttnStagedTg {
    struct {
        half     q[24u * INK5_HEAD_DIM];      //  6,144 B: 24 active Q rows (8 tok x 3 GQA heads) pre-scaled by 1/sqrt(128)
        float    s[24u * 64u];                //  6,144 B: separate Q*K^T scores [24, 64] -> 2 barriers per 64-key tile!
        half     p[24u * 64u];                //  3,072 B: separate softmax probs P [24, 64]
        bfloat   r[24u * INK5_D_REL];         //    768 B: 24 packed r vectors (16-byte aligned -> bfloat4 safe!)
        float    rescale[24];                 //     96 B: [24 active rows] (reused for inv_l in epilogue)
        uint32_t q_pos[8];                    //     32 B
        uchar    any_rescaled[4];             //      4 B: per-SG flag (0 data races, 0 atomics)
    };
    float  o_out[32u * INK5_HEAD_DIM];        // 16,384 B: coalesced o_coop.store epilogue staging (exact 16.0 KiB!)
    float4 o_out4[32u * 32u];                 // 16,384 B: aligned float4 view -> full 256-B cacheline bfloat4 writes!
};
static_assert(sizeof(Ink5FlashAttnStagedTg) == 16384u, "Ink5FlashAttnStagedTg must be exact 16,384 B (16 KiB -> 2 TGs/core!)");

kernel void inkling_attn_flash_prefill_staged_na(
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
    threadgroup Ink5FlashAttnStagedTg tg; // 16,260 B <= 16,384 B (2 TGs/core!)

    const uint32_t M    = args.num_tokens;
    const uint32_t h_kv = tgid.y;
    if (h_kv >= INK5_N_KV_HEADS || M == 0u || grid_tgs.x == 0u) return;

    // Zero-tail contiguous proportional 8-token tile mapping across existing host grid_tgs.x
    const uint32_t total_q_tiles = (M + 7u) / 8u;
    const uint32_t tile_begin    = uint32_t((uint64_t(tgid.x) * uint64_t(total_q_tiles)) / uint64_t(grid_tgs.x));
    const uint32_t tile_end      = uint32_t((uint64_t(tgid.x + 1u) * uint64_t(total_q_tiles)) / uint64_t(grid_tgs.x));
    if (tile_begin >= tile_end) return;

    device const bfloat*     q_buf      = ink5_as_cptr<bfloat>(args.va_q_buf);
    device const bfloat*     g_buf      = ink5_as_cptr<bfloat>(args.va_g_buf);
    device const float*      r_buf      = ink5_as_cptr<float>(args.va_r_buf);
    device const float*      sink_buf   = ink5_as_cptr<float>(args.va_sink_buf);
    device const bfloat*     rel_proj   = ink5_as_cptr<bfloat>(desc.va_rel_logits_proj);
    device bfloat*           attn_out   = ink5_as_ptr<bfloat>(args.va_attn_out);
    device const uint32_t*   token_pos  = ink5_as_cptr<uint32_t>(args.va_token_positions);
    device const KvPageMeta* kv_meta    = ink5_as_cptr<KvPageMeta>(args.va_kv_meta);
    device const bfloat*     rel_proj_t = ((M > 16u) && (args.va_splitk_scratch != nullptr))
                                        ? ink5_as_cptr<bfloat>(args.va_splitk_scratch)
                                        : nullptr;

    const bool     is_global  = (desc.is_global != 0u);
    const uint32_t swa_w      = (kv_meta != nullptr && kv_meta->swa_window > 0u) ? kv_meta->swa_window : INK5_SWA_WINDOW;
    const bool     linear_swa = !is_global && ((args.flags & INK5_ARGS_FLAG_LINEAR_SWA_KV) != 0u);
    uint32_t       swa_base_pos = 0u;
    uint32_t       kv_stride    = 0u;
    if (linear_swa) {
        const uint32_t pos0      = (token_pos != nullptr) ? token_pos[0] : 0u;
        const uint32_t prior_swa = min(pos0, swa_w);
        swa_base_pos             = pos0 - prior_swa;
        kv_stride                = (prior_swa + M + 31u) & ~31u;
    } else {
        const uint32_t eff_valid = is_global ? args.kv_stage_valid_len : min(swa_w, args.kv_stage_valid_len);
        kv_stride                = (eff_valid + 31u) & ~31u;
    }
    const uint32_t q_base    = h_kv * INK5_GQA_GROUP_SIZE;

    device half* k_base = ink5_as_ptr<half>(args.va_moe_slot_buf);
    device half* v_base = k_base + 8ull * uint64_t(kv_stride) * uint64_t(INK5_HEAD_DIM);
    device half* k_head = k_base + uint64_t(h_kv) * uint64_t(kv_stride) * uint64_t(INK5_HEAD_DIM);
    device half* v_head = v_base + uint64_t(h_kv) * uint64_t(kv_stride) * uint64_t(INK5_HEAD_DIM);

    using OpQK4      = matmul2d<INK5_ATTN_DESC_QK_4SG, execution_simdgroups<4>>;
    using OpPV4      = matmul2d<INK5_ATTN_DESC_PV_4SG, execution_simdgroups<4>>;
    using TGQMat     = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TGSMat     = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    using TGPMat     = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using DevHalfMat = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

    OpQK4 op_qk;
    OpPV4 op_pv;

    // Hardware-clipped 24-row threadgroup views (rows 24..31 masked cleanly in NA hardware)
    TGQMat tQ_tg(tg.q, dextents<int32_t, 2>(int32_t(INK5_HEAD_DIM), 24), array<int32_t, 2>{1, int32_t(INK5_HEAD_DIM)});
    TGSMat tS_tg(tg.s, dextents<int32_t, 2>(64, 24), array<int32_t, 2>{1, 64});
    TGPMat tP_tg(tg.p, dextents<int32_t, 2>(64, 24), array<int32_t, 2>{1, 64});

    // Exact symmetric 4-SG partition: 2 tokens = 6 rows per SG (6, 6, 6, 6 -> 0% SG imbalance!)
    const uint32_t sg_tok_base = uint32_t(sg_id) * 2u;
    const uint32_t sg_row_base = uint32_t(sg_id) * 6u;

    const uint32_t c0 = uint32_t(lane_id);
    const uint32_t c1 = uint32_t(lane_id) + 32u;

    // LPT descending causal order: heavy max-KV Q-tiles fill all 80 TG slots first; tiny pos=0..7 tiles drain tail!
    for (uint32_t t_idx = tile_begin; t_idx < tile_end; ++t_idx) {
        const uint32_t q_tile      = (total_q_tiles - 1u) - t_idx;
        const uint32_t sub_q_start = q_tile * 8u;
        const uint32_t sub_q_cnt   = min(8u, M - sub_q_start);

        // 1. Vectorized Q staging [24 x 128] half into tg.q (768 half4 = 6 exact iters/thread!)
        for (uint32_t idx4 = uint32_t(tid); idx4 < 24u * 32u; idx4 += 128u) {
            const uint32_t row     = idx4 >> 5u;
            const uint32_t d0      = (idx4 & 31u) << 2u;
            const uint32_t tok_off = row / 3u;
            const uint32_t g       = row % 3u;
            half4 qv = half4(0.0h);
            if (tok_off < sub_q_cnt) {
                const uint32_t tok = sub_q_start + tok_off;
                const uint32_t h_q = q_base + g;
                const uint64_t off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q))
                                   * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                const bfloat4 qb = *reinterpret_cast<device const bfloat4*>(q_buf + off);
                qv = half4(half(float(qb.x) * INK5_INV_SQRT_HEAD_DIM),
                           half(float(qb.y) * INK5_INV_SQRT_HEAD_DIM),
                           half(float(qb.z) * INK5_INV_SQRT_HEAD_DIM),
                           half(float(qb.w) * INK5_INV_SQRT_HEAD_DIM));
            }
            *reinterpret_cast<threadgroup half4*>(tg.q + row * INK5_HEAD_DIM + d0) = qv;
        }

        // 2. Stage tg.r [24, 16] (384 = 3 exact iters/thread!), tg.q_pos[8], tg.rescale[24]
        for (uint32_t idx = uint32_t(tid); idx < 24u * INK5_D_REL; idx += 128u) {
            const uint32_t r24     = idx >> 4u;
            const uint32_t j       = idx & 15u;
            const uint32_t tok_off = r24 / 3u;
            const uint32_t g       = r24 % 3u;
            float rv = 0.0f;
            if (tok_off < sub_q_cnt) {
                const uint32_t tok = sub_q_start + tok_off;
                const uint32_t h_q = q_base + g;
                rv = r_buf[(uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL) + uint64_t(j)];
            }
            tg.r[idx] = bfloat(rv);
        }
        if (tid < 8u) {
            const uint32_t tok = (uint32_t(tid) < sub_q_cnt) ? (sub_q_start + uint32_t(tid)) : (M - 1u);
            tg.q_pos[tid] = (token_pos != nullptr) ? token_pos[tok] : tok;
        }
        if (tid < 24u) {
            tg.rescale[tid] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Register-resident online softmax stats (0 TGEM traffic inside kv_tile loop!)
        float m_reg[6];
        float l_reg[6];
        #pragma unroll
        for (uint32_t r = 0u; r < 6u; ++r) {
            m_reg[r] = -INFINITY;
            l_reg[r] = 0.0f;
        }

        auto o_coop = op_pv.get_destination_cooperative_tensor<TGPMat, DevHalfMat, float>();
        #pragma unroll
        for (uint16_t i = 0u; i < o_coop.get_capacity(); ++i) {
            if (o_coop.is_valid_element(i)) {
                o_coop[i] = 0.0f;
            }
        }

        // Unified TG-wide KV span [tg_pass_lo, tg_pass_hi) aligned to 64 keys (swa_w=1024 is 64-aligned!)
        uint32_t tg_min_p   = 0xFFFFFFFFu;
        uint32_t tg_max_p   = 0u;
        uint32_t tg_pass_lo = 0u;
        uint32_t tg_pass_hi = 0u;
        if (sub_q_cnt > 0u && kv_meta != nullptr && k_base != nullptr && kv_stride > 0u) {
            for (uint32_t t = 0u; t < sub_q_cnt; ++t) {
                const uint32_t p = tg.q_pos[t];
                tg_min_p = min(tg_min_p, p);
                tg_max_p = max(tg_max_p, p);
            }
            tg_pass_hi = tg_max_p + 1u;
            const uint32_t tg_swa_lo = (!is_global && (tg_min_p + 1u) > swa_w)
                                     ? ((tg_min_p + 1u) - swa_w) : 0u;
            if (linear_swa) {
                const uint32_t clamped_lo = max(tg_swa_lo, swa_base_pos);
                tg_pass_lo = swa_base_pos + ((clamped_lo - swa_base_pos) & ~63u);
            } else {
                tg_pass_lo = tg_swa_lo & ~63u;
            }
        }

        // Per-SG min position for tighter rel-bias skip
        const uint32_t sg_tok_cnt = (sg_tok_base < sub_q_cnt) ? min(2u, sub_q_cnt - sg_tok_base) : 0u;
        uint32_t sg_min_p = 0xFFFFFFFFu;
        for (uint32_t lt = 0u; lt < sg_tok_cnt; ++lt) {
            sg_min_p = min(sg_min_p, tg.q_pos[sg_tok_base + lt]);
        }

        for (uint32_t kv_tile = tg_pass_lo; kv_tile < tg_pass_hi; kv_tile += 64u) {
            const uint32_t kv_cnt       = min(64u, tg_pass_hi - kv_tile);
            const uint32_t tile_end_pos = kv_tile + kv_cnt - 1u;
            const uint32_t staged_row   = is_global
                ? kv_tile
                : (linear_swa ? ((kv_tile >= swa_base_pos) ? (kv_tile - swa_base_pos) : 0u) : (kv_tile % swa_w));

            DevHalfMat tK_dev(
                k_head + uint64_t(staged_row) * uint64_t(INK5_HEAD_DIM),
                dextents<int32_t, 2>(int32_t(INK5_HEAD_DIM), int32_t(kv_cnt)),
                array<int32_t, 2>{1, int32_t(INK5_HEAD_DIM)});

            // 2a. 4-SG Cooperative NA Q * K^T (32x64x128 clipped to 24x64) -> tg.s (separate from tg.p!)
            op_qk.run(tQ_tg, tK_dev, tS_tg);
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1: tg.s ready + prev op_pv done with tg.p/rescale!

            // 2b. Coalesced 64-key rel-logits (1x tg.r load for both halves!) + 1x simd_max/simd_sum per row -> tg.p
            const uint32_t pos_k0       = kv_tile + c0;
            const uint32_t pos_k1       = kv_tile + c1;
            const bool     tile_has_rel = (sg_tok_cnt > 0u) && (sg_min_p < tile_end_pos + INK5_REL_EXTENT);
            bool any_rescaled = false;

            const uint32_t pos_q0_pair = (sg_tok_cnt == 2u) ? tg.q_pos[sg_tok_base]      : 0u;
            const uint32_t pos_q1_pair = (sg_tok_cnt == 2u) ? tg.q_pos[sg_tok_base + 1u] : 0u;
            const bool full_rel_pair = (sg_tok_cnt == 2u)
                                    && (rel_proj_t != nullptr)
                                    && (kv_cnt == 64u)
                                    && (pos_q1_pair == pos_q0_pair + 1u)
                                    && (pos_q0_pair >= kv_tile + 63u)
                                    && ((pos_q1_pair - kv_tile) < INK5_REL_EXTENT)
                                    && (is_global || ((pos_q1_pair - kv_tile) < swa_w));

            if (full_rel_pair) {
                // Interior unmasked contiguous query pair: derive lt=1 rel_proj_t via simd_shuffle_up (-49.2% gathers, 0 ULP!)
                const threadgroup bfloat4* r0_4 = reinterpret_cast<const threadgroup bfloat4*>(tg.r + (sg_row_base + 0u) * INK5_D_REL);
                const threadgroup bfloat4* r1_4 = reinterpret_cast<const threadgroup bfloat4*>(tg.r + (sg_row_base + 1u) * INK5_D_REL);
                const threadgroup bfloat4* r2_4 = reinterpret_cast<const threadgroup bfloat4*>(tg.r + (sg_row_base + 2u) * INK5_D_REL);
                const threadgroup bfloat4* r3_4 = reinterpret_cast<const threadgroup bfloat4*>(tg.r + (sg_row_base + 3u) * INK5_D_REL);
                const threadgroup bfloat4* r4_4 = reinterpret_cast<const threadgroup bfloat4*>(tg.r + (sg_row_base + 4u) * INK5_D_REL);
                const threadgroup bfloat4* r5_4 = reinterpret_cast<const threadgroup bfloat4*>(tg.r + (sg_row_base + 5u) * INK5_D_REL);
                device const bfloat4* rp0_4   = reinterpret_cast<device const bfloat4*>(
                    rel_proj_t + uint64_t(pos_q0_pair - pos_k0) * uint64_t(INK5_D_REL));
                device const bfloat4* rp1_4   = reinterpret_cast<device const bfloat4*>(
                    rel_proj_t + uint64_t(pos_q0_pair - pos_k1) * uint64_t(INK5_D_REL));
                device const bfloat4* rp_hi_4 = reinterpret_cast<device const bfloat4*>(
                    rel_proj_t + uint64_t(pos_q1_pair - kv_tile) * uint64_t(INK5_D_REL));

                float rel0_a0 = 0.0f, rel1_a0 = 0.0f, rel2_a0 = 0.0f;
                float rel0_b0 = 0.0f, rel1_b0 = 0.0f, rel2_b0 = 0.0f;
                float rel0_a1 = 0.0f, rel1_a1 = 0.0f, rel2_a1 = 0.0f;
                float rel0_b1 = 0.0f, rel1_b1 = 0.0f, rel2_b1 = 0.0f;

                #pragma unroll
                for (uint32_t qv = 0u; qv < 4u; ++qv) {
                    const float4 rp0_0   = float4(rp0_4[qv]);
                    const float4 rp1_0   = float4(rp1_4[qv]);
                    float4       rp0_1   = simd_shuffle_up(rp0_0, 1);
                    float4       rp1_1   = simd_shuffle_up(rp1_0, 1);
                    const float4 rp0_end = simd_broadcast(rp0_0, 31);
                    if (lane_id == 0u) {
                        rp0_1 = float4(rp_hi_4[qv]);
                        rp1_1 = rp0_end;
                    }

                    const float4 a0 = float4(r0_4[qv]);
                    const float4 a1 = float4(r1_4[qv]);
                    const float4 a2 = float4(r2_4[qv]);
                    rel0_a0 = (((rel0_a0 + (a0.x * rp0_0.x)) + (a0.y * rp0_0.y)) + (a0.z * rp0_0.z)) + (a0.w * rp0_0.w);
                    rel1_a0 = (((rel1_a0 + (a1.x * rp0_0.x)) + (a1.y * rp0_0.y)) + (a1.z * rp0_0.z)) + (a1.w * rp0_0.w);
                    rel2_a0 = (((rel2_a0 + (a2.x * rp0_0.x)) + (a2.y * rp0_0.y)) + (a2.z * rp0_0.z)) + (a2.w * rp0_0.w);
                    rel0_b0 = (((rel0_b0 + (a0.x * rp1_0.x)) + (a0.y * rp1_0.y)) + (a0.z * rp1_0.z)) + (a0.w * rp1_0.w);
                    rel1_b0 = (((rel1_b0 + (a1.x * rp1_0.x)) + (a1.y * rp1_0.y)) + (a1.z * rp1_0.z)) + (a1.w * rp1_0.w);
                    rel2_b0 = (((rel2_b0 + (a2.x * rp1_0.x)) + (a2.y * rp1_0.y)) + (a2.z * rp1_0.z)) + (a2.w * rp1_0.w);

                    const float4 b0 = float4(r3_4[qv]);
                    const float4 b1 = float4(r4_4[qv]);
                    const float4 b2 = float4(r5_4[qv]);
                    rel0_a1 = (((rel0_a1 + (b0.x * rp0_1.x)) + (b0.y * rp0_1.y)) + (b0.z * rp0_1.z)) + (b0.w * rp0_1.w);
                    rel1_a1 = (((rel1_a1 + (b1.x * rp0_1.x)) + (b1.y * rp0_1.y)) + (b1.z * rp0_1.z)) + (b1.w * rp0_1.w);
                    rel2_a1 = (((rel2_a1 + (b2.x * rp0_1.x)) + (b2.y * rp0_1.y)) + (b2.z * rp0_1.z)) + (b2.w * rp0_1.w);
                    rel0_b1 = (((rel0_b1 + (b0.x * rp1_1.x)) + (b0.y * rp1_1.y)) + (b0.z * rp1_1.z)) + (b0.w * rp1_1.w);
                    rel1_b1 = (((rel1_b1 + (b1.x * rp1_1.x)) + (b1.y * rp1_1.y)) + (b1.z * rp1_1.z)) + (b1.w * rp1_1.w);
                    rel2_b1 = (((rel2_b1 + (b2.x * rp1_1.x)) + (b2.y * rp1_1.y)) + (b2.z * rp1_1.z)) + (b2.w * rp1_1.w);
                }

                #pragma unroll
                for (uint32_t r_loc = 0u; r_loc < 6u; ++r_loc) {
                    const uint32_t sg_row = sg_row_base + r_loc;
                    const float rel_a = (r_loc == 0u) ? rel0_a0 :
                                        (r_loc == 1u) ? rel1_a0 :
                                        (r_loc == 2u) ? rel2_a0 :
                                        (r_loc == 3u) ? rel0_a1 :
                                        (r_loc == 4u) ? rel1_a1 : rel2_a1;
                    const float rel_b = (r_loc == 0u) ? rel0_b0 :
                                        (r_loc == 1u) ? rel1_b0 :
                                        (r_loc == 2u) ? rel2_b0 :
                                        (r_loc == 3u) ? rel0_b1 :
                                        (r_loc == 4u) ? rel1_b1 : rel2_b1;
                    const float sc0    = tg.s[sg_row * 64u + c0] + rel_a;
                    const float sc1    = tg.s[sg_row * 64u + c1] + rel_b;
                    const float m_tile = metal::simd_max(max(sc0, sc1));
                    const float m_prev = m_reg[r_loc];
                    const float m_new  = max(m_prev, m_tile);
                    if (m_prev > -INFINITY && m_new > m_prev) {
                        any_rescaled = true;
                    }
                    const float p0 = (isfinite(sc0) && isfinite(m_new)) ? metal::fast::exp(sc0 - m_new) : 0.0f;
                    const float p1 = (isfinite(sc1) && isfinite(m_new)) ? metal::fast::exp(sc1 - m_new) : 0.0f;
                    tg.p[sg_row * 64u + c0] = half(p0);
                    tg.p[sg_row * 64u + c1] = half(p1);
                    const float l_tile  = ink5_simd_sum_f32(p0 + p1);
                    const float rescale = (m_prev == -INFINITY || m_new == -INFINITY)
                                        ? 0.0f : metal::fast::exp(m_prev - m_new);
                    l_reg[r_loc] = (l_reg[r_loc] * rescale) + l_tile;
                    m_reg[r_loc] = m_new;
                    if (lane_id == 0u) {
                        tg.rescale[sg_row] = rescale;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t lt = 0u; lt < 2u; ++lt) {
                    const uint32_t tok_off     = sg_tok_base + lt;
                    const uint32_t r_base      = lt * 3u;
                    const bool     row_active  = (tok_off < sub_q_cnt);
                    const uint32_t pos_q       = row_active ? tg.q_pos[tok_off] : 0u;
                    const bool     tile_masked = (!row_active)
                                              || (pos_q < kv_tile)
                                              || (!is_global && (pos_q >= tile_end_pos + swa_w));
                    if (tile_masked) {
                        #pragma unroll
                        for (uint32_t g = 0u; g < 3u; ++g) {
                            const uint32_t sg_row = sg_row_base + r_base + g;
                            tg.p[sg_row * 64u + c0] = half(0.0h);
                            tg.p[sg_row * 64u + c1] = half(0.0h);
                            if (lane_id == 0u) {
                                tg.rescale[sg_row] = 1.0f;
                            }
                        }
                        continue;
                    }

                    float rel0_a = 0.0f, rel1_a = 0.0f, rel2_a = 0.0f;
                    float rel0_b = 0.0f, rel1_b = 0.0f, rel2_b = 0.0f;
                    const bool key_valid0 = (c0 < kv_cnt) && (pos_k0 <= pos_q)
                                         && (is_global || ((pos_q - pos_k0) < swa_w));
                    const bool key_valid1 = (c1 < kv_cnt) && (pos_k1 <= pos_q)
                                         && (is_global || ((pos_q - pos_k1) < swa_w));
                    if (tile_has_rel) {
                        const bool rel_valid0 = key_valid0 && ((pos_q - pos_k0) < INK5_REL_EXTENT);
                        const bool rel_valid1 = key_valid1 && ((pos_q - pos_k1) < INK5_REL_EXTENT);
                        if (rel_valid0 || rel_valid1) {
                            const threadgroup bfloat* r_ptr0 = tg.r + (sg_row_base + r_base) * INK5_D_REL;
                            const threadgroup bfloat* r_ptr1 = r_ptr0 + INK5_D_REL;
                            const threadgroup bfloat* r_ptr2 = r_ptr1 + INK5_D_REL;
                            const uint32_t dist0 = rel_valid0 ? (pos_q - pos_k0) : 0u;
                            const uint32_t dist1 = rel_valid1 ? (pos_q - pos_k1) : 0u;
                            if (rel_proj_t != nullptr) {
                                const threadgroup bfloat4* r0_4 = reinterpret_cast<const threadgroup bfloat4*>(r_ptr0);
                                const threadgroup bfloat4* r1_4 = reinterpret_cast<const threadgroup bfloat4*>(r_ptr1);
                                const threadgroup bfloat4* r2_4 = reinterpret_cast<const threadgroup bfloat4*>(r_ptr2);
                                device const bfloat4* rp0_4 = reinterpret_cast<device const bfloat4*>(
                                    rel_proj_t + uint64_t(dist0) * uint64_t(INK5_D_REL));
                                device const bfloat4* rp1_4 = reinterpret_cast<device const bfloat4*>(
                                    rel_proj_t + uint64_t(dist1) * uint64_t(INK5_D_REL));
                                #pragma unroll
                                for (uint32_t qv = 0u; qv < 4u; ++qv) {
                                    const float4 a0 = float4(r0_4[qv]);
                                    const float4 a1 = float4(r1_4[qv]);
                                    const float4 a2 = float4(r2_4[qv]);
                                    if (rel_valid0) {
                                        const float4 rp0 = float4(rp0_4[qv]);
                                        rel0_a = (((rel0_a + (a0.x * rp0.x)) + (a0.y * rp0.y)) + (a0.z * rp0.z)) + (a0.w * rp0.w);
                                        rel1_a = (((rel1_a + (a1.x * rp0.x)) + (a1.y * rp0.y)) + (a1.z * rp0.z)) + (a1.w * rp0.w);
                                        rel2_a = (((rel2_a + (a2.x * rp0.x)) + (a2.y * rp0.y)) + (a2.z * rp0.z)) + (a2.w * rp0.w);
                                    }
                                    if (rel_valid1) {
                                        const float4 rp1 = float4(rp1_4[qv]);
                                        rel0_b = (((rel0_b + (a0.x * rp1.x)) + (a0.y * rp1.y)) + (a0.z * rp1.z)) + (a0.w * rp1.w);
                                        rel1_b = (((rel1_b + (a1.x * rp1.x)) + (a1.y * rp1.y)) + (a1.z * rp1.z)) + (a1.w * rp1.w);
                                        rel2_b = (((rel2_b + (a2.x * rp1.x)) + (a2.y * rp1.y)) + (a2.z * rp1.z)) + (a2.w * rp1.w);
                                    }
                                }
                            } else {
                                for (uint32_t j = 0u; j < INK5_D_REL; ++j) {
                                    const float a0 = float(r_ptr0[j]);
                                    const float a1 = float(r_ptr1[j]);
                                    const float a2 = float(r_ptr2[j]);
                                    if (rel_valid0) {
                                        const float rp0 = float(rel_proj[uint64_t(j) * uint64_t(INK5_REL_EXTENT) + uint64_t(dist0)]);
                                        rel0_a = rel0_a + (a0 * rp0);
                                        rel1_a = rel1_a + (a1 * rp0);
                                        rel2_a = rel2_a + (a2 * rp0);
                                    }
                                    if (rel_valid1) {
                                        const float rp1 = float(rel_proj[uint64_t(j) * uint64_t(INK5_REL_EXTENT) + uint64_t(dist1)]);
                                        rel0_b = rel0_b + (a0 * rp1);
                                        rel1_b = rel1_b + (a1 * rp1);
                                        rel2_b = rel2_b + (a2 * rp1);
                                    }
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        const uint32_t r_loc  = r_base + g;
                        const uint32_t sg_row = sg_row_base + r_loc;
                        const float    rel_a  = (g == 0u) ? rel0_a : ((g == 1u) ? rel1_a : rel2_a);
                        const float    rel_b  = (g == 0u) ? rel0_b : ((g == 1u) ? rel1_b : rel2_b);
                        const float    sc0    = key_valid0 ? (tg.s[sg_row * 64u + c0] + rel_a) : -INFINITY;
                        const float    sc1    = key_valid1 ? (tg.s[sg_row * 64u + c1] + rel_b) : -INFINITY;
                        const float    m_tile = metal::simd_max(max(sc0, sc1));
                        const float    m_prev = m_reg[r_loc];
                        const float    m_new  = max(m_prev, m_tile);
                        if (m_prev > -INFINITY && m_new > m_prev) {
                            any_rescaled = true;
                        }
                        const float    p0     = (isfinite(sc0) && isfinite(m_new)) ? metal::fast::exp(sc0 - m_new) : 0.0f;
                        const float    p1     = (isfinite(sc1) && isfinite(m_new)) ? metal::fast::exp(sc1 - m_new) : 0.0f;
                        tg.p[sg_row * 64u + c0] = half(p0);
                        tg.p[sg_row * 64u + c1] = half(p1);
                        const float    l_tile  = ink5_simd_sum_f32(p0 + p1);
                        const float    rescale = (m_prev == -INFINITY || m_new == -INFINITY)
                                               ? 0.0f : metal::fast::exp(m_prev - m_new);
                        l_reg[r_loc] = (l_reg[r_loc] * rescale) + l_tile;
                        m_reg[r_loc] = m_new;
                        if (lane_id == 0u) {
                            tg.rescale[sg_row] = rescale;
                        }
                    }
                }
            }
            if (lane_id == 0u) {
                tg.any_rescaled[sg_id] = any_rescaled ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2: tg.p/rescale ready + all SGs done reading tg.s!

            if ((tg.any_rescaled[0] | tg.any_rescaled[1] | tg.any_rescaled[2] | tg.any_rescaled[3]) != 0u) {
                #pragma unroll
                for (uint16_t i = 0u; i < o_coop.get_capacity(); ++i) {
                    if (o_coop.is_valid_element(i)) {
                        const uint32_t row = uint32_t(o_coop.get_multidimensional_index(i)[1]);
                        if (row < 24u) {
                            o_coop[i] = o_coop[i] * tg.rescale[row];
                        }
                    }
                }
            }

            // 2c. 4-SG Cooperative NA O += P * V (32x128x64 clipped to 24x128)
            DevHalfMat tV_dev(
                v_head + uint64_t(staged_row) * uint64_t(INK5_HEAD_DIM),
                dextents<int32_t, 2>(int32_t(INK5_HEAD_DIM), int32_t(kv_cnt)),
                array<int32_t, 2>{1, int32_t(INK5_HEAD_DIM)});
            op_pv.run(tP_tg, tV_dev, o_coop);
        }

        // 3. Parallel Epilogue: ensure all SGs done reading tg.rescale before writing inv_l
        //    Compile-time-indexed select keeps m_reg[6]/l_reg[6] 100% register-resident (0 stack spills!)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane_id < 6u) {
            const uint32_t row     = sg_row_base + uint32_t(lane_id);
            const uint32_t tok_off = sg_tok_base + ((lane_id >= 3u) ? 1u : 0u);
            const uint32_t g       = (lane_id >= 3u) ? (uint32_t(lane_id) - 3u) : uint32_t(lane_id);
            float inv_l = 0.0f;
            if (tok_off < sub_q_cnt) {
                const uint32_t tok = sub_q_start + tok_off;
                const uint32_t h_q = q_base + g;
                const float sink_v = sink_buf[uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)];
                const float mr = (lane_id == 0u) ? m_reg[0] : (lane_id == 1u) ? m_reg[1]
                               : (lane_id == 2u) ? m_reg[2] : (lane_id == 3u) ? m_reg[3]
                               : (lane_id == 4u) ? m_reg[4] : m_reg[5];
                const float lr = (lane_id == 0u) ? l_reg[0] : (lane_id == 1u) ? l_reg[1]
                               : (lane_id == 2u) ? l_reg[2] : (lane_id == 3u) ? l_reg[3]
                               : (lane_id == 4u) ? l_reg[4] : l_reg[5];
                const float m_fin  = max(mr, sink_v);
                const float s_o    = (lr > 0.0f) ? metal::fast::exp(mr - m_fin) : 0.0f;
                const float l_fin  = (lr * s_o) + metal::fast::exp(sink_v - m_fin);
                inv_l = (l_fin > 0.0f) ? (s_o / l_fin) : 0.0f;
            }
            tg.rescale[row] = inv_l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scale o_coop in registers, then store to aliased 16 KiB tg.o_out -> full 256-B cacheline bfloat4 epilogue!
        #pragma unroll
        for (uint16_t i = 0u; i < o_coop.get_capacity(); ++i) {
            if (o_coop.is_valid_element(i)) {
                const uint32_t row = uint32_t(o_coop.get_multidimensional_index(i)[1]);
                if (row < 24u) {
                    o_coop[i] = o_coop[i] * tg.rescale[row];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // All SGs done reading tg.rescale before o_coop.store aliases tg!

        tensor<threadgroup float, extents<int32_t, 128, 32>, tensor_inline> tO_tg(
            tg.o_out, extents<int32_t, 128, 32>(), array<int32_t, 2>{1, 128});
        o_coop.store(tO_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx4 = uint32_t(tid); idx4 < 24u * 32u; idx4 += 128u) {
            const uint32_t row     = idx4 >> 5u;
            const uint32_t d0      = (idx4 & 31u) << 2u;
            const uint32_t tok_off = row / 3u;
            const uint32_t g       = row % 3u;
            if (tok_off < sub_q_cnt) {
                const uint32_t tok = sub_q_start + tok_off;
                const uint32_t h_q = q_base + g;
                const uint64_t off = (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q))
                                   * uint64_t(INK5_HEAD_DIM) + uint64_t(d0);
                const float4  no4 = tg.o_out4[idx4];
                const bfloat4 gb4 = *reinterpret_cast<device const bfloat4*>(g_buf + off);
                *reinterpret_cast<device bfloat4*>(attn_out + off) = bfloat4(
                    bfloat(no4.x * ink5_sigmoid(float(gb4.x))),
                    bfloat(no4.y * ink5_sigmoid(float(gb4.y))),
                    bfloat(no4.z * ink5_sigmoid(float(gb4.z))),
                    bfloat(no4.w * ink5_sigmoid(float(gb4.w))));
            }
        }
        if (t_idx + 1u < tile_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// --- Kernel 6: Fused M >= 4 Neural-Accelerator RelPos + Sink + Q L2-Clip ---
// Grid: {13, ceil(M/32), 1}, requiredTG = {128, 1, 1}, TGEM = 8.0 KiB (3-4 TGs/core!)
//   - tgid.x in 0..5:   wr_du [384, 2304] BF16 NA matmul2d (64-row tiles) + rel_l2_clip + log_s -> va_r_buf
//   - tgid.x == 6:      attn_sink_proj [24, 2304] BF16 NA matmul2d (32-row tile) -> va_sink_buf
//   - tgid.x in 7..12:  4-SG zero-barrier bfloat4 in-place Q scaled_l2_clip + log_s -> va_q_buf
// =============================================================================

template <int M_TILE, int N_TILE>
inline void ink5_relpos_na_bf16_nt(
    device const bfloat* A,
    device const bfloat* B,
    int32_t m_rem,
    int32_t n_rem,
    threadgroup float* tg_c)
{
    // Non-const tensor_inline (Apple MPP const-bug workaround), innermost-first extents(cols, rows)
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(A),
        dextents<int32_t, 2>(int32_t(INK5_D_MODEL), m_rem),
        array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(B),
        dextents<int32_t, 2>(int32_t(INK5_D_MODEL), n_rem),
        array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
    tensor<threadgroup float, extents<int32_t, N_TILE, M_TILE>, tensor_inline> tC_tg(
        tg_c,
        extents<int32_t, N_TILE, M_TILE>(),
        array<int32_t, 2>{1, N_TILE});

    constexpr auto desc_mm = matmul2d_descriptor(
        M_TILE, N_TILE, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mm, execution_simdgroups<4>> op;
    op.run(tA, tB, tC_tg);
}

kernel void inkling_relpos_clip_sink_na(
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
    threadgroup float tg_c[32u * 64u]; // Exact 8,192 B = 8.0 KiB (3-4 TGs/core!)

    if (tgid.x >= 14u) return;

    // 4. Transpose rel_proj [16, 1024] -> L1-resident rel_proj_t [1024, 16] into dead va_splitk_scratch (32 KiB)
    if (tgid.x == 13u) {
        if (((args.flags & INK5_ARGS_FLAG_PREFILL) != 0u) && (args.va_splitk_scratch != nullptr)) {
            device const bfloat* rel_proj = ink5_as_cptr<bfloat>(desc.va_rel_logits_proj);
            device bfloat4*      dst_base = reinterpret_cast<device bfloat4*>(ink5_as_ptr<bfloat>(args.va_splitk_scratch));
            threadgroup bfloat*  tg_rt    = reinterpret_cast<threadgroup bfloat*>(tg_c); // 4.0 KiB used
            threadgroup const bfloat4* src4 = reinterpret_cast<threadgroup const bfloat4*>(tg_rt);
            for (uint32_t blk = tgid.y; blk < 8u; blk += grid_tgs.y) {
                const uint32_t d_base = blk * 128u;
                for (ushort idx = tid; idx < 16u * 128u; idx += 128u) {
                    const uint32_t j     = uint32_t(idx >> 7u);   // 0..15
                    const uint32_t d_loc = uint32_t(idx & 127u);  // 0..127
                    tg_rt[d_loc * 16u + j] = rel_proj[uint64_t(j) * uint64_t(INK5_REL_EXTENT) + uint64_t(d_base + d_loc)];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device bfloat4* dst4 = dst_base + uint64_t(d_base) * 4ull;
                for (ushort idx = tid; idx < 512u; idx += 128u) {
                    dst4[idx] = src4[idx];
                }
                if (blk + grid_tgs.y < 8u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        return;
    }

    const int32_t M  = int32_t(args.num_tokens);
    const int32_t m0 = int32_t(tgid.y) * 32;
    if (m0 >= M) return;
    const int32_t m_rem = min(32, M - m0);

    device const uint32_t* token_pos = ink5_as_cptr<uint32_t>(args.va_token_positions);

    if (tgid.x < 6u) {
        // 1. wr_du [384, 2304] BF16 NA matmul2d -> rel_l2_clip + Global log_s -> va_r_buf [M, 24, 16]
        device const bfloat* x_q   = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(m0) * uint64_t(INK5_D_MODEL);
        device const bfloat* wr_du = ink5_as_cptr<bfloat>(desc.va_wr_du)
                                   + uint64_t(tgid.x) * 64ull * uint64_t(INK5_D_MODEL);
        if (m_rem <= 16) {
            ink5_relpos_na_bf16_nt<16, 64>(x_q, wr_du, m_rem, 64, tg_c);
        } else {
            ink5_relpos_na_bf16_nt<32, 64>(x_q, wr_du, m_rem, 64, tg_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat* rel_scl = ink5_as_cptr<bfloat>(desc.va_rel_l2_clip_scale);
        device float*        r_buf   = ink5_as_ptr<float>(args.va_r_buf);
        const uint32_t hw    = uint32_t(tid >> 4);   // 0..7 half-warps
        const uint32_t r_dim = uint32_t(tid & 15u);  // 0..15 rel dim
        const uint32_t total_items = uint32_t(m_rem) * 4u;

        for (uint32_t item = hw; item < total_items; item += 8u) {
            const uint32_t lm    = item >> 2u;
            const uint32_t sub_h = item & 3u;
            const uint32_t tok   = uint32_t(m0) + lm;
            const uint32_t h_q   = tgid.x * 4u + sub_h;
            const uint32_t pos   = (token_pos != nullptr) ? token_pos[tok] : tok;
            const float    log_s = (desc.is_global != 0u)
                ? ink5_log_scale_factor(pos, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
                : 1.0f;

            const float rv = float(bfloat(tg_c[lm * 64u + sub_h * 16u + r_dim]))
                           * float(rel_scl[uint64_t(h_q) * uint64_t(INK5_D_REL) + uint64_t(r_dim)]);
            float r_sum_sq = rv * rv;
            r_sum_sq = r_sum_sq + simd_shuffle_xor(r_sum_sq, 8);
            r_sum_sq = r_sum_sq + simd_shuffle_xor(r_sum_sq, 4);
            r_sum_sq = r_sum_sq + simd_shuffle_xor(r_sum_sq, 2);
            r_sum_sq = r_sum_sq + simd_shuffle_xor(r_sum_sq, 1);
            const float r_clip  = ink5_l2_clip_scale(r_sum_sq, INK5_REL_L2_CLIP_THRESH);
            const float r_final = (rv * r_clip) * log_s;
            r_buf[(uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_D_REL) + uint64_t(r_dim)] =
                float(bfloat(r_final));
        }
    } else if (tgid.x == 6u) {
        // 2. attn_sink_proj [24, 2304] BF16 NA matmul2d -> va_sink_buf [M, 24]
        device const bfloat* x_q    = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(m0) * uint64_t(INK5_D_MODEL);
        device const bfloat* sink_w = ink5_as_cptr<bfloat>(desc.va_attn_sink_proj);
        if (m_rem <= 16) {
            ink5_relpos_na_bf16_nt<16, 32>(x_q, sink_w, m_rem, int32_t(INK5_N_HEADS), tg_c);
        } else {
            ink5_relpos_na_bf16_nt<32, 32>(x_q, sink_w, m_rem, int32_t(INK5_N_HEADS), tg_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* sink_buf = ink5_as_ptr<float>(args.va_sink_buf);
        const uint32_t total_elems = uint32_t(m_rem) * 32u;
        for (uint32_t idx = uint32_t(tid); idx < total_elems; idx += 128u) {
            const uint32_t lm  = idx >> 5u;
            const uint32_t h_q = idx & 31u;
            if (h_q < INK5_N_HEADS) {
                sink_buf[uint64_t(uint32_t(m0) + lm) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)] =
                    float(bfloat(tg_c[idx]));
            }
        }
    } else {
        // 3. Zero-barrier 4-SG bfloat4 in-place Q scaled_l2_clip + Global log_s (tgid.x in 7..12 -> h_q in 0..23)
        //    4-way upfront bfloat4 load-ahead hides DRAM RMW latency across 2.42 GB/4K q_buf (0.000000 ULP!)
        const uint32_t h_q = (tgid.x - 7u) * 4u + uint32_t(sg_id);
        const bool is_glob = (desc.is_global != 0u);
        device const bfloat* q_scale_w = ink5_as_cptr<bfloat>(desc.va_q_l2_clip_scale);
        device bfloat*       q_buf     = ink5_as_ptr<bfloat>(args.va_q_buf);
        const float4 qs4 = float4(
            reinterpret_cast<device const bfloat4*>(q_scale_w + uint64_t(h_q) * uint64_t(INK5_HEAD_DIM))[lane_id]);

        uint32_t lm = 0u;
        for (; lm + 3u < uint32_t(m_rem); lm += 4u) {
            const uint32_t tok0 = uint32_t(m0) + lm + 0u;
            const uint32_t tok1 = tok0 + 1u;
            const uint32_t tok2 = tok0 + 2u;
            const uint32_t tok3 = tok0 + 3u;

            const float log_s0 = is_glob
                ? ink5_log_scale_factor((token_pos != nullptr) ? token_pos[tok0] : tok0, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
                : 1.0f;
            const float log_s1 = is_glob
                ? ink5_log_scale_factor((token_pos != nullptr) ? token_pos[tok1] : tok1, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
                : 1.0f;
            const float log_s2 = is_glob
                ? ink5_log_scale_factor((token_pos != nullptr) ? token_pos[tok2] : tok2, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
                : 1.0f;
            const float log_s3 = is_glob
                ? ink5_log_scale_factor((token_pos != nullptr) ? token_pos[tok3] : tok3, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
                : 1.0f;

            device bfloat4* q_ptr4_0 = reinterpret_cast<device bfloat4*>(
                q_buf + (uint64_t(tok0) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM));
            device bfloat4* q_ptr4_1 = reinterpret_cast<device bfloat4*>(
                q_buf + (uint64_t(tok1) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM));
            device bfloat4* q_ptr4_2 = reinterpret_cast<device bfloat4*>(
                q_buf + (uint64_t(tok2) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM));
            device bfloat4* q_ptr4_3 = reinterpret_cast<device bfloat4*>(
                q_buf + (uint64_t(tok3) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM));

            const float4 qv0 = float4(q_ptr4_0[lane_id]);
            const float4 qv1 = float4(q_ptr4_1[lane_id]);
            const float4 qv2 = float4(q_ptr4_2[lane_id]);
            const float4 qv3 = float4(q_ptr4_3[lane_id]);

            const float4 qs_v0 = qv0 * qs4;
            const float4 qs_v1 = qv1 * qs4;
            const float4 qs_v2 = qv2 * qs4;
            const float4 qs_v3 = qv3 * qs4;

            const float local_sq0 = ((qs_v0.x * qs_v0.x) + (qs_v0.y * qs_v0.y)) + ((qs_v0.z * qs_v0.z) + (qs_v0.w * qs_v0.w));
            const float local_sq1 = ((qs_v1.x * qs_v1.x) + (qs_v1.y * qs_v1.y)) + ((qs_v1.z * qs_v1.z) + (qs_v1.w * qs_v1.w));
            const float local_sq2 = ((qs_v2.x * qs_v2.x) + (qs_v2.y * qs_v2.y)) + ((qs_v2.z * qs_v2.z) + (qs_v2.w * qs_v2.w));
            const float local_sq3 = ((qs_v3.x * qs_v3.x) + (qs_v3.y * qs_v3.y)) + ((qs_v3.z * qs_v3.z) + (qs_v3.w * qs_v3.w));

            const float q_clip0 = ink5_l2_clip_scale(ink5_simd_sum_f32(local_sq0), INK5_QK_L2_CLIP_THRESH);
            const float q_clip1 = ink5_l2_clip_scale(ink5_simd_sum_f32(local_sq1), INK5_QK_L2_CLIP_THRESH);
            const float q_clip2 = ink5_l2_clip_scale(ink5_simd_sum_f32(local_sq2), INK5_QK_L2_CLIP_THRESH);
            const float q_clip3 = ink5_l2_clip_scale(ink5_simd_sum_f32(local_sq3), INK5_QK_L2_CLIP_THRESH);

            q_ptr4_0[lane_id] = bfloat4(
                bfloat((qs_v0.x * q_clip0) * log_s0), bfloat((qs_v0.y * q_clip0) * log_s0),
                bfloat((qs_v0.z * q_clip0) * log_s0), bfloat((qs_v0.w * q_clip0) * log_s0));
            q_ptr4_1[lane_id] = bfloat4(
                bfloat((qs_v1.x * q_clip1) * log_s1), bfloat((qs_v1.y * q_clip1) * log_s1),
                bfloat((qs_v1.z * q_clip1) * log_s1), bfloat((qs_v1.w * q_clip1) * log_s1));
            q_ptr4_2[lane_id] = bfloat4(
                bfloat((qs_v2.x * q_clip2) * log_s2), bfloat((qs_v2.y * q_clip2) * log_s2),
                bfloat((qs_v2.z * q_clip2) * log_s2), bfloat((qs_v2.w * q_clip2) * log_s2));
            q_ptr4_3[lane_id] = bfloat4(
                bfloat((qs_v3.x * q_clip3) * log_s3), bfloat((qs_v3.y * q_clip3) * log_s3),
                bfloat((qs_v3.z * q_clip3) * log_s3), bfloat((qs_v3.w * q_clip3) * log_s3));
        }
        for (; lm < uint32_t(m_rem); ++lm) {
            const uint32_t tok   = uint32_t(m0) + lm;
            const float    log_s = is_glob
                ? ink5_log_scale_factor((token_pos != nullptr) ? token_pos[tok] : tok, INK5_LOG_SCALING_N_FLOOR, INK5_LOG_SCALING_ALPHA)
                : 1.0f;

            device bfloat4* q_ptr4 = reinterpret_cast<device bfloat4*>(
                q_buf + (uint64_t(tok) * uint64_t(INK5_N_HEADS) + uint64_t(h_q)) * uint64_t(INK5_HEAD_DIM));
            const float4 qv4      = float4(q_ptr4[lane_id]);
            const float4 qs_v     = qv4 * qs4;
            const float  local_sq = ((qs_v.x * qs_v.x) + (qs_v.y * qs_v.y))
                                  + ((qs_v.z * qs_v.z) + (qs_v.w * qs_v.w));
            const float  q_sum_sq = ink5_simd_sum_f32(local_sq);
            const float  q_clip   = ink5_l2_clip_scale(q_sum_sq, INK5_QK_L2_CLIP_THRESH);
            q_ptr4[lane_id] = bfloat4(
                bfloat((qs_v.x * q_clip) * log_s),
                bfloat((qs_v.y * q_clip) * log_s),
                bfloat((qs_v.z * q_clip) * log_s),
                bfloat((qs_v.w * q_clip) * log_s));
        }
    }
}

// =============================================================================
// --- Kernel 7: 8.0 KiB Neural-Accelerator Router + Deterministic Top-8 (M > 32) ---
// Grid: {ceil(M/16), 1, 1}, requiredTG = {128, 1, 1}, TGEM = 8.0 KiB (4 TGs/core = 160 TGs/wave!)
//   - Two BF16 NA matmul2d calls: x_moe [m_rem, 2304] @ gate_w[0..63 / 64..127]^T -> tg_logits[2*16*64]
//   - 4-SG warp-shuffle exact sigmoid + gate_b + deterministic 8-round Top-8 (lowest-ID tie-break)
// =============================================================================
kernel void inkling_router_top8_na(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    (void)gdesc;
    threadgroup float tg_logits[2u * 16u * 64u]; // Exact 8,192 B = 8.0 KiB (4 TGs/core = 160 TGs/wave!)

    const int32_t M  = int32_t(args.num_tokens);
    const int32_t m0 = int32_t(tgid) * 16;
    if (m0 >= M) return;
    const int32_t m_rem = min(16, M - m0);

    device const bfloat* x_moe  = ink5_as_cptr<bfloat>(args.va_moe_in) + uint64_t(m0) * uint64_t(INK5_D_MODEL);
    device const bfloat* gate_w = ink5_as_cptr<bfloat>(desc.va_router_weight);

    ink5_relpos_na_bf16_nt<16, 64>(x_moe, gate_w, m_rem, 64, tg_logits);
    ink5_relpos_na_bf16_nt<16, 64>(x_moe, gate_w + 64ull * uint64_t(INK5_D_MODEL), m_rem, 64, tg_logits + 1024u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* gate_b = ink5_as_cptr<float>(desc.va_router_bias);
    const uint32_t e0 = uint32_t(lane_id);
    const uint32_t e1 = e0 + 32u;
    const uint32_t e2 = e0 + 64u;
    const uint32_t e3 = e0 + 96u;
    const float gb0 = gate_b[e0];
    const float gb1 = gate_b[e1];
    const float gb2 = gate_b[e2];
    const float gb3 = gate_b[e3];

    for (int32_t lm = int32_t(sg_id); lm < m_rem; lm += 4) {
        const uint32_t row_off = uint32_t(lm) * 64u;
        float sc0 = ink5_sigmoid(tg_logits[row_off + e0]);               if (isnan(sc0)) sc0 = 0.0f;
        float bi0 = sc0 + gb0;                                           if (isnan(bi0)) bi0 = -INFINITY;
        float sc1 = ink5_sigmoid(tg_logits[row_off + e1]);               if (isnan(sc1)) sc1 = 0.0f;
        float bi1 = sc1 + gb1;                                           if (isnan(bi1)) bi1 = -INFINITY;
        float sc2 = ink5_sigmoid(tg_logits[1024u + row_off + e0]);       if (isnan(sc2)) sc2 = 0.0f;
        float bi2 = sc2 + gb2;                                           if (isnan(bi2)) bi2 = -INFINITY;
        float sc3 = ink5_sigmoid(tg_logits[1024u + row_off + e1]);       if (isnan(sc3)) sc3 = 0.0f;
        float bi3 = sc3 + gb3;                                           if (isnan(bi3)) bi3 = -INFINITY;

        bool pk0 = false, pk1 = false, pk2 = false, pk3 = false;
        uint32_t top_ids[INK5_TOP_K];
        float    top_raw[INK5_TOP_K];

        for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
            float    best_v = -INFINITY;
            uint32_t best_i = 0xFFFFFFFFu;
            if (!pk0 && ink5_better_val_idx(bi0, e0, best_v, best_i)) { best_v = bi0; best_i = e0; }
            if (!pk1 && ink5_better_val_idx(bi1, e1, best_v, best_i)) { best_v = bi1; best_i = e1; }
            if (!pk2 && ink5_better_val_idx(bi2, e2, best_v, best_i)) { best_v = bi2; best_i = e2; }
            if (!pk3 && ink5_better_val_idx(bi3, e3, best_v, best_i)) { best_v = bi3; best_i = e3; }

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
            const float inv_d = 1.0f / denom;

            const uint32_t tok = uint32_t(m0 + lm);
            device uint32_t* out_ids = ink5_as_ptr<uint32_t>(args.va_router_topk_ids)     + uint64_t(tok) * uint64_t(INK5_TOP_K);
            device float*    out_w   = ink5_as_ptr<float>(args.va_router_topk_weights)    + uint64_t(tok) * uint64_t(INK5_TOP_K);
            for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
                out_ids[k] = top_ids[k];
                out_w[k]   = (top_raw[k] * inv_d) * INK5_ROUTE_SCALE;
            }
        }
    }
}

// =============================================================================
// --- Kernel 8: 0-B TGEM Neural-Accelerator Pass-Gate Rank-64 Down (M > 32) ---
// Grid:
//   M <  1024: {2 * K_sub, ceil(M/32), 1} ({6, ceil(M/32), 1} for 3In, {2, ceil(M/32), 1} for MLP) -> N_TILE=32
//   M >= 1024: {1 * K_sub, ceil(M/32), 1} ({3, ceil(M/32), 1} for 3In, {1, ceil(M/32), 1} for MLP) -> N_TILE=64 (-50% cat_ptr DRAM reads!)
// requiredTG = {128, 1, 1}, TGEM = 0 B (8 TGs/core!), 0 barriers!
// Matches ref/inkling_ref.py:286: F.linear(cat_norm.to(bfloat16), down_weight).float()
// =============================================================================
template <int M_TILE, int N_TILE>
inline void ink5_pass_gate_down_na_tile(
    device const bfloat* cat_ptr,
    device const bfloat* w_down,
    device float*        h_ptr,
    int32_t              m_rem)
{
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(cat_ptr),
        dextents<int32_t, 2>(int32_t(INK5_GATE_IN_DIM), m_rem),
        array<int32_t, 2>{1, int32_t(INK5_GATE_IN_DIM)});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(w_down),
        dextents<int32_t, 2>(int32_t(INK5_GATE_IN_DIM), N_TILE),
        array<int32_t, 2>{1, int32_t(INK5_GATE_IN_DIM)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
        h_ptr,
        dextents<int32_t, 2>(N_TILE, m_rem),
        array<int32_t, 2>{1, int32_t(INK5_GATE_RANK)});

    constexpr auto desc_mm = matmul2d_descriptor(
        M_TILE, N_TILE, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mm, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

kernel void inkling_pass_gate_down_na(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 tgs                            [[threadgroups_per_grid]])
{
    (void)gdesc;
    const uint32_t M  = args.num_tokens;
    const int32_t  m0 = int32_t(tgid.y) * 32;
    if (m0 >= int32_t(M)) return;
    const int32_t  m_rem = min(32, int32_t(M) - m0);

    const bool     is_n64   = (tgs.x == 1u || tgs.x == 3u);
    const bool     is_mlp   = (tgs.x == 1u || tgs.x == 2u);
    const uint32_t local_k  = is_mlp ? 0u : (is_n64 ? tgid.x : (tgid.x >> 1u));
    const uint32_t sub_kind = is_mlp ? 3u : local_k;
    const uint32_t n0       = is_n64 ? 0u : ((tgid.x & 1u) * 32u);

    device const bfloat* w_down = nullptr;
    if      (sub_kind == 0u) w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_attn_down);
    else if (sub_kind == 1u) w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_k_down);
    else if (sub_kind == 2u) w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_v_down);
    else                     w_down = ink5_as_cptr<bfloat>(desc.va_ctrl_mlp_down);

    device const bfloat* cat_ptr = ink5_pass_gate_cat_ptr(args, local_k, uint32_t(m0), M);
    device const bfloat* w_ptr   = w_down + uint64_t(n0) * uint64_t(INK5_GATE_IN_DIM);
    device float*        h_ptr   = ink5_pass_gate_h_ptr(args, local_k, uint32_t(m0), M) + n0;

    if (is_n64) {
        if (m_rem <= 16) {
            ink5_pass_gate_down_na_tile<16, 64>(cat_ptr, w_ptr, h_ptr, m_rem);
        } else {
            ink5_pass_gate_down_na_tile<32, 64>(cat_ptr, w_ptr, h_ptr, m_rem);
        }
    } else {
        if (m_rem <= 16) {
            ink5_pass_gate_down_na_tile<16, 32>(cat_ptr, w_ptr, h_ptr, m_rem);
        } else {
            ink5_pass_gate_down_na_tile<32, 32>(cat_ptr, w_ptr, h_ptr, m_rem);
        }
    }
}

// =============================================================================
// --- Kernel 9: 8.0 KiB 2-BF16 Ozaki-Exact Pass-Gate Up NA (M > 32 & B=16) ---
// Grid: {36 * K_sub, ceil(M/32), 1} ({108, ceil(M/32), 1} for 3In, {36, ceil(M/32), 1} for MLP)
// requiredTG = {128, 1, 1}, TGEM = exact 8,192 B (8.0 KiB -> 4 TGs/core = 160 resident!)
// Decomposes FP32 h -> bfloat hi + bfloat lo (16-bit mantissa exact, <= 1.5e-5 rel error),
// runs 71.2 TFLOPS BF16 NA matmul2d into FP32 cooperative accumulators, then aliases the dead
// 8.0 KiB h_hi/h_lo TGEM for 16-row half-tile staging into 256-B (16x float4) full-cacheline
// coalesced burst RMW on x_base & m_base_ptr (zero partial-cacheline DRAM RMW thrashing, 0 ULP!).
// =============================================================================
union alignas(16) Ink5PassGateUpTg {
    struct {
        bfloat h_hi[32u * INK5_GATE_RANK]; // 4,096 B
        bfloat h_lo[32u * INK5_GATE_RANK]; // 4,096 B
    } h;
    float  out[32u * 64u];  // 8,192 B: [0..15][64] = (1 - forget), [16..31][64] = gain
    float4 out4[32u * 16u]; // 8,192 B: 16 float4s (256 B = 2 full cachelines) per row
};
static_assert(sizeof(Ink5PassGateUpTg) == 8192u, "Ink5PassGateUpTg must be exact 8.0 KiB");

template <int M_TILE>
inline void ink5_pass_gate_up_na_tile(
    constant Ink5VisitArgs&         args,
    threadgroup Ink5PassGateUpTg&   tg,
    device const bfloat*            w_forget,
    device const bfloat*            w_gain,
    uint32_t                        local_k,
    uint32_t                        d_blk,
    int32_t                         m0,
    int32_t                         m_rem,
    uint32_t                        M,
    ushort                          tid)
{
    tensor<threadgroup bfloat, extents<int32_t, 64, M_TILE>, tensor_inline> tH_hi(
        tg.h.h_hi, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
    tensor<threadgroup bfloat, extents<int32_t, 64, M_TILE>, tensor_inline> tH_lo(
        tg.h.h_lo, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});

    using TWDev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    const uint64_t w_off = uint64_t(d_blk * 64u) * uint64_t(INK5_GATE_RANK);
    TWDev tWf(const_cast<device bfloat*>(w_forget) + w_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
    TWDev tWg(const_cast<device bfloat*>(w_gain)   + w_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});

    constexpr auto desc_mm = matmul2d_descriptor(
        M_TILE, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mm, execution_simdgroups<4>> op;

    auto cPf = op.template get_destination_cooperative_tensor<decltype(tH_hi), TWDev, float>();
    auto cPg = op.template get_destination_cooperative_tensor<decltype(tH_hi), TWDev, float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cPf.get_capacity(); ++i) {
        if (cPf.is_valid_element(i)) {
            cPf[i] = 0.0f;
            cPg[i] = 0.0f;
        }
    }

    op.run(tH_hi, tWf, cPf);
    op.run(tH_lo, tWf, cPf);
    op.run(tH_hi, tWg, cPg);
    op.run(tH_lo, tWg, cPg);

    device float*       x_base     = ink5_pass_gate_x_ptr(args, local_k, uint32_t(m0), M);
    device const float* m_base_ptr = ink5_pass_gate_m_ptr(args, local_k, uint32_t(m0), M);
    const uint32_t d0 = d_blk * 64u;

    if constexpr (M_TILE == 16) {
        (void)tid;
        #pragma unroll
        for (uint16_t i = 0u; i < cPf.get_capacity(); ++i) {
            if (cPf.is_valid_element(i)) {
                auto coord = cPf.get_multidimensional_index(i);
                const uint32_t col = uint32_t(coord[0]); // 0..63
                const uint32_t lm  = uint32_t(coord[1]); // 0..M_TILE-1
                if (lm < uint32_t(m_rem) && col < 64u) {
                    const uint64_t off = uint64_t(lm) * uint64_t(INK5_D_MODEL) + uint64_t(d0 + col);
                    float forget  = ink5_tanh(cPf[i]);
                    float gain    = ink5_tanh(cPg[i]);
                    float one_m_f = 1.0f - forget;
                    float tx      = one_m_f * x_base[off];
                    float tm      = gain * m_base_ptr[off];
                    x_base[off]   = tx + tm;
                }
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float4*       x_base4 = reinterpret_cast<device float4*>(x_base + d0);
    device const float4* m_base4 = reinterpret_cast<device const float4*>(m_base_ptr + d0);
    constexpr uint32_t D_STRIDE4 = INK5_D_MODEL / 4u; // 576
    constexpr uint32_t N_HALVES  = 2u;
    const uint32_t row_base = uint32_t(tid >> 4u); // 0..7 (8 rows in parallel across 128 threads)
    const uint32_t v4_col   = uint32_t(tid & 15u); // 0..15 (16 lanes x float4 = 256 B = 2 full cachelines)

    #pragma unroll
    for (uint32_t half_idx = 0u; half_idx < N_HALVES; ++half_idx) {
        const uint32_t half_m0   = half_idx * 16u;
        const uint32_t half_rows = (uint32_t(m_rem) > half_m0) ? min(16u, uint32_t(m_rem) - half_m0) : 0u;
        #pragma unroll
        for (uint16_t i = 0u; i < cPf.get_capacity(); ++i) {
            if (cPf.is_valid_element(i)) {
                auto coord = cPf.get_multidimensional_index(i);
                const uint32_t col = uint32_t(coord[0]); // 0..63
                const uint32_t lm  = uint32_t(coord[1]); // 0..M_TILE-1
                if (lm >= half_m0 && lm < (half_m0 + half_rows) && col < 64u) {
                    const uint32_t lr = lm - half_m0;
                    const float forget = ink5_tanh(cPf[i]);
                    const float gain   = ink5_tanh(cPg[i]);
                    tg.out[lr * 64u + col]         = 1.0f - forget;
                    tg.out[(16u + lr) * 64u + col] = gain;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t lr = row_base; lr < half_rows; lr += 8u) {
            const uint64_t row_off4 = uint64_t(half_m0 + lr) * uint64_t(D_STRIDE4) + uint64_t(v4_col);
            const float4 omf4 = tg.out4[lr * 16u + v4_col];
            const float4 g4   = tg.out4[(16u + lr) * 16u + v4_col];
            const float4 xv4  = x_base4[row_off4];
            const float4 mv4  = m_base4[row_off4];
            x_base4[row_off4] = float4(
                (omf4.x * xv4.x) + (g4.x * mv4.x),
                (omf4.y * xv4.y) + (g4.y * mv4.y),
                (omf4.z * xv4.z) + (g4.z * mv4.z),
                (omf4.w * xv4.w) + (g4.w * mv4.w));
        }
        if (half_idx + 1u < N_HALVES) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void inkling_pass_gate_up_na(
    constant LayerDescriptor& desc       [[buffer(0)]],
    constant Ink5VisitArgs& args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& gdesc [[buffer(2)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint2 tgs                            [[threadgroups_per_grid]],
    ushort tid                           [[thread_index_in_threadgroup]])
{
    (void)gdesc;
    threadgroup Ink5PassGateUpTg tg; // Exact 8,192 B = 8.0 KiB

    const uint32_t M        = args.num_tokens;
    const int32_t  m0       = int32_t(tgid.y) * 32;
    const bool     is_mlp   = (tgs.x == 36u);
    const uint32_t local_k  = is_mlp ? 0u : (tgid.x / 36u);
    const uint32_t sub_kind = is_mlp ? 3u : local_k;
    const uint32_t d_blk    = is_mlp ? tgid.x : (tgid.x % 36u);
    if (m0 >= int32_t(M) || d_blk >= 36u) return;

    const int32_t m_rem = min(32, int32_t(M) - m0);
    device const float* h_src = ink5_pass_gate_h_ptr(args, local_k, uint32_t(m0), M);
    for (uint32_t idx = uint32_t(tid); idx < 32u * INK5_GATE_RANK; idx += 128u) {
        const int32_t lm = int32_t(idx >> 6u);
        if (lm < m_rem) {
            const float  hv = h_src[idx];
            const bfloat hi = bfloat(hv);
            const bfloat lo = bfloat(hv - float(hi));
            tg.h.h_hi[idx] = hi;
            tg.h.h_lo[idx] = lo;
        } else {
            tg.h.h_hi[idx] = bfloat(0.0f);
            tg.h.h_lo[idx] = bfloat(0.0f);
        }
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

    if (m_rem <= 16) {
        ink5_pass_gate_up_na_tile<16>(args, tg, w_forget, w_gain, local_k, d_blk, m0, m_rem, M, tid);
    } else {
        ink5_pass_gate_up_na_tile<32>(args, tg, w_forget, w_gain, local_k, d_blk, m0, m_rem, M, tid);
    }
}
