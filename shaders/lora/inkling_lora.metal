#pragma STDC FP_CONTRACT OFF

// =============================================================================
// shaders/lora/inkling_lora.metal
// Strictly FP32, No-FMA Runtime GGUF LoRA Adapter Kernels (6th Compile Unit)
//
// Compilation Contract:
//   - Compiled in parallel via MTL4Compiler (MTLLanguageVersion4_1 / 4_0)
//   - MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise + SAFE_MATH_BUILD=1
//   - #pragma STDC FP_CONTRACT OFF enforced at top of translation unit
//   - Zero-ULP deterministic reductions (fixed tree order, 0 atomics)
//   - ZERO touches to base safe/attn/dense/moe/dspark shaders (0% no-LoRA overhead)
//
// Supported Targets (1 <= rank <= 64):
//   1. inkling_lora_embed_lookup_norm     (token_embd BEFORE embed_norm + fused L0 attn_norm)
//   2. inkling_lora_wo_add                (blk.{0..23}.attn_output -> in-place va_sublayer_out)
//   3. inkling_lora_moe_down_decode_add   (blk.{0..23}.ffn_down_exps, M <= 8 Decode2PassCoalesced)
//   4. inkling_lora_moe_down_batched_proj (blk.{0..23}.ffn_down_exps Phase 1 proj -> lora_z, M >= 9)
//   5. inkling_lora_moe_down_batched_add  (blk.{0..23}.ffn_down_exps Phase 2 add -> va_sublayer_out)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include "octoling/ink5_gpu_defs.h"
#include "common/ink5_math.metal"

using namespace metal;

// =============================================================================
// 1. inkling_lora_embed_lookup_norm
//    Grid: {M, 1, 1}, TG: {256, 1, 1} (TGEM: 288 B)
//    Applies exact FP32 token_embd LoRA delta BEFORE embed_norm:
//      embed[tok, d] += emb_scale * sum_r A_emb[tok, r] * B_emb[d, r]
//    Preserves ANE ViT vision_embeds splice on INK5_IMAGE_TOKEN_ID.
//    Fuses Visit 0 (L0) attn_norm -> args0->va_x_q when FUSE_PRE_ATTN is set,
//    matching inkling_embed_lookup_norm bit-for-bit when emb_scale == 0.0f!
// =============================================================================
kernel void inkling_lora_embed_lookup_norm(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const int32_t* token_ids      [[buffer(1)]],
    device float* out_hidden             [[buffer(2)]],
    device const bfloat* vision_embeds   [[buffer(3)]],
    constant LayerDescriptor* desc0      [[buffer(4)]],
    constant Ink5VisitArgs* args0        [[buffer(5)]],
    constant Ink5LoraDescriptor& lora    [[buffer(6)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg_id                         [[simdgroup_index_in_threadgroup]],
    ushort lane_id                       [[thread_index_in_simdgroup]])
{
    threadgroup float smem_red[8];
    threadgroup float s_a[INK5_LORA_MAX_RANK];

    const uint32_t tok = tgid;
    device const bfloat* embed_w = ink5_as_cptr<bfloat>(gdesc.va_embed);
    device const bfloat* norm_w  = ink5_as_cptr<bfloat>(gdesc.va_embed_norm);

    const int32_t raw_id = token_ids[tok];
    const uint32_t tid_clamped = (raw_id < 0) ? 0u : min(uint32_t(raw_id), INK5_VOCAB_SIZE - 1u);

    // Preserve ANE ViT multimodal embedding splice when token == INK5_IMAGE_TOKEN_ID
    const bool use_vision = (vision_embeds != nullptr) && (tid_clamped == INK5_IMAGE_TOKEN_ID);
    uint32_t vis_idx = 0u;
    if (use_vision) {
        for (uint32_t p = 0u; p < tok; ++p) {
            if (uint32_t(max(token_ids[p], 0)) == INK5_IMAGE_TOKEN_ID) {
                ++vis_idx;
            }
        }
    }

    device const bfloat* src_row = use_vision
        ? (vision_embeds + uint64_t(vis_idx) * uint64_t(INK5_D_MODEL))
        : (embed_w       + uint64_t(tid_clamped) * uint64_t(INK5_D_MODEL));

    const uint32_t r_e = lora.emb_rank;
    const bool apply_lora = (!use_vision) && (r_e > 0u) && (r_e <= INK5_LORA_MAX_RANK) &&
                            (lora.emb_scale != 0.0f) &&
                            (lora.va_emb_a != nullptr) && (lora.va_emb_b != nullptr);
    if (apply_lora) {
        if (uint32_t(tid) < r_e) {
            device const float* emb_a = ink5_as_cptr<float>(lora.va_emb_a);
            s_a[tid] = emb_a[uint64_t(tid_clamped) * uint64_t(r_e) + uint64_t(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* emb_b = ink5_as_cptr<float>(lora.va_emb_b);
    const float emb_scale = lora.emb_scale;

    // 256 threads x 9 elements = 2304 exact
    float vals[9];
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < 9u; ++i) {
        const uint32_t d = uint32_t(tid) + i * 256u;
        float v = float(src_row[d]);
        if (apply_lora) {
            device const float* b_row = emb_b + uint64_t(d) * uint64_t(r_e);
            float delta = 0.0f;
            for (uint32_t r = 0u; r < r_e; ++r) {
                delta = delta + (s_a[r] * b_row[r]);
            }
            v = v + (emb_scale * delta);
        }
        vals[i] = v;
        const float sq = v * v;
        sum_sq = sum_sq + sq;
    }

    const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);

    device float* dst_row = out_hidden + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    float cur_x[9];
    for (uint32_t i = 0u; i < 9u; ++i) {
        const uint32_t d = uint32_t(tid) + i * 256u;
        const float nw = float(norm_w[d]);
        const float normed = vals[i] * inv_rms;
        const float y = normed * nw;
        const float out_v = float(bfloat(y));
        dst_row[d] = out_v;
        cur_x[i] = out_v;
    }

    // Fuse Visit 0 (L0) Pre-Attn attn_norm -> args0->va_x_q (bit-exact match to ink5_attn_res_1in_impl for L0!)
    if (desc0 != nullptr && args0 != nullptr && ((args0->flags & INK5_ARGS_FLAG_FUSE_PRE_ATTN) != 0u)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok < args0->num_tokens) {
            device const bfloat* attn_norm_w = ink5_as_cptr<bfloat>(desc0->va_attn_norm);
            device bfloat* out_xq = ink5_as_ptr<bfloat>(args0->va_x_q) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
            float sq_a = 0.0f;
            for (uint32_t i = 0u; i < 9u; ++i) {
                sq_a = sq_a + (cur_x[i] * cur_x[i]);
            }
            const float ir_a = ink5_rmsnorm_inv_rms_tg(sq_a, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sg_id, lane_id, 8u);
            for (uint32_t i = 0u; i < 9u; ++i) {
                const uint32_t d = uint32_t(tid) + i * 256u;
                const float y = (cur_x[i] * ir_a) * float(attn_norm_w[d]);
                out_xq[d] = bfloat(y);
            }
        }
    }
}

// =============================================================================
// 2. inkling_lora_wo_add
//    Grid: {M, 1, 1}, TG: {256, 1, 1} (TGEM: 288 B)
//    wo_out[m, d] += wo_scale * sum_r B[d, r] * dot(A[r, :], attn_out[m, :])
// =============================================================================
kernel void inkling_lora_wo_add(
    constant LayerDescriptor& desc     [[buffer(0)]],
    constant Ink5VisitArgs& args       [[buffer(1)]],
    constant Ink5LoraDescriptor& lora  [[buffer(6)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg_id                       [[simdgroup_index_in_threadgroup]],
    ushort lane_id                     [[thread_index_in_simdgroup]])
{
    const uint32_t tok = tgid;
    if (tok >= args.num_tokens) return;
    const uint32_t phys = uint32_t(desc.physical_layer_id);
    if (phys >= INK5_N_PHYSICAL_LAYERS) return;

    constant Ink5LoraLayerDesc& ld = lora.layers[phys];
    const uint32_t rank = ld.wo_rank;
    if (rank == 0u || rank > INK5_LORA_MAX_RANK || ld.wo_scale == 0.0f ||
        ld.va_wo_a == nullptr || ld.va_wo_b == nullptr)
    {
        return;
    }

    threadgroup float smem_red[8];
    threadgroup float s_z[INK5_LORA_MAX_RANK];

    // Load attn_out[tok, 0..3071] once into registers (256 * 12 = 3072 exact)
    device const bfloat* x_in = ink5_as_cptr<bfloat>(args.va_attn_out) + uint64_t(tok) * uint64_t(INK5_Q_DIM);
    float x_regs[12];
    for (uint32_t i = 0u; i < 12u; ++i) {
        x_regs[i] = float(x_in[uint32_t(tid) + i * 256u]);
    }

    device const float* a_mat = ink5_as_cptr<float>(ld.va_wo_a);
    const float wo_scale = ld.wo_scale;
    for (uint32_t r = 0u; r < rank; ++r) {
        device const float* a_row = a_mat + uint64_t(r) * uint64_t(INK5_Q_DIM);
        float acc = 0.0f;
        for (uint32_t i = 0u; i < 12u; ++i) {
            acc = acc + (a_row[uint32_t(tid) + i * 256u] * x_regs[i]);
        }
        const float dot_r = ink5_tg_sum_f32(acc, smem_red, sg_id, lane_id, 8u);
        if (tid == 0u) {
            s_z[r] = dot_r * wo_scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* b_mat = ink5_as_cptr<float>(ld.va_wo_b);
    device float* out_row = ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    for (uint32_t i = 0u; i < 9u; ++i) {
        const uint32_t d = uint32_t(tid) + i * 256u;
        device const float* b_row = b_mat + uint64_t(d) * uint64_t(rank);
        float delta = 0.0f;
        for (uint32_t r = 0u; r < rank; ++r) {
            delta = delta + (b_row[r] * s_z[r]);
        }
        out_row[d] = out_row[d] + delta;
    }
}

// =============================================================================
// 3. inkling_lora_moe_down_decode_add
//    Grid: {M, 1, 1}, TG: {256, 1, 1} (TGEM: 288 B)
//    Decode2PassCoalesced (M <= 8): accumulates strict ascending slot = 0..7 in
//    float acc[9], adding ONCE to args.va_sublayer_out (0 atomics, 0 ULP!).
// =============================================================================
kernel void inkling_lora_moe_down_decode_add(
    constant LayerDescriptor& desc     [[buffer(0)]],
    constant Ink5VisitArgs& args       [[buffer(1)]],
    constant Ink5LoraDescriptor& lora  [[buffer(6)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg_id                       [[simdgroup_index_in_threadgroup]],
    ushort lane_id                     [[thread_index_in_simdgroup]])
{
    const uint32_t tok = tgid;
    if (tok >= args.num_tokens) return;
    const uint32_t phys = uint32_t(desc.physical_layer_id);
    if (phys >= INK5_N_PHYSICAL_LAYERS) return;

    constant Ink5LoraLayerDesc& ld = lora.layers[phys];
    const uint32_t rank = ld.moe_down_rank;
    if (rank == 0u || rank > INK5_LORA_MAX_RANK || ld.moe_down_scale == 0.0f ||
        ld.va_moe_down_a == nullptr || ld.va_moe_down_b == nullptr)
    {
        return;
    }

    threadgroup float smem_red[8];
    threadgroup float s_z[INK5_LORA_MAX_RANK];

    device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
    device const float*    topk_w   = ink5_as_cptr<float>(args.va_router_topk_weights);
    device const bfloat*   h_ff     = ink5_as_cptr<bfloat>(args.va_moe_h_ff);
    device const float*    a_base   = ink5_as_cptr<float>(ld.va_moe_down_a);
    device const float*    b_base   = ink5_as_cptr<float>(ld.va_moe_down_b);
    const float moe_scale = ld.moe_down_scale;

    float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t slot = 0u; slot < INK5_TOP_K; ++slot) {
        const uint32_t pair_idx = tok * INK5_TOP_K + slot;
        const uint32_t eid = topk_ids[pair_idx];
        if (eid >= INK5_N_EXPERTS) continue;
        const float rw = topk_w[pair_idx];
        const float eff_s = rw * moe_scale;

        device const bfloat* h_row = h_ff + uint64_t(pair_idx) * uint64_t(INK5_D_FF);
        float h_regs[5];
        for (uint32_t i = 0u; i < 5u; ++i) {
            const uint32_t k = uint32_t(tid) + i * 256u;
            h_regs[i] = (k < INK5_D_FF) ? float(h_row[k]) : 0.0f;
        }

        device const float* a_exp = a_base + uint64_t(eid) * uint64_t(rank) * uint64_t(INK5_D_FF);
        for (uint32_t r = 0u; r < rank; ++r) {
            device const float* a_row = a_exp + uint64_t(r) * uint64_t(INK5_D_FF);
            float part = 0.0f;
            for (uint32_t i = 0u; i < 5u; ++i) {
                const uint32_t k = uint32_t(tid) + i * 256u;
                if (k < INK5_D_FF) {
                    part = part + (a_row[k] * h_regs[i]);
                }
            }
            const float dot_r = ink5_tg_sum_f32(part, smem_red, sg_id, lane_id, 8u);
            if (tid == 0u) {
                s_z[r] = dot_r * eff_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* b_exp = b_base + uint64_t(eid) * uint64_t(INK5_D_MODEL) * uint64_t(rank);
        for (uint32_t i = 0u; i < 9u; ++i) {
            const uint32_t d = uint32_t(tid) + i * 256u;
            device const float* b_row = b_exp + uint64_t(d) * uint64_t(rank);
            float delta = 0.0f;
            for (uint32_t r = 0u; r < rank; ++r) {
                delta = delta + (b_row[r] * s_z[r]);
            }
            acc[i] = acc[i] + delta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* out_row = ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    for (uint32_t i = 0u; i < 9u; ++i) {
        const uint32_t d = uint32_t(tid) + i * 256u;
        out_row[d] = out_row[d] + acc[i];
    }
}

// =============================================================================
// 4. inkling_lora_moe_down_batched_proj
//    Grid: {M * 8, 1, 1}, TG: {128, 1, 1} (TGEM: 16 B)
//    Runs AFTER Phase 1 (MoeMediumSimdGemm + hot_k) and BEFORE Arena 3 Phase 2
//    in-place h_ff quant so va_moe_h_ff[pos] is 100% exact BF16 even in Arena 3!
//    Computes lora_z[pair_idx * rank + r] = rw * moe_scale * dot(A[eid, r, :], h_ff[pos]).
// =============================================================================
kernel void inkling_lora_moe_down_batched_proj(
    constant LayerDescriptor& desc     [[buffer(0)]],
    constant Ink5VisitArgs& args       [[buffer(1)]],
    constant Ink5LoraDescriptor& lora  [[buffer(6)]],
    device float* lora_z               [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg_id                       [[simdgroup_index_in_threadgroup]],
    ushort lane_id                     [[thread_index_in_simdgroup]])
{
    const uint32_t pos = tgid;
    if (pos >= args.num_tokens * INK5_TOP_K) return;
    const uint32_t phys = uint32_t(desc.physical_layer_id);
    if (phys >= INK5_N_PHYSICAL_LAYERS) return;

    constant Ink5LoraLayerDesc& ld = lora.layers[phys];
    const uint32_t rank = ld.moe_down_rank;
    if (rank == 0u || rank > INK5_LORA_MAX_RANK || ld.moe_down_scale == 0.0f ||
        ld.va_moe_down_a == nullptr || lora_z == nullptr)
    {
        return;
    }

    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    const uint32_t packed   = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots)[pos];
    const uint32_t tok      = packed >> 3u;
    const uint32_t slot     = packed & 7u;
    const uint32_t pair_idx = tok * INK5_TOP_K + slot;
    const uint32_t eid      = ink5_as_cptr<uint32_t>(args.va_router_topk_ids)[pair_idx];

    device float* z_dst = lora_z + uint64_t(pair_idx) * uint64_t(rank);
    if (eid >= INK5_N_EXPERTS) {
        if (uint32_t(tid) < rank) {
            z_dst[tid] = 0.0f;
        }
        return;
    }

    const float rw    = ink5_as_cptr<float>(args.va_router_topk_weights)[pair_idx];
    const float eff_s = rw * ld.moe_down_scale;

    // Load exact BF16 h_ff[pos, 0..1151] once into registers (128 * 9 = 1152 exact)
    device const bfloat* h_row = ink5_as_cptr<bfloat>(args.va_moe_h_ff) + uint64_t(pos) * uint64_t(INK5_D_FF);
    float h_regs[9];
    for (uint32_t i = 0u; i < 9u; ++i) {
        h_regs[i] = float(h_row[uint32_t(tid) + i * 128u]);
    }

    threadgroup float smem_red[4];
    device const float* a_exp = ink5_as_cptr<float>(ld.va_moe_down_a) +
                                uint64_t(eid) * uint64_t(rank) * uint64_t(INK5_D_FF);
    for (uint32_t r = 0u; r < rank; ++r) {
        device const float* a_row = a_exp + uint64_t(r) * uint64_t(INK5_D_FF);
        float part = 0.0f;
        for (uint32_t i = 0u; i < 9u; ++i) {
            part = part + (a_row[uint32_t(tid) + i * 128u] * h_regs[i]);
        }
        const float dot_r = ink5_tg_sum_f32(part, smem_red, sg_id, lane_id, 4u);
        if (tid == 0u) {
            z_dst[r] = dot_r * eff_s;
        }
    }
}

// =============================================================================
// 5. inkling_lora_moe_down_batched_add
//    Grid: {M, 1, 1}, TG: {256, 1, 1} (TGEM: 256 B)
//    Runs right AFTER MoeBatchedSerialCombine: accumulates strict ascending
//    slot = 0..7 in float acc[9], adding ONCE to args.va_sublayer_out (0 ULP!).
// =============================================================================
kernel void inkling_lora_moe_down_batched_add(
    constant LayerDescriptor& desc     [[buffer(0)]],
    constant Ink5VisitArgs& args       [[buffer(1)]],
    constant Ink5LoraDescriptor& lora  [[buffer(6)]],
    device const float* lora_z         [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]])
{
    const uint32_t tok = tgid;
    if (tok >= args.num_tokens) return;
    const uint32_t phys = uint32_t(desc.physical_layer_id);
    if (phys >= INK5_N_PHYSICAL_LAYERS) return;

    constant Ink5LoraLayerDesc& ld = lora.layers[phys];
    const uint32_t rank = ld.moe_down_rank;
    if (rank == 0u || rank > INK5_LORA_MAX_RANK || ld.moe_down_scale == 0.0f ||
        ld.va_moe_down_b == nullptr || lora_z == nullptr)
    {
        return;
    }

    threadgroup float s_z[INK5_LORA_MAX_RANK];
    device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
    device const float* b_base = ink5_as_cptr<float>(ld.va_moe_down_b);

    float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t slot = 0u; slot < INK5_TOP_K; ++slot) {
        const uint32_t pair_idx = tok * INK5_TOP_K + slot;
        const uint32_t eid = topk_ids[pair_idx];
        if (eid >= INK5_N_EXPERTS) continue;

        if (uint32_t(tid) < rank) {
            s_z[tid] = lora_z[uint64_t(pair_idx) * uint64_t(rank) + uint64_t(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* b_exp = b_base + uint64_t(eid) * uint64_t(INK5_D_MODEL) * uint64_t(rank);
        for (uint32_t i = 0u; i < 9u; ++i) {
            const uint32_t d = uint32_t(tid) + i * 256u;
            device const float* b_row = b_exp + uint64_t(d) * uint64_t(rank);
            float delta = 0.0f;
            for (uint32_t r = 0u; r < rank; ++r) {
                delta = delta + (b_row[r] * s_z[r]);
            }
            acc[i] = acc[i] + delta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* out_row = ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * uint64_t(INK5_D_MODEL);
    for (uint32_t i = 0u; i < 9u; ++i) {
        const uint32_t d = uint32_t(tid) + i * 256u;
        out_row[d] = out_row[d] + acc[i];
    }
}
