#pragma once
#ifndef OCTOLING_INK5_PASS_GATE_PTRS_METAL
#define OCTOLING_INK5_PASS_GATE_PTRS_METAL

#ifdef SAFE_MATH_BUILD
#pragma STDC FP_CONTRACT OFF
#endif

// =============================================================================
// shaders/common/ink5_pass_gate_ptrs.metal
// Shared AttnRes & Decomposed Pass-Gate Scratchpad Pointer Helpers
// Included by both shaders/safe/inkling_safe.metal and
// shaders/attention/inkling_attn.metal so each compiles as an independent unit.
// =============================================================================

#include "octoling/ink5_gpu_defs.h"
#include "common/ink5_math.metal"

// Pointer to AttnRes block slot `blk` (in 0..7) for token `tok` (in 0..M-1)
// Layout matches TargetGraph ScratchpadLayout: [max_blocks, M, 2304] FP32
inline device float* ink5_attnres_block_ptr(
    device float* blocks_base,
    uint32_t blk,
    uint32_t tok,
    uint32_t M)
{
    return blocks_base + (uint64_t(blk) * uint64_t(M) + uint64_t(tok)) * uint64_t(INK5_D_MODEL);
}

inline device const float* ink5_attnres_block_cptr(
    device const float* blocks_base,
    uint32_t blk,
    uint32_t tok,
    uint32_t M)
{
    return blocks_base + (uint64_t(blk) * uint64_t(M) + uint64_t(tok)) * uint64_t(INK5_D_MODEL);
}

inline device float* ink5_pass_gate_x_ptr(
    constant Ink5VisitArgs& args, uint32_t local_k, uint32_t tok, uint32_t M)
{
    device float* blocks = ink5_as_ptr<float>(args.va_attn_res_blocks);
    return ink5_attnres_block_ptr(blocks, 5u + local_k, tok, M);
}

inline device float* ink5_pass_gate_m_ptr(
    constant Ink5VisitArgs& args, uint32_t local_k, uint32_t tok, uint32_t M)
{
    // Zone 3 (va_q_buf = blocks + 8*C*d_model): 100% disjoint from blocks[0..7] and va_moe_slot_buf for all M <= C
    return ink5_as_ptr<float>(args.va_q_buf)
         + (uint64_t(local_k) * uint64_t(M) + uint64_t(tok)) * uint64_t(INK5_D_MODEL);
}

inline device float* ink5_pass_gate_h_ptr(
    constant Ink5VisitArgs& args, uint32_t local_k, uint32_t tok, uint32_t M)
{
    return ink5_as_ptr<float>(args.va_q_buf)
         + uint64_t(3u * M) * uint64_t(INK5_D_MODEL)
         + (uint64_t(local_k) * uint64_t(M) + uint64_t(tok)) * uint64_t(INK5_GATE_RANK);
}

inline device bfloat* ink5_pass_gate_cat_ptr(
    constant Ink5VisitArgs& args, uint32_t local_k, uint32_t tok, uint32_t M)
{
    if (local_k == 0u) {
        return ink5_as_ptr<bfloat>(args.va_moe_h_ff) + uint64_t(tok) * uint64_t(INK5_GATE_IN_DIM);
    } else if (local_k == 1u) {
        return ink5_as_ptr<bfloat>(args.va_moe_h_ff) + uint64_t(M + tok) * uint64_t(INK5_GATE_IN_DIM);
    } else {
        // Slot 4 of va_attn_res_blocks (exact 1 FP32 slot = M * 4608 BF16): disjoint from blocks[0..3] & [5..7] for all M <= C
        return reinterpret_cast<device bfloat*>(
            ink5_attnres_block_ptr(ink5_as_ptr<float>(args.va_attn_res_blocks), 4u, tok, M));
    }
}

#endif // OCTOLING_INK5_PASS_GATE_PTRS_METAL
