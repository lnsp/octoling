// =============================================================================
// shaders/gemm/inkling_moe.metal
// Production Metal 4.0 / 4.1 40-Core Regime-Aware Sparse MoE Shaders for
// Inkling 2 Mini on 128 GB Apple M5 Max (40 GPU Cores, 48 MB SLC, 32 KiB TGEM)
//
// Compiled at runtime via MTL4Compiler (MTLMathModeRelaxed,
// MTLMathFloatingPointFunctionsFast, MTLLanguageVersion4_1 w/ 4_0 compat guard).
//
// VERIFIED GROUND-TRUTH NUMERICS & LAYOUTS:
//   - Mandatory Softcapped SwiGLU (modeling_inkling2_loop.py:804-815, ref/inkling_ref.py:759):
//       act = softcap(gate, 4.0) * sigmoid(RAW gate) * softcap(up, 25.0)
//     via ink5_softcapped_swiglu(g, u) from shaders/common/ink5_math.metal.
//   - L0..L19 NVFP4: 32x64 packets (1,152 B = 9 CL: 1,024 B U8 nibbles + 128 B E4M3 [1,16]),
//     interleaved [Gate_pkt, Up_pkt] per (n_blk, k_blk), outer_scale = amax / 2688.0 (Arena 0A).
//     Uses half2 subnormal bit-trick decode (folding 16384.0f into FP32 outer_scale).
//   - L20..L23 MXFP8 (exact): 64x64 packets (4,224 B = 33 CL: 4,096 B E4M3 + 128 B UE8M0 [1,32]).
//   - L20..L23 INT8-g64 (turbo-safe): 64x64 packets (4,224 B = 33 CL: 4,096 B INT8 + 128 B FP16 [1,64]).
//   - Arena 3 (optional M >= 64 prefill mirror, L0..L19): calibrated row-wide INT8
//     w13: [2304, 2304] int8 (0..1151 Gate, 1152..2303 Up) + [2304] f32 scales @ +5,308,416 B
//     w2:  [2304, 1152] int8                               + [2304] f32 scales @ +2,654,208 B
//   - Atomic-Free Deterministic Serial Combine over slot 0..7 -> 0-ULP deterministic replay.
//   - ZERO mixed FP16xINT8 / FP16xINT4 on M5 Neural Accelerators.
//
// =============================================================================
// REQUIRED THREADGROUP SIZES (requiredThreadsPerThreadgroup) FOR ALL KERNELS
// =============================================================================
//   Kernel Name                          | matmul2d? | requiredThreadsPerThreadgroup | Dispatch Grid
//   -------------------------------------+-----------+-------------------------------+---------------------------
//   inkling_moe_decode_c2a_nvfp4         | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   moe_decode_c2a_gate_up_nvfp4         | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   inkling_moe_decode_c2a_mxfp8         | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   moe_decode_c2a_gate_up_mxfp8         | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   inkling_moe_decode_c2a_int8g64       | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   moe_decode_c2a_gate_up_int8g64       | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   inkling_moe_decode_c2b_nvfp4         | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   moe_decode_c2b_down_combine_nvfp4    | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   inkling_moe_decode_c2b_mxfp8         | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   moe_decode_c2b_down_combine_mxfp8    | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   inkling_moe_decode_c2b_int8g64       | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   moe_decode_c2b_down_combine_int8g64  | No        | (0, 0, 0) [launch (128,1,1)]  | (40..80, 1, 1)
//   inkling_moe_cold_tgem_swiglu         | No        | (0, 0, 0) [launch (128,1,1)]  | Indirect cold_dispatch (<=20.25 KiB TGEM)
//   moe_cold_tgem_swiglu                 | No        | (0, 0, 0) [launch (128,1,1)]  | Indirect cold_dispatch
//   inkling_moe_medium_simd_gemm         | No        | (0, 0, 0) [launch (128,1,1)]  | Indirect med_dispatch  (<=20.00 KiB TGEM)
//   moe_medium_simd_gemm                 | No        | (0, 0, 0) [launch (128,1,1)]  | Indirect med_dispatch
//   inkling_moe_hot_na_fp16_nvfp4        | YES (4SG) | (128, 1, 1)  MANDATORY        | Indirect hot_dispatch  (16.0 KiB TGEM)
//   moe_hot_na_fp16_nvfp4                | YES (4SG) | (128, 1, 1)  MANDATORY        | Indirect hot_dispatch
//   inkling_moe_hot_na_mxfp8             | YES (4SG) | (128, 1, 1)  MANDATORY        | Indirect hot_dispatch  (16.5 KiB TGEM)
//   moe_hot_na_mxfp8                     | YES (4SG) | (128, 1, 1)  MANDATORY        | Indirect hot_dispatch
//   inkling_moe_hot_na_int8_mirror       | YES (4SG) | (128, 1, 1)  MANDATORY        | Indirect hot_dispatch  (16.3 KiB TGEM)
//   moe_hot_na_int8_mirror               | YES (4SG) | (128, 1, 1)  MANDATORY        | Indirect hot_dispatch
//   inkling_moe_batched_serial_combine   | No        | (0, 0, 0) [launch (128,1,1)]  | (40, M, 1)
//   moe_batched_combine                  | No        | (0, 0, 0) [launch (128,1,1)]  | (40, M, 1)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#if defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#if defined(__HAVE_PACKED_NUMERIC__)
#include <metal_packed_numeric>
#endif

#ifndef OCTOLING_INK5_GPU_DEFS_H
#include "octoling/ink5_gpu_defs.h"
#endif
#ifndef OCTOLING_INK5_MATH_METAL
#include "common/ink5_math.metal"
#endif

using namespace metal;
#if defined(__HAVE_TENSOR__)
using namespace mpp::tensor_ops;
#endif

// -----------------------------------------------------------------------------
// MoE Packet Constants & Deterministic Sub-Warp Reduction Helpers
// -----------------------------------------------------------------------------
constant constexpr uint32_t kArena3W13ScaleByteOff = 2304u * 2304u; // 5,308,416 B
constant constexpr uint32_t kArena3W2ScaleByteOff  = 2304u * 1152u; // 2,654,208 B

// 8-lane deterministic butterfly sum (XOR 4, 2, 1) for NVFP4 32x64 packets:
// 8 lanes x 4 bytes (8 nibbles) = 64 K elements = 1 full packet row;
// 4 rows/SIMD-group = 128 B exact M5 Max cacheline per load!
inline float ink5_lane8_sum_f32(float v) {
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// 16-lane deterministic butterfly sum (XOR 8, 4, 2, 1) for 64x64 MXFP8/INT8-g64 packets
inline float ink5_lane16_sum_f32(float v) {
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// Dot 8 unscaled NVFP4 weights (packed in u32) against pre-loaded FP32 activation vec4 pair (x0, x1).
// Caller folds 2^22 (4194304.0f = 16384.0f * 256.0f) when paired with ink5_e4m3_to_float_2m8!
inline float ink5_nvfp4_u32_dot_vec(uint32_t packed4, float4 x0, float4 x1) {
    half4 w0, w1;
    ink5_nvfp4_u32_to_half4x2_unscaled(packed4, w0, w1);
    return dot(float4(w0), x0) + dot(float4(w1), x1);
}

// Vectorized 128-bit float4 TGEM NVFP4 dot (k_off always 8-aligned, x_k 16-B aligned)
inline float ink5_nvfp4_u32_dot_f32(uint32_t packed4, threadgroup const float* x_k, ushort k_off) {
    threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(x_k);
    const ushort idx4 = k_off >> 2;
    return ink5_nvfp4_u32_dot_vec(packed4, x4[idx4], x4[idx4 + 1u]);
}

// Vectorized 64-bit bfloat4 TGEM NVFP4 dot (k_off always 8-aligned, x_bf 8-B aligned)
inline float ink5_nvfp4_u32_dot_bf16(uint32_t packed4, threadgroup const bfloat* x_bf, ushort k_off) {
    threadgroup const bfloat4* x4 = reinterpret_cast<threadgroup const bfloat4*>(x_bf);
    const ushort idx4 = k_off >> 2;
    return ink5_nvfp4_u32_dot_vec(
        packed4, ink5_bf16x4_to_float4(x4[idx4]), ink5_bf16x4_to_float4(x4[idx4 + 1u]));
}

// Compute OCP MXFP8 UE8M0 power-of-2 scale byte matching ref/inkling_ref.py:178-190
// Rounds ceil_pow2(amax / 448.0) up so max(|x|/scale) <= 448.0 (zero E4M3 NaN).
// Strictly clamps exp_ceil <= 254 on all paths (incl. mant==0 and +Inf/NaN) so
// UE8M0 0xFF (OCP MX NaN) can NEVER be emitted!
inline uchar ink5_mxfp8_ue8m0_from_amax(float amax, thread float& out_inv_scale) {
    if (!(amax > 0.0f)) {
        out_inv_scale = 0.0f;
        return 0u;
    }
    if (!isfinite(amax)) {
        out_inv_scale = 0.0f;
        return 254u;
    }
    float s_hp = amax * (1.0f / 448.0f);
    uint32_t bits = as_type<uint32_t>(s_hp);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant =  bits & 0x7FFFFFu;
    uint32_t exp_ceil = min((mant == 0u) ? exp : (exp + 1u), 254u);
    if (exp_ceil == 0u) {
        exp_ceil = 1u;
    }
    float scale = as_type<float>(exp_ceil << 23);
    out_inv_scale = 1.0f / scale;
    return uchar(exp_ceil);
}

// =============================================================================
// 1. B = 1..8 DECODE — PASS C2a: ZERO-INNER-BARRIER STREAMING B=1 + 4-K-BLOCK M=2..8
//    Grid: (144, 1, 1) at M=1 | (160, 1, 1) at M=2..8  |  TG: (128, 1, 1)
//    Shared 9.0 KiB TGEM union -> exact 3 TGs/core (12 warps/core on M5 Max!).
//    - M == 1: stages moe_in[2304] ONCE at entry (1 barrier total, 0 inner barriers!),
//      single pass over all 8 rows in Last4, 4 scalar accumulators in Nvfp4.
//    - M = 2..8: stages 4 K-blocks (256 bfloat/tok) at a time -> 4x fewer inner barriers!
// =============================================================================

union alignas(16) Ink5DecodeC2aTg {
    float  x_m1[INK5_D_MODEL];      // 9,216 B = exact 9.0 KiB (3 TGs/core, 16-B aligned for float4!)
    bfloat x_m2[2 * INK5_D_MODEL];  // 9,216 B = exact 9.0 KiB (2 tokens BF16, 16-B aligned!)
    struct {
        bfloat   x_k[8 * 256]; // 4,096 B (4 K-blocks x 8 tokens, 8B-aligned!)
        uint32_t tok[8];       // 32 B
        uint32_t slot[8];      // 32 B
    } mb;
};
static_assert(sizeof(Ink5DecodeC2aTg) == 9216u, "Ink5DecodeC2aTg must be exact 9.0 KiB (3 TGs/core)");

// 0-ULP IEEE-754 exact M==1 Router Top-8 reduction (overlapped with tg.x_m1 load -> 0 extra barriers!)
// Safe sigmoid(logit) + gate_b[e] was computed strictly inside Safe Library (inkling_router_top8):
//   rl[0..127]   = bi = sigmoid(logit) + gate_b[e]  (NaN -> -INFINITY)
//   rl[128..255] = sc = sigmoid(logit)              (NaN -> 0.0f)
#pragma STDC FP_CONTRACT OFF
inline void ink5_moe_m1_fused_topk(
    constant Ink5VisitArgs& args,
    uint2 tgid,
    ushort sgid,
    ushort lane,
    threadgroup uint32_t* s_topk_ids)
{
    if (sgid != 0u) {
        return;
    }
    device const float* rl = ink5_as_cptr<float>(args.va_router_logits);
    const uint32_t e0 = uint32_t(lane);
    const uint32_t e1 = e0 + 32u;
    const uint32_t e2 = e0 + 64u;
    const uint32_t e3 = e0 + 96u;
    const float bi0 = rl[e0],        bi1 = rl[e1],        bi2 = rl[e2],        bi3 = rl[e3];
    const float sc0 = rl[128u + e0], sc1 = rl[128u + e1], sc2 = rl[128u + e2], sc3 = rl[128u + e3];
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
        if (lane == 0u) {
            s_topk_ids[k] = win_e;
        }

        if (lane == win_lane) {
            if      (win_j == 0u) pk0 = true;
            else if (win_j == 1u) pk1 = true;
            else if (win_j == 2u) pk2 = true;
            else if (win_j == 3u) pk3 = true;
        }
    }

    if (tgid.x == 0u && lane == 0u) {
        float denom = 0.0f;
        for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
            denom = denom + top_raw[k];
        }
        denom = denom + 1e-20f;
        const float inv_d = metal::precise::divide(1.0f, denom);
        device uint32_t* out_ids = ink5_as_ptr<uint32_t>(args.va_router_topk_ids);
        device float*    out_w   = ink5_as_ptr<float>(args.va_router_topk_weights);
        for (uint32_t k = 0u; k < INK5_TOP_K; ++k) {
            out_ids[k] = top_ids[k];
            out_w[k]   = (top_raw[k] * inv_d) * INK5_ROUTE_SCALE;
        }
    }
}
#pragma STDC FP_CONTRACT DEFAULT

inline void moe_decode_c2a_nvfp4_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DecodeC2aTg& tg,
    threadgroup uint32_t*        s_topk_ids)
{
    device const bfloat* moe_in    = ink5_as_cptr<bfloat>(args.va_moe_in);
    device bfloat*       h_ff      = ink5_as_ptr<bfloat>(args.va_moe_h_ff);
    device const uchar*  w13_base  = ink5_as_cptr<uchar>(desc.va_experts_w13);
    device const float*  outer_w13 = ink5_as_cptr<float>(desc.va_experts_w13_outer_scale);

    // 36 row-blocks of 32 rows (= 1152 Gate + 1152 Up), 36 K-blocks of 64 (= 2304)
    const uint32_t N_BLKS  = 36u;
    const ushort row_in_sg = lane >> 3;   // 0..3 (4 rows/SG simultaneously = 128 B CL!)
    const ushort lane8     = lane & 7u;   // 0..7 (8 nibbles = 4 bytes/lane -> 64 K)
    const ushort sc_idx    = lane8 >> 1;  // 0..3 (16-K E4M3 scale block)
    const ushort r0        = sgid * 8u + row_in_sg;
    const ushort r1        = r0 + 4u;

    // --- Fast Path: M == 1 (1 barrier at entry, 0 inner barriers, fused Top-8 argmax!) ---
    if (args.num_tokens == 1u) {
        const bool fused_topk = ((args.flags & INK5_ARGS_FLAG_FUSE_M1_TOPK) != 0u) && (args.va_router_logits != nullptr);
        if (fused_topk) {
            ink5_moe_m1_fused_topk(args, tgid, sgid, lane, s_topk_ids);
        }
        device const bfloat4* x_in4 = reinterpret_cast<device const bfloat4*>(moe_in);
        threadgroup float4*   x_dst4 = reinterpret_cast<threadgroup float4*>(tg.x_m1);
        for (ushort i = tid; i < (INK5_D_MODEL / 4u); i += 128u) {
            x_dst4[i] = ink5_bf16x4_to_float4(x_in4[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const float4* x_m1_4 = reinterpret_cast<threadgroup const float4*>(tg.x_m1);
        device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
        const ushort w_idx0 = r0 * 8u + lane8;
        const ushort w_idx1 = r1 * 8u + lane8;
        const ushort s_idx0 = r0 * 4u + sc_idx;
        const ushort s_idx1 = r1 * 4u + sc_idx;

        // Fast Path: 144 TGs -> fuse (slot0, slot0 + 4) on the exact same n_blk & x_m1_4 slice!
        // Halves x_m1_4 TGEM loads (72 -> 36) and streams 2 distinct experts simultaneously (0.000000 ULP!).
        if (tgs.x == 144u && tgid.x < 144u) {
            const uint32_t slot0 = tgid.x / N_BLKS;
            const uint32_t n_blk = tgid.x - slot0 * N_BLKS;
            const uint32_t slot1 = slot0 + 4u;
            const uint32_t eid0  = fused_topk ? s_topk_ids[slot0] : topk_ids[slot0];
            const uint32_t eid1  = fused_topk ? s_topk_ids[slot1] : topk_ids[slot1];
            const float outer0   = outer_w13[eid0] * 4194304.0f;
            const float outer1   = outer_w13[eid1] * 4194304.0f;
            const uint64_t n_pkt_off = uint64_t(n_blk) * 72u * uint64_t(INK5_NVFP4_PKT_BYTES);
            device const uchar* exp0 = w13_base + uint64_t(eid0) * uint64_t(desc.expert_w13_stride_bytes) + n_pkt_off;
            device const uchar* exp1 = w13_base + uint64_t(eid1) * uint64_t(desc.expert_w13_stride_bytes) + n_pkt_off;

            float acc_g0a = 0.0f, acc_u0a = 0.0f, acc_g1a = 0.0f, acc_u1a = 0.0f;
            float acc_g0b = 0.0f, acc_u0b = 0.0f, acc_g1b = 0.0f, acc_u1b = 0.0f;

            for (ushort kb = 0u; kb < 36u; ++kb) {
                const uint64_t kb_off = uint64_t(kb) * 2u * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* g_pkt0 = exp0 + kb_off;
                device const uchar* u_pkt0 = g_pkt0 + uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* g_pkt1 = exp1 + kb_off;
                device const uchar* u_pkt1 = g_pkt1 + uint64_t(INK5_NVFP4_PKT_BYTES);

                // Upfront dual-expert device loads (8 cacheline streams/warp -> 96 CL/core DRAM MLP!)
                const uint32_t gw0a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx0];
                const uint32_t uw0a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx0];
                const uint32_t gw1a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx1];
                const uint32_t uw1a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx1];
                const uchar    gs0a = g_pkt0[1024u + s_idx0];
                const uchar    us0a = u_pkt0[1024u + s_idx0];
                const uchar    gs1a = g_pkt0[1024u + s_idx1];
                const uchar    us1a = u_pkt0[1024u + s_idx1];

                const uint32_t gw0b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx0];
                const uint32_t uw0b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx0];
                const uint32_t gw1b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx1];
                const uint32_t uw1b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx1];
                const uchar    gs0b = g_pkt1[1024u + s_idx0];
                const uchar    us0b = u_pkt1[1024u + s_idx0];
                const uchar    gs1b = g_pkt1[1024u + s_idx1];
                const uchar    us1b = u_pkt1[1024u + s_idx1];

                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;
                const float4 x0 = x_m1_4[k_vec4];
                const float4 x1 = x_m1_4[k_vec4 + 1u];

                acc_g0a += ink5_nvfp4_u32_dot_vec(gw0a, x0, x1) * ink5_e4m3_to_float_2m8(gs0a);
                acc_u0a += ink5_nvfp4_u32_dot_vec(uw0a, x0, x1) * ink5_e4m3_to_float_2m8(us0a);
                acc_g1a += ink5_nvfp4_u32_dot_vec(gw1a, x0, x1) * ink5_e4m3_to_float_2m8(gs1a);
                acc_u1a += ink5_nvfp4_u32_dot_vec(uw1a, x0, x1) * ink5_e4m3_to_float_2m8(us1a);

                acc_g0b += ink5_nvfp4_u32_dot_vec(gw0b, x0, x1) * ink5_e4m3_to_float_2m8(gs0b);
                acc_u0b += ink5_nvfp4_u32_dot_vec(uw0b, x0, x1) * ink5_e4m3_to_float_2m8(us0b);
                acc_g1b += ink5_nvfp4_u32_dot_vec(gw1b, x0, x1) * ink5_e4m3_to_float_2m8(gs1b);
                acc_u1b += ink5_nvfp4_u32_dot_vec(uw1b, x0, x1) * ink5_e4m3_to_float_2m8(us1b);
            }

            const float g0a = ink5_lane8_sum_f32(acc_g0a) * outer0;
            const float u0a = ink5_lane8_sum_f32(acc_u0a) * outer0;
            const float g1a = ink5_lane8_sum_f32(acc_g1a) * outer0;
            const float u1a = ink5_lane8_sum_f32(acc_u1a) * outer0;
            const float g0b = ink5_lane8_sum_f32(acc_g0b) * outer1;
            const float u0b = ink5_lane8_sum_f32(acc_u0b) * outer1;
            const float g1b = ink5_lane8_sum_f32(acc_g1b) * outer1;
            const float u1b = ink5_lane8_sum_f32(acc_u1b) * outer1;
            if (lane8 == 0u) {
                const uint64_t pair_row0 = uint64_t(slot0) * INK5_D_FF;
                const uint64_t pair_row1 = uint64_t(slot1) * INK5_D_FF;
                const uint32_t col0 = n_blk * 32u + uint32_t(r0);
                const uint32_t col1 = n_blk * 32u + uint32_t(r1);
                h_ff[pair_row0 + col0] = bfloat(ink5_softcapped_swiglu(g0a, u0a));
                h_ff[pair_row0 + col1] = bfloat(ink5_softcapped_swiglu(g1a, u1a));
                h_ff[pair_row1 + col0] = bfloat(ink5_softcapped_swiglu(g0b, u0b));
                h_ff[pair_row1 + col1] = bfloat(ink5_softcapped_swiglu(g1b, u1b));
            }
            return;
        }

        const uint32_t total_tasks = INK5_TOP_K * N_BLKS; // 8 * 36 = 288 (arbitrary-grid fallback)
        for (uint32_t task = tgid.x; task < total_tasks; task += tgs.x) {
            const uint32_t slot  = task / N_BLKS;
            const uint32_t n_blk = task - slot * N_BLKS;
            const uint32_t eid   = fused_topk ? s_topk_ids[slot] : topk_ids[slot];
            const float outer_scaled = outer_w13[eid] * 4194304.0f;
            device const uchar* exp_w13 = w13_base + uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);

            float acc_g0 = 0.0f, acc_u0 = 0.0f;
            float acc_g1 = 0.0f, acc_u1 = 0.0f;
            const uint64_t n_base = uint64_t(n_blk) * 36u;

            for (ushort kb = 0u; kb < 36u; kb += 2u) {
                const uint64_t pair_pkt0 = (n_base + uint64_t(kb)) * 2u;
                device const uchar* g_pkt0 = exp_w13 + (pair_pkt0 + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt0 = exp_w13 + (pair_pkt0 + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* g_pkt1 = exp_w13 + (pair_pkt0 + 2u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt1 = exp_w13 + (pair_pkt0 + 3u) * uint64_t(INK5_NVFP4_PKT_BYTES);

                // Dual-kb upfront device loads -> 2x Little's-Law DRAM MLP (strict kb, kb+1 order -> 0 ULP!)
                const uint32_t gw0a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx0];
                const uint32_t uw0a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx0];
                const uint32_t gw1a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx1];
                const uint32_t uw1a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx1];
                const uchar    gs0a = g_pkt0[1024u + s_idx0];
                const uchar    us0a = u_pkt0[1024u + s_idx0];
                const uchar    gs1a = g_pkt0[1024u + s_idx1];
                const uchar    us1a = u_pkt0[1024u + s_idx1];

                const uint32_t gw0b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx0];
                const uint32_t uw0b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx0];
                const uint32_t gw1b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx1];
                const uint32_t uw1b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx1];
                const uchar    gs0b = g_pkt1[1024u + s_idx0];
                const uchar    us0b = u_pkt1[1024u + s_idx0];
                const uchar    gs1b = g_pkt1[1024u + s_idx1];
                const uchar    us1b = u_pkt1[1024u + s_idx1];

                const ushort k_vec4a = (kb * 64u + lane8 * 8u) >> 2;
                const float4 x0a = x_m1_4[k_vec4a];
                const float4 x1a = x_m1_4[k_vec4a + 1u];
                acc_g0 += ink5_nvfp4_u32_dot_vec(gw0a, x0a, x1a) * ink5_e4m3_to_float_2m8(gs0a);
                acc_u0 += ink5_nvfp4_u32_dot_vec(uw0a, x0a, x1a) * ink5_e4m3_to_float_2m8(us0a);
                acc_g1 += ink5_nvfp4_u32_dot_vec(gw1a, x0a, x1a) * ink5_e4m3_to_float_2m8(gs1a);
                acc_u1 += ink5_nvfp4_u32_dot_vec(uw1a, x0a, x1a) * ink5_e4m3_to_float_2m8(us1a);

                const ushort k_vec4b = k_vec4a + 16u;
                const float4 x0b = x_m1_4[k_vec4b];
                const float4 x1b = x_m1_4[k_vec4b + 1u];
                acc_g0 += ink5_nvfp4_u32_dot_vec(gw0b, x0b, x1b) * ink5_e4m3_to_float_2m8(gs0b);
                acc_u0 += ink5_nvfp4_u32_dot_vec(uw0b, x0b, x1b) * ink5_e4m3_to_float_2m8(us0b);
                acc_g1 += ink5_nvfp4_u32_dot_vec(gw1b, x0b, x1b) * ink5_e4m3_to_float_2m8(gs1b);
                acc_u1 += ink5_nvfp4_u32_dot_vec(uw1b, x0b, x1b) * ink5_e4m3_to_float_2m8(us1b);
            }

            float g0 = ink5_lane8_sum_f32(acc_g0) * outer_scaled;
            float u0 = ink5_lane8_sum_f32(acc_u0) * outer_scaled;
            float g1 = ink5_lane8_sum_f32(acc_g1) * outer_scaled;
            float u1 = ink5_lane8_sum_f32(acc_u1) * outer_scaled;
            if (lane8 == 0u) {
                const uint64_t pair_row = uint64_t(slot) * INK5_D_FF;
                h_ff[pair_row + n_blk * 32u + uint32_t(r0)] = bfloat(ink5_softcapped_swiglu(g0, u0));
                h_ff[pair_row + n_blk * 32u + uint32_t(r1)] = bfloat(ink5_softcapped_swiglu(g1, u1));
            }
        }
        return;
    }

    // --- Batched M = 2..8 Path: Indirect 2D {num_active, 36, 1} 1-Task/TG + Zero-Inner-Barrier total_m == 1, 2! ---
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    const uint32_t num_active = plan->num_active_experts;
    if (num_active == 0u) {
        return;
    }

    device const uint32_t* counts  = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* offsets = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
    device const uint32_t* slots   = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
    device const uint32_t* eids    = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);

    const bool     is_2d       = (tgs.y > 1u);
    const uint32_t total_tasks = num_active * N_BLKS;
    const uint32_t task_begin  = is_2d ? (tgid.x * N_BLKS + tgid.y) : tgid.x;
    const uint32_t task_end    = is_2d
        ? ((tgid.x < num_active && tgid.y < N_BLKS) ? (task_begin + 1u) : task_begin)
        : total_tasks;
    const uint32_t task_step   = is_2d ? 1u : tgs.x;

    for (uint32_t task = task_begin; task < task_end; task += task_step) {
        const uint32_t e_idx = is_2d ? tgid.x : (task / N_BLKS);
        const uint32_t n_blk = is_2d ? tgid.y : (task - e_idx * N_BLKS);
        const uint32_t eid   = eids[e_idx];
        const uint32_t total_m = counts[eid];
        const uint32_t off0  = offsets[eid];
        const float outer_scaled = outer_w13[eid] * 4194304.0f;
        device const uchar* exp_w13 = w13_base + uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);
        const uint64_t n_base = uint64_t(n_blk) * 36u;
        const uint32_t out_c0 = n_blk * 32u + uint32_t(r0);
        const uint32_t out_c1 = n_blk * 32u + uint32_t(r1);

        // Fast Path 1: total_m == 1 (~80% of experts at M=2..6) -> 1 barrier total, 0 inner barriers!
        if (total_m == 1u) {
            const uint32_t packed0 = slots[off0];
            const uint32_t tok0    = packed0 >> 3;
            const uint32_t slot0   = packed0 & 7u;
            device const bfloat4* x_in4  = reinterpret_cast<device const bfloat4*>(
                moe_in + uint64_t(tok0) * INK5_D_MODEL);
            threadgroup float4*   x_dst4 = reinterpret_cast<threadgroup float4*>(tg.x_m1);
            for (ushort i = tid; i < (INK5_D_MODEL / 4u); i += 128u) {
                x_dst4[i] = ink5_bf16x4_to_float4(x_in4[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float4* x_m1_4 = reinterpret_cast<threadgroup const float4*>(tg.x_m1);
            float acc_g0 = 0.0f, acc_u0 = 0.0f;
            float acc_g1 = 0.0f, acc_u1 = 0.0f;
            const ushort w_idx0 = r0 * 8u + lane8;
            const ushort w_idx1 = r1 * 8u + lane8;
            const ushort s_idx0 = r0 * 4u + sc_idx;
            const ushort s_idx1 = r1 * 4u + sc_idx;
            for (ushort kb = 0u; kb < 36u; kb += 2u) {
                const uint64_t pair_pkt0 = (n_base + uint64_t(kb)) * 2u;
                device const uchar* g_pkt0 = exp_w13 + (pair_pkt0 + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt0 = exp_w13 + (pair_pkt0 + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* g_pkt1 = exp_w13 + (pair_pkt0 + 2u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt1 = exp_w13 + (pair_pkt0 + 3u) * uint64_t(INK5_NVFP4_PKT_BYTES);

                // Dual-kb upfront device loads -> 2x Little's-Law DRAM MLP (strict kb, kb+1 order -> 0 ULP!)
                const uint32_t gw0a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx0];
                const uint32_t uw0a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx0];
                const uint32_t gw1a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx1];
                const uint32_t uw1a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx1];
                const uchar    gs0a = g_pkt0[1024u + s_idx0];
                const uchar    us0a = u_pkt0[1024u + s_idx0];
                const uchar    gs1a = g_pkt0[1024u + s_idx1];
                const uchar    us1a = u_pkt0[1024u + s_idx1];

                const uint32_t gw0b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx0];
                const uint32_t uw0b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx0];
                const uint32_t gw1b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx1];
                const uint32_t uw1b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx1];
                const uchar    gs0b = g_pkt1[1024u + s_idx0];
                const uchar    us0b = u_pkt1[1024u + s_idx0];
                const uchar    gs1b = g_pkt1[1024u + s_idx1];
                const uchar    us1b = u_pkt1[1024u + s_idx1];

                const ushort k_vec4a = (kb * 64u + lane8 * 8u) >> 2;
                const float4 x0a = x_m1_4[k_vec4a];
                const float4 x1a = x_m1_4[k_vec4a + 1u];
                acc_g0 += ink5_nvfp4_u32_dot_vec(gw0a, x0a, x1a) * ink5_e4m3_to_float_2m8(gs0a);
                acc_u0 += ink5_nvfp4_u32_dot_vec(uw0a, x0a, x1a) * ink5_e4m3_to_float_2m8(us0a);
                acc_g1 += ink5_nvfp4_u32_dot_vec(gw1a, x0a, x1a) * ink5_e4m3_to_float_2m8(gs1a);
                acc_u1 += ink5_nvfp4_u32_dot_vec(uw1a, x0a, x1a) * ink5_e4m3_to_float_2m8(us1a);

                const ushort k_vec4b = k_vec4a + 16u;
                const float4 x0b = x_m1_4[k_vec4b];
                const float4 x1b = x_m1_4[k_vec4b + 1u];
                acc_g0 += ink5_nvfp4_u32_dot_vec(gw0b, x0b, x1b) * ink5_e4m3_to_float_2m8(gs0b);
                acc_u0 += ink5_nvfp4_u32_dot_vec(uw0b, x0b, x1b) * ink5_e4m3_to_float_2m8(us0b);
                acc_g1 += ink5_nvfp4_u32_dot_vec(gw1b, x0b, x1b) * ink5_e4m3_to_float_2m8(gs1b);
                acc_u1 += ink5_nvfp4_u32_dot_vec(uw1b, x0b, x1b) * ink5_e4m3_to_float_2m8(us1b);
            }

            float g0 = ink5_lane8_sum_f32(acc_g0) * outer_scaled;
            float u0 = ink5_lane8_sum_f32(acc_u0) * outer_scaled;
            float g1 = ink5_lane8_sum_f32(acc_g1) * outer_scaled;
            float u1 = ink5_lane8_sum_f32(acc_u1) * outer_scaled;
            if (lane8 == 0u) {
                const uint64_t pair_row = (uint64_t(tok0) * INK5_TOP_K + uint64_t(slot0)) * INK5_D_FF;
                h_ff[pair_row + out_c0] = bfloat(ink5_softcapped_swiglu(g0, u0));
                h_ff[pair_row + out_c1] = bfloat(ink5_softcapped_swiglu(g1, u1));
            }
            if (is_2d) return;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Fast Path 2: total_m == 2 (~18% of experts at M=2..6) -> 1 barrier total, 0 inner barriers, 1x weight read!
        if (total_m == 2u) {
            const uint32_t packed0 = slots[off0 + 0u];
            const uint32_t packed1 = slots[off0 + 1u];
            const uint32_t tok0    = packed0 >> 3;
            const uint32_t slot0   = packed0 & 7u;
            const uint32_t tok1    = packed1 >> 3;
            const uint32_t slot1   = packed1 & 7u;

            device const bfloat4* x0_in4 = reinterpret_cast<device const bfloat4*>(
                moe_in + uint64_t(tok0) * INK5_D_MODEL);
            device const bfloat4* x1_in4 = reinterpret_cast<device const bfloat4*>(
                moe_in + uint64_t(tok1) * INK5_D_MODEL);
            threadgroup bfloat4* x_dst4 = reinterpret_cast<threadgroup bfloat4*>(tg.x_m2);
            for (ushort i = tid; i < (2u * INK5_D_MODEL / 4u); i += 128u) {
                x_dst4[i] = (i < (INK5_D_MODEL / 4u)) ? x0_in4[i] : x1_in4[i - (INK5_D_MODEL / 4u)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc_g0_0 = 0.0f, acc_u0_0 = 0.0f, acc_g1_0 = 0.0f, acc_u1_0 = 0.0f;
            float acc_g0_1 = 0.0f, acc_u0_1 = 0.0f, acc_g1_1 = 0.0f, acc_u1_1 = 0.0f;
            threadgroup const bfloat4* x0_4 = reinterpret_cast<threadgroup const bfloat4*>(tg.x_m2);
            threadgroup const bfloat4* x1_4 = reinterpret_cast<threadgroup const bfloat4*>(tg.x_m2 + INK5_D_MODEL);
            const ushort w_idx0 = r0 * 8u + lane8;
            const ushort w_idx1 = r1 * 8u + lane8;
            const ushort s_idx0 = r0 * 4u + sc_idx;
            const ushort s_idx1 = r1 * 4u + sc_idx;

            for (ushort kb = 0u; kb < 36u; kb += 2u) {
                const uint64_t pair_pkt0 = (n_base + uint64_t(kb)) * 2u;
                device const uchar* g_pkt0 = exp_w13 + (pair_pkt0 + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt0 = exp_w13 + (pair_pkt0 + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* g_pkt1 = exp_w13 + (pair_pkt0 + 2u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt1 = exp_w13 + (pair_pkt0 + 3u) * uint64_t(INK5_NVFP4_PKT_BYTES);

                // Dual-kb upfront device loads -> 2x Little's-Law DRAM MLP (strict kb, kb+1 order -> 0 ULP!)
                const uint32_t gw0a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx0];
                const uint32_t uw0a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx0];
                const uint32_t gw1a = reinterpret_cast<device const uint32_t*>(g_pkt0)[w_idx1];
                const uint32_t uw1a = reinterpret_cast<device const uint32_t*>(u_pkt0)[w_idx1];
                const uchar    gs0a = g_pkt0[1024u + s_idx0];
                const uchar    us0a = u_pkt0[1024u + s_idx0];
                const uchar    gs1a = g_pkt0[1024u + s_idx1];
                const uchar    us1a = u_pkt0[1024u + s_idx1];

                const uint32_t gw0b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx0];
                const uint32_t uw0b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx0];
                const uint32_t gw1b = reinterpret_cast<device const uint32_t*>(g_pkt1)[w_idx1];
                const uint32_t uw1b = reinterpret_cast<device const uint32_t*>(u_pkt1)[w_idx1];
                const uchar    gs0b = g_pkt1[1024u + s_idx0];
                const uchar    us0b = u_pkt1[1024u + s_idx0];
                const uchar    gs1b = g_pkt1[1024u + s_idx1];
                const uchar    us1b = u_pkt1[1024u + s_idx1];

                const ushort k_vec4a = (kb * 64u + lane8 * 8u) >> 2;
                const float  fgs0a   = ink5_e4m3_to_float_2m8(gs0a);
                const float  fus0a   = ink5_e4m3_to_float_2m8(us0a);
                const float  fgs1a   = ink5_e4m3_to_float_2m8(gs1a);
                const float  fus1a   = ink5_e4m3_to_float_2m8(us1a);

                const float4 x0_0a = ink5_bf16x4_to_float4(x0_4[k_vec4a]);
                const float4 x0_1a = ink5_bf16x4_to_float4(x0_4[k_vec4a + 1u]);
                acc_g0_0 += ink5_nvfp4_u32_dot_vec(gw0a, x0_0a, x0_1a) * fgs0a;
                acc_u0_0 += ink5_nvfp4_u32_dot_vec(uw0a, x0_0a, x0_1a) * fus0a;
                acc_g1_0 += ink5_nvfp4_u32_dot_vec(gw1a, x0_0a, x0_1a) * fgs1a;
                acc_u1_0 += ink5_nvfp4_u32_dot_vec(uw1a, x0_0a, x0_1a) * fus1a;

                const float4 x1_0a = ink5_bf16x4_to_float4(x1_4[k_vec4a]);
                const float4 x1_1a = ink5_bf16x4_to_float4(x1_4[k_vec4a + 1u]);
                acc_g0_1 += ink5_nvfp4_u32_dot_vec(gw0a, x1_0a, x1_1a) * fgs0a;
                acc_u0_1 += ink5_nvfp4_u32_dot_vec(uw0a, x1_0a, x1_1a) * fus0a;
                acc_g1_1 += ink5_nvfp4_u32_dot_vec(gw1a, x1_0a, x1_1a) * fgs1a;
                acc_u1_1 += ink5_nvfp4_u32_dot_vec(uw1a, x1_0a, x1_1a) * fus1a;

                const ushort k_vec4b = k_vec4a + 16u;
                const float  fgs0b   = ink5_e4m3_to_float_2m8(gs0b);
                const float  fus0b   = ink5_e4m3_to_float_2m8(us0b);
                const float  fgs1b   = ink5_e4m3_to_float_2m8(gs1b);
                const float  fus1b   = ink5_e4m3_to_float_2m8(us1b);

                const float4 x0_0b = ink5_bf16x4_to_float4(x0_4[k_vec4b]);
                const float4 x0_1b = ink5_bf16x4_to_float4(x0_4[k_vec4b + 1u]);
                acc_g0_0 += ink5_nvfp4_u32_dot_vec(gw0b, x0_0b, x0_1b) * fgs0b;
                acc_u0_0 += ink5_nvfp4_u32_dot_vec(uw0b, x0_0b, x0_1b) * fus0b;
                acc_g1_0 += ink5_nvfp4_u32_dot_vec(gw1b, x0_0b, x0_1b) * fgs1b;
                acc_u1_0 += ink5_nvfp4_u32_dot_vec(uw1b, x0_0b, x0_1b) * fus1b;

                const float4 x1_0b = ink5_bf16x4_to_float4(x1_4[k_vec4b]);
                const float4 x1_1b = ink5_bf16x4_to_float4(x1_4[k_vec4b + 1u]);
                acc_g0_1 += ink5_nvfp4_u32_dot_vec(gw0b, x1_0b, x1_1b) * fgs0b;
                acc_u0_1 += ink5_nvfp4_u32_dot_vec(uw0b, x1_0b, x1_1b) * fus0b;
                acc_g1_1 += ink5_nvfp4_u32_dot_vec(gw1b, x1_0b, x1_1b) * fgs1b;
                acc_u1_1 += ink5_nvfp4_u32_dot_vec(uw1b, x1_0b, x1_1b) * fus1b;
            }

            float g0_0 = ink5_lane8_sum_f32(acc_g0_0) * outer_scaled;
            float u0_0 = ink5_lane8_sum_f32(acc_u0_0) * outer_scaled;
            float g1_0 = ink5_lane8_sum_f32(acc_g1_0) * outer_scaled;
            float u1_0 = ink5_lane8_sum_f32(acc_u1_0) * outer_scaled;
            float g0_1 = ink5_lane8_sum_f32(acc_g0_1) * outer_scaled;
            float u0_1 = ink5_lane8_sum_f32(acc_u0_1) * outer_scaled;
            float g1_1 = ink5_lane8_sum_f32(acc_g1_1) * outer_scaled;
            float u1_1 = ink5_lane8_sum_f32(acc_u1_1) * outer_scaled;
            if (lane8 == 0u) {
                const uint64_t pair_row0 = (uint64_t(tok0) * INK5_TOP_K + uint64_t(slot0)) * INK5_D_FF;
                const uint64_t pair_row1 = (uint64_t(tok1) * INK5_TOP_K + uint64_t(slot1)) * INK5_D_FF;
                h_ff[pair_row0 + out_c0] = bfloat(ink5_softcapped_swiglu(g0_0, u0_0));
                h_ff[pair_row0 + out_c1] = bfloat(ink5_softcapped_swiglu(g1_0, u1_0));
                h_ff[pair_row1 + out_c0] = bfloat(ink5_softcapped_swiglu(g0_1, u0_1));
                h_ff[pair_row1 + out_c1] = bfloat(ink5_softcapped_swiglu(g1_1, u1_1));
            }
            if (is_2d) return;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // General Path: total_m >= 3 (<3% of experts at M=2..6) -> 4-K-block staging
        for (uint32_t m_base = 0u; m_base < total_m; m_base += 8u) {
            const ushort m_cnt = ushort(min(8u, total_m - m_base));
            if (tid < m_cnt) {
                const uint32_t packed = slots[off0 + m_base + uint32_t(tid)];
                tg.mb.tok[tid]  = packed >> 3;
                tg.mb.slot[tid] = packed & 7u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc_g0[8], acc_u0[8], acc_g1[8], acc_u1[8];
            #pragma unroll
            for (ushort t = 0u; t < 8u; ++t) {
                acc_g0[t] = 0.0f; acc_u0[t] = 0.0f;
                acc_g1[t] = 0.0f; acc_u1[t] = 0.0f;
            }

            const ushort total_v4 = m_cnt * 64u; // m_cnt * 256 bfloat / 4
            for (ushort kb_base = 0u; kb_base < 36u; kb_base += 4u) {
                const uint32_t k0_base = uint32_t(kb_base) * 64u;
                for (ushort idx = tid; idx < total_v4; idx += 128u) {
                    const ushort t   = idx >> 6;
                    const ushort lk4 = (idx & 63u) << 2;
                    *reinterpret_cast<threadgroup bfloat4*>(tg.mb.x_k + t * 256u + lk4) =
                        *reinterpret_cast<device const bfloat4*>(
                            moe_in + uint64_t(tg.mb.tok[t]) * INK5_D_MODEL + k0_base + uint32_t(lk4));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (ushort sub_kb = 0u; sub_kb < 4u; ++sub_kb) {
                    const ushort kb = kb_base + sub_kb;
                    const uint64_t pair_pkt = (n_base + uint64_t(kb)) * 2u;
                    device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                    device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);

                    device const uint32_t* gw = reinterpret_cast<device const uint32_t*>(g_pkt);
                    device const uchar*    gs = g_pkt + 1024u;
                    device const uint32_t* uw = reinterpret_cast<device const uint32_t*>(u_pkt);
                    device const uchar*    us = u_pkt + 1024u;

                    const uint32_t gw0 = gw[r0 * 8u + lane8];
                    const uint32_t uw0 = uw[r0 * 8u + lane8];
                    const float    gs0 = ink5_e4m3_to_float_2m8(gs[r0 * 4u + sc_idx]);
                    const float    us0 = ink5_e4m3_to_float_2m8(us[r0 * 4u + sc_idx]);

                    const uint32_t gw1 = gw[r1 * 8u + lane8];
                    const uint32_t uw1 = uw[r1 * 8u + lane8];
                    const float    gs1 = ink5_e4m3_to_float_2m8(gs[r1 * 4u + sc_idx]);
                    const float    us1 = ink5_e4m3_to_float_2m8(us[r1 * 4u + sc_idx]);

                    const ushort k_vec4 = (sub_kb * 64u + lane8 * 8u) >> 2;
                    for (ushort t = 0u; t < m_cnt; ++t) {
                        threadgroup const bfloat4* xt4 = reinterpret_cast<threadgroup const bfloat4*>(tg.mb.x_k + t * 256u);
                        const float4 xa = ink5_bf16x4_to_float4(xt4[k_vec4]);
                        const float4 xb = ink5_bf16x4_to_float4(xt4[k_vec4 + 1u]);
                        acc_g0[t] += ink5_nvfp4_u32_dot_vec(gw0, xa, xb) * gs0;
                        acc_u0[t] += ink5_nvfp4_u32_dot_vec(uw0, xa, xb) * us0;
                        acc_g1[t] += ink5_nvfp4_u32_dot_vec(gw1, xa, xb) * gs1;
                        acc_u1[t] += ink5_nvfp4_u32_dot_vec(uw1, xa, xb) * us1;
                    }
                }
                if (kb_base + 4u < 36u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            for (ushort t = 0u; t < m_cnt; ++t) {
                float g0 = ink5_lane8_sum_f32(acc_g0[t]) * outer_scaled;
                float u0 = ink5_lane8_sum_f32(acc_u0[t]) * outer_scaled;
                float g1 = ink5_lane8_sum_f32(acc_g1[t]) * outer_scaled;
                float u1 = ink5_lane8_sum_f32(acc_u1[t]) * outer_scaled;
                if (lane8 == 0u) {
                    const uint64_t pair_row = (uint64_t(tg.mb.tok[t]) * INK5_TOP_K + uint64_t(tg.mb.slot[t])) * INK5_D_FF;
                    h_ff[pair_row + out_c0] = bfloat(ink5_softcapped_swiglu(g0, u0));
                    h_ff[pair_row + out_c1] = bfloat(ink5_softcapped_swiglu(g1, u1));
                }
            }
            if (!is_2d || (m_base + 8u < total_m)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void inkling_moe_decode_c2a_nvfp4(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2aTg tg;           // 9,216 B + 32 B = 9,248 B <= 10,922 B (3 TGs/core!)
    threadgroup uint32_t s_topk_ids[INK5_TOP_K];
    moe_decode_c2a_nvfp4_impl(desc, args, tgid, tgs, tid, sgid, lane, tg, s_topk_ids);
}

kernel void moe_decode_c2a_gate_up_nvfp4(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2aTg tg;
    threadgroup uint32_t s_topk_ids[INK5_TOP_K];
    moe_decode_c2a_nvfp4_impl(desc, args, tgid, tgs, tid, sgid, lane, tg, s_topk_ids);
}

// Unified template for 64x64 8-bit packets (IS_MXFP8=true -> E4M3 + UE8M0 [1,32];
// IS_MXFP8=false -> INT8 + FP16 [1,64])
template <bool IS_MXFP8>
inline void moe_decode_c2a_8bit_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DecodeC2aTg& tg,
    threadgroup uint32_t*        s_topk_ids)
{
    device const bfloat* moe_in   = ink5_as_cptr<bfloat>(args.va_moe_in);
    device bfloat*       h_ff     = ink5_as_ptr<bfloat>(args.va_moe_h_ff);
    device const uchar*  w13_base = ink5_as_cptr<uchar>(desc.va_experts_w13);

    // 18 row-blocks of 64 rows (= 1152), 36 K-blocks of 64 (= 2304)
    const uint32_t N_BLKS = 18u;
    const ushort sub    = lane >> 4;   // 0 or 1
    const ushort lane16 = lane & 15u;  // 0..15 (4 K-elements/lane -> 64 K)
    const ushort ue_idx = lane16 >> 3; // 0 (k=0..31) or 1 (k=32..63)

    // --- Fast Path: M == 1 (1 barrier at entry, 0 inner barriers, fused Top-8 argmax!) ---
    if (args.num_tokens == 1u) {
        const bool fused_topk = ((args.flags & INK5_ARGS_FLAG_FUSE_M1_TOPK) != 0u) && (args.va_router_logits != nullptr);
        if (fused_topk) {
            ink5_moe_m1_fused_topk(args, tgid, sgid, lane, s_topk_ids);
        }
        device const bfloat4* x_in4 = reinterpret_cast<device const bfloat4*>(moe_in);
        for (ushort i = tid; i < (INK5_D_MODEL / 4u); i += 128u) {
            const float4 v = ink5_bf16x4_to_float4(x_in4[i]);
            const ushort b = i << 2;
            tg.x_m1[b + 0u] = v.x;
            tg.x_m1[b + 1u] = v.y;
            tg.x_m1[b + 2u] = v.z;
            tg.x_m1[b + 3u] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
        const uint32_t total_tasks = INK5_TOP_K * N_BLKS; // 8 * 18 = 144 (exact 1 task/TG @ 144 TGs!)
        for (uint32_t task = tgid.x; task < total_tasks; task += tgs.x) {
            const uint32_t slot  = task / N_BLKS;
            const uint32_t n_blk = task - slot * N_BLKS;
            const uint32_t eid   = fused_topk ? s_topk_ids[slot] : topk_ids[slot];
            device const uchar* exp_w13 = w13_base + uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);

            float acc_g[8], acc_u[8];
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                acc_g[j] = 0.0f;
                acc_u[j] = 0.0f;
            }

            const uint64_t n_base = uint64_t(n_blk) * 36u;
            for (ushort kb = 0u; kb < 36u; ++kb) {
                const uint64_t pair_pkt = (n_base + uint64_t(kb)) * 2u;
                device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                const ushort x_off = kb * 64u + lane16 * 4u;
                const float4 xv = *reinterpret_cast<threadgroup const float4*>(tg.x_m1 + x_off);

                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    float4 gw_f, uw_f;
                    if constexpr (IS_MXFP8) {
                        uchar4 g4 = reinterpret_cast<device const uchar4*>(g_pkt)[lr * 16u + lane16];
                        uchar4 u4 = reinterpret_cast<device const uchar4*>(u_pkt)[lr * 16u + lane16];
                        float gs = ue8m0_to_float(g_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        float us = ue8m0_to_float(u_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        gw_f = ink5_e4m3x4_to_float4_2m8(g4) * gs;
                        uw_f = ink5_e4m3x4_to_float4_2m8(u4) * us;
                    } else {
                        char4 g4 = reinterpret_cast<device const char4*>(g_pkt)[lr * 16u + lane16];
                        char4 u4 = reinterpret_cast<device const char4*>(u_pkt)[lr * 16u + lane16];
                        float gs = float(reinterpret_cast<device const half*>(g_pkt + 4096u)[lr]);
                        float us = float(reinterpret_cast<device const half*>(u_pkt + 4096u)[lr]);
                        gw_f = float4(float(g4.x), float(g4.y), float(g4.z), float(g4.w)) * gs;
                        uw_f = float4(float(u4.x), float(u4.y), float(u4.z), float(u4.w)) * us;
                    }
                    acc_g[j] += dot(xv, gw_f);
                    acc_u[j] += dot(xv, uw_f);
                }
            }

            const uint64_t pair_row = uint64_t(slot) * INK5_D_FF;
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                float g = ink5_lane16_sum_f32(acc_g[j]);
                float u = ink5_lane16_sum_f32(acc_u[j]);
                if (lane16 == 0u) {
                    const uint32_t out_c = n_blk * 64u + uint32_t(sgid * 16u + j * 2u + sub);
                    h_ff[pair_row + out_c] = bfloat(ink5_softcapped_swiglu(g, u));
                }
            }
        }
        return;
    }

    // --- Batched M = 2..8 Path: Indirect 2D {num_active, 18, 1} 1-Task/TG + Zero-Inner-Barrier total_m == 1, 2! ---
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    const uint32_t num_active = plan->num_active_experts;
    if (num_active == 0u) {
        return;
    }

    device const uint32_t* counts   = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* offsets  = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
    device const uint32_t* slots    = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
    device const uint32_t* eids     = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);

    const bool     is_2d       = (tgs.y > 1u);
    const uint32_t total_tasks = num_active * N_BLKS;
    const uint32_t task_begin  = is_2d ? (tgid.x * N_BLKS + tgid.y) : tgid.x;
    const uint32_t task_end    = is_2d
        ? ((tgid.x < num_active && tgid.y < N_BLKS) ? (task_begin + 1u) : task_begin)
        : total_tasks;
    const uint32_t task_step   = is_2d ? 1u : tgs.x;

    for (uint32_t task = task_begin; task < task_end; task += task_step) {
        const uint32_t e_idx = is_2d ? tgid.x : (task / N_BLKS);
        const uint32_t n_blk = is_2d ? tgid.y : (task - e_idx * N_BLKS);
        const uint32_t eid   = eids[e_idx];
        const uint32_t total_m = counts[eid];
        const uint32_t off0  = offsets[eid];
        device const uchar* exp_w13 = w13_base + uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);
        const uint64_t n_base = uint64_t(n_blk) * 36u;

        // Fast Path 1: total_m == 1 -> 1 barrier total, 0 inner barriers, single 8-row pass!
        if (total_m == 1u) {
            const uint32_t packed0 = slots[off0];
            const uint32_t tok0    = packed0 >> 3;
            const uint32_t slot0   = packed0 & 7u;
            device const bfloat4* x_in4 = reinterpret_cast<device const bfloat4*>(
                moe_in + uint64_t(tok0) * INK5_D_MODEL);
            for (ushort i = tid; i < (INK5_D_MODEL / 4u); i += 128u) {
                const float4 v = ink5_bf16x4_to_float4(x_in4[i]);
                const ushort b = i << 2;
                tg.x_m1[b + 0u] = v.x;
                tg.x_m1[b + 1u] = v.y;
                tg.x_m1[b + 2u] = v.z;
                tg.x_m1[b + 3u] = v.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc_g[8], acc_u[8];
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                acc_g[j] = 0.0f;
                acc_u[j] = 0.0f;
            }

            for (ushort kb = 0u; kb < 36u; ++kb) {
                const uint64_t pair_pkt = (n_base + uint64_t(kb)) * 2u;
                device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                const ushort x_off = kb * 64u + lane16 * 4u;
                const float4 xv = *reinterpret_cast<threadgroup const float4*>(tg.x_m1 + x_off);

                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    float4 gw_f, uw_f;
                    if constexpr (IS_MXFP8) {
                        uchar4 g4 = reinterpret_cast<device const uchar4*>(g_pkt)[lr * 16u + lane16];
                        uchar4 u4 = reinterpret_cast<device const uchar4*>(u_pkt)[lr * 16u + lane16];
                        float gs = ue8m0_to_float(g_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        float us = ue8m0_to_float(u_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        gw_f = ink5_e4m3x4_to_float4_2m8(g4) * gs;
                        uw_f = ink5_e4m3x4_to_float4_2m8(u4) * us;
                    } else {
                        char4 g4 = reinterpret_cast<device const char4*>(g_pkt)[lr * 16u + lane16];
                        char4 u4 = reinterpret_cast<device const char4*>(u_pkt)[lr * 16u + lane16];
                        float gs = float(reinterpret_cast<device const half*>(g_pkt + 4096u)[lr]);
                        float us = float(reinterpret_cast<device const half*>(u_pkt + 4096u)[lr]);
                        gw_f = float4(float(g4.x), float(g4.y), float(g4.z), float(g4.w)) * gs;
                        uw_f = float4(float(u4.x), float(u4.y), float(u4.z), float(u4.w)) * us;
                    }
                    acc_g[j] += dot(xv, gw_f);
                    acc_u[j] += dot(xv, uw_f);
                }
            }

            const uint64_t pair_row = (uint64_t(tok0) * INK5_TOP_K + uint64_t(slot0)) * INK5_D_FF;
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                float g = ink5_lane16_sum_f32(acc_g[j]);
                float u = ink5_lane16_sum_f32(acc_u[j]);
                if (lane16 == 0u) {
                    const uint32_t out_c = n_blk * 64u + uint32_t(sgid * 16u + j * 2u + sub);
                    h_ff[pair_row + out_c] = bfloat(ink5_softcapped_swiglu(g, u));
                }
            }
            if (is_2d) return;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Fast Path 2: total_m == 2 -> 1 barrier total, 0 inner barriers, single 8-row pass reading weights ONCE!
        if (total_m == 2u) {
            const uint32_t packed0 = slots[off0 + 0u];
            const uint32_t packed1 = slots[off0 + 1u];
            const uint32_t tok0    = packed0 >> 3;
            const uint32_t slot0   = packed0 & 7u;
            const uint32_t tok1    = packed1 >> 3;
            const uint32_t slot1   = packed1 & 7u;

            device const bfloat4* x0_in4 = reinterpret_cast<device const bfloat4*>(
                moe_in + uint64_t(tok0) * INK5_D_MODEL);
            device const bfloat4* x1_in4 = reinterpret_cast<device const bfloat4*>(
                moe_in + uint64_t(tok1) * INK5_D_MODEL);
            threadgroup bfloat4* x_dst4 = reinterpret_cast<threadgroup bfloat4*>(tg.x_m2);
            for (ushort i = tid; i < (2u * INK5_D_MODEL / 4u); i += 128u) {
                x_dst4[i] = (i < (INK5_D_MODEL / 4u)) ? x0_in4[i] : x1_in4[i - (INK5_D_MODEL / 4u)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc_g0[8], acc_u0[8], acc_g1[8], acc_u1[8];
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                acc_g0[j] = 0.0f; acc_u0[j] = 0.0f;
                acc_g1[j] = 0.0f; acc_u1[j] = 0.0f;
            }

            for (ushort kb = 0u; kb < 36u; ++kb) {
                const uint64_t pair_pkt = (n_base + uint64_t(kb)) * 2u;
                device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                const ushort x_off = kb * 64u + lane16 * 4u;
                const float4 xv0 = ink5_bf16x4_to_float4(
                    *reinterpret_cast<threadgroup const bfloat4*>(tg.x_m2 + x_off));
                const float4 xv1 = ink5_bf16x4_to_float4(
                    *reinterpret_cast<threadgroup const bfloat4*>(tg.x_m2 + INK5_D_MODEL + x_off));

                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    float4 gw_f, uw_f;
                    if constexpr (IS_MXFP8) {
                        uchar4 g4 = reinterpret_cast<device const uchar4*>(g_pkt)[lr * 16u + lane16];
                        uchar4 u4 = reinterpret_cast<device const uchar4*>(u_pkt)[lr * 16u + lane16];
                        float gs = ue8m0_to_float(g_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        float us = ue8m0_to_float(u_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        gw_f = ink5_e4m3x4_to_float4_2m8(g4) * gs;
                        uw_f = ink5_e4m3x4_to_float4_2m8(u4) * us;
                    } else {
                        char4 g4 = reinterpret_cast<device const char4*>(g_pkt)[lr * 16u + lane16];
                        char4 u4 = reinterpret_cast<device const char4*>(u_pkt)[lr * 16u + lane16];
                        float gs = float(reinterpret_cast<device const half*>(g_pkt + 4096u)[lr]);
                        float us = float(reinterpret_cast<device const half*>(u_pkt + 4096u)[lr]);
                        gw_f = float4(float(g4.x), float(g4.y), float(g4.z), float(g4.w)) * gs;
                        uw_f = float4(float(u4.x), float(u4.y), float(u4.z), float(u4.w)) * us;
                    }
                    acc_g0[j] += dot(xv0, gw_f);
                    acc_u0[j] += dot(xv0, uw_f);
                    acc_g1[j] += dot(xv1, gw_f);
                    acc_u1[j] += dot(xv1, uw_f);
                }
            }

            const uint64_t pair_row0 = (uint64_t(tok0) * INK5_TOP_K + uint64_t(slot0)) * INK5_D_FF;
            const uint64_t pair_row1 = (uint64_t(tok1) * INK5_TOP_K + uint64_t(slot1)) * INK5_D_FF;
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                float g0 = ink5_lane16_sum_f32(acc_g0[j]);
                float u0 = ink5_lane16_sum_f32(acc_u0[j]);
                float g1 = ink5_lane16_sum_f32(acc_g1[j]);
                float u1 = ink5_lane16_sum_f32(acc_u1[j]);
                if (lane16 == 0u) {
                    const uint32_t out_c = n_blk * 64u + uint32_t(sgid * 16u + j * 2u + sub);
                    h_ff[pair_row0 + out_c] = bfloat(ink5_softcapped_swiglu(g0, u0));
                    h_ff[pair_row1 + out_c] = bfloat(ink5_softcapped_swiglu(g1, u1));
                }
            }
            if (is_2d) return;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // General Path: total_m >= 3 -> 4-K-block staging
        for (uint32_t m_base = 0u; m_base < total_m; m_base += 8u) {
            const ushort m_cnt = ushort(min(8u, total_m - m_base));
            if (tid < m_cnt) {
                const uint32_t packed = slots[off0 + m_base + uint32_t(tid)];
                tg.mb.tok[tid]  = packed >> 3;
                tg.mb.slot[tid] = packed & 7u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ushort total_v4 = m_cnt * 64u;
            for (ushort rb = 0u; rb < 8u; rb += 4u) {
                float acc_g[4][8];
                float acc_u[4][8];
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (ushort t = 0u; t < 8u; ++t) {
                        acc_g[j][t] = 0.0f;
                        acc_u[j][t] = 0.0f;
                    }
                }

                for (ushort kb_base = 0u; kb_base < 36u; kb_base += 4u) {
                    const uint32_t k0_base = uint32_t(kb_base) * 64u;
                    for (ushort idx = tid; idx < total_v4; idx += 128u) {
                        const ushort t   = idx >> 6;
                        const ushort lk4 = (idx & 63u) << 2;
                        *reinterpret_cast<threadgroup bfloat4*>(tg.mb.x_k + t * 256u + lk4) =
                            *reinterpret_cast<device const bfloat4*>(
                                moe_in + uint64_t(tg.mb.tok[t]) * INK5_D_MODEL + k0_base + uint32_t(lk4));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (ushort sub_kb = 0u; sub_kb < 4u; ++sub_kb) {
                        const ushort kb = kb_base + sub_kb;
                        const uint64_t pair_pkt = (n_base + uint64_t(kb)) * 2u;
                        device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                        device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                        const ushort x_off = sub_kb * 64u + lane16 * 4u;

                        #pragma unroll
                        for (ushort j = 0u; j < 4u; ++j) {
                            const ushort lr = sgid * 16u + (rb + j) * 2u + sub;
                            float4 gw_f, uw_f;
                            if constexpr (IS_MXFP8) {
                                uchar4 g4 = reinterpret_cast<device const uchar4*>(g_pkt)[lr * 16u + lane16];
                                uchar4 u4 = reinterpret_cast<device const uchar4*>(u_pkt)[lr * 16u + lane16];
                                float gs = ue8m0_to_float(g_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                                float us = ue8m0_to_float(u_pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                                gw_f = ink5_e4m3x4_to_float4_2m8(g4) * gs;
                                uw_f = ink5_e4m3x4_to_float4_2m8(u4) * us;
                            } else {
                                char4 g4 = reinterpret_cast<device const char4*>(g_pkt)[lr * 16u + lane16];
                                char4 u4 = reinterpret_cast<device const char4*>(u_pkt)[lr * 16u + lane16];
                                float gs = float(reinterpret_cast<device const half*>(g_pkt + 4096u)[lr]);
                                float us = float(reinterpret_cast<device const half*>(u_pkt + 4096u)[lr]);
                                gw_f = float4(float(g4.x), float(g4.y), float(g4.z), float(g4.w)) * gs;
                                uw_f = float4(float(u4.x), float(u4.y), float(u4.z), float(u4.w)) * us;
                            }

                            for (ushort t = 0u; t < m_cnt; ++t) {
                                const float4 xv = ink5_bf16x4_to_float4(
                                    *reinterpret_cast<threadgroup const bfloat4*>(tg.mb.x_k + t * 256u + x_off));
                                acc_g[j][t] += dot(xv, gw_f);
                                acc_u[j][t] += dot(xv, uw_f);
                            }
                        }
                    }
                    if (rb == 0u || (kb_base + 4u < 36u)) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint32_t out_c = n_blk * 64u + uint32_t(sgid * 16u + (rb + j) * 2u + sub);
                    for (ushort t = 0u; t < m_cnt; ++t) {
                        float g = ink5_lane16_sum_f32(acc_g[j][t]);
                        float u = ink5_lane16_sum_f32(acc_u[j][t]);
                        if (lane16 == 0u) {
                            const uint64_t pair_row = (uint64_t(tg.mb.tok[t]) * INK5_TOP_K + uint64_t(tg.mb.slot[t])) * INK5_D_FF;
                            h_ff[pair_row + out_c] = bfloat(ink5_softcapped_swiglu(g, u));
                        }
                    }
                }
            }
            if (!is_2d || (m_base + 8u < total_m)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void inkling_moe_decode_c2a_mxfp8(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2aTg tg; // 9,216 B + 32 B = 9,248 B (3 TGs/core!)
    threadgroup uint32_t s_topk_ids[INK5_TOP_K];
    moe_decode_c2a_8bit_impl<true>(desc, args, tgid, tgs, tid, sgid, lane, tg, s_topk_ids);
}

kernel void moe_decode_c2a_gate_up_mxfp8(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2aTg tg;
    threadgroup uint32_t s_topk_ids[INK5_TOP_K];
    moe_decode_c2a_8bit_impl<true>(desc, args, tgid, tgs, tid, sgid, lane, tg, s_topk_ids);
}

kernel void inkling_moe_decode_c2a_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2aTg tg;
    threadgroup uint32_t s_topk_ids[INK5_TOP_K];
    moe_decode_c2a_8bit_impl<false>(desc, args, tgid, tgs, tid, sgid, lane, tg, s_topk_ids);
}

kernel void moe_decode_c2a_gate_up_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2aTg tg;
    threadgroup uint32_t s_topk_ids[INK5_TOP_K];
    moe_decode_c2a_8bit_impl<false>(desc, args, tgid, tgs, tid, sgid, lane, tg, s_topk_ids);
}

// =============================================================================
// 2. B = 1..8 DECODE — PASS C2b: DOWN PROJECTION + ATOMIC-FREE SERIAL COMBINE
//    Grid: (144, 1, 1) at M=1 | (160, 1, 1) at M=2..8  |  TG: (128, 1, 1)
//    Shared 9.0 KiB TGEM union -> exact 3 TGs/core (12 warps/core on M5 Max!).
//    - M == 1 && tgs_x == 144: 16 rows/TG (1.00 exact task/TG), stages 4 slots
//      at a time into tg.h4_m1 (only 3 barriers total!), strict slot 0..7 order!
//    - M = 2..8 / other grids: legacy per-slot tg.h_sh path unchanged.
// =============================================================================

union alignas(16) Ink5DecodeC2bTg {
    bfloat h4_m1[4 * INK5_D_FF]; // 9,216 B = exact 9.0 KiB (3 TGs/core, 16-B aligned!)
    float  h_sh[INK5_D_FF];      // 4,608 B (legacy 1D grid path, 16-B aligned for float4!)
};

inline void moe_decode_c2b_nvfp4_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DecodeC2bTg& tg)
{
    const uint32_t M = args.num_tokens;
    const uint32_t N_BLKS = 72u; // 72 x 32 = 2304

    device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
    device const float*    topk_w   = ink5_as_cptr<float>(args.va_router_topk_weights);
    device const bfloat*   h_ff     = ink5_as_cptr<bfloat>(args.va_moe_h_ff);
    device const uchar*    w2_base  = ink5_as_cptr<uchar>(desc.va_experts_w2);
    device const float*    outer_w2 = ink5_as_cptr<float>(desc.va_experts_w2_outer_scale);
    device float*          out_f32  = ink5_as_ptr<float>(args.va_sublayer_out);

    const ushort row_in_sg = lane >> 3;  // 0..3
    const ushort lane8     = lane & 7u;  // 0..7
    const ushort sc_idx    = lane8 >> 1; // 0..3

    // --- Fast Path: {144, M, 1} for ALL M in 1..8 (16 rows/TG, 2 x 4-slot groups = 3 barriers total!) ---
    if (tgs.x == 144u) {
        const uint32_t tok = tgid.y;
        if (tok >= M || tgid.x >= 144u) {
            return;
        }
        const uint32_t tok_slot_base = tok * INK5_TOP_K;
        const uint32_t n_blk  = tgid.x >> 1;         // 0..71
        const ushort   half_n = ushort(tgid.x & 1u); // 0 or 1
        const ushort   r      = half_n * 16u + sgid * 4u + row_in_sg; // 1 row / 8-lane sub-warp
        const uint64_t n_pkt_base = uint64_t(n_blk) * 18u;

        const ushort w_idx = r * 8u + lane8;
        const ushort s_idx = r * 4u + sc_idx;
        const uint64_t n_pkt_off = n_pkt_base * uint64_t(INK5_NVFP4_PKT_BYTES);
        float total = 0.0f;
        for (ushort grp = 0u; grp < 2u; ++grp) {
            const uint32_t slot_base = tok_slot_base + uint32_t(grp * 4u);
            device const bfloat4* h4_src = reinterpret_cast<device const bfloat4*>(
                h_ff + uint64_t(slot_base) * INK5_D_FF);
            threadgroup bfloat4* h4_dst = reinterpret_cast<threadgroup bfloat4*>(tg.h4_m1);
            for (ushort i = tid; i < 1152u; i += 128u) {
                h4_dst[i] = h4_src[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t eid0 = topk_ids[slot_base + 0u];
            const uint32_t eid1 = topk_ids[slot_base + 1u];
            const uint32_t eid2 = topk_ids[slot_base + 2u];
            const uint32_t eid3 = topk_ids[slot_base + 3u];
            const float sc0 = outer_w2[eid0] * 4194304.0f * topk_w[slot_base + 0u];
            const float sc1 = outer_w2[eid1] * 4194304.0f * topk_w[slot_base + 1u];
            const float sc2 = outer_w2[eid2] * 4194304.0f * topk_w[slot_base + 2u];
            const float sc3 = outer_w2[eid3] * 4194304.0f * topk_w[slot_base + 3u];

            device const uchar* exp0 = w2_base + uint64_t(eid0) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;
            device const uchar* exp1 = w2_base + uint64_t(eid1) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;
            device const uchar* exp2 = w2_base + uint64_t(eid2) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;
            device const uchar* exp3 = w2_base + uint64_t(eid3) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;

            threadgroup const bfloat4* hs4_0 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 0u * INK5_D_FF);
            threadgroup const bfloat4* hs4_1 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 1u * INK5_D_FF);
            threadgroup const bfloat4* hs4_2 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 2u * INK5_D_FF);
            threadgroup const bfloat4* hs4_3 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 3u * INK5_D_FF);

            // 4-slot simultaneous kb stream -> 4x expert DRAM MLP (48 CL/core!) & 4x ILP
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (ushort kb = 0u; kb < 18u; ++kb) {
                const uint64_t kb_off = uint64_t(kb) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* p0 = exp0 + kb_off;
                device const uchar* p1 = exp1 + kb_off;
                device const uchar* p2 = exp2 + kb_off;
                device const uchar* p3 = exp3 + kb_off;

                const uint32_t w0 = reinterpret_cast<device const uint32_t*>(p0)[w_idx];
                const uchar    s0 = p0[1024u + s_idx];
                const uint32_t w1 = reinterpret_cast<device const uint32_t*>(p1)[w_idx];
                const uchar    s1 = p1[1024u + s_idx];
                const uint32_t w2 = reinterpret_cast<device const uint32_t*>(p2)[w_idx];
                const uchar    s2 = p2[1024u + s_idx];
                const uint32_t w3 = reinterpret_cast<device const uint32_t*>(p3)[w_idx];
                const uchar    s3 = p3[1024u + s_idx];

                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;
                acc0 += ink5_nvfp4_u32_dot_vec(w0, ink5_bf16x4_to_float4(hs4_0[k_vec4]),
                                                   ink5_bf16x4_to_float4(hs4_0[k_vec4 + 1u]))
                      * ink5_e4m3_to_float_2m8(s0);
                acc1 += ink5_nvfp4_u32_dot_vec(w1, ink5_bf16x4_to_float4(hs4_1[k_vec4]),
                                                   ink5_bf16x4_to_float4(hs4_1[k_vec4 + 1u]))
                      * ink5_e4m3_to_float_2m8(s1);
                acc2 += ink5_nvfp4_u32_dot_vec(w2, ink5_bf16x4_to_float4(hs4_2[k_vec4]),
                                                   ink5_bf16x4_to_float4(hs4_2[k_vec4 + 1u]))
                      * ink5_e4m3_to_float_2m8(s2);
                acc3 += ink5_nvfp4_u32_dot_vec(w3, ink5_bf16x4_to_float4(hs4_3[k_vec4]),
                                                   ink5_bf16x4_to_float4(hs4_3[k_vec4 + 1u]))
                      * ink5_e4m3_to_float_2m8(s3);
            }
            // Strict ascending slot order: 0,1,2,3 then 4,5,6,7 -> 0.000000 ULP deterministic!
            total += ink5_lane8_sum_f32(acc0) * sc0;
            total += ink5_lane8_sum_f32(acc1) * sc1;
            total += ink5_lane8_sum_f32(acc2) * sc2;
            total += ink5_lane8_sum_f32(acc3) * sc3;
            if (grp == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (lane8 == 0u) {
            device float* dst = out_f32 + uint64_t(tok) * INK5_D_MODEL;
            dst[n_blk * 32u + uint32_t(r)] = total;
        }
        return;
    }

    // --- Batched M = 2..8 Active-Expert-Deduplicated 2D Indirect Path: {num_active, 72, 1} ---
    // Reads each shared expert's w2 ONCE across all slots assigned to it, writing pre-weighted FP32
    // into args.va_moe_slot_buf for strict 0-ULP ascending 0..7 combine in MoeBatchedSerialCombine!
    if (tgs.y == 72u) {
        device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
        const uint32_t e_idx = tgid.x;
        const uint32_t n_blk = tgid.y;
        if (plan == nullptr || e_idx >= plan->num_active_experts || n_blk >= 72u ||
            args.va_moe_slot_buf == nullptr) {
            return;
        }

        device const uint32_t* counts  = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
        device const uint32_t* offsets = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
        device const uint32_t* slots   = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
        device const uint32_t* eids    = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);

        const uint32_t eid     = eids[e_idx];
        const uint32_t total_m = counts[eid];
        const uint32_t off0    = offsets[eid];
        if (total_m == 0u) {
            return;
        }

        device const uchar* exp_w2  = w2_base + uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);
        const uint64_t n_pkt_base   = uint64_t(n_blk) * 18u;
        const float outer_s         = outer_w2[eid] * 4194304.0f;
        device float* slot_f32      = ink5_as_ptr<float>(args.va_moe_slot_buf);
        const ushort r0             = sgid * 8u + row_in_sg;
        const ushort r1             = r0 + 4u;
        const uint32_t out_c0       = n_blk * 32u + uint32_t(r0);
        const uint32_t out_c1       = n_blk * 32u + uint32_t(r1);
        threadgroup bfloat4* h4_dst = reinterpret_cast<threadgroup bfloat4*>(tg.h4_m1);

        if (total_m == 1u) {
            const uint32_t pair0 = slots[off0];
            device const bfloat4* h4_src = reinterpret_cast<device const bfloat4*>(
                h_ff + uint64_t(pair0) * INK5_D_FF);
            for (ushort i = tid; i < 288u; i += 128u) {
                h4_dst[i] = h4_src[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const bfloat4* h0_4 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1);
            const ushort w_idx0 = r0 * 8u + lane8;
            const ushort w_idx1 = r1 * 8u + lane8;
            const ushort s_idx0 = r0 * 4u + sc_idx;
            const ushort s_idx1 = r1 * 4u + sc_idx;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (ushort kb = 0u; kb < 18u; kb += 2u) {
                device const uchar* pkt0 = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* pkt1 = pkt0 + uint64_t(INK5_NVFP4_PKT_BYTES);

                const uint32_t w0a = reinterpret_cast<device const uint32_t*>(pkt0)[w_idx0];
                const uint32_t w1a = reinterpret_cast<device const uint32_t*>(pkt0)[w_idx1];
                const uchar    s0a = pkt0[1024u + s_idx0];
                const uchar    s1a = pkt0[1024u + s_idx1];

                const uint32_t w0b = reinterpret_cast<device const uint32_t*>(pkt1)[w_idx0];
                const uint32_t w1b = reinterpret_cast<device const uint32_t*>(pkt1)[w_idx1];
                const uchar    s0b = pkt1[1024u + s_idx0];
                const uchar    s1b = pkt1[1024u + s_idx1];

                const ushort k_vec4a = (kb * 64u + lane8 * 8u) >> 2;
                const float4 ha0 = ink5_bf16x4_to_float4(h0_4[k_vec4a]);
                const float4 hb0 = ink5_bf16x4_to_float4(h0_4[k_vec4a + 1u]);
                acc0 += ink5_nvfp4_u32_dot_vec(w0a, ha0, hb0) * ink5_e4m3_to_float_2m8(s0a);
                acc1 += ink5_nvfp4_u32_dot_vec(w1a, ha0, hb0) * ink5_e4m3_to_float_2m8(s1a);

                const ushort k_vec4b = k_vec4a + 16u;
                const float4 ha1 = ink5_bf16x4_to_float4(h0_4[k_vec4b]);
                const float4 hb1 = ink5_bf16x4_to_float4(h0_4[k_vec4b + 1u]);
                acc0 += ink5_nvfp4_u32_dot_vec(w0b, ha1, hb1) * ink5_e4m3_to_float_2m8(s0b);
                acc1 += ink5_nvfp4_u32_dot_vec(w1b, ha1, hb1) * ink5_e4m3_to_float_2m8(s1b);
            }
            const float scale0 = outer_s * topk_w[pair0];
            const float v0 = ink5_lane8_sum_f32(acc0) * scale0;
            const float v1 = ink5_lane8_sum_f32(acc1) * scale0;
            if (lane8 == 0u) {
                device float* dst = slot_f32 + uint64_t(pair0) * INK5_D_MODEL;
                dst[out_c0] = v0;
                dst[out_c1] = v1;
            }
            return;
        }

        if (total_m == 2u) {
            const uint32_t pair0 = slots[off0 + 0u];
            const uint32_t pair1 = slots[off0 + 1u];
            device const bfloat4* h0_src = reinterpret_cast<device const bfloat4*>(h_ff + uint64_t(pair0) * INK5_D_FF);
            device const bfloat4* h1_src = reinterpret_cast<device const bfloat4*>(h_ff + uint64_t(pair1) * INK5_D_FF);
            for (ushort i = tid; i < 576u; i += 128u) {
                h4_dst[i] = (i < 288u) ? h0_src[i] : h1_src[i - 288u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const bfloat4* h0_4 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1);
            threadgroup const bfloat4* h1_4 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + INK5_D_FF);
            float a0_0 = 0.0f, a1_0 = 0.0f;
            float a0_1 = 0.0f, a1_1 = 0.0f;
            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
                device const uchar*    sc  = pkt + 1024u;
                const uint32_t wv0 = w32[r0 * 8u + lane8];
                const uint32_t wv1 = w32[r1 * 8u + lane8];
                const float s0 = ink5_e4m3_to_float_2m8(sc[r0 * 4u + sc_idx]);
                const float s1 = ink5_e4m3_to_float_2m8(sc[r1 * 4u + sc_idx]);
                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;

                const float4 h0a = ink5_bf16x4_to_float4(h0_4[k_vec4]);
                const float4 h0b = ink5_bf16x4_to_float4(h0_4[k_vec4 + 1u]);
                a0_0 += ink5_nvfp4_u32_dot_vec(wv0, h0a, h0b) * s0;
                a1_0 += ink5_nvfp4_u32_dot_vec(wv1, h0a, h0b) * s1;

                const float4 h1a = ink5_bf16x4_to_float4(h1_4[k_vec4]);
                const float4 h1b = ink5_bf16x4_to_float4(h1_4[k_vec4 + 1u]);
                a0_1 += ink5_nvfp4_u32_dot_vec(wv0, h1a, h1b) * s0;
                a1_1 += ink5_nvfp4_u32_dot_vec(wv1, h1a, h1b) * s1;
            }
            const float scale0 = outer_s * topk_w[pair0];
            const float scale1 = outer_s * topk_w[pair1];
            const float v0_0 = ink5_lane8_sum_f32(a0_0) * scale0;
            const float v1_0 = ink5_lane8_sum_f32(a1_0) * scale0;
            const float v0_1 = ink5_lane8_sum_f32(a0_1) * scale1;
            const float v1_1 = ink5_lane8_sum_f32(a1_1) * scale1;
            if (lane8 == 0u) {
                device float* d0 = slot_f32 + uint64_t(pair0) * INK5_D_MODEL;
                device float* d1 = slot_f32 + uint64_t(pair1) * INK5_D_MODEL;
                d0[out_c0] = v0_0; d0[out_c1] = v1_0;
                d1[out_c0] = v0_1; d1[out_c1] = v1_1;
            }
            return;
        }

        // total_m >= 3: process 4 slots at a time inside 9.0 KiB tg.h4_m1 -> 1x exp_w2 DRAM read per 4 slots!
        for (uint32_t m_base = 0u; m_base < total_m; m_base += 4u) {
            const uint32_t m_cnt = min(4u, total_m - m_base);
            uint32_t pair_ids[4];
            for (uint32_t s = 0u; s < m_cnt; ++s) {
                pair_ids[s] = slots[off0 + m_base + s];
                device const bfloat4* hs_src = reinterpret_cast<device const bfloat4*>(
                    h_ff + uint64_t(pair_ids[s]) * INK5_D_FF);
                threadgroup bfloat4* hs_dst = h4_dst + s * 288u;
                for (ushort i = tid; i < 288u; i += 128u) {
                    hs_dst[i] = hs_src[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
                device const uchar*    sc  = pkt + 1024u;
                const uint32_t wv0 = w32[r0 * 8u + lane8];
                const uint32_t wv1 = w32[r1 * 8u + lane8];
                const float s0 = ink5_e4m3_to_float_2m8(sc[r0 * 4u + sc_idx]);
                const float s1 = ink5_e4m3_to_float_2m8(sc[r1 * 4u + sc_idx]);
                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;

                for (uint32_t s = 0u; s < m_cnt; ++s) {
                    threadgroup const bfloat4* hs4 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + s * INK5_D_FF);
                    const float4 ha = ink5_bf16x4_to_float4(hs4[k_vec4]);
                    const float4 hb = ink5_bf16x4_to_float4(hs4[k_vec4 + 1u]);
                    acc0[s] += ink5_nvfp4_u32_dot_vec(wv0, ha, hb) * s0;
                    acc1[s] += ink5_nvfp4_u32_dot_vec(wv1, ha, hb) * s1;
                }
            }

            for (uint32_t s = 0u; s < m_cnt; ++s) {
                const float sc_w = outer_s * topk_w[pair_ids[s]];
                const float v0 = ink5_lane8_sum_f32(acc0[s]) * sc_w;
                const float v1 = ink5_lane8_sum_f32(acc1[s]) * sc_w;
                if (lane8 == 0u) {
                    device float* dst = slot_f32 + uint64_t(pair_ids[s]) * INK5_D_MODEL;
                    dst[out_c0] = v0;
                    dst[out_c1] = v1;
                }
            }
            if (m_base + 4u < total_m) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // --- Legacy 1D Grid Fallback ---
    const uint32_t total_tasks = M * N_BLKS;
    const ushort r0 = sgid * 8u + row_in_sg;
    const ushort r1 = r0 + 4u;

    for (uint32_t task = tgid.x; task < total_tasks; task += tgs.x) {
        const uint32_t tok   = task / N_BLKS;
        const uint32_t n_blk = task - tok * N_BLKS;

        float total0 = 0.0f;
        float total1 = 0.0f;

        for (ushort slot = 0u; slot < 8u; ++slot) {
            const uint32_t pair_idx = tok * INK5_TOP_K + uint32_t(slot);
            const uint32_t eid      = topk_ids[pair_idx];
            const float    rw       = topk_w[pair_idx];
            const float    scale_w2 = outer_w2[eid] * 4194304.0f * rw;

            device const bfloat4* h4     = reinterpret_cast<device const bfloat4*>(
                h_ff + uint64_t(pair_idx) * INK5_D_FF);
            threadgroup float4*   h_dst4 = reinterpret_cast<threadgroup float4*>(tg.h_sh);
            for (ushort i = tid; i < 288u; i += 128u) {
                h_dst4[i] = ink5_bf16x4_to_float4(h4[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const uchar* exp_w2 = w2_base + uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);
            const uint64_t n_pkt_base  = uint64_t(n_blk) * 18u;
            threadgroup const float4* h_sh4 = reinterpret_cast<threadgroup const float4*>(tg.h_sh);

            float slot_acc0 = 0.0f;
            float slot_acc1 = 0.0f;
            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
                device const uchar*    sc  = pkt + 1024u;
                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;
                const float4 ha = h_sh4[k_vec4];
                const float4 hb = h_sh4[k_vec4 + 1u];

                slot_acc0 += ink5_nvfp4_u32_dot_vec(w32[r0 * 8u + lane8], ha, hb) * ink5_e4m3_to_float_2m8(sc[r0 * 4u + sc_idx]);
                slot_acc1 += ink5_nvfp4_u32_dot_vec(w32[r1 * 8u + lane8], ha, hb) * ink5_e4m3_to_float_2m8(sc[r1 * 4u + sc_idx]);
            }

            total0 += ink5_lane8_sum_f32(slot_acc0) * scale_w2;
            total1 += ink5_lane8_sum_f32(slot_acc1) * scale_w2;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane8 == 0u) {
            device float* dst = out_f32 + uint64_t(tok) * INK5_D_MODEL;
            dst[n_blk * 32u + uint32_t(r0)] = total0;
            dst[n_blk * 32u + uint32_t(r1)] = total1;
        }
    }
}

kernel void inkling_moe_decode_c2b_nvfp4(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2bTg tg; // Exact 9.0 KiB (3 TGs/core!)
    moe_decode_c2b_nvfp4_impl(desc, args, tgid, tgs, tid, sgid, lane, tg);
}

kernel void moe_decode_c2b_down_combine_nvfp4(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2bTg tg; // Exact 9.0 KiB (3 TGs/core!)
    moe_decode_c2b_nvfp4_impl(desc, args, tgid, tgs, tid, sgid, lane, tg);
}

template <bool IS_MXFP8>
inline void moe_decode_c2b_8bit_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DecodeC2bTg& tg)
{
    const uint32_t M = args.num_tokens;
    const uint32_t N_BLKS = 36u; // 36 x 64 = 2304

    device const uint32_t* topk_ids = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);
    device const float*    topk_w   = ink5_as_cptr<float>(args.va_router_topk_weights);
    device const bfloat*   h_ff     = ink5_as_cptr<bfloat>(args.va_moe_h_ff);
    device const uchar*    w2_base  = ink5_as_cptr<uchar>(desc.va_experts_w2);
    device float*          out_f32  = ink5_as_ptr<float>(args.va_sublayer_out);

    const ushort sub    = lane >> 4;
    const ushort lane16 = lane & 15u;
    const ushort ue_idx = lane16 >> 3;

    // --- Fast Path: {144, M, 1} for ALL M in 1..8 (16 rows/TG, 2 rows/half-warp, 3 barriers total!) ---
    if (tgs.x == 144u) {
        const uint32_t tok = tgid.y;
        if (tok >= M || tgid.x >= 144u) {
            return;
        }
        const uint32_t tok_slot_base = tok * INK5_TOP_K;
        const uint32_t n_blk = tgid.x >> 2;         // 0..35
        const ushort   qtr_n = ushort(tgid.x & 3u); // 0..3
        const uint64_t n_pkt_base = uint64_t(n_blk) * 18u;

        const ushort lr0 = qtr_n * 16u + sgid * 4u + sub;
        const ushort lr1 = lr0 + 2u;
        const ushort w_idx0 = lr0 * 16u + lane16;
        const ushort w_idx1 = lr1 * 16u + lane16;
        const uint64_t n_pkt_off = n_pkt_base * uint64_t(INK5_MXFP8_PKT_BYTES);

        float total_acc[2] = {0.0f, 0.0f};
        for (ushort grp = 0u; grp < 2u; ++grp) {
            const uint32_t slot_base = tok_slot_base + uint32_t(grp * 4u);
            device const bfloat4* h4_src = reinterpret_cast<device const bfloat4*>(
                h_ff + uint64_t(slot_base) * INK5_D_FF);
            threadgroup bfloat4* h4_dst = reinterpret_cast<threadgroup bfloat4*>(tg.h4_m1);
            for (ushort i = tid; i < 1152u; i += 128u) {
                h4_dst[i] = h4_src[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t eid0 = topk_ids[slot_base + 0u];
            const uint32_t eid1 = topk_ids[slot_base + 1u];
            const uint32_t eid2 = topk_ids[slot_base + 2u];
            const uint32_t eid3 = topk_ids[slot_base + 3u];
            const float rw0 = topk_w[slot_base + 0u];
            const float rw1 = topk_w[slot_base + 1u];
            const float rw2 = topk_w[slot_base + 2u];
            const float rw3 = topk_w[slot_base + 3u];

            device const uchar* exp0 = w2_base + uint64_t(eid0) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;
            device const uchar* exp1 = w2_base + uint64_t(eid1) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;
            device const uchar* exp2 = w2_base + uint64_t(eid2) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;
            device const uchar* exp3 = w2_base + uint64_t(eid3) * uint64_t(desc.expert_w2_stride_bytes) + n_pkt_off;

            threadgroup const bfloat4* hs4_0 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 0u * INK5_D_FF);
            threadgroup const bfloat4* hs4_1 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 1u * INK5_D_FF);
            threadgroup const bfloat4* hs4_2 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 2u * INK5_D_FF);
            threadgroup const bfloat4* hs4_3 = reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 3u * INK5_D_FF);

            // 4-slot simultaneous kb stream -> 4x expert DRAM MLP & 8 independent accumulators (0.000000 ULP!)
            float acc00 = 0.0f, acc01 = 0.0f;
            float acc10 = 0.0f, acc11 = 0.0f;
            float acc20 = 0.0f, acc21 = 0.0f;
            float acc30 = 0.0f, acc31 = 0.0f;
            for (ushort kb = 0u; kb < 18u; ++kb) {
                const uint64_t kb_off = uint64_t(kb) * uint64_t(INK5_MXFP8_PKT_BYTES);
                device const uchar* p0 = exp0 + kb_off;
                device const uchar* p1 = exp1 + kb_off;
                device const uchar* p2 = exp2 + kb_off;
                device const uchar* p3 = exp3 + kb_off;
                const ushort h_vec4 = kb * 16u + lane16;

                if constexpr (IS_MXFP8) {
                    const ushort s_off0 = 4096u + lr0 * 2u + ue_idx;
                    const ushort s_off1 = 4096u + lr1 * 2u + ue_idx;

                    const uchar4 w00 = reinterpret_cast<device const uchar4*>(p0)[w_idx0];
                    const uchar4 w01 = reinterpret_cast<device const uchar4*>(p0)[w_idx1];
                    const uchar  s00 = p0[s_off0];
                    const uchar  s01 = p0[s_off1];
                    const uchar4 w10 = reinterpret_cast<device const uchar4*>(p1)[w_idx0];
                    const uchar4 w11 = reinterpret_cast<device const uchar4*>(p1)[w_idx1];
                    const uchar  s10 = p1[s_off0];
                    const uchar  s11 = p1[s_off1];
                    const uchar4 w20 = reinterpret_cast<device const uchar4*>(p2)[w_idx0];
                    const uchar4 w21 = reinterpret_cast<device const uchar4*>(p2)[w_idx1];
                    const uchar  s20 = p2[s_off0];
                    const uchar  s21 = p2[s_off1];
                    const uchar4 w30 = reinterpret_cast<device const uchar4*>(p3)[w_idx0];
                    const uchar4 w31 = reinterpret_cast<device const uchar4*>(p3)[w_idx1];
                    const uchar  s30 = p3[s_off0];
                    const uchar  s31 = p3[s_off1];

                    const float4 hv0 = ink5_bf16x4_to_float4(hs4_0[h_vec4]);
                    acc00 += dot(hv0, ink5_e4m3x4_to_float4_2m8(w00) * (ue8m0_to_float(s00) * 256.0f));
                    acc01 += dot(hv0, ink5_e4m3x4_to_float4_2m8(w01) * (ue8m0_to_float(s01) * 256.0f));

                    const float4 hv1 = ink5_bf16x4_to_float4(hs4_1[h_vec4]);
                    acc10 += dot(hv1, ink5_e4m3x4_to_float4_2m8(w10) * (ue8m0_to_float(s10) * 256.0f));
                    acc11 += dot(hv1, ink5_e4m3x4_to_float4_2m8(w11) * (ue8m0_to_float(s11) * 256.0f));

                    const float4 hv2 = ink5_bf16x4_to_float4(hs4_2[h_vec4]);
                    acc20 += dot(hv2, ink5_e4m3x4_to_float4_2m8(w20) * (ue8m0_to_float(s20) * 256.0f));
                    acc21 += dot(hv2, ink5_e4m3x4_to_float4_2m8(w21) * (ue8m0_to_float(s21) * 256.0f));

                    const float4 hv3 = ink5_bf16x4_to_float4(hs4_3[h_vec4]);
                    acc30 += dot(hv3, ink5_e4m3x4_to_float4_2m8(w30) * (ue8m0_to_float(s30) * 256.0f));
                    acc31 += dot(hv3, ink5_e4m3x4_to_float4_2m8(w31) * (ue8m0_to_float(s31) * 256.0f));
                } else {
                    const char4 w00 = reinterpret_cast<device const char4*>(p0)[w_idx0];
                    const char4 w01 = reinterpret_cast<device const char4*>(p0)[w_idx1];
                    const half  s00 = reinterpret_cast<device const half*>(p0 + 4096u)[lr0];
                    const half  s01 = reinterpret_cast<device const half*>(p0 + 4096u)[lr1];
                    const char4 w10 = reinterpret_cast<device const char4*>(p1)[w_idx0];
                    const char4 w11 = reinterpret_cast<device const char4*>(p1)[w_idx1];
                    const half  s10 = reinterpret_cast<device const half*>(p1 + 4096u)[lr0];
                    const half  s11 = reinterpret_cast<device const half*>(p1 + 4096u)[lr1];
                    const char4 w20 = reinterpret_cast<device const char4*>(p2)[w_idx0];
                    const char4 w21 = reinterpret_cast<device const char4*>(p2)[w_idx1];
                    const half  s20 = reinterpret_cast<device const half*>(p2 + 4096u)[lr0];
                    const half  s21 = reinterpret_cast<device const half*>(p2 + 4096u)[lr1];
                    const char4 w30 = reinterpret_cast<device const char4*>(p3)[w_idx0];
                    const char4 w31 = reinterpret_cast<device const char4*>(p3)[w_idx1];
                    const half  s30 = reinterpret_cast<device const half*>(p3 + 4096u)[lr0];
                    const half  s31 = reinterpret_cast<device const half*>(p3 + 4096u)[lr1];

                    const float4 hv0 = ink5_bf16x4_to_float4(hs4_0[h_vec4]);
                    acc00 += dot(hv0, float4(float(w00.x), float(w00.y), float(w00.z), float(w00.w)) * float(s00));
                    acc01 += dot(hv0, float4(float(w01.x), float(w01.y), float(w01.z), float(w01.w)) * float(s01));

                    const float4 hv1 = ink5_bf16x4_to_float4(hs4_1[h_vec4]);
                    acc10 += dot(hv1, float4(float(w10.x), float(w10.y), float(w10.z), float(w10.w)) * float(s10));
                    acc11 += dot(hv1, float4(float(w11.x), float(w11.y), float(w11.z), float(w11.w)) * float(s11));

                    const float4 hv2 = ink5_bf16x4_to_float4(hs4_2[h_vec4]);
                    acc20 += dot(hv2, float4(float(w20.x), float(w20.y), float(w20.z), float(w20.w)) * float(s20));
                    acc21 += dot(hv2, float4(float(w21.x), float(w21.y), float(w21.z), float(w21.w)) * float(s21));

                    const float4 hv3 = ink5_bf16x4_to_float4(hs4_3[h_vec4]);
                    acc30 += dot(hv3, float4(float(w30.x), float(w30.y), float(w30.z), float(w30.w)) * float(s30));
                    acc31 += dot(hv3, float4(float(w31.x), float(w31.y), float(w31.z), float(w31.w)) * float(s31));
                }
            }
            // Strict ascending slot order: 0..3 then 4..7 -> 0.000000 ULP deterministic!
            total_acc[0] += ink5_lane16_sum_f32(acc00) * rw0;
            total_acc[1] += ink5_lane16_sum_f32(acc01) * rw0;
            total_acc[0] += ink5_lane16_sum_f32(acc10) * rw1;
            total_acc[1] += ink5_lane16_sum_f32(acc11) * rw1;
            total_acc[0] += ink5_lane16_sum_f32(acc20) * rw2;
            total_acc[1] += ink5_lane16_sum_f32(acc21) * rw2;
            total_acc[0] += ink5_lane16_sum_f32(acc30) * rw3;
            total_acc[1] += ink5_lane16_sum_f32(acc31) * rw3;
            if (grp == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (lane16 == 0u) {
            device float* dst = out_f32 + uint64_t(tok) * INK5_D_MODEL;
            #pragma unroll
            for (ushort j = 0u; j < 2u; ++j) {
                dst[n_blk * 64u + uint32_t(qtr_n * 16u + sgid * 4u + j * 2u + sub)] = total_acc[j];
            }
        }
        return;
    }

    // --- Batched M = 2..8 Active-Expert-Deduplicated 2D Indirect Path: {num_active, 36, 1} ---
    // Reads each shared expert's w2 ONCE across all slots assigned to it, writing pre-weighted FP32
    // into args.va_moe_slot_buf for strict 0-ULP ascending 0..7 combine in MoeBatchedSerialCombine!
    if (tgs.y == 36u) {
        device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
        const uint32_t e_idx = tgid.x;
        const uint32_t n_blk = tgid.y;
        if (plan == nullptr || e_idx >= plan->num_active_experts || n_blk >= 36u ||
            args.va_moe_slot_buf == nullptr) {
            return;
        }

        device const uint32_t* counts  = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
        device const uint32_t* offsets = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
        device const uint32_t* slots   = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
        device const uint32_t* eids    = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);

        const uint32_t eid     = eids[e_idx];
        const uint32_t total_m = counts[eid];
        const uint32_t off0    = offsets[eid];
        if (total_m == 0u) {
            return;
        }

        device const uchar* exp_w2  = w2_base + uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);
        const uint64_t n_pkt_base   = uint64_t(n_blk) * 18u;
        device float* slot_f32      = ink5_as_ptr<float>(args.va_moe_slot_buf);
        threadgroup bfloat4* h4_dst = reinterpret_cast<threadgroup bfloat4*>(tg.h4_m1);

        if (total_m == 1u) {
            const uint32_t pair0 = slots[off0];
            device const bfloat4* h4_src = reinterpret_cast<device const bfloat4*>(
                h_ff + uint64_t(pair0) * INK5_D_FF);
            for (ushort i = tid; i < 288u; i += 128u) {
                h4_dst[i] = h4_src[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_MXFP8_PKT_BYTES);
                const ushort h_off = kb * 64u + lane16 * 4u;
                const float4 hv = ink5_bf16x4_to_float4(
                    *reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + h_off));
                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    float4 wf;
                    if constexpr (IS_MXFP8) {
                        uchar4 w4 = reinterpret_cast<device const uchar4*>(pkt)[lr * 16u + lane16];
                        float  sc = ue8m0_to_float(pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        wf = ink5_e4m3x4_to_float4_2m8(w4) * sc;
                    } else {
                        char4 w4 = reinterpret_cast<device const char4*>(pkt)[lr * 16u + lane16];
                        float sc = float(reinterpret_cast<device const half*>(pkt + 4096u)[lr]);
                        wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)) * sc;
                    }
                    acc[j] += dot(hv, wf);
                }
            }
            const float rw0 = topk_w[pair0];
            device float* dst = slot_f32 + uint64_t(pair0) * INK5_D_MODEL;
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                const float v = ink5_lane16_sum_f32(acc[j]) * rw0;
                if (lane16 == 0u) {
                    dst[n_blk * 64u + uint32_t(sgid * 16u + j * 2u + sub)] = v;
                }
            }
            return;
        }

        if (total_m == 2u) {
            const uint32_t pair0 = slots[off0 + 0u];
            const uint32_t pair1 = slots[off0 + 1u];
            device const bfloat4* h0_src = reinterpret_cast<device const bfloat4*>(h_ff + uint64_t(pair0) * INK5_D_FF);
            device const bfloat4* h1_src = reinterpret_cast<device const bfloat4*>(h_ff + uint64_t(pair1) * INK5_D_FF);
            for (ushort i = tid; i < 576u; i += 128u) {
                h4_dst[i] = (i < 288u) ? h0_src[i] : h1_src[i - 288u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const bfloat* h0 = tg.h4_m1;
            threadgroup const bfloat* h1 = tg.h4_m1 + INK5_D_FF;
            float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_MXFP8_PKT_BYTES);
                const ushort h_off = kb * 64u + lane16 * 4u;
                const float4 hv0 = ink5_bf16x4_to_float4(*reinterpret_cast<threadgroup const bfloat4*>(h0 + h_off));
                const float4 hv1 = ink5_bf16x4_to_float4(*reinterpret_cast<threadgroup const bfloat4*>(h1 + h_off));
                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    float4 wf;
                    if constexpr (IS_MXFP8) {
                        uchar4 w4 = reinterpret_cast<device const uchar4*>(pkt)[lr * 16u + lane16];
                        float  sc = ue8m0_to_float(pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        wf = ink5_e4m3x4_to_float4_2m8(w4) * sc;
                    } else {
                        char4 w4 = reinterpret_cast<device const char4*>(pkt)[lr * 16u + lane16];
                        float sc = float(reinterpret_cast<device const half*>(pkt + 4096u)[lr]);
                        wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)) * sc;
                    }
                    acc0[j] += dot(hv0, wf);
                    acc1[j] += dot(hv1, wf);
                }
            }
            const float rw0 = topk_w[pair0];
            const float rw1 = topk_w[pair1];
            device float* d0 = slot_f32 + uint64_t(pair0) * INK5_D_MODEL;
            device float* d1 = slot_f32 + uint64_t(pair1) * INK5_D_MODEL;
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                const float v0 = ink5_lane16_sum_f32(acc0[j]) * rw0;
                const float v1 = ink5_lane16_sum_f32(acc1[j]) * rw1;
                if (lane16 == 0u) {
                    const uint32_t col = n_blk * 64u + uint32_t(sgid * 16u + j * 2u + sub);
                    d0[col] = v0;
                    d1[col] = v1;
                }
            }
            return;
        }

        // total_m >= 3: process 4 slots at a time (split 8 rows into 2x4 disjoint row passes -> 16 reg accs, 1x DRAM!)
        for (uint32_t m_base = 0u; m_base < total_m; m_base += 4u) {
            const uint32_t m_cnt = min(4u, total_m - m_base);
            uint32_t pair_ids[4];
            for (uint32_t s = 0u; s < m_cnt; ++s) {
                pair_ids[s] = slots[off0 + m_base + s];
                device const bfloat4* hs_src = reinterpret_cast<device const bfloat4*>(
                    h_ff + uint64_t(pair_ids[s]) * INK5_D_FF);
                threadgroup bfloat4* hs_dst = h4_dst + s * 288u;
                for (ushort i = tid; i < 288u; i += 128u) {
                    hs_dst[i] = hs_src[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (ushort grp4 = 0u; grp4 < 2u; ++grp4) {
                float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (ushort kb = 0u; kb < 18u; ++kb) {
                    device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_MXFP8_PKT_BYTES);
                    const ushort h_off = kb * 64u + lane16 * 4u;
                    const float4 hv0 = ink5_bf16x4_to_float4(*reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 0u * INK5_D_FF + h_off));
                    const float4 hv1 = (m_cnt > 1u) ? ink5_bf16x4_to_float4(*reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 1u * INK5_D_FF + h_off)) : float4(0.0f);
                    const float4 hv2 = (m_cnt > 2u) ? ink5_bf16x4_to_float4(*reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 2u * INK5_D_FF + h_off)) : float4(0.0f);
                    const float4 hv3 = (m_cnt > 3u) ? ink5_bf16x4_to_float4(*reinterpret_cast<threadgroup const bfloat4*>(tg.h4_m1 + 3u * INK5_D_FF + h_off)) : float4(0.0f);

                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const ushort lr = sgid * 16u + (grp4 * 4u + j) * 2u + sub;
                        float4 wf;
                        if constexpr (IS_MXFP8) {
                            uchar4 w4 = reinterpret_cast<device const uchar4*>(pkt)[lr * 16u + lane16];
                            float  sc = ue8m0_to_float(pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                            wf = ink5_e4m3x4_to_float4_2m8(w4) * sc;
                        } else {
                            char4 w4 = reinterpret_cast<device const char4*>(pkt)[lr * 16u + lane16];
                            float sc = float(reinterpret_cast<device const half*>(pkt + 4096u)[lr]);
                            wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)) * sc;
                        }
                        a0[j] += dot(hv0, wf);
                        if (m_cnt > 1u) a1[j] += dot(hv1, wf);
                        if (m_cnt > 2u) a2[j] += dot(hv2, wf);
                        if (m_cnt > 3u) a3[j] += dot(hv3, wf);
                    }
                }
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const float sv[4] = {
                        ink5_lane16_sum_f32(a0[j]),
                        (m_cnt > 1u) ? ink5_lane16_sum_f32(a1[j]) : 0.0f,
                        (m_cnt > 2u) ? ink5_lane16_sum_f32(a2[j]) : 0.0f,
                        (m_cnt > 3u) ? ink5_lane16_sum_f32(a3[j]) : 0.0f
                    };
                    if (lane16 == 0u) {
                        const uint32_t col = n_blk * 64u + uint32_t(sgid * 16u + (grp4 * 4u + j) * 2u + sub);
                        for (uint32_t s = 0u; s < m_cnt; ++s) {
                            slot_f32[uint64_t(pair_ids[s]) * INK5_D_MODEL + col] = sv[s] * topk_w[pair_ids[s]];
                        }
                    }
                }
            }
            if (m_base + 4u < total_m) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // --- Legacy 1D Grid Fallback ---
    const uint32_t total_tasks = M * N_BLKS;
    for (uint32_t task = tgid.x; task < total_tasks; task += tgs.x) {
        const uint32_t tok   = task / N_BLKS;
        const uint32_t n_blk = task - tok * N_BLKS;

        float total_acc[8];
        #pragma unroll
        for (ushort j = 0u; j < 8u; ++j) {
            total_acc[j] = 0.0f;
        }

        for (ushort slot = 0u; slot < 8u; ++slot) {
            const uint32_t pair_idx = tok * INK5_TOP_K + uint32_t(slot);
            const uint32_t eid      = topk_ids[pair_idx];
            const float    rw       = topk_w[pair_idx];

            device const bfloat4* h4 = reinterpret_cast<device const bfloat4*>(
                h_ff + uint64_t(pair_idx) * INK5_D_FF);
            for (ushort i = tid; i < 288u; i += 128u) {
                float4 hv = ink5_bf16x4_to_float4(h4[i]);
                const ushort base = i << 2;
                tg.h_sh[base + 0u] = hv.x;
                tg.h_sh[base + 1u] = hv.y;
                tg.h_sh[base + 2u] = hv.z;
                tg.h_sh[base + 3u] = hv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const uchar* exp_w2 = w2_base + uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);
            const uint64_t n_pkt_base  = uint64_t(n_blk) * 18u;

            float slot_acc[8];
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                slot_acc[j] = 0.0f;
            }

            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_MXFP8_PKT_BYTES);
                const ushort h_off = kb * 64u + lane16 * 4u;
                const float4 hv = *reinterpret_cast<threadgroup const float4*>(tg.h_sh + h_off);

                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    float4 wf;
                    if constexpr (IS_MXFP8) {
                        uchar4 w4 = reinterpret_cast<device const uchar4*>(pkt)[lr * 16u + lane16];
                        float  s  = ue8m0_to_float(pkt[4096u + lr * 2u + ue_idx]) * 256.0f;
                        wf = ink5_e4m3x4_to_float4_2m8(w4) * s;
                    } else {
                        char4 w4 = reinterpret_cast<device const char4*>(pkt)[lr * 16u + lane16];
                        float s  = float(reinterpret_cast<device const half*>(pkt + 4096u)[lr]);
                        wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)) * s;
                    }
                    slot_acc[j] += dot(hv, wf);
                }
            }

            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                total_acc[j] += ink5_lane16_sum_f32(slot_acc[j]) * rw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane16 == 0u) {
            device float* dst = out_f32 + uint64_t(tok) * INK5_D_MODEL;
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                dst[n_blk * 64u + uint32_t(sgid * 16u + j * 2u + sub)] = total_acc[j];
            }
        }
    }
}

kernel void inkling_moe_decode_c2b_mxfp8(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2bTg tg; // Exact 9.0 KiB (3 TGs/core!)
    moe_decode_c2b_8bit_impl<true>(desc, args, tgid, tgs, tid, sgid, lane, tg);
}

kernel void moe_decode_c2b_down_combine_mxfp8(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2bTg tg; // Exact 9.0 KiB (3 TGs/core!)
    moe_decode_c2b_8bit_impl<true>(desc, args, tgid, tgs, tid, sgid, lane, tg);
}

kernel void inkling_moe_decode_c2b_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2bTg tg; // Exact 9.0 KiB (3 TGs/core!)
    moe_decode_c2b_8bit_impl<false>(desc, args, tgid, tgs, tid, sgid, lane, tg);
}

kernel void moe_decode_c2b_down_combine_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup Ink5DecodeC2bTg tg; // Exact 9.0 KiB (3 TGs/core!)
    moe_decode_c2b_8bit_impl<false>(desc, args, tgid, tgs, tid, sgid, lane, tg);
}

// =============================================================================
// 3. B >= 6 / PREFILL INDIRECT REGIME — COLD EXPERTS (m_e <= 3)
//    EXACT 20.25 KiB TGEM (13.50 KiB x_tg[3][2304] + 6.75 KiB h_tg[3][1152]),
//    fusing Gate/Up + Softcapped SwiGLU + Down inside 32 KiB hardware budget
//    with ZERO h_ff DRAM traffic and ZERO atomics!
//    Grid: Indirect plan->cold_dispatch = (num_cold_experts, 1, 1), TG (128,1,1)
// =============================================================================

inline void moe_cold_tgem_swiglu_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    uint   tgid_x,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup bfloat* x_tg, // 3 * 2304 * 2 B = 13,824 B (13.50 KiB)
    threadgroup bfloat* h_tg) // 3 * 1152 * 2 B =  6,912 B ( 6.75 KiB) -> Total = 20.25 KiB!
{
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    if (tgid_x >= plan->num_cold_experts) {
        return;
    }

    device const uint32_t* counts  = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* offsets = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
    device const uint32_t* slots   = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
    device const uint32_t* eids    = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);
    device const bfloat*   moe_in  = ink5_as_cptr<bfloat>(args.va_moe_in);

    const uint32_t eid   = eids[plan->num_hot_experts + plan->num_med_experts + tgid_x];
    const ushort   m_e   = ushort(min(counts[eid], uint32_t(INK5_MOE_COLD_MAX_TOKENS)));
    const uint32_t off0  = offsets[eid];
    if (m_e == 0u) {
        return;
    }

    uint32_t pair_idx[3];
    for (ushort t = 0u; t < m_e; ++t) {
        pair_idx[t] = slots[off0 + uint32_t(t)];
    }

    // Phase 1: Cooperatively load x_tg[0..m_e-1][0..2303] (BF16)
    for (ushort t = 0u; t < m_e; ++t) {
        const uint32_t tok = pair_idx[t] >> 3;
        device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
            moe_in + uint64_t(tok) * INK5_D_MODEL);
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(
            x_tg + uint32_t(t) * INK5_D_MODEL);
        for (ushort i = tid; i < 576u; i += 128u) {
            dst4[i] = src4[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* exp_w13 = ink5_as_cptr<uchar>(desc.va_experts_w13) +
                                  uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);
    device const uchar* exp_w2  = ink5_as_cptr<uchar>(desc.va_experts_w2) +
                                  uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);

    if (desc.expert_quant_format == INK5_EXPERT_FMT_NVFP4_32x64) {
        const float outer_w13 = ink5_as_cptr<float>(desc.va_experts_w13_outer_scale)[eid] * 4194304.0f;
        const float outer_w2  = ink5_as_cptr<float>(desc.va_experts_w2_outer_scale)[eid] * 4194304.0f;
        const ushort row_in_sg = lane >> 3;
        const ushort lane8     = lane & 7u;
        const ushort sc_idx    = lane8 >> 1;
        const ushort r0 = sgid * 8u + row_in_sg;
        const ushort r1 = r0 + 4u;

        // Phase 2: Gate + Up + Softcapped SwiGLU -> h_tg (zero DRAM write!)
        for (ushort n_blk = 0u; n_blk < 36u; ++n_blk) {
            float g0[3] = {0.0f, 0.0f, 0.0f}, u0[3] = {0.0f, 0.0f, 0.0f};
            float g1[3] = {0.0f, 0.0f, 0.0f}, u1[3] = {0.0f, 0.0f, 0.0f};
            for (ushort kb = 0u; kb < 36u; ++kb) {
                const uint64_t pair_pkt = (uint64_t(n_blk) * 36u + uint64_t(kb)) * 2u;
                device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uint32_t* gw = reinterpret_cast<device const uint32_t*>(g_pkt);
                device const uint32_t* uw = reinterpret_cast<device const uint32_t*>(u_pkt);
                const uint32_t gw0 = gw[r0 * 8u + lane8], uw0 = uw[r0 * 8u + lane8];
                const uint32_t gw1 = gw[r1 * 8u + lane8], uw1 = uw[r1 * 8u + lane8];
                const float gs0 = ink5_e4m3_to_float_2m8(g_pkt[1024u + r0 * 4u + sc_idx]);
                const float us0 = ink5_e4m3_to_float_2m8(u_pkt[1024u + r0 * 4u + sc_idx]);
                const float gs1 = ink5_e4m3_to_float_2m8(g_pkt[1024u + r1 * 4u + sc_idx]);
                const float us1 = ink5_e4m3_to_float_2m8(u_pkt[1024u + r1 * 4u + sc_idx]);
                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;
                for (ushort t = 0u; t < m_e; ++t) {
                    threadgroup const bfloat4* xt4 = reinterpret_cast<threadgroup const bfloat4*>(x_tg + uint32_t(t) * INK5_D_MODEL);
                    const float4 xa = ink5_bf16x4_to_float4(xt4[k_vec4]);
                    const float4 xb = ink5_bf16x4_to_float4(xt4[k_vec4 + 1u]);
                    g0[t] += ink5_nvfp4_u32_dot_vec(gw0, xa, xb) * gs0;
                    u0[t] += ink5_nvfp4_u32_dot_vec(uw0, xa, xb) * us0;
                    g1[t] += ink5_nvfp4_u32_dot_vec(gw1, xa, xb) * gs1;
                    u1[t] += ink5_nvfp4_u32_dot_vec(uw1, xa, xb) * us1;
                }
            }
            for (ushort t = 0u; t < m_e; ++t) {
                float gv0 = ink5_lane8_sum_f32(g0[t]) * outer_w13;
                float uv0 = ink5_lane8_sum_f32(u0[t]) * outer_w13;
                float gv1 = ink5_lane8_sum_f32(g1[t]) * outer_w13;
                float uv1 = ink5_lane8_sum_f32(u1[t]) * outer_w13;
                if (lane8 == 0u) {
                    h_tg[uint32_t(t) * INK5_D_FF + uint32_t(n_blk) * 32u + uint32_t(r0)] = bfloat(ink5_softcapped_swiglu(gv0, uv0));
                    h_tg[uint32_t(t) * INK5_D_FF + uint32_t(n_blk) * 32u + uint32_t(r1)] = bfloat(ink5_softcapped_swiglu(gv1, uv1));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Fused Down projection directly from h_tg -> moe_slot_buf
        for (ushort n_blk = 0u; n_blk < 72u; ++n_blk) {
            float d0[3] = {0.0f, 0.0f, 0.0f}, d1[3] = {0.0f, 0.0f, 0.0f};
            for (ushort kb = 0u; kb < 18u; ++kb) {
                device const uchar* pkt = exp_w2 + (uint64_t(n_blk) * 18u + uint64_t(kb)) * uint64_t(INK5_NVFP4_PKT_BYTES);
                device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
                const uint32_t wv0 = w32[r0 * 8u + lane8];
                const uint32_t wv1 = w32[r1 * 8u + lane8];
                const float s0 = ink5_e4m3_to_float_2m8(pkt[1024u + r0 * 4u + sc_idx]);
                const float s1 = ink5_e4m3_to_float_2m8(pkt[1024u + r1 * 4u + sc_idx]);
                const ushort k_vec4 = (kb * 64u + lane8 * 8u) >> 2;
                for (ushort t = 0u; t < m_e; ++t) {
                    threadgroup const bfloat4* ht4 = reinterpret_cast<threadgroup const bfloat4*>(h_tg + uint32_t(t) * INK5_D_FF);
                    const float4 ha = ink5_bf16x4_to_float4(ht4[k_vec4]);
                    const float4 hb = ink5_bf16x4_to_float4(ht4[k_vec4 + 1u]);
                    d0[t] += ink5_nvfp4_u32_dot_vec(wv0, ha, hb) * s0;
                    d1[t] += ink5_nvfp4_u32_dot_vec(wv1, ha, hb) * s1;
                }
            }
            for (ushort t = 0u; t < m_e; ++t) {
                float ov0 = ink5_lane8_sum_f32(d0[t]) * outer_w2;
                float ov1 = ink5_lane8_sum_f32(d1[t]) * outer_w2;
                if (lane8 == 0u) {
                    device bfloat* dst = moe_slot_buf + uint64_t(pair_idx[t]) * INK5_D_MODEL;
                    dst[uint32_t(n_blk) * 32u + uint32_t(r0)] = bfloat(ov0);
                    dst[uint32_t(n_blk) * 32u + uint32_t(r1)] = bfloat(ov1);
                }
            }
        }
    } else {
        // MXFP8 or INT8-g64 64x64 packets
        const bool is_mxfp8 = (desc.expert_quant_format == INK5_EXPERT_FMT_MXFP8_64x64);
        const ushort sub    = lane >> 4;
        const ushort lane16 = lane & 15u;
        const ushort ue_idx = lane16 >> 3;

        // Phase 2: Gate + Up + Softcapped SwiGLU -> h_tg
        for (ushort n_blk = 0u; n_blk < 18u; ++n_blk) {
            for (ushort rb = 0u; rb < 8u; rb += 4u) {
                float acc_g[4][3];
                float acc_u[4][3];
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (ushort t = 0u; t < 3u; ++t) {
                        acc_g[j][t] = 0.0f;
                        acc_u[j][t] = 0.0f;
                    }
                }
                for (ushort kb = 0u; kb < 36u; ++kb) {
                    const uint64_t pair_pkt = (uint64_t(n_blk) * 36u + uint64_t(kb)) * 2u;
                    device const uchar* g_pkt = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                    device const uchar* u_pkt = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                    const ushort k_off = kb * 64u + lane16 * 4u;

                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const ushort lr = sgid * 16u + (rb + j) * 2u + sub;
                        float4 gw_f, uw_f;
                        if (is_mxfp8) {
                            gw_f = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(g_pkt)[lr * 16u + lane16]) *
                                   (ue8m0_to_float(g_pkt[4096u + lr * 2u + ue_idx]) * 256.0f);
                            uw_f = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(u_pkt)[lr * 16u + lane16]) *
                                   (ue8m0_to_float(u_pkt[4096u + lr * 2u + ue_idx]) * 256.0f);
                        } else {
                            char4 g4 = reinterpret_cast<device const char4*>(g_pkt)[lr * 16u + lane16];
                            char4 u4 = reinterpret_cast<device const char4*>(u_pkt)[lr * 16u + lane16];
                            float gs = float(reinterpret_cast<device const half*>(g_pkt + 4096u)[lr]);
                            float us = float(reinterpret_cast<device const half*>(u_pkt + 4096u)[lr]);
                            gw_f = float4(float(g4.x), float(g4.y), float(g4.z), float(g4.w)) * gs;
                            uw_f = float4(float(u4.x), float(u4.y), float(u4.z), float(u4.w)) * us;
                        }
                        for (ushort t = 0u; t < m_e; ++t) {
                            threadgroup const bfloat* xt = x_tg + uint32_t(t) * INK5_D_MODEL + k_off;
                            float4 xv = float4(float(xt[0]), float(xt[1]), float(xt[2]), float(xt[3]));
                            acc_g[j][t] += dot(xv, gw_f);
                            acc_u[j][t] += dot(xv, uw_f);
                        }
                    }
                }
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint32_t out_c = uint32_t(n_blk) * 64u + uint32_t(sgid * 16u + (rb + j) * 2u + sub);
                    for (ushort t = 0u; t < m_e; ++t) {
                        float gv = ink5_lane16_sum_f32(acc_g[j][t]);
                        float uv = ink5_lane16_sum_f32(acc_u[j][t]);
                        if (lane16 == 0u) {
                            h_tg[uint32_t(t) * INK5_D_FF + out_c] = bfloat(ink5_softcapped_swiglu(gv, uv));
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Fused Down projection from h_tg -> moe_slot_buf
        for (ushort n_blk = 0u; n_blk < 36u; ++n_blk) {
            for (ushort rb = 0u; rb < 8u; rb += 4u) {
                float acc_d[4][3];
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    #pragma unroll
                    for (ushort t = 0u; t < 3u; ++t) {
                        acc_d[j][t] = 0.0f;
                    }
                }
                for (ushort kb = 0u; kb < 18u; ++kb) {
                    device const uchar* pkt = exp_w2 + (uint64_t(n_blk) * 18u + uint64_t(kb)) * uint64_t(INK5_MXFP8_PKT_BYTES);
                    const ushort k_off = kb * 64u + lane16 * 4u;
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const ushort lr = sgid * 16u + (rb + j) * 2u + sub;
                        float4 wf;
                        if (is_mxfp8) {
                            wf = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(pkt)[lr * 16u + lane16]) *
                                 (ue8m0_to_float(pkt[4096u + lr * 2u + ue_idx]) * 256.0f);
                        } else {
                            char4 w4 = reinterpret_cast<device const char4*>(pkt)[lr * 16u + lane16];
                            float s  = float(reinterpret_cast<device const half*>(pkt + 4096u)[lr]);
                            wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)) * s;
                        }
                        for (ushort t = 0u; t < m_e; ++t) {
                            threadgroup const bfloat* ht = h_tg + uint32_t(t) * INK5_D_FF + k_off;
                            float4 hv = float4(float(ht[0]), float(ht[1]), float(ht[2]), float(ht[3]));
                            acc_d[j][t] += dot(hv, wf);
                        }
                    }
                }
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint32_t out_c = uint32_t(n_blk) * 64u + uint32_t(sgid * 16u + (rb + j) * 2u + sub);
                    for (ushort t = 0u; t < m_e; ++t) {
                        float dv = ink5_lane16_sum_f32(acc_d[j][t]);
                        if (lane16 == 0u) {
                            moe_slot_buf[uint64_t(pair_idx[t]) * INK5_D_MODEL + out_c] = bfloat(dv);
                        }
                    }
                }
            }
        }
    }
}

kernel void inkling_moe_cold_tgem_swiglu(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint   tgid_x [[threadgroup_position_in_grid]],
    ushort tid    [[thread_index_in_threadgroup]],
    ushort sgid   [[simdgroup_index_in_threadgroup]],
    ushort lane   [[thread_index_in_simdgroup]])
{
    (void)_gdesc;
    // Exact 20.25 KiB TGEM (13.50 KiB + 6.75 KiB <= 32 KiB limit, bfloat4-aligned!)
    threadgroup bfloat4 x_tg4[3 * (INK5_D_MODEL / 4)];
    threadgroup bfloat4 h_tg4[3 * (INK5_D_FF / 4)];
    moe_cold_tgem_swiglu_impl(desc, args, moe_slot_buf, tgid_x, tid, sgid, lane,
                              reinterpret_cast<threadgroup bfloat*>(x_tg4),
                              reinterpret_cast<threadgroup bfloat*>(h_tg4));
}

kernel void moe_cold_tgem_swiglu(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint   tgid_x [[threadgroup_position_in_grid]],
    ushort tid    [[thread_index_in_threadgroup]],
    ushort sgid   [[simdgroup_index_in_threadgroup]],
    ushort lane   [[thread_index_in_simdgroup]])
{
    (void)_gdesc;
    threadgroup bfloat4 x_tg4[3 * (INK5_D_MODEL / 4)];
    threadgroup bfloat4 h_tg4[3 * (INK5_D_FF / 4)];
    moe_cold_tgem_swiglu_impl(desc, args, moe_slot_buf, tgid_x, tid, sgid, lane,
                              reinterpret_cast<threadgroup bfloat*>(x_tg4),
                              reinterpret_cast<threadgroup bfloat*>(h_tg4));
}

// =============================================================================
// 4. B >= 9 / PREFILL INDIRECT REGIME — UNIFIED SPLIT-N 2-PASS COLD + MEDIUM (1 <= m_e <= 8)
//    Grid.y == 18: Phase 1 Gate+Up+SwiGLU (18 x 64-col blocks = 1152 -> args.va_moe_h_ff)
//    Grid.y == 36: Phase 2 Down           (36 x 64-col blocks = 2304 -> moe_slot_buf)
//    Grid.y ==  1: Legacy combined Phase 1 + Phase 2 fallback (via args.va_moe_h_ff)
//    TGEM: ONLY 4.0 KiB (x_k_tg4[8*32]) -> 8 TGs/core = 32/32 warps/core (100% max occupancy)!
// =============================================================================

inline void moe_medium_simd_gemm_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup float4* x_tg4) // 8 * 32 * 16 B = 4,096 B (4.0 KiB exact)
{
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    const bool is_split_cm = (tgs.y == 18u || tgs.y == 36u);
    const uint32_t max_experts = is_split_cm
                                     ? (plan->num_med_experts + plan->num_cold_experts)
                                     : plan->num_med_experts;
    if (tgid.x >= max_experts) {
        return;
    }

    device const uint32_t* counts  = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* offsets = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
    device const uint32_t* slots   = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
    device const uint32_t* eids    = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);
    device const bfloat*   moe_in  = ink5_as_cptr<bfloat>(args.va_moe_in);
    device bfloat*         h_ff    = ink5_as_ptr<bfloat>(args.va_moe_h_ff);

    const uint32_t eid  = eids[plan->num_hot_experts + tgid.x];
    const ushort   m_e  = ushort(min(counts[eid], uint32_t(INK5_MOE_MED_MAX_TOKENS)));
    const uint32_t off0 = offsets[eid];
    if (m_e == 0u) {
        return;
    }

    uint32_t pair_idx[8];
    uint32_t tok_idx[8];
    for (ushort t = 0u; t < m_e; ++t) {
        pair_idx[t] = slots[off0 + uint32_t(t)];
        tok_idx[t]  = pair_idx[t] >> 3;
    }

    device const uchar* exp_w13 = ink5_as_cptr<uchar>(desc.va_experts_w13) +
                                  uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);
    device const uchar* exp_w2  = ink5_as_cptr<uchar>(desc.va_experts_w2) +
                                  uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);

    const bool run_phase1 = (tgs.y == 18u || tgs.y == 1u);
    const bool run_phase2 = (tgs.y == 36u || tgs.y == 1u);
    const ushort p1_begin = (tgs.y == 18u) ? ushort(tgid.y) : 0u;
    const ushort p1_end   = (tgs.y == 18u) ? ushort(tgid.y + 1u) : 18u;
    const ushort p2_begin = (tgs.y == 36u) ? ushort(tgid.y) : 0u;
    const ushort p2_end   = (tgs.y == 36u) ? ushort(tgid.y + 1u) : 36u;
    const ushort n_vec4   = m_e * 32u; // 128 K-elements (32 float4) per token

    if (desc.expert_quant_format == INK5_EXPERT_FMT_NVFP4_32x64) {
        const float outer_w13 = ink5_as_cptr<float>(desc.va_experts_w13_outer_scale)[eid] * 4194304.0f;
        const float outer_w2  = ink5_as_cptr<float>(desc.va_experts_w2_outer_scale)[eid] * 4194304.0f;
        const ushort row_in_sg = lane >> 3;
        const ushort lane8     = lane & 7u;
        const ushort sc_idx    = lane8 >> 1;
        const ushort r0        = sgid * 8u + row_in_sg;
        const ushort r1        = r0 + 4u;
        const ushort k_vec4    = lane8 * 2u;
        const ushort w_idx0    = r0 * 8u + lane8;
        const ushort w_idx1    = r1 * 8u + lane8;
        const ushort s_idx0    = r0 * 4u + sc_idx;
        const ushort s_idx1    = r1 * 4u + sc_idx;

        // Phase 1: Gate + Up + Softcapped SwiGLU -> args.va_moe_h_ff (18 x 64-col blocks = 1152)
        // Stages 128 K-elems (kb, kb+1) per barrier via coalesced bfloat4 -> float4 (-50% barriers, 2x DRAM MLP!).
        if (run_phase1) {
            for (ushort n_blk64 = p1_begin; n_blk64 < p1_end; ++n_blk64) {
                for (ushort sub_nb = 0u; sub_nb < 2u; ++sub_nb) {
                    const ushort nb = n_blk64 * 2u + sub_nb;
                    float acc_g0[8] = {0,0,0,0,0,0,0,0};
                    float acc_u0[8] = {0,0,0,0,0,0,0,0};
                    float acc_g1[8] = {0,0,0,0,0,0,0,0};
                    float acc_u1[8] = {0,0,0,0,0,0,0,0};

                    for (ushort kb = 0u; kb < 36u; kb += 2u) {
                        for (ushort idx = tid; idx < n_vec4; idx += 128u) {
                            const ushort t   = idx >> 5;
                            const ushort lk4 = idx & 31u;
                            device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
                                moe_in + uint64_t(tok_idx[t]) * INK5_D_MODEL + uint32_t(kb) * 64u);
                            x_tg4[idx] = ink5_bf16x4_to_float4(src4[lk4]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const uint64_t pair_pkt = (uint64_t(nb) * 36u + uint64_t(kb)) * 2u;
                        device const uchar* g_pkt_a = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                        device const uchar* u_pkt_a = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                        device const uchar* g_pkt_b = exp_w13 + (pair_pkt + 2u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                        device const uchar* u_pkt_b = exp_w13 + (pair_pkt + 3u) * uint64_t(INK5_NVFP4_PKT_BYTES);

                        const uint32_t gw0_a = reinterpret_cast<device const uint32_t*>(g_pkt_a)[w_idx0];
                        const uint32_t uw0_a = reinterpret_cast<device const uint32_t*>(u_pkt_a)[w_idx0];
                        const float    gs0_a = ink5_e4m3_to_float_2m8(g_pkt_a[1024u + s_idx0]);
                        const float    us0_a = ink5_e4m3_to_float_2m8(u_pkt_a[1024u + s_idx0]);

                        const uint32_t gw1_a = reinterpret_cast<device const uint32_t*>(g_pkt_a)[w_idx1];
                        const uint32_t uw1_a = reinterpret_cast<device const uint32_t*>(u_pkt_a)[w_idx1];
                        const float    gs1_a = ink5_e4m3_to_float_2m8(g_pkt_a[1024u + s_idx1]);
                        const float    us1_a = ink5_e4m3_to_float_2m8(u_pkt_a[1024u + s_idx1]);

                        const uint32_t gw0_b = reinterpret_cast<device const uint32_t*>(g_pkt_b)[w_idx0];
                        const uint32_t uw0_b = reinterpret_cast<device const uint32_t*>(u_pkt_b)[w_idx0];
                        const float    gs0_b = ink5_e4m3_to_float_2m8(g_pkt_b[1024u + s_idx0]);
                        const float    us0_b = ink5_e4m3_to_float_2m8(u_pkt_b[1024u + s_idx0]);

                        const uint32_t gw1_b = reinterpret_cast<device const uint32_t*>(g_pkt_b)[w_idx1];
                        const uint32_t uw1_b = reinterpret_cast<device const uint32_t*>(u_pkt_b)[w_idx1];
                        const float    gs1_b = ink5_e4m3_to_float_2m8(g_pkt_b[1024u + s_idx1]);
                        const float    us1_b = ink5_e4m3_to_float_2m8(u_pkt_b[1024u + s_idx1]);

                        for (ushort t = 0u; t < m_e; ++t) {
                            threadgroup const float4* xt4 = x_tg4 + t * 32u;
                            const float4 xa0 = xt4[k_vec4];
                            const float4 xa1 = xt4[k_vec4 + 1u];
                            acc_g0[t] += ink5_nvfp4_u32_dot_vec(gw0_a, xa0, xa1) * gs0_a;
                            acc_u0[t] += ink5_nvfp4_u32_dot_vec(uw0_a, xa0, xa1) * us0_a;
                            acc_g1[t] += ink5_nvfp4_u32_dot_vec(gw1_a, xa0, xa1) * gs1_a;
                            acc_u1[t] += ink5_nvfp4_u32_dot_vec(uw1_a, xa0, xa1) * us1_a;

                            const float4 xb0 = xt4[16u + k_vec4];
                            const float4 xb1 = xt4[16u + k_vec4 + 1u];
                            acc_g0[t] += ink5_nvfp4_u32_dot_vec(gw0_b, xb0, xb1) * gs0_b;
                            acc_u0[t] += ink5_nvfp4_u32_dot_vec(uw0_b, xb0, xb1) * us0_b;
                            acc_g1[t] += ink5_nvfp4_u32_dot_vec(gw1_b, xb0, xb1) * gs1_b;
                            acc_u1[t] += ink5_nvfp4_u32_dot_vec(uw1_b, xb0, xb1) * us1_b;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    const uint32_t out_c0 = uint32_t(nb) * 32u + uint32_t(r0);
                    const uint32_t out_c1 = uint32_t(nb) * 32u + uint32_t(r1);
                    for (ushort t = 0u; t < m_e; ++t) {
                        float g0 = ink5_lane8_sum_f32(acc_g0[t]) * outer_w13;
                        float u0 = ink5_lane8_sum_f32(acc_u0[t]) * outer_w13;
                        float g1 = ink5_lane8_sum_f32(acc_g1[t]) * outer_w13;
                        float u1 = ink5_lane8_sum_f32(acc_u1[t]) * outer_w13;
                        if (lane8 == 0u) {
                            const uint32_t h_row   = is_split_cm ? (off0 + uint32_t(t)) : pair_idx[t];
                            const uint64_t row_off = uint64_t(h_row) * INK5_D_FF;
                            h_ff[row_off + out_c0] = bfloat(ink5_softcapped_swiglu(g0, u0));
                            h_ff[row_off + out_c1] = bfloat(ink5_softcapped_swiglu(g1, u1));
                        }
                    }
                }
            }
            if (!run_phase2) {
                return;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        // Phase 2: Down projection from args.va_moe_h_ff -> moe_slot_buf (36 x 64-col blocks = 2304)
        // Stages 128 K-elems (kb, kb+1) ONCE across BOTH 32-row sub-blocks nb0 & nb1 (9 K-steps!).
        if (run_phase2) {
            for (ushort n_blk64 = p2_begin; n_blk64 < p2_end; ++n_blk64) {
                const ushort nb0 = n_blk64 * 2u;
                const ushort nb1 = nb0 + 1u;
                float acc_d00[8] = {0,0,0,0,0,0,0,0};
                float acc_d01[8] = {0,0,0,0,0,0,0,0};
                float acc_d10[8] = {0,0,0,0,0,0,0,0};
                float acc_d11[8] = {0,0,0,0,0,0,0,0};

                for (ushort kb = 0u; kb < 18u; kb += 2u) {
                    for (ushort idx = tid; idx < n_vec4; idx += 128u) {
                        const ushort t   = idx >> 5;
                        const ushort lk4 = idx & 31u;
                        const uint32_t h_row = is_split_cm ? (off0 + uint32_t(t)) : pair_idx[t];
                        device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
                            h_ff + uint64_t(h_row) * INK5_D_FF + uint32_t(kb) * 64u);
                        x_tg4[idx] = ink5_bf16x4_to_float4(src4[lk4]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint64_t pkt0_base = uint64_t(nb0) * 18u + uint64_t(kb);
                    const uint64_t pkt1_base = uint64_t(nb1) * 18u + uint64_t(kb);
                    device const uchar* pkt0_a = exp_w2 + (pkt0_base + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                    device const uchar* pkt0_b = exp_w2 + (pkt0_base + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                    device const uchar* pkt1_a = exp_w2 + (pkt1_base + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES);
                    device const uchar* pkt1_b = exp_w2 + (pkt1_base + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES);

                    const uint32_t w00_a = reinterpret_cast<device const uint32_t*>(pkt0_a)[w_idx0];
                    const uint32_t w01_a = reinterpret_cast<device const uint32_t*>(pkt0_a)[w_idx1];
                    const float    s00_a = ink5_e4m3_to_float_2m8(pkt0_a[1024u + s_idx0]);
                    const float    s01_a = ink5_e4m3_to_float_2m8(pkt0_a[1024u + s_idx1]);

                    const uint32_t w10_a = reinterpret_cast<device const uint32_t*>(pkt1_a)[w_idx0];
                    const uint32_t w11_a = reinterpret_cast<device const uint32_t*>(pkt1_a)[w_idx1];
                    const float    s10_a = ink5_e4m3_to_float_2m8(pkt1_a[1024u + s_idx0]);
                    const float    s11_a = ink5_e4m3_to_float_2m8(pkt1_a[1024u + s_idx1]);

                    const uint32_t w00_b = reinterpret_cast<device const uint32_t*>(pkt0_b)[w_idx0];
                    const uint32_t w01_b = reinterpret_cast<device const uint32_t*>(pkt0_b)[w_idx1];
                    const float    s00_b = ink5_e4m3_to_float_2m8(pkt0_b[1024u + s_idx0]);
                    const float    s01_b = ink5_e4m3_to_float_2m8(pkt0_b[1024u + s_idx1]);

                    const uint32_t w10_b = reinterpret_cast<device const uint32_t*>(pkt1_b)[w_idx0];
                    const uint32_t w11_b = reinterpret_cast<device const uint32_t*>(pkt1_b)[w_idx1];
                    const float    s10_b = ink5_e4m3_to_float_2m8(pkt1_b[1024u + s_idx0]);
                    const float    s11_b = ink5_e4m3_to_float_2m8(pkt1_b[1024u + s_idx1]);

                    for (ushort t = 0u; t < m_e; ++t) {
                        threadgroup const float4* ht4 = x_tg4 + t * 32u;
                        const float4 ha0 = ht4[k_vec4];
                        const float4 ha1 = ht4[k_vec4 + 1u];
                        acc_d00[t] += ink5_nvfp4_u32_dot_vec(w00_a, ha0, ha1) * s00_a;
                        acc_d01[t] += ink5_nvfp4_u32_dot_vec(w01_a, ha0, ha1) * s01_a;
                        acc_d10[t] += ink5_nvfp4_u32_dot_vec(w10_a, ha0, ha1) * s10_a;
                        acc_d11[t] += ink5_nvfp4_u32_dot_vec(w11_a, ha0, ha1) * s11_a;

                        const float4 hb0 = ht4[16u + k_vec4];
                        const float4 hb1 = ht4[16u + k_vec4 + 1u];
                        acc_d00[t] += ink5_nvfp4_u32_dot_vec(w00_b, hb0, hb1) * s00_b;
                        acc_d01[t] += ink5_nvfp4_u32_dot_vec(w01_b, hb0, hb1) * s01_b;
                        acc_d10[t] += ink5_nvfp4_u32_dot_vec(w10_b, hb0, hb1) * s10_b;
                        acc_d11[t] += ink5_nvfp4_u32_dot_vec(w11_b, hb0, hb1) * s11_b;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const uint32_t out_c00 = uint32_t(nb0) * 32u + uint32_t(r0);
                const uint32_t out_c01 = uint32_t(nb0) * 32u + uint32_t(r1);
                const uint32_t out_c10 = uint32_t(nb1) * 32u + uint32_t(r0);
                const uint32_t out_c11 = uint32_t(nb1) * 32u + uint32_t(r1);
                for (ushort t = 0u; t < m_e; ++t) {
                    float d00 = ink5_lane8_sum_f32(acc_d00[t]) * outer_w2;
                    float d01 = ink5_lane8_sum_f32(acc_d01[t]) * outer_w2;
                    float d10 = ink5_lane8_sum_f32(acc_d10[t]) * outer_w2;
                    float d11 = ink5_lane8_sum_f32(acc_d11[t]) * outer_w2;
                    if (lane8 == 0u) {
                        const uint64_t row_off = uint64_t(pair_idx[t]) * INK5_D_MODEL;
                        moe_slot_buf[row_off + out_c00] = bfloat(d00);
                        moe_slot_buf[row_off + out_c01] = bfloat(d01);
                        moe_slot_buf[row_off + out_c10] = bfloat(d10);
                        moe_slot_buf[row_off + out_c11] = bfloat(d11);
                    }
                }
            }
        }
    } else {
        const bool is_mxfp8 = (desc.expert_quant_format == INK5_EXPERT_FMT_MXFP8_64x64);
        const ushort sub    = lane >> 4;
        const ushort lane16 = lane & 15u;
        const ushort ue_idx = lane16 >> 3;

        // Phase 1: Gate + Up + Softcapped SwiGLU -> args.va_moe_h_ff (18 x 64-col blocks = 1152)
        if (run_phase1) {
            for (ushort n_blk = p1_begin; n_blk < p1_end; ++n_blk) {
                for (ushort rb = 0u; rb < 8u; rb += 2u) {
                    float acc_g[2][8];
                    float acc_u[2][8];
                    #pragma unroll
                    for (ushort j = 0u; j < 2u; ++j) {
                        #pragma unroll
                        for (ushort t = 0u; t < 8u; ++t) {
                            acc_g[j][t] = 0.0f;
                            acc_u[j][t] = 0.0f;
                        }
                    }
                    for (ushort kb = 0u; kb < 36u; kb += 2u) {
                        for (ushort idx = tid; idx < n_vec4; idx += 128u) {
                            const ushort t   = idx >> 5;
                            const ushort lk4 = idx & 31u;
                            device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
                                moe_in + uint64_t(tok_idx[t]) * INK5_D_MODEL + uint32_t(kb) * 64u);
                            x_tg4[idx] = ink5_bf16x4_to_float4(src4[lk4]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const uint64_t pair_pkt = (uint64_t(n_blk) * 36u + uint64_t(kb)) * 2u;
                        device const uchar* g_pkt_a = exp_w13 + (pair_pkt + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                        device const uchar* u_pkt_a = exp_w13 + (pair_pkt + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                        device const uchar* g_pkt_b = exp_w13 + (pair_pkt + 2u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                        device const uchar* u_pkt_b = exp_w13 + (pair_pkt + 3u) * uint64_t(INK5_MXFP8_PKT_BYTES);

                        #pragma unroll
                        for (ushort j = 0u; j < 2u; ++j) {
                            const ushort lr    = sgid * 16u + (rb + j) * 2u + sub;
                            const ushort w_idx = lr * 16u + lane16;
                            float4 gw_a, uw_a, gw_b, uw_b;
                            if (is_mxfp8) {
                                const ushort s_idx = 4096u + lr * 2u + ue_idx;
                                gw_a = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(g_pkt_a)[w_idx]) *
                                       (ue8m0_to_float(g_pkt_a[s_idx]) * 256.0f);
                                uw_a = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(u_pkt_a)[w_idx]) *
                                       (ue8m0_to_float(u_pkt_a[s_idx]) * 256.0f);
                                gw_b = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(g_pkt_b)[w_idx]) *
                                       (ue8m0_to_float(g_pkt_b[s_idx]) * 256.0f);
                                uw_b = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(u_pkt_b)[w_idx]) *
                                       (ue8m0_to_float(u_pkt_b[s_idx]) * 256.0f);
                            } else {
                                const char4 g4_a = reinterpret_cast<device const char4*>(g_pkt_a)[w_idx];
                                const char4 u4_a = reinterpret_cast<device const char4*>(u_pkt_a)[w_idx];
                                const float gs_a = float(reinterpret_cast<device const half*>(g_pkt_a + 4096u)[lr]);
                                const float us_a = float(reinterpret_cast<device const half*>(u_pkt_a + 4096u)[lr]);
                                const char4 g4_b = reinterpret_cast<device const char4*>(g_pkt_b)[w_idx];
                                const char4 u4_b = reinterpret_cast<device const char4*>(u_pkt_b)[w_idx];
                                const float gs_b = float(reinterpret_cast<device const half*>(g_pkt_b + 4096u)[lr]);
                                const float us_b = float(reinterpret_cast<device const half*>(u_pkt_b + 4096u)[lr]);
                                gw_a = float4(float(g4_a.x), float(g4_a.y), float(g4_a.z), float(g4_a.w)) * gs_a;
                                uw_a = float4(float(u4_a.x), float(u4_a.y), float(u4_a.z), float(u4_a.w)) * us_a;
                                gw_b = float4(float(g4_b.x), float(g4_b.y), float(g4_b.z), float(g4_b.w)) * gs_b;
                                uw_b = float4(float(u4_b.x), float(u4_b.y), float(u4_b.z), float(u4_b.w)) * us_b;
                            }
                            for (ushort t = 0u; t < m_e; ++t) {
                                threadgroup const float4* xt4 = x_tg4 + t * 32u;
                                const float4 xva = xt4[lane16];
                                const float4 xvb = xt4[16u + lane16];
                                acc_g[j][t] += dot(xva, gw_a);
                                acc_u[j][t] += dot(xva, uw_a);
                                acc_g[j][t] += dot(xvb, gw_b);
                                acc_u[j][t] += dot(xvb, uw_b);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    #pragma unroll
                    for (ushort j = 0u; j < 2u; ++j) {
                        const uint32_t out_c = uint32_t(n_blk) * 64u + uint32_t(sgid * 16u + (rb + j) * 2u + sub);
                        for (ushort t = 0u; t < m_e; ++t) {
                            float gv = ink5_lane16_sum_f32(acc_g[j][t]);
                            float uv = ink5_lane16_sum_f32(acc_u[j][t]);
                            if (lane16 == 0u) {
                                const uint32_t h_row = is_split_cm ? (off0 + uint32_t(t)) : pair_idx[t];
                                h_ff[uint64_t(h_row) * INK5_D_FF + out_c] = bfloat(ink5_softcapped_swiglu(gv, uv));
                            }
                        }
                    }
                }
            }
            if (!run_phase2) {
                return;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        // Phase 2: Down projection from args.va_moe_h_ff -> moe_slot_buf (36 x 64-col blocks = 2304)
        if (run_phase2) {
            for (ushort n_blk = p2_begin; n_blk < p2_end; ++n_blk) {
                for (ushort rb = 0u; rb < 8u; rb += 2u) {
                    float acc_d[2][8];
                    #pragma unroll
                    for (ushort j = 0u; j < 2u; ++j) {
                        #pragma unroll
                        for (ushort t = 0u; t < 8u; ++t) {
                            acc_d[j][t] = 0.0f;
                        }
                    }
                    for (ushort kb = 0u; kb < 18u; kb += 2u) {
                        for (ushort idx = tid; idx < n_vec4; idx += 128u) {
                            const ushort t   = idx >> 5;
                            const ushort lk4 = idx & 31u;
                            const uint32_t h_row = is_split_cm ? (off0 + uint32_t(t)) : pair_idx[t];
                            device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
                                h_ff + uint64_t(h_row) * INK5_D_FF + uint32_t(kb) * 64u);
                            x_tg4[idx] = ink5_bf16x4_to_float4(src4[lk4]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const uint64_t pkt_base = uint64_t(n_blk) * 18u + uint64_t(kb);
                        device const uchar* pkt_a = exp_w2 + (pkt_base + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES);
                        device const uchar* pkt_b = exp_w2 + (pkt_base + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES);

                        float4 wf_a[2], wf_b[2];
                        #pragma unroll
                        for (ushort j = 0u; j < 2u; ++j) {
                            const ushort lr    = sgid * 16u + (rb + j) * 2u + sub;
                            const ushort w_idx = lr * 16u + lane16;
                            if (is_mxfp8) {
                                const ushort s_idx = 4096u + lr * 2u + ue_idx;
                                wf_a[j] = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(pkt_a)[w_idx]) *
                                          (ue8m0_to_float(pkt_a[s_idx]) * 256.0f);
                                wf_b[j] = ink5_e4m3x4_to_float4_2m8(reinterpret_cast<device const uchar4*>(pkt_b)[w_idx]) *
                                          (ue8m0_to_float(pkt_b[s_idx]) * 256.0f);
                            } else {
                                const char4 wa = reinterpret_cast<device const char4*>(pkt_a)[w_idx];
                                const char4 wb = reinterpret_cast<device const char4*>(pkt_b)[w_idx];
                                const float sa = float(reinterpret_cast<device const half*>(pkt_a + 4096u)[lr]);
                                const float sb = float(reinterpret_cast<device const half*>(pkt_b + 4096u)[lr]);
                                wf_a[j] = float4(float(wa.x), float(wa.y), float(wa.z), float(wa.w)) * sa;
                                wf_b[j] = float4(float(wb.x), float(wb.y), float(wb.z), float(wb.w)) * sb;
                            }
                        }
                        for (ushort t = 0u; t < m_e; ++t) {
                            threadgroup const float4* ht4 = x_tg4 + t * 32u;
                            const float4 hva = ht4[lane16];
                            const float4 hvb = ht4[16u + lane16];
                            acc_d[0][t] += dot(hva, wf_a[0]);
                            acc_d[1][t] += dot(hva, wf_a[1]);
                            acc_d[0][t] += dot(hvb, wf_b[0]);
                            acc_d[1][t] += dot(hvb, wf_b[1]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    #pragma unroll
                    for (ushort j = 0u; j < 2u; ++j) {
                        const uint32_t out_c = uint32_t(n_blk) * 64u + uint32_t(sgid * 16u + (rb + j) * 2u + sub);
                        for (ushort t = 0u; t < m_e; ++t) {
                            float dv = ink5_lane16_sum_f32(acc_d[j][t]);
                            if (lane16 == 0u) {
                                moe_slot_buf[uint64_t(pair_idx[t]) * INK5_D_MODEL + out_c] = bfloat(dv);
                            }
                        }
                    }
                }
            }
        }
    }
}

kernel void inkling_moe_medium_simd_gemm(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_gdesc;
    threadgroup float4 x_k_tg4[8 * 32]; // 4.0 KiB exact (8 TGs/core = 32/32 warps/core!)
    moe_medium_simd_gemm_impl(desc, args, moe_slot_buf, tgid, tgs, tid, sgid, lane, x_k_tg4);
}

kernel void moe_medium_simd_gemm(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_gdesc;
    threadgroup float4 x_k_tg4[8 * 32]; // 4.0 KiB exact (8 TGs/core = 32/32 warps/core!)
    moe_medium_simd_gemm_impl(desc, args, moe_slot_buf, tgid, tgs, tid, sgid, lane, x_k_tg4);
}

// =============================================================================
// 4b. HOT EXPERT CONTIGUOUS INPUT GATHER (0 B TGEM)
//     Grid: (M * 8, 1, 1)  |  TG: (128, 1, 1)
//     Pre-gathers Hot moe_in rows ONCE into dead moe_slot_buf[sorted_idx * 2304]
//     so Hot NA Phase 1 reads contiguous zero-copy device bfloat A (K_TILE=128)!
// =============================================================================
kernel void inkling_moe_gather_sorted_in(
    constant LayerDescriptor&      _desc        [[buffer(0)]],
    constant Ink5VisitArgs&        args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc       [[buffer(2)]],
    device bfloat*                 moe_slot_buf [[buffer(3)]],
    uint   tgid_x [[threadgroup_position_in_grid]],
    ushort tid    [[thread_index_in_threadgroup]])
{
    (void)_desc;
    (void)_gdesc;
    const uint32_t total_slots = args.num_tokens * INK5_TOP_K;
    if (tgid_x >= total_slots) {
        return;
    }
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    if (plan->num_hot_experts == 0u) {
        return;
    }
    device const uint32_t* sorted_slots = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
    device const uint32_t* counts       = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* topk_ids     = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);

    const uint32_t pair_idx = sorted_slots[tgid_x];
    const uint32_t eid      = topk_ids[pair_idx];
    if (counts[eid] < INK5_MOE_HOT_MIN_TOKENS) {
        return;
    }

    const uint32_t tok = pair_idx >> 3;
    device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
        ink5_as_cptr<bfloat>(args.va_moe_in) + uint64_t(tok) * INK5_D_MODEL);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        moe_slot_buf + uint64_t(tgid_x) * INK5_D_MODEL);

    constexpr ushort D_VEC4 = ushort(INK5_D_MODEL >> 2); // 576
    for (ushort i = tid; i < D_VEC4; i += 128u) {
        dst4[i] = src4[i];
    }
}

// =============================================================================
// 4c. DEDICATED ARENA 3 ONCE-PER-SLOT INT8 PRE-QUANTIZATION (16 B TGEM)
//     Grid: (M * 8, 1, 1)  |  TG: (128, 1, 1)
//     Isolated from inkling_moe_gather_sorted_in so B=16 / standard Prefill
//     keeps 0 B TGEM and minimal registers!
//       - phase2_hff_inplace == nullptr: Phase 1 gather+quant moe_in -> moe_slot_buf (int8_t + upper scales)
//       - phase2_hff_inplace != nullptr: Phase 2 in-place quant Hot h_ff -> int8_t[1152] + float @ +1152
// =============================================================================
kernel void inkling_moe_quantize_arena3_in(
    constant LayerDescriptor&      _desc              [[buffer(0)]],
    constant Ink5VisitArgs&        args               [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc             [[buffer(2)]],
    device bfloat*                 moe_slot_buf       [[buffer(3)]],
    device void*                   phase2_hff_inplace [[buffer(4)]],
    uint   tgid_x [[threadgroup_position_in_grid]],
    ushort tid    [[thread_index_in_threadgroup]],
    ushort sgid   [[simdgroup_index_in_threadgroup]],
    ushort lane   [[thread_index_in_simdgroup]])
{
    (void)_desc;
    (void)_gdesc;
    threadgroup float smem_red[4]; // 16 B exact
    const uint32_t total_slots = args.num_tokens * INK5_TOP_K;
    if (tgid_x >= total_slots) {
        return;
    }
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    if (plan->num_hot_experts == 0u || plan->use_arena3_int8 == 0u) {
        return;
    }
    device const uint32_t* sorted_slots = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots);
    device const uint32_t* counts       = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* topk_ids     = ink5_as_cptr<uint32_t>(args.va_router_topk_ids);

    const uint32_t pair_idx = sorted_slots[tgid_x];
    const uint32_t eid      = topk_ids[pair_idx];
    if (counts[eid] < INK5_MOE_HOT_MIN_TOKENS) {
        return;
    }

    if (phase2_hff_inplace == nullptr) {
        const uint32_t tok = pair_idx >> 3;
        device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
            ink5_as_cptr<bfloat>(args.va_moe_in) + uint64_t(tok) * INK5_D_MODEL);
        constexpr ushort D_VEC4 = ushort(INK5_D_MODEL >> 2); // 576
        float4 v4[5];
        float local_max = 0.0f;
        #pragma unroll
        for (ushort it = 0u; it < 5u; ++it) {
            const ushort i = tid + it * 128u;
            if (i < D_VEC4) {
                const float4 f = ink5_bf16x4_to_float4(src4[i]);
                v4[it] = f;
                const float4 af = fabs(f);
                local_max = max(local_max, max(max(af.x, af.y), max(af.z, af.w)));
            }
        }
        const float amax      = ink5_tg_max_f32(local_max, smem_red, sgid, lane, 4u);
        const float row_scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s     = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        device int8_t* slot_i8_base = reinterpret_cast<device int8_t*>(moe_slot_buf);
        device char4*  dst4 = reinterpret_cast<device char4*>(slot_i8_base + uint64_t(tgid_x) * INK5_D_MODEL);
        #pragma unroll
        for (ushort it = 0u; it < 5u; ++it) {
            const ushort i = tid + it * 128u;
            if (i < D_VEC4) {
                const float4 f = v4[it];
                dst4[i] = char4(
                    ink5_quant_int8_sym(f.x, inv_s),
                    ink5_quant_int8_sym(f.y, inv_s),
                    ink5_quant_int8_sym(f.z, inv_s),
                    ink5_quant_int8_sym(f.w, inv_s));
            }
        }
        if (tid == 0u) {
            device float* slot_scales = reinterpret_cast<device float*>(
                slot_i8_base + uint64_t(total_slots) * uint64_t(INK5_D_MODEL));
            slot_scales[tgid_x] = row_scale;
        }
    } else {
        device const bfloat4* h_row4 = reinterpret_cast<device const bfloat4*>(
            reinterpret_cast<device const bfloat*>(phase2_hff_inplace) + uint64_t(tgid_x) * INK5_D_FF);
        constexpr ushort FF_VEC4 = ushort(INK5_D_FF >> 2); // 288
        float4 v4[3];
        float local_max = 0.0f;
        #pragma unroll
        for (ushort it = 0u; it < 3u; ++it) {
            const ushort i = tid + it * 128u;
            if (i < FF_VEC4) {
                const float4 f = ink5_bf16x4_to_float4(h_row4[i]);
                v4[it] = f;
                const float4 af = fabs(f);
                local_max = max(local_max, max(max(af.x, af.y), max(af.z, af.w)));
            }
        }
        const float amax      = ink5_tg_max_f32(local_max, smem_red, sgid, lane, 4u);
        const float row_scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s     = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        device int8_t* row_i8 = reinterpret_cast<device int8_t*>(phase2_hff_inplace) + uint64_t(tgid_x) * 2304ull;
        device char4*  dst4   = reinterpret_cast<device char4*>(row_i8);
        #pragma unroll
        for (ushort it = 0u; it < 3u; ++it) {
            const ushort i = tid + it * 128u;
            if (i < FF_VEC4) {
                const float4 f = v4[it];
                dst4[i] = char4(
                    ink5_quant_int8_sym(f.x, inv_s),
                    ink5_quant_int8_sym(f.y, inv_s),
                    ink5_quant_int8_sym(f.z, inv_s),
                    ink5_quant_int8_sym(f.w, inv_s));
            }
        }
        if (tid == 0u) {
            *reinterpret_cast<device float*>(row_i8 + 1152ull) = row_scale;
        }
    }
}

// =============================================================================
// 5. B >= 6 / PREFILL INDIRECT REGIME — HOT EXPERTS (m_e >= 9, LPT-SORTED)
//    MANDATORY requiredThreadsPerThreadgroup = (128, 1, 1) [execution_simdgroups<4>]
//
//    Each indirect TG tgid_x in [0 .. plan->total_hot_tiles - 1] maps
//    deterministically onto (expert_id, m_tile_start, m_rem <= 64) in
//    LPT-descending order of bucket_expert_ids[0 .. num_hot_experts - 1].
//    Executes BOTH Phase 1 (Gate/Up + Softcapped SwiGLU -> SLC h_ff) and
//    Phase 2 (Down -> moe_slot_buf) with a TG-local device barrier between
//    phases and ZERO atomics.
// =============================================================================
#if defined(__HAVE_TENSOR__)

struct Ink5HotTileInfo {
    uint32_t expert_id;
    uint32_t slot_off;  // Start index into plan->va_sorted_token_slots
    uint32_t m_rem;     // 1..64 tokens in this M-tile
    bool     valid;
};

inline Ink5HotTileInfo ink5_resolve_hot_tile(
    uint32_t tgid_x,
    device const MoePlanHeader* plan)
{
    Ink5HotTileInfo info{0u, 0u, 0u, false};
    const uint32_t n_hot = plan->num_hot_experts;
    if (n_hot == 0u) {
        return info;
    }
    device const uint32_t* counts  = ink5_as_cptr<uint32_t>(plan->va_expert_counts);
    device const uint32_t* offsets = ink5_as_cptr<uint32_t>(plan->va_expert_offsets);
    device const uint32_t* eids    = ink5_as_cptr<uint32_t>(plan->va_bucket_expert_ids);

    uint32_t tile_cursor = 0u;
    for (uint32_t h = 0u; h < n_hot; ++h) {
        const uint32_t eid   = eids[h];
        const uint32_t m_e   = counts[eid];
        const uint32_t tiles = (m_e + 63u) >> 6;
        if (tgid_x < tile_cursor + tiles) {
            const uint32_t local_tile = tgid_x - tile_cursor;
            const uint32_t m_off      = local_tile * 64u;
            info.expert_id = eid;
            info.slot_off  = offsets[eid] + m_off;
            info.m_rem     = min(64u, m_e - m_off);
            info.valid     = true;
            return info;
        }
        tile_cursor += tiles;
    }
    return info;
}

// -----------------------------------------------------------------------------
// 5a. Hot NVFP4 (`exact` L0..L19): Split-N 2-Pass 64x64x64 NA (Exact 16.0 KiB TGEM -> 2 TGs/core)
//     requiredThreadsPerThreadgroup = (128, 1, 1)
//     Grid.y == 18: Phase 1 Gate+Up+SwiGLU (18 x 64-col blocks = 1152 -> h_ff)
//     Grid.y == 36: Phase 2 Down           (36 x 64-col blocks = 2304 -> moe_slot_buf)
//     Grid.y ==  1: Legacy combined Phase 1 + Phase 2 fallback
// -----------------------------------------------------------------------------
union Ink5HotNvfp4Tg {
    Ink5HotTileInfo init_tile;
    struct {
        half a[64 * 64];     // 8 KiB (legacy tgs.y == 1 fallback)
        half b[64 * 64];     // 8 KiB
    } ab;
    bfloat b_bf16[64 * 128]; // 16 KiB exact (K_TILE = 128 zero-copy-A bfloat x bfloat NA -> 2 TGs/core!)
    float  c[64 * 64];       // 16 KiB exact!
    float4 c4[64 * 16];      // 16 KiB exact (16-byte aligned vectorized epilogue loads!)
};
static_assert(sizeof(Ink5HotNvfp4Tg) == 16384u, "Ink5HotNvfp4Tg must be exact 16.0 KiB (2 TGs/core)");

inline void ink5_dequant_nvfp4_k128_to_tg_bf16(
    device const uchar* pkt0,       // [32][64] NVFP4 -> cols 0..63
    device const uchar* pkt1,       // [32][64] NVFP4 -> cols 64..127
    threadgroup bfloat* dst_32x128, // [32][128] bfloat (stride 128 bfloat = 256 B)
    ushort tid)
{
    device const uint32_t* w0 = reinterpret_cast<device const uint32_t*>(pkt0);
    device const uchar*    s0 = pkt0 + 1024u;
    device const uint32_t* w1 = reinterpret_cast<device const uint32_t*>(pkt1);
    device const uchar*    s1 = pkt1 + 1024u;
    for (ushort idx = tid; idx < 256u; idx += 128u) {
        const ushort r     = idx >> 3;     // 0..31
        const ushort lane8 = idx & 7u;     // 0..7
        const ushort sc_i  = r * 4u + (lane8 >> 1);

        // Fold 2^14 FP4 + 2^8 E4M3 bit-trick factors = 2^22 (4194304.0f) in FP32 (#95 rule -> zero FP16 Inf/NaN!)
        const float sc0 = ink5_e4m3_to_float_2m8(s0[sc_i]) * 4194304.0f;
        half4 u00, u01;
        ink5_nvfp4_u32_to_half4x2_unscaled(w0[idx], u00, u01);
        const float4 f00 = float4(u00) * sc0;
        const float4 f01 = float4(u01) * sc0;
        const ushort off0 = r * 128u + lane8 * 8u;
        *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + off0 + 0u) =
            bfloat4(bfloat(f00.x), bfloat(f00.y), bfloat(f00.z), bfloat(f00.w));
        *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + off0 + 4u) =
            bfloat4(bfloat(f01.x), bfloat(f01.y), bfloat(f01.z), bfloat(f01.w));

        const float sc1 = ink5_e4m3_to_float_2m8(s1[sc_i]) * 4194304.0f;
        half4 u10, u11;
        ink5_nvfp4_u32_to_half4x2_unscaled(w1[idx], u10, u11);
        const float4 f10 = float4(u10) * sc1;
        const float4 f11 = float4(u11) * sc1;
        const ushort off1 = r * 128u + 64u + lane8 * 8u;
        *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + off1 + 0u) =
            bfloat4(bfloat(f10.x), bfloat(f10.y), bfloat(f10.z), bfloat(f10.w));
        *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + off1 + 4u) =
            bfloat4(bfloat(f11.x), bfloat(f11.y), bfloat(f11.z), bfloat(f11.w));
    }
}

inline void ink5_dequant_nvfp4_pkt_to_tg_half(
    device const uchar* pkt,
    threadgroup half*   dst_tg, // [32][64] half
    ushort tid)
{
    // 32 rows x 32 packed bytes = 1,024 bytes = 256 u32 words -> 128 threads x 2 u32 each
    device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
    device const uchar*    sc  = pkt + 1024u;
    for (ushort idx = tid; idx < 256u; idx += 128u) {
        const ushort r     = idx >> 3;     // 0..31
        const ushort lane8 = idx & 7u;     // 0..7
        // Fold 2^14 FP4 + 2^8 E4M3 bit-trick factors = 2^22 (4194304.0f) in FP32 (#95 rule -> zero FP16 Inf/NaN!).
        const float s = ink5_e4m3_to_float_2m8(sc[r * 4u + (lane8 >> 1)]) * 4194304.0f;
        half4 u0, u1;
        ink5_nvfp4_u32_to_half4x2_unscaled(w32[idx], u0, u1);
        const ushort dst_off = r * 64u + lane8 * 8u;
        *reinterpret_cast<threadgroup half4*>(dst_tg + dst_off + 0u) = half4(float4(u0) * s);
        *reinterpret_cast<threadgroup half4*>(dst_tg + dst_off + 4u) = half4(float4(u1) * s);
    }
}

inline void ink5_prefetch_nvfp4_4pkts(
    device const uchar* pkt_a0,
    device const uchar* pkt_a1,
    device const uchar* pkt_b0,
    device const uchar* pkt_b1,
    ushort tid,
    thread uint32_t w_out[8],
    thread uchar    s_out[8])
{
    device const uint32_t* wa0 = reinterpret_cast<device const uint32_t*>(pkt_a0);
    device const uchar*    sa0 = pkt_a0 + 1024u;
    device const uint32_t* wa1 = reinterpret_cast<device const uint32_t*>(pkt_a1);
    device const uchar*    sa1 = pkt_a1 + 1024u;
    device const uint32_t* wb0 = reinterpret_cast<device const uint32_t*>(pkt_b0);
    device const uchar*    sb0 = pkt_b0 + 1024u;
    device const uint32_t* wb1 = reinterpret_cast<device const uint32_t*>(pkt_b1);
    device const uchar*    sb1 = pkt_b1 + 1024u;

    #pragma unroll
    for (ushort it = 0u; it < 2u; ++it) {
        const ushort idx   = tid + it * 128u;
        const ushort r     = idx >> 3;     // 0..31
        const ushort lane8 = idx & 7u;     // 0..7
        const ushort sc_i  = r * 4u + (lane8 >> 1);
        const ushort o     = it * 4u;
        w_out[o + 0u] = wa0[idx]; s_out[o + 0u] = sa0[sc_i];
        w_out[o + 1u] = wa1[idx]; s_out[o + 1u] = sa1[sc_i];
        w_out[o + 2u] = wb0[idx]; s_out[o + 2u] = sb0[sc_i];
        w_out[o + 3u] = wb1[idx]; s_out[o + 3u] = sb1[sc_i];
    }
}

inline void ink5_dequant_nvfp4_4pkts_to_tg_bf16(
    thread const uint32_t w_in[8],
    thread const uchar    s_in[8],
    threadgroup bfloat*   dst_64x128,
    ushort tid)
{
    #pragma unroll
    for (ushort it = 0u; it < 2u; ++it) {
        const ushort idx   = tid + it * 128u;
        const ushort r     = idx >> 3;     // 0..31
        const ushort lane8 = idx & 7u;     // 0..7
        const ushort o     = it * 4u;
        const ushort off0  = r * 128u + lane8 * 8u;
        const ushort off1  = off0 + 64u;

        // Fold 2^14 FP4 + 2^8 E4M3 bit-trick factors = 2^22 (4194304.0f) in FP32 (#95 rule -> zero FP16 Inf/NaN!)
        {
            const float sc = ink5_e4m3_to_float_2m8(s_in[o + 0u]) * 4194304.0f;
            half4 u0, u1;
            ink5_nvfp4_u32_to_half4x2_unscaled(w_in[o + 0u], u0, u1);
            const float4 f0 = float4(u0) * sc;
            const float4 f1 = float4(u1) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off0 + 0u) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off0 + 4u) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        }
        {
            const float sc = ink5_e4m3_to_float_2m8(s_in[o + 1u]) * 4194304.0f;
            half4 u0, u1;
            ink5_nvfp4_u32_to_half4x2_unscaled(w_in[o + 1u], u0, u1);
            const float4 f0 = float4(u0) * sc;
            const float4 f1 = float4(u1) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off1 + 0u) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off1 + 4u) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        }
        {
            const float sc = ink5_e4m3_to_float_2m8(s_in[o + 2u]) * 4194304.0f;
            half4 u0, u1;
            ink5_nvfp4_u32_to_half4x2_unscaled(w_in[o + 2u], u0, u1);
            const float4 f0 = float4(u0) * sc;
            const float4 f1 = float4(u1) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + 4096u + off0 + 0u) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + 4096u + off0 + 4u) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        }
        {
            const float sc = ink5_e4m3_to_float_2m8(s_in[o + 3u]) * 4194304.0f;
            half4 u0, u1;
            ink5_nvfp4_u32_to_half4x2_unscaled(w_in[o + 3u], u0, u1);
            const float4 f0 = float4(u0) * sc;
            const float4 f1 = float4(u1) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + 4096u + off1 + 0u) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + 4096u + off1 + 4u) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        }
    }
}

template <int M_TILE>
inline void moe_hot_na_fp16_nvfp4_tile(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    Ink5HotTileInfo           tile,
    device const uint32_t*    tile_slots,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    threadgroup Ink5HotNvfp4Tg& tg)
{
    device bfloat* h_ff = ink5_as_ptr<bfloat>(args.va_moe_h_ff);

    const uint32_t eid = tile.expert_id;
    const float outer_w13 = ink5_as_cptr<float>(desc.va_experts_w13_outer_scale)[eid];
    const float outer_w2  = ink5_as_cptr<float>(desc.va_experts_w2_outer_scale)[eid];
    device const uchar* exp_w13 = ink5_as_cptr<uchar>(desc.va_experts_w13) +
                                  uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);
    device const uchar* exp_w2  = ink5_as_cptr<uchar>(desc.va_experts_w2) +
                                  uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);

    // Fast Zero-Copy-A K_TILE=128 bfloat x bfloat Split-N Paths (exact 16.0 KiB TGEM -> 2 TGs/core!)
    if (tgs.y == 18u) {
        // Phase 1: Fused [Gate_32 (rows 0..31) | Up_32 (rows 32..63)] -> SINGLE cGateUp accumulator (-50% regs, -75% barriers!)
        const ushort nb = ushort(tgid.y) * 2u + ushort(tgid.x & 1u); // 0..35 -> 32 Gate + 32 Up cols
        constexpr auto desc_k128 = matmul2d_descriptor(
            M_TILE, 64, 128,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k128, execution_simdgroups<4>> op_k128;

        using TA_Dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
        tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline> tB_tg(
            tg.b_bf16, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});

        auto cGateUp = op_k128.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cGateUp.get_capacity(); ++i) {
            if (cGateUp.is_valid_element(i)) {
                cGateUp[i] = 0.0f;
            }
        }

        device bfloat* a_tile_base = moe_slot_buf + uint64_t(tile.slot_off) * uint64_t(INK5_D_MODEL);
        const uint64_t nb_pair_base = uint64_t(nb) * 36u * 2u;
        uint32_t w_pref[8];
        uchar    s_pref[8];
        ink5_prefetch_nvfp4_4pkts(
            exp_w13 + (nb_pair_base + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            exp_w13 + (nb_pair_base + 2u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            exp_w13 + (nb_pair_base + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            exp_w13 + (nb_pair_base + 3u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            tid, w_pref, s_pref);

        for (ushort kb = 0u; kb < 36u; kb += 2u) {
            ink5_dequant_nvfp4_4pkts_to_tg_bf16(w_pref, s_pref, tg.b_bf16, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kb + 2u < 36u) {
                const uint64_t next_k0 = nb_pair_base + uint64_t(kb + 2u) * 2u;
                ink5_prefetch_nvfp4_4pkts(
                    exp_w13 + (next_k0 + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    exp_w13 + (next_k0 + 2u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    exp_w13 + (next_k0 + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    exp_w13 + (next_k0 + 3u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    tid, w_pref, s_pref);
            }

            TA_Dev tA_dev(
                a_tile_base + uint32_t(kb) * 64u,
                dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
            op_k128.run(tA_dev, tB_tg, cGateUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
            tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
        cGateUp.store(tC_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced 64-byte bfloat4 bursts to contiguous h_ff (8 threads/row x 8 B = 64 B, 16 rows/iter!)
        const uint32_t n0 = uint32_t(nb) * 32u;
        const uint32_t c4 = uint32_t(tid) & 7u;
        const uint32_t r0 = uint32_t(tid) >> 3u;
        for (uint32_t lm = r0; lm < tile.m_rem; lm += 16u) {
            const float4 g4 = tg.c4[lm * 16u + c4] * outer_w13;
            const float4 u4 = tg.c4[lm * 16u + 8u + c4] * outer_w13;
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                h_ff + uint64_t(tile.slot_off + lm) * INK5_D_FF + n0);
            dst4[c4] = bfloat4(
                bfloat(ink5_softcapped_swiglu(g4.x, u4.x)),
                bfloat(ink5_softcapped_swiglu(g4.y, u4.y)),
                bfloat(ink5_softcapped_swiglu(g4.z, u4.z)),
                bfloat(ink5_softcapped_swiglu(g4.w, u4.w)));
        }
        return;
    }

    if (tgs.y == 36u) {
        // Phase 2: Zero-Copy Contiguous h_ff -> moe_slot_buf (K_TILE = 128 -> 9 iters!)
        const ushort n_blk = ushort(tgid.y);
        const ushort nb0   = n_blk * 2u;
        const ushort nb1   = nb0 + 1u;
        constexpr auto desc_k128 = matmul2d_descriptor(
            M_TILE, 64, 128,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k128, execution_simdgroups<4>> op_k128;

        using TA_Dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
        tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline> tB_tg(
            tg.b_bf16, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});

        auto cOut = op_k128.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                cOut[i] = 0.0f;
            }
        }

        device bfloat* h_tile_base = h_ff + uint64_t(tile.slot_off) * uint64_t(INK5_D_FF);
        const uint64_t p0_base = uint64_t(nb0) * 18u;
        const uint64_t p1_base = uint64_t(nb1) * 18u;
        uint32_t w_pref[8];
        uchar    s_pref[8];
        ink5_prefetch_nvfp4_4pkts(
            exp_w2 + (p0_base + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            exp_w2 + (p0_base + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            exp_w2 + (p1_base + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            exp_w2 + (p1_base + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES),
            tid, w_pref, s_pref);

        for (ushort kb = 0u; kb < 18u; kb += 2u) {
            ink5_dequant_nvfp4_4pkts_to_tg_bf16(w_pref, s_pref, tg.b_bf16, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kb + 2u < 18u) {
                const uint64_t np0 = p0_base + uint64_t(kb + 2u);
                const uint64_t np1 = p1_base + uint64_t(kb + 2u);
                ink5_prefetch_nvfp4_4pkts(
                    exp_w2 + (np0 + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    exp_w2 + (np0 + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    exp_w2 + (np1 + 0u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    exp_w2 + (np1 + 1u) * uint64_t(INK5_NVFP4_PKT_BYTES),
                    tid, w_pref, s_pref);
            }

            TA_Dev tH_dev(
                h_tile_base + uint32_t(kb) * 64u,
                dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                array<int32_t, 2>{1, int32_t(INK5_D_FF)});
            op_k128.run(tH_dev, tB_tg, cOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint16_t i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                cOut[i] = cOut[i] * outer_w2;
            }
        }

        tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
            tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
        cOut.store(tC_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced FULL 128-byte cacheline bfloat4 bursts to moe_slot_buf (16 threads/row x 8 B = 128 B!)
        const uint32_t n0 = uint32_t(n_blk) * 64u;
        const uint32_t c4 = uint32_t(tid) & 15u;
        const uint32_t r0 = uint32_t(tid) >> 4u;
        for (uint32_t lm = r0; lm < tile.m_rem; lm += 8u) {
            const float4 v = tg.c4[lm * 16u + c4];
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                moe_slot_buf + uint64_t(tile_slots[lm]) * INK5_D_MODEL + n0);
            dst4[c4] = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
        }
        return;
    }
}

inline void moe_hot_na_fp16_nvfp4_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    threadgroup Ink5HotNvfp4Tg& tg)
{
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    const uint32_t tile_idx = (tgs.y == 18u) ? (tgid.x >> 1) : tgid.x;
    if (tid == 0u) {
        tg.init_tile = ink5_resolve_hot_tile(tile_idx, plan);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Ink5HotTileInfo tile = tg.init_tile;
    if (!tile.valid) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint32_t* tile_slots = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots) + tile.slot_off;

    if (tile.m_rem <= 16u) {
        moe_hot_na_fp16_nvfp4_tile<16>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
    } else if (tile.m_rem <= 32u) {
        moe_hot_na_fp16_nvfp4_tile<32>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
    } else {
        moe_hot_na_fp16_nvfp4_tile<64>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
    }
}

kernel void inkling_moe_hot_na_fp16_nvfp4(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_gdesc;
    threadgroup Ink5HotNvfp4Tg tg; // Exact 16.0 KiB (2 TGs/core on M5 Max!)
    moe_hot_na_fp16_nvfp4_impl(desc, args, moe_slot_buf, tgid, tgs, tid, tg);
}

kernel void moe_hot_na_fp16_nvfp4(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_gdesc;
    threadgroup Ink5HotNvfp4Tg tg; // Exact 16.0 KiB (2 TGs/core on M5 Max!)
    moe_hot_na_fp16_nvfp4_impl(desc, args, moe_slot_buf, tgid, tgs, tid, tg);
}

// -----------------------------------------------------------------------------
// 5b. Hot MXFP8 / INT8-g64 (`L20..L23`):
//     Unified exact 16.0 KiB TGEM (2 TGs/core!) Zero-Copy-A K_TILE=128 bfloat x bfloat
//     with Fused [Gate_32 | Up_32] single cGateUp accumulator in Phase 1 (36 barriers!).
//     Every finite MXFP8 weight (E4M3 x UE8M0) is 0.000000 ULP lossless in bfloat!
//     requiredThreadsPerThreadgroup = (128, 1, 1)
// -----------------------------------------------------------------------------
union Ink5Hot8BitTg {
    Ink5HotTileInfo init_tile;
    struct {
        half a[64 * 64];     // 8 KiB (legacy tgs.y == 1u fallback)
        half b[64 * 64];     // 8 KiB
    } fp16;
    bfloat b_bf16[64 * 128]; // 16 KiB exact (K_TILE = 128 zero-copy-A MXFP8 & INT8-g64 -> 2 TGs/core!)
    float  c[64 * 64];       // 16 KiB epilogue staging
    float4 c4[64 * 16];      // 16 KiB exact (16-byte aligned vectorized epilogue loads!)
};
static_assert(sizeof(Ink5Hot8BitTg) == 16384u, "Ink5Hot8BitTg must be exact 16.0 KiB (2 TGs/core)");

template <bool IS_MXFP8>
inline void ink5_dequant_8bit_half32_k128_to_tg_bf16(
    device const uchar* pkt0,
    device const uchar* pkt1,
    ushort              half_n,
    threadgroup bfloat* dst_32x128,
    ushort              tid)
{
    for (ushort idx = tid; idx < 512u; idx += 128u) {
        const ushort ln_loc  = idx >> 4;              // 0..31
        const ushort ln_pkt  = half_n * 32u + ln_loc; // 0..31 or 32..63
        const ushort col4    = idx & 15u;             // 0..15
        const ushort lk      = col4 << 2;             // 0,4..60
        const uint32_t row_off = uint32_t(ln_pkt) * 16u + uint32_t(col4);

        if constexpr (IS_MXFP8) {
            const ushort ue_sub = lk >> 5; // 0 (k=0..31) or 1 (k=32..63)
            const float s0 = ue8m0_to_float(pkt0[4096u + ln_pkt * 2u + ue_sub]) * 256.0f;
            const uchar4 w0 = reinterpret_cast<device const uchar4*>(pkt0)[row_off];
            const float4 f0 = ink5_e4m3x4_to_float4_2m8(w0) * s0;
            *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + ln_loc * 128u + lk) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));

            const float s1 = ue8m0_to_float(pkt1[4096u + ln_pkt * 2u + ue_sub]) * 256.0f;
            const uchar4 w1 = reinterpret_cast<device const uchar4*>(pkt1)[row_off];
            const float4 f1 = ink5_e4m3x4_to_float4_2m8(w1) * s1;
            *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + ln_loc * 128u + 64u + lk) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        } else {
            const float s0 = float(reinterpret_cast<device const half*>(pkt0 + 4096u)[ln_pkt]);
            const char4 c0 = reinterpret_cast<device const char4*>(pkt0)[row_off];
            *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + ln_loc * 128u + lk) =
                bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                        bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

            const float s1 = float(reinterpret_cast<device const half*>(pkt1 + 4096u)[ln_pkt]);
            const char4 c1 = reinterpret_cast<device const char4*>(pkt1)[row_off];
            *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + ln_loc * 128u + 64u + lk) =
                bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                        bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
        }
    }
}

template <bool IS_MXFP8>
inline void ink5_dequant_8bit_k128_to_tg_bf16(
    device const uchar* pkt0,
    device const uchar* pkt1,
    threadgroup bfloat* dst_64x128,
    ushort              tid)
{
    for (ushort idx = tid; idx < 1024u; idx += 128u) {
        const ushort ln = idx >> 4;         // 0..63
        const ushort lk = (idx & 15u) << 2; // 0,4..60

        if constexpr (IS_MXFP8) {
            const ushort ue_sub = lk >> 5;
            const float s0 = ue8m0_to_float(pkt0[4096u + ln * 2u + ue_sub]) * 256.0f;
            const uchar4 w0 = reinterpret_cast<device const uchar4*>(pkt0)[idx];
            const float4 f0 = ink5_e4m3x4_to_float4_2m8(w0) * s0;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + ln * 128u + lk) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));

            const float s1 = ue8m0_to_float(pkt1[4096u + ln * 2u + ue_sub]) * 256.0f;
            const uchar4 w1 = reinterpret_cast<device const uchar4*>(pkt1)[idx];
            const float4 f1 = ink5_e4m3x4_to_float4_2m8(w1) * s1;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + ln * 128u + 64u + lk) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        } else {
            const float s0 = float(reinterpret_cast<device const half*>(pkt0 + 4096u)[ln]);
            const char4 c0 = reinterpret_cast<device const char4*>(pkt0)[idx];
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + ln * 128u + lk) =
                bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                        bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

            const float s1 = float(reinterpret_cast<device const half*>(pkt1 + 4096u)[ln]);
            const char4 c1 = reinterpret_cast<device const char4*>(pkt1)[idx];
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + ln * 128u + 64u + lk) =
                bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                        bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
        }
    }
}

inline void ink5_dequant_8bit_pkt_to_tg_half(
    device const uchar* pkt,
    threadgroup half*   dst_tg,
    bool is_mxfp8,
    ushort tid)
{
    for (ushort idx = tid; idx < 1024u; idx += 128u) {
        const ushort ln = idx >> 4;         // 0..63
        const ushort lk = (idx & 15u) << 2; // 0,4..60
        half4 bh;
        if (is_mxfp8) {
            const uchar4 w4 = reinterpret_cast<device const uchar4*>(pkt)[idx];
            const float  s  = ue8m0_to_float(pkt[4096u + ln * 2u + (lk >> 5)]) * 256.0f;
            const float4 wf = ink5_e4m3x4_to_float4_2m8(w4) * s;
            bh = half4(half(wf.x), half(wf.y), half(wf.z), half(wf.w));
        } else {
            const char4 w4 = reinterpret_cast<device const char4*>(pkt)[idx];
            const half  s  = reinterpret_cast<device const half*>(pkt + 4096u)[ln];
            bh = half4(half(w4.x) * s, half(w4.y) * s, half(w4.z) * s, half(w4.w) * s);
        }
        *reinterpret_cast<threadgroup half4*>(dst_tg + ln * 64u + lk) = bh;
    }
}

template <bool IS_MXFP8>
inline void ink5_prefetch_8bit_p1(
    device const uchar* pkt_g0,
    device const uchar* pkt_g1,
    device const uchar* pkt_u0,
    device const uchar* pkt_u1,
    ushort              half_n,
    ushort              tid,
    thread uint32_t     w_out[16],
    thread ushort       s_out[16])
{
    device const uint32_t* wg0 = reinterpret_cast<device const uint32_t*>(pkt_g0);
    device const uint32_t* wg1 = reinterpret_cast<device const uint32_t*>(pkt_g1);
    device const uint32_t* wu0 = reinterpret_cast<device const uint32_t*>(pkt_u0);
    device const uint32_t* wu1 = reinterpret_cast<device const uint32_t*>(pkt_u1);
    const ushort col4 = tid & 15u; // 0..15 (invariant across it = 0..3)

    #pragma unroll
    for (ushort it = 0u; it < 4u; ++it) {
        const ushort   idx     = tid + it * 128u;
        const ushort   ln_loc  = idx >> 4;              // 0..31
        const ushort   ln_pkt  = half_n * 32u + ln_loc; // 0..31 or 32..63
        const uint32_t row_off = uint32_t(ln_pkt) * 16u + uint32_t(col4);
        const ushort   o       = it * 4u;

        w_out[o + 0u] = wg0[row_off];
        w_out[o + 1u] = wg1[row_off];
        w_out[o + 2u] = wu0[row_off];
        w_out[o + 3u] = wu1[row_off];

        if constexpr (IS_MXFP8) {
            const ushort sc_off = 4096u + ln_pkt * 2u + (col4 >> 3);
            s_out[o + 0u] = ushort(pkt_g0[sc_off]);
            s_out[o + 1u] = ushort(pkt_g1[sc_off]);
            s_out[o + 2u] = ushort(pkt_u0[sc_off]);
            s_out[o + 3u] = ushort(pkt_u1[sc_off]);
        } else {
            s_out[o + 0u] = reinterpret_cast<device const ushort*>(pkt_g0 + 4096u)[ln_pkt];
            s_out[o + 1u] = reinterpret_cast<device const ushort*>(pkt_g1 + 4096u)[ln_pkt];
            s_out[o + 2u] = reinterpret_cast<device const ushort*>(pkt_u0 + 4096u)[ln_pkt];
            s_out[o + 3u] = reinterpret_cast<device const ushort*>(pkt_u1 + 4096u)[ln_pkt];
        }
    }
}

template <bool IS_MXFP8>
inline void ink5_dequant_8bit_p1_from_pref(
    thread const uint32_t w_in[16],
    thread const ushort   s_in[16],
    threadgroup bfloat*   dst_64x128,
    ushort                tid)
{
    const ushort lk = (tid & 15u) << 2; // 0, 4..60 (invariant across it = 0..3)

    #pragma unroll
    for (ushort it = 0u; it < 4u; ++it) {
        const ushort idx    = tid + it * 128u;
        const ushort ln_loc = idx >> 4; // 0..31
        const ushort o      = it * 4u;
        const ushort off_g0 = ln_loc * 128u + lk;
        const ushort off_g1 = off_g0 + 64u;
        const ushort off_u0 = 4096u + off_g0;
        const ushort off_u1 = 4096u + off_g1;

        if constexpr (IS_MXFP8) {
            const float  sg0 = ue8m0_to_float(uchar(s_in[o + 0u])) * 256.0f;
            const float4 fg0 = ink5_e4m3x4_to_float4_2m8(as_type<uchar4>(w_in[o + 0u])) * sg0;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_g0) =
                bfloat4(bfloat(fg0.x), bfloat(fg0.y), bfloat(fg0.z), bfloat(fg0.w));

            const float  sg1 = ue8m0_to_float(uchar(s_in[o + 1u])) * 256.0f;
            const float4 fg1 = ink5_e4m3x4_to_float4_2m8(as_type<uchar4>(w_in[o + 1u])) * sg1;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_g1) =
                bfloat4(bfloat(fg1.x), bfloat(fg1.y), bfloat(fg1.z), bfloat(fg1.w));

            const float  su0 = ue8m0_to_float(uchar(s_in[o + 2u])) * 256.0f;
            const float4 fu0 = ink5_e4m3x4_to_float4_2m8(as_type<uchar4>(w_in[o + 2u])) * su0;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_u0) =
                bfloat4(bfloat(fu0.x), bfloat(fu0.y), bfloat(fu0.z), bfloat(fu0.w));

            const float  su1 = ue8m0_to_float(uchar(s_in[o + 3u])) * 256.0f;
            const float4 fu1 = ink5_e4m3x4_to_float4_2m8(as_type<uchar4>(w_in[o + 3u])) * su1;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_u1) =
                bfloat4(bfloat(fu1.x), bfloat(fu1.y), bfloat(fu1.z), bfloat(fu1.w));
        } else {
            const float sg0 = float(as_type<half>(s_in[o + 0u]));
            const char4 cg0 = as_type<char4>(w_in[o + 0u]);
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_g0) =
                bfloat4(bfloat(float(cg0.x) * sg0), bfloat(float(cg0.y) * sg0),
                        bfloat(float(cg0.z) * sg0), bfloat(float(cg0.w) * sg0));

            const float sg1 = float(as_type<half>(s_in[o + 1u]));
            const char4 cg1 = as_type<char4>(w_in[o + 1u]);
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_g1) =
                bfloat4(bfloat(float(cg1.x) * sg1), bfloat(float(cg1.y) * sg1),
                        bfloat(float(cg1.z) * sg1), bfloat(float(cg1.w) * sg1));

            const float su0 = float(as_type<half>(s_in[o + 2u]));
            const char4 cu0 = as_type<char4>(w_in[o + 2u]);
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_u0) =
                bfloat4(bfloat(float(cu0.x) * su0), bfloat(float(cu0.y) * su0),
                        bfloat(float(cu0.z) * su0), bfloat(float(cu0.w) * su0));

            const float su1 = float(as_type<half>(s_in[o + 3u]));
            const char4 cu1 = as_type<char4>(w_in[o + 3u]);
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off_u1) =
                bfloat4(bfloat(float(cu1.x) * su1), bfloat(float(cu1.y) * su1),
                        bfloat(float(cu1.z) * su1), bfloat(float(cu1.w) * su1));
        }
    }
}

template <bool IS_MXFP8>
inline void ink5_prefetch_8bit_p2(
    device const uchar* pkt0,
    device const uchar* pkt1,
    ushort              tid,
    thread uint32_t     w_out[16],
    thread ushort       s_out[16])
{
    device const uint32_t* w0 = reinterpret_cast<device const uint32_t*>(pkt0);
    device const uint32_t* w1 = reinterpret_cast<device const uint32_t*>(pkt1);

    #pragma unroll
    for (ushort it = 0u; it < 8u; ++it) {
        const ushort idx = tid + it * 128u;
        const ushort ln  = idx >> 4; // 0..63
        const ushort o   = it * 2u;

        w_out[o + 0u] = w0[idx];
        w_out[o + 1u] = w1[idx];

        if constexpr (IS_MXFP8) {
            const ushort sc_off = 4096u + ln * 2u + ((tid >> 3) & 1u);
            s_out[o + 0u] = ushort(pkt0[sc_off]);
            s_out[o + 1u] = ushort(pkt1[sc_off]);
        } else {
            s_out[o + 0u] = reinterpret_cast<device const ushort*>(pkt0 + 4096u)[ln];
            s_out[o + 1u] = reinterpret_cast<device const ushort*>(pkt1 + 4096u)[ln];
        }
    }
}

template <bool IS_MXFP8>
inline void ink5_dequant_8bit_p2_from_pref(
    thread const uint32_t w_in[16],
    thread const ushort   s_in[16],
    threadgroup bfloat*   dst_64x128,
    ushort                tid)
{
    const ushort lk = (tid & 15u) << 2; // 0, 4..60 (invariant across it = 0..7)

    #pragma unroll
    for (ushort it = 0u; it < 8u; ++it) {
        const ushort idx  = tid + it * 128u;
        const ushort ln   = idx >> 4; // 0..63
        const ushort o    = it * 2u;
        const ushort off0 = ln * 128u + lk;
        const ushort off1 = off0 + 64u;

        if constexpr (IS_MXFP8) {
            const float  s0 = ue8m0_to_float(uchar(s_in[o + 0u])) * 256.0f;
            const float4 f0 = ink5_e4m3x4_to_float4_2m8(as_type<uchar4>(w_in[o + 0u])) * s0;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off0) =
                bfloat4(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));

            const float  s1 = ue8m0_to_float(uchar(s_in[o + 1u])) * 256.0f;
            const float4 f1 = ink5_e4m3x4_to_float4_2m8(as_type<uchar4>(w_in[o + 1u])) * s1;
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off1) =
                bfloat4(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
        } else {
            const float s0 = float(as_type<half>(s_in[o + 0u]));
            const char4 c0 = as_type<char4>(w_in[o + 0u]);
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off0) =
                bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                        bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

            const float s1 = float(as_type<half>(s_in[o + 1u]));
            const char4 c1 = as_type<char4>(w_in[o + 1u]);
            *reinterpret_cast<threadgroup bfloat4*>(dst_64x128 + off1) =
                bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                        bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
        }
    }
}

template <int M_TILE, bool IS_MXFP8>
inline void moe_hot_na_mxfp8_tile(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    Ink5HotTileInfo           tile,
    device const uint32_t*    tile_slots,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    threadgroup Ink5Hot8BitTg& tg)
{
    if (tgs.y != 18u && tgs.y != 36u) {
        return;
    }

    device bfloat* h_ff = ink5_as_ptr<bfloat>(args.va_moe_h_ff);

    const uint32_t eid = tile.expert_id;
    device const uchar* exp_w13 = ink5_as_cptr<uchar>(desc.va_experts_w13) +
                                  uint64_t(eid) * uint64_t(desc.expert_w13_stride_bytes);
    device const uchar* exp_w2  = ink5_as_cptr<uchar>(desc.va_experts_w2) +
                                  uint64_t(eid) * uint64_t(desc.expert_w2_stride_bytes);

    // Unified Zero-Copy-A K_TILE=128 bfloat x bfloat Split-N Path for BOTH MXFP8 & INT8-g64 (exact 16.0 KiB TGEM!)
    constexpr auto desc_k128 = matmul2d_descriptor(
        M_TILE, 64, 128,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k128, execution_simdgroups<4>> op_k128;

    using TA_Dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline> tB_tg(
        tg.b_bf16, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});

    // Phase 1 (tgs.y == 18u): Fused [Gate_32 (rows 0..31) | Up_32 (rows 32..63)] -> SINGLE cGateUp (36 barriers!)
    if (tgs.y == 18u) {
        const ushort n_blk  = ushort(tgid.y);      // 0..17
        const ushort half_n = ushort(tgid.x & 1u); // 0 or 1
        auto cGateUp = op_k128.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cGateUp.get_capacity(); ++i) {
            if (cGateUp.is_valid_element(i)) {
                cGateUp[i] = 0.0f;
            }
        }

        device bfloat* a_tile_base = moe_slot_buf + uint64_t(tile.slot_off) * uint64_t(INK5_D_MODEL);
        if constexpr (M_TILE == 64) {
            const uint64_t n_pair_base = uint64_t(n_blk) * 36u * 2u;
            uint32_t w_pref[16];
            ushort   s_pref[16];
            ink5_prefetch_8bit_p1<IS_MXFP8>(
                exp_w13 + (n_pair_base + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                exp_w13 + (n_pair_base + 2u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                exp_w13 + (n_pair_base + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                exp_w13 + (n_pair_base + 3u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                half_n, tid, w_pref, s_pref);

            for (ushort kb = 0u; kb < 36u; kb += 2u) {
                ink5_dequant_8bit_p1_from_pref<IS_MXFP8>(w_pref, s_pref, tg.b_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (kb + 2u < 36u) {
                    const uint64_t next_gp0 = n_pair_base + uint64_t(kb + 2u) * 2u;
                    ink5_prefetch_8bit_p1<IS_MXFP8>(
                        exp_w13 + (next_gp0 + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                        exp_w13 + (next_gp0 + 2u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                        exp_w13 + (next_gp0 + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                        exp_w13 + (next_gp0 + 3u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                        half_n, tid, w_pref, s_pref);
                }

                TA_Dev tA_dev(
                    a_tile_base + uint32_t(kb) * 64u,
                    dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                    array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
                op_k128.run(tA_dev, tB_tg, cGateUp);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (ushort kb = 0u; kb < 36u; kb += 2u) {
                const uint64_t gp0 = (uint64_t(n_blk) * 36u + uint64_t(kb)) * 2u;
                const uint64_t gp1 = gp0 + 2u;
                ink5_dequant_8bit_half32_k128_to_tg_bf16<IS_MXFP8>(
                    exp_w13 + (gp0 + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                    exp_w13 + (gp1 + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                    half_n, tg.b_bf16 + 0u, tid);
                ink5_dequant_8bit_half32_k128_to_tg_bf16<IS_MXFP8>(
                    exp_w13 + (gp0 + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                    exp_w13 + (gp1 + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                    half_n, tg.b_bf16 + 4096u, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                TA_Dev tA_dev(
                    a_tile_base + uint32_t(kb) * 64u,
                    dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                    array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
                op_k128.run(tA_dev, tB_tg, cGateUp);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
            tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
        cGateUp.store(tC_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced 64-byte bfloat4 bursts to contiguous h_ff (8 threads/row x 8 B = 64 B, 16 rows/iter!)
        const uint32_t n0 = uint32_t(n_blk) * 64u + uint32_t(half_n) * 32u;
        const uint32_t c4 = uint32_t(tid) & 7u;
        const uint32_t r0 = uint32_t(tid) >> 3u;
        for (uint32_t lm = r0; lm < tile.m_rem; lm += 16u) {
            const float4 g4 = tg.c4[lm * 16u + c4];
            const float4 u4 = tg.c4[lm * 16u + 8u + c4];
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                h_ff + uint64_t(tile.slot_off + lm) * INK5_D_FF + n0);
            dst4[c4] = bfloat4(
                bfloat(ink5_softcapped_swiglu(g4.x, u4.x)),
                bfloat(ink5_softcapped_swiglu(g4.y, u4.y)),
                bfloat(ink5_softcapped_swiglu(g4.z, u4.z)),
                bfloat(ink5_softcapped_swiglu(g4.w, u4.w)));
        }
        return;
    }

    // Phase 2 (tgs.y == 36u): Zero-Copy Contiguous h_ff -> moe_slot_buf (9 K128-steps!)
    {
        const ushort n_blk = ushort(tgid.y);
        auto cOut = op_k128.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                cOut[i] = 0.0f;
            }
        }

        device bfloat* h_tile_base = h_ff + uint64_t(tile.slot_off) * uint64_t(INK5_D_FF);
        if constexpr (M_TILE == 64) {
            const uint64_t p_base = uint64_t(n_blk) * 18u;
            uint32_t w_pref[16];
            ushort   s_pref[16];
            ink5_prefetch_8bit_p2<IS_MXFP8>(
                exp_w2 + (p_base + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                exp_w2 + (p_base + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                tid, w_pref, s_pref);

            for (ushort kb = 0u; kb < 18u; kb += 2u) {
                ink5_dequant_8bit_p2_from_pref<IS_MXFP8>(w_pref, s_pref, tg.b_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (kb + 2u < 18u) {
                    const uint64_t np0 = p_base + uint64_t(kb + 2u);
                    ink5_prefetch_8bit_p2<IS_MXFP8>(
                        exp_w2 + (np0 + 0u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                        exp_w2 + (np0 + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                        tid, w_pref, s_pref);
                }

                TA_Dev tH_dev(
                    h_tile_base + uint32_t(kb) * 64u,
                    dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                    array<int32_t, 2>{1, int32_t(INK5_D_FF)});
                op_k128.run(tH_dev, tB_tg, cOut);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (ushort kb = 0u; kb < 18u; kb += 2u) {
                const uint64_t p0 = uint64_t(n_blk) * 18u + uint64_t(kb);
                ink5_dequant_8bit_k128_to_tg_bf16<IS_MXFP8>(
                    exp_w2 + p0 * uint64_t(INK5_MXFP8_PKT_BYTES),
                    exp_w2 + (p0 + 1u) * uint64_t(INK5_MXFP8_PKT_BYTES),
                    tg.b_bf16, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                TA_Dev tH_dev(
                    h_tile_base + uint32_t(kb) * 64u,
                    dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                    array<int32_t, 2>{1, int32_t(INK5_D_FF)});
                op_k128.run(tH_dev, tB_tg, cOut);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
            tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
        cOut.store(tC_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced FULL 128-byte cacheline bfloat4 bursts to moe_slot_buf (16 threads/row x 8 B = 128 B!)
        const uint32_t n0 = uint32_t(n_blk) * 64u;
        const uint32_t c4 = uint32_t(tid) & 15u;
        const uint32_t r0 = uint32_t(tid) >> 4u;
        for (uint32_t lm = r0; lm < tile.m_rem; lm += 8u) {
            const float4 v = tg.c4[lm * 16u + c4];
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                moe_slot_buf + uint64_t(tile_slots[lm]) * INK5_D_MODEL + n0);
            dst4[c4] = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
        }
        return;
    }
}

inline void moe_hot_na_mxfp8_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    threadgroup Ink5Hot8BitTg& tg)
{
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    const uint32_t tile_idx = (tgs.y == 18u) ? (tgid.x >> 1) : tgid.x;
    if (tid == 0u) {
        tg.init_tile = ink5_resolve_hot_tile(tile_idx, plan);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Ink5HotTileInfo tile = tg.init_tile;
    if (!tile.valid) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint32_t* tile_slots = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots) + tile.slot_off;

    const bool is_mxfp8 = (desc.expert_quant_format == INK5_EXPERT_FMT_MXFP8_64x64);
    if (is_mxfp8) {
        if (tile.m_rem <= 16u) {
            moe_hot_na_mxfp8_tile<16, true>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
        } else if (tile.m_rem <= 32u) {
            moe_hot_na_mxfp8_tile<32, true>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
        } else {
            moe_hot_na_mxfp8_tile<64, true>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
        }
    } else {
        if (tile.m_rem <= 16u) {
            moe_hot_na_mxfp8_tile<16, false>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
        } else if (tile.m_rem <= 32u) {
            moe_hot_na_mxfp8_tile<32, false>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
        } else {
            moe_hot_na_mxfp8_tile<64, false>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
        }
    }
}

kernel void inkling_moe_hot_na_mxfp8(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_gdesc;
    threadgroup Ink5Hot8BitTg tg; // Exact 16.0 KiB (2 TGs/core in BOTH exact MXFP8 & turbo INT8-g64!)
    moe_hot_na_mxfp8_impl(desc, args, moe_slot_buf, tgid, tgs, tid, tg);
}

kernel void moe_hot_na_mxfp8(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_gdesc;
    threadgroup Ink5Hot8BitTg tg; // Exact 16.0 KiB (2 TGs/core!)
    moe_hot_na_mxfp8_impl(desc, args, moe_slot_buf, tgid, tgs, tid, tg);
}

// -----------------------------------------------------------------------------
// 5c. 128 GB Superpower Arena 3 (`M >= 64`): 8.0 KiB TGEM (4 TGs/core = 160 TGs/wave)
//     Row-Wide Full-Width <M_TILE,64,128> INT8xINT8 -> INT32 NA + 128-B Cacheline Epilogue!
//       - Phase 1 (tgs.y == 18): 64 Gate + 64 Up cols/TG -> 128-B full-cacheline bfloat4 to h_ff
//       - Phase 2 (tgs.y == 36): 64 Down cols/TG -> 128-B full-cacheline bfloat4 to moe_slot_buf
//         (eliminates 16-way DRAM partial-cacheline RMW thrashing at C=2048!)
//     requiredThreadsPerThreadgroup = (128, 1, 1)
// -----------------------------------------------------------------------------
union Ink5Arena3Tg {
    Ink5HotTileInfo init_tile;
    bfloat          out[64 * 64];  // Exact 8,192 B (8.0 KiB -> 4 TGs/core = 160 TGs/wave!)
    bfloat4         out4[64 * 16]; // Guarantees 8-byte alignment for vectorized bfloat4 stores
};

template <int M_TILE>
inline void moe_hot_na_int8_mirror_tile(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    Ink5HotTileInfo           tile,
    device const uint32_t*    tile_slots,
    uint2                     tgid,
    uint2                     tgs,
    ushort                    tid,
    threadgroup Ink5Arena3Tg& tg)
{
    if (desc.va_arena3_w13_int8 == nullptr || desc.va_arena3_w2_int8 == nullptr) {
        return;
    }

    const uint32_t eid  = tile.expert_id;
    device bfloat* h_ff = ink5_as_ptr<bfloat>(args.va_moe_h_ff);

    using TDevI8 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;

    if (tgs.y == 18u) {
        device const uchar* exp_w13_raw = ink5_as_cptr<uchar>(desc.va_arena3_w13_int8) +
                                          uint64_t(eid) * uint64_t(desc.arena3_w13_stride_bytes);
        device const int8_t* w13_i8     = reinterpret_cast<device const int8_t*>(exp_w13_raw);
        device const float*  w13_sc     = reinterpret_cast<device const float*>(exp_w13_raw + kArena3W13ScaleByteOff);

        const int32_t n0_g = int32_t(tgid.y) * 64;
        const int32_t n0_u = int32_t(INK5_D_FF) + n0_g;

        constexpr auto desc64 = matmul2d_descriptor(
            M_TILE, 64, 128,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;

        auto cGate = op64.template get_destination_cooperative_tensor<TDevI8, TDevI8, int32_t>();
        auto cUp   = op64.template get_destination_cooperative_tensor<TDevI8, TDevI8, int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                cGate[i] = 0;
                cUp[i]   = 0;
            }
        }

        device const int8_t* slot_i8_base = reinterpret_cast<device const int8_t*>(moe_slot_buf);
        device const int8_t* a_i8_base    = slot_i8_base + uint64_t(tile.slot_off) * uint64_t(INK5_D_MODEL);
        device const float*  slot_scales  = reinterpret_cast<device const float*>(
            slot_i8_base + uint64_t(args.num_tokens) * uint64_t(INK5_TOP_K) * uint64_t(INK5_D_MODEL));

        // Full K = 2304 = 18 x 128: ZERO mid-K rescaling, ZERO barriers inside K-loop!
        for (ushort k128 = 0u; k128 < 18u; ++k128) {
            const int32_t k0 = int32_t(k128) * 128;
            TDevI8 tA(
                const_cast<device int8_t*>(a_i8_base) + k0,
                dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
            TDevI8 tBg(
                const_cast<device int8_t*>(w13_i8) + int64_t(n0_g) * int32_t(INK5_D_MODEL) + k0,
                dextents<int32_t, 2>(128, 64),
                array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
            TDevI8 tBu(
                const_cast<device int8_t*>(w13_i8) + int64_t(n0_u) * int32_t(INK5_D_MODEL) + k0,
                dextents<int32_t, 2>(128, 64),
                array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
            op64.run(tA, tBg, cGate);
            op64.run(tA, tBu, cUp);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto coord = cGate.get_multidimensional_index(i);
                const uint32_t lc = uint32_t(coord[0]); // 0..63
                const uint32_t lm = uint32_t(coord[1]); // 0..M_TILE-1
                if (lm < tile.m_rem && lc < 64u) {
                    const float sx    = slot_scales[tile.slot_off + lm];
                    const float g_val = float(cGate[i]) * sx * w13_sc[uint32_t(n0_g) + lc];
                    const float u_val = float(cUp[i])   * sx * w13_sc[uint32_t(n0_u) + lc];
                    tg.out[lm * 64u + lc] = bfloat(ink5_softcapped_swiglu(g_val, u_val));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced FULL 128-BYTE CACHELINE bfloat4 stores to contiguous h_ff:
        // 16 threads/row * 8 B = 128 B aligned cacheline, 8 rows/iter across 128 threads!
        const uint32_t c4 = uint32_t(tid) & 15u;
        const uint32_t r0 = uint32_t(tid) >> 4u;
        for (uint32_t lm = r0; lm < tile.m_rem; lm += 8u) {
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                h_ff + uint64_t(tile.slot_off + lm) * INK5_D_FF + uint32_t(n0_g));
            dst4[c4] = tg.out4[lm * 16u + c4];
        }
        return;
    }

    if (tgs.y == 36u) {
        device const uchar* exp_w2_raw = ink5_as_cptr<uchar>(desc.va_arena3_w2_int8) +
                                         uint64_t(eid) * uint64_t(desc.arena3_w2_stride_bytes);
        device const int8_t* w2_i8     = reinterpret_cast<device const int8_t*>(exp_w2_raw);
        device const float*  w2_sc     = reinterpret_cast<device const float*>(exp_w2_raw + kArena3W2ScaleByteOff);

        const int32_t n0 = int32_t(tgid.y) * 64;

        constexpr auto desc64 = matmul2d_descriptor(
            M_TILE, 64, 128,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc64, execution_simdgroups<4>> op64;

        auto cOut = op64.template get_destination_cooperative_tensor<TDevI8, TDevI8, int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                cOut[i] = 0;
            }
        }

        // In-place quantized Hot h_ff rows: stride 2304 B (int8_t[1152] @ +0, float row_scale @ +1152)
        device const int8_t* h_i8_base = reinterpret_cast<device const int8_t*>(h_ff) + uint64_t(tile.slot_off) * 2304ull;

        // Full K = 1152 = 9 x 128: ZERO mid-K rescaling, ZERO barriers inside K-loop!
        for (ushort k128 = 0u; k128 < 9u; ++k128) {
            const int32_t k0 = int32_t(k128) * 128;
            TDevI8 tH(
                const_cast<device int8_t*>(h_i8_base) + k0,
                dextents<int32_t, 2>(128, int32_t(tile.m_rem)),
                array<int32_t, 2>{1, 2304});
            TDevI8 tBw(
                const_cast<device int8_t*>(w2_i8) + int64_t(n0) * int32_t(INK5_D_FF) + k0,
                dextents<int32_t, 2>(128, 64),
                array<int32_t, 2>{1, int32_t(INK5_D_FF)});
            op64.run(tH, tBw, cOut);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint16_t i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto coord = cOut.get_multidimensional_index(i);
                const uint32_t ln = uint32_t(coord[0]); // 0..63
                const uint32_t lm = uint32_t(coord[1]); // 0..M_TILE-1
                if (lm < tile.m_rem && ln < 64u) {
                    const float sh  = *reinterpret_cast<device const float*>(
                        h_i8_base + uint64_t(lm) * 2304ull + 1152ull);
                    const float val = float(cOut[i]) * sh * w2_sc[uint32_t(n0) + ln];
                    tg.out[lm * 64u + ln] = bfloat(val);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced FULL 128-BYTE CACHELINE bfloat4 stores to moe_slot_buf:
        // 16 threads/row * 8 B = 128 B aligned cacheline -> ZERO DRAM partial-line RMW!
        const uint32_t c4 = uint32_t(tid) & 15u;
        const uint32_t r0 = uint32_t(tid) >> 4u;
        for (uint32_t lm = r0; lm < tile.m_rem; lm += 8u) {
            const uint32_t dst_slot = tile_slots[lm];
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                moe_slot_buf + uint64_t(dst_slot) * INK5_D_MODEL + uint32_t(n0));
            dst4[c4] = tg.out4[lm * 16u + c4];
        }
    }
}

inline void moe_hot_na_int8_mirror_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs&   args,
    device bfloat*            moe_slot_buf,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    threadgroup Ink5Arena3Tg& tg)
{
    device const MoePlanHeader* plan = ink5_as_cptr<MoePlanHeader>(args.va_moe_plan);
    if (tgid.x >= plan->total_hot_tiles) {
        return;
    }
    const uint32_t tile_idx = tgid.x;
    if (tid == 0u) {
        tg.init_tile = ink5_resolve_hot_tile(tile_idx, plan);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Ink5HotTileInfo tile = tg.init_tile;
    if (!tile.valid) {
        return;
    }
    device const uint32_t* tile_slots = ink5_as_cptr<uint32_t>(plan->va_sorted_token_slots) + tile.slot_off;

    if (tile.m_rem <= 16u) {
        moe_hot_na_int8_mirror_tile<16>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
    } else if (tile.m_rem <= 32u) {
        moe_hot_na_int8_mirror_tile<32>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
    } else {
        moe_hot_na_int8_mirror_tile<64>(desc, args, moe_slot_buf, tile, tile_slots, tgid, tgs, tid, tg);
    }
}

kernel void inkling_moe_hot_na_int8_mirror(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_gdesc;
    threadgroup Ink5Arena3Tg tg; // Exact 8.0 KiB (4 TGs/core = 160 TGs/wave!)
    moe_hot_na_int8_mirror_impl(desc, args, moe_slot_buf, tgid, tgs, tid, tg);
}

kernel void moe_hot_na_int8_mirror(
    constant LayerDescriptor& desc         [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device bfloat*            moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_gdesc;
    threadgroup Ink5Arena3Tg tg; // Exact 8.0 KiB (4 TGs/core = 160 TGs/wave!)
    moe_hot_na_int8_mirror_impl(desc, args, moe_slot_buf, tgid, tgs, tid, tg);
}

#endif // defined(__HAVE_TENSOR__)

// =============================================================================
// 6. DETERMINISTIC SERIAL COMBINE FOR BATCHED / PREFILL (B >= 6)
//    Grid: (40, M, 1)  |  TG: (128, 1, 1)
//    Accumulates moe_slot_buf[(tok*8 + slot)*2304 + col] strictly over
//    slot = 0, 1, ..., 7 weighted by router_topk_weights[tok*8 + slot] into
//    FP32 args.va_sublayer_out[tok*2304 + col]. ZERO atomics -> 0-ULP replay!
// =============================================================================

inline void moe_batched_serial_combine_impl(
    constant Ink5VisitArgs& args,
    device const bfloat*    moe_slot_buf,
    uint2  tgid,
    uint2  tgs,
    ushort tid)
{
    // Fast 4-Token/TG Vectorized bfloat4/float4 Zero-Barrier Path ({18, M, 1} x 128 threads -> 4 warps = 4 tokens/TG!)
    if (tgs.x == 18u) {
        const uint32_t tok_base = tgid.y * 4u;
        if (tok_base >= args.num_tokens) return;
        const uint32_t tok = tok_base + uint32_t(tid >> 5);
        if (tok >= args.num_tokens) return;
        const uint32_t c4 = tgid.x * 32u + uint32_t(tid & 31u);
        device float4* dst4 = reinterpret_cast<device float4*>(
            ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * INK5_D_MODEL);
        if (args.num_tokens <= 8u) {
            // Decode2PassCoalesced M in 2..8: pre-weighted FP32 slots -> exact 0-ULP ascending sum 0..7!
            device const float4* sf4 = reinterpret_cast<device const float4*>(
                reinterpret_cast<device const float*>(moe_slot_buf) + uint64_t(tok) * INK5_TOP_K * INK5_D_MODEL);
            constexpr uint32_t D4 = INK5_D_MODEL / 4u; // 576
            float4 sum4 = float4(0.0f);
            sum4 = sum4 + sf4[0u * D4 + c4];
            sum4 = sum4 + sf4[1u * D4 + c4];
            sum4 = sum4 + sf4[2u * D4 + c4];
            sum4 = sum4 + sf4[3u * D4 + c4];
            sum4 = sum4 + sf4[4u * D4 + c4];
            sum4 = sum4 + sf4[5u * D4 + c4];
            sum4 = sum4 + sf4[6u * D4 + c4];
            sum4 = sum4 + sf4[7u * D4 + c4];
            dst4[c4] = sum4;
            return;
        }
        device const float* topk_w = ink5_as_cptr<float>(args.va_router_topk_weights) + uint64_t(tok) * INK5_TOP_K;
        const float w0 = topk_w[0], w1 = topk_w[1], w2 = topk_w[2], w3 = topk_w[3];
        const float w4 = topk_w[4], w5 = topk_w[5], w6 = topk_w[6], w7 = topk_w[7];
        device const bfloat4* sb4 = reinterpret_cast<device const bfloat4*>(
            moe_slot_buf + uint64_t(tok) * INK5_TOP_K * INK5_D_MODEL);
        constexpr uint32_t D4 = INK5_D_MODEL / 4u; // 576
        float4 sum4 = float4(0.0f);
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[0u * D4 + c4]) * w0;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[1u * D4 + c4]) * w1;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[2u * D4 + c4]) * w2;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[3u * D4 + c4]) * w3;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[4u * D4 + c4]) * w4;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[5u * D4 + c4]) * w5;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[6u * D4 + c4]) * w6;
        sum4 = sum4 + ink5_bf16x4_to_float4(sb4[7u * D4 + c4]) * w7;
        dst4[c4] = sum4;
        return;
    }

    const uint32_t tok = tgid.y;
    if (tok >= args.num_tokens) {
        return;
    }

    device float* dst = ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * INK5_D_MODEL;

    device const float* topk_w = ink5_as_cptr<float>(args.va_router_topk_weights) + uint64_t(tok) * INK5_TOP_K;
    const float w0 = topk_w[0], w1 = topk_w[1], w2 = topk_w[2], w3 = topk_w[3];
    const float w4 = topk_w[4], w5 = topk_w[5], w6 = topk_w[6], w7 = topk_w[7];

    const uint64_t slot_base = uint64_t(tok) * INK5_TOP_K * INK5_D_MODEL;
    device const bfloat* s0 = moe_slot_buf + slot_base + 0ull * INK5_D_MODEL;
    device const bfloat* s1 = moe_slot_buf + slot_base + 1ull * INK5_D_MODEL;
    device const bfloat* s2 = moe_slot_buf + slot_base + 2ull * INK5_D_MODEL;
    device const bfloat* s3 = moe_slot_buf + slot_base + 3ull * INK5_D_MODEL;
    device const bfloat* s4 = moe_slot_buf + slot_base + 4ull * INK5_D_MODEL;
    device const bfloat* s5 = moe_slot_buf + slot_base + 5ull * INK5_D_MODEL;
    device const bfloat* s6 = moe_slot_buf + slot_base + 6ull * INK5_D_MODEL;
    device const bfloat* s7 = moe_slot_buf + slot_base + 7ull * INK5_D_MODEL;

    // Distribute 2304 columns evenly across tgs.x TGs (legacy unit-test fallback)
    const uint32_t cols_per_tg = (INK5_D_MODEL + tgs.x - 1u) / tgs.x;
    const uint32_t c_start     = tgid.x * cols_per_tg;
    const uint32_t c_end       = min(INK5_D_MODEL, c_start + cols_per_tg);

    for (uint32_t c = c_start + uint32_t(tid); c < c_end; c += 128u) {
        // STRICT ASCENDING SLOT ORDER 0..7 FOR 0-ULP DETERMINISTIC REPLAY
        float sum = 0.0f;
        sum = sum + float(s0[c]) * w0;
        sum = sum + float(s1[c]) * w1;
        sum = sum + float(s2[c]) * w2;
        sum = sum + float(s3[c]) * w3;
        sum = sum + float(s4[c]) * w4;
        sum = sum + float(s5[c]) * w5;
        sum = sum + float(s6[c]) * w6;
        sum = sum + float(s7[c]) * w7;
        dst[c] = sum;
    }
}

kernel void inkling_moe_batched_serial_combine(
    constant LayerDescriptor& _desc        [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device const bfloat*      moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_desc;
    (void)_gdesc;
    moe_batched_serial_combine_impl(args, moe_slot_buf, tgid, tgs, tid);
}

kernel void moe_batched_combine(
    constant LayerDescriptor& _desc        [[buffer(0)]],
    constant Ink5VisitArgs&   args         [[buffer(1)]],
    constant Ink5GlobalDescriptor& _gdesc  [[buffer(2)]],
    device const bfloat*      moe_slot_buf [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_desc;
    (void)_gdesc;
    moe_batched_serial_combine_impl(args, moe_slot_buf, tgid, tgs, tid);
}
