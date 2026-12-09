// =============================================================================
// shaders/gemm/inkling_dense.metal
// Production Metal 4.0 / 4.1 Dense GEMV, Neural Accelerator matmul2d & LM Head
// Kernels for Inkling 2 Mini on 128 GB Apple M5 Max (40-Core GPU, 614 GB/s)
//
// Compiled at runtime via MTL4Compiler (MTLMathModeRelaxed,
// MTLMathFloatingPointFunctionsFast, MTLLanguageVersion4_1 w/ 4_0 compat guard).
//
// CRITICAL APPLE MPP / METAL 4.1 RULES ENFORCED THROUGHOUT:
//   1. Non-const metal::tensor<device T, ..., tensor_inline> (const_cast on
//      const kernel pointers) to avoid Apple MPPTensorOpsMatMul2dImpl.h bug.
//   2. Innermost-first extents(cols, rows) and zero .slice() calls (pointer-
//      offset tensor_inline only).
//   3. Zero mixed FP16xINT8 / FP16xINT4 on M5 Neural Accelerators (INT8-g64
//      uses TG-staged dequant to threadgroup half -> pure FP16xFP16 matmul2d).
//   4. 16-bit ushort inner K-loops for maximum Apple GPU ALU throughput.
//   5. 0-ULP deterministic butterfly reductions via shaders/common/ink5_math.metal.
//   6. LM Head strictly outputs FP32 logits, applies final_logit_softcapping=30.0,
//      and hard-masks ALL vocab_id >= 200,058 (INK5_UNPADDED_VOCAB) to -INFINITY.
//
// =============================================================================
// REQUIRED THREADGROUP SIZES (requiredThreadsPerThreadgroup) FOR ALL KERNELS
// =============================================================================
//   Kernel Name                      | matmul2d? | requiredThreadsPerThreadgroup | Dispatch Grid
//   ---------------------------------+-----------+-------------------------------+---------------------------
//   inkling_qkvg_decode_bf16         | No        | (0, 0, 0) [launch (128,1,1)]  | (128, M, 1)
//   qkvg_decode_bf16                 | No        | (0, 0, 0) [launch (128,1,1)]  | (128, M, 1)
//   inkling_qkvg_decode_int8g64      | No        | (0, 0, 0) [launch (128,1,1)]  | (128, M, 1)
//   qkvg_decode_int8g64              | No        | (0, 0, 0) [launch (128,1,1)]  | (128, M, 1)
//   inkling_wo_decode_bf16           | No        | (0, 0, 0) [launch (128,1,1)]  | (36..40, M, 1)
//   wo_decode_bf16                   | No        | (0, 0, 0) [launch (128,1,1)]  | (36..40, M, 1)
//   inkling_wo_decode_int8g64        | No        | (0, 0, 0) [launch (128,1,1)]  | (36..40, M, 1)
//   wo_decode_int8g64                | No        | (0, 0, 0) [launch (128,1,1)]  | (36..40, M, 1)
//   inkling_dense_gemm_fp16_na       | YES (4SG) | (128, 1, 1)  MANDATORY        | (128|36, ceil(M/64), 1)
//   inkling_dense_gemm_int8g64_na    | YES (4SG) | (128, 1, 1)  MANDATORY        | (128|36, ceil(M/64), 1)
//   dense_gemm_fp16_na               | YES (4SG) | (128, 1, 1)  MANDATORY        | (ceil(N/64), ceil(M/64), 1)
//   dense_gemm_bf16_na               | YES (4SG) | (128, 1, 1)  MANDATORY        | (ceil(N/64), ceil(M/64), 1)
//   dense_gemm_rel_logits_na         | YES (4SG) | (128, 1, 1)  MANDATORY        | (ceil(N/64), ceil(M/64), 1)
//   dense_gemm_int8g64_na            | YES (4SG) | (128, 1, 1)  MANDATORY        | (ceil(N/64), ceil(M/64), 1)
//   inkling_lm_head_bf16             | No        | (0, 0, 0) [launch (128,1,1)]  | (1571, B_log, 1)
//   lm_head_bf16                     | No        | (0, 0, 0) [launch (128,1,1)]  | (1571, B_log, 1)
//   inkling_lm_head_int8g64          | No        | (0, 0, 0) [launch (128,1,1)]  | (1571, B_log, 1)
//   lm_head_int8g64                  | No        | (0, 0, 0) [launch (128,1,1)]  | (1571, B_log, 1)
//   inkling_lm_head_bf16_na          | YES (4SG) | (128, 1, 1)  MANDATORY        | (3142, ceil(B_log/64), 1)
//   inkling_lm_head_int8g64_na       | YES (4SG) | (128, 1, 1)  MANDATORY        | (3142, ceil(B_log/64), 1)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#if defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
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
// Shared Argument Structs & Helper Primitives for Dense Kernels
// -----------------------------------------------------------------------------

// Generic GEMM dimension descriptor for standalone NA matmul2d kernels
// (used for wr_du [384,2304], rel_logits_proj [16,1024], attn_sink_proj [24,2304],
//  Q/G/K/V, W_O, and unit tests).
struct Ink5DenseGemmDims {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // b0: output_is_bf16 (else fp32)
};

// LM Head flags for optional softcap bypass (e.g. DSpark base logits before Markov delta)
#define INK5_LMHEAD_FLAG_NO_SOFTCAP  (1u << 0)

// 16-lane deterministic half-warp sum (XOR butterfly 8, 4, 2, 1)
inline float ink5_halfwarp_sum_f32(float v) {
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// Cooperatively load BF16 input vector x[K] -> threadgroup float x_sh[K] (K multiple of 4)
inline void ink5_stage_bf16_vec_f32(
    device const bfloat* x,
    threadgroup float* x_sh,
    ushort tid,
    ushort K)
{
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    const ushort k_vec4 = K >> 2;
    for (ushort i = tid; i < k_vec4; i += 128u) {
        float4 v = ink5_bf16x4_to_float4(x4[i]);
        const ushort base = i << 2;
        x_sh[base + 0u] = v.x;
        x_sh[base + 1u] = v.y;
        x_sh[base + 2u] = v.z;
        x_sh[base + 3u] = v.w;
    }
}

// Cooperatively load BF16 input vector x[K] -> threadgroup bfloat4 x_sh4[K/4] (half TGEM -> 2x occupancy, 0 ULP!)
inline void ink5_stage_bf16_vec(
    device const bfloat* x,
    threadgroup bfloat4* x_sh4,
    ushort tid,
    ushort K)
{
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    const ushort k_vec4 = K >> 2;
    for (ushort i = tid; i < k_vec4; i += 128u) {
        x_sh4[i] = x4[i];
    }
}

// -----------------------------------------------------------------------------
// Core 64-Row BF16 GEMV Block Helper (128 threads = 4 SGs x 16 rows/SG)
// -----------------------------------------------------------------------------
template <bool OUT_FP32>
inline void ink5_gemv_64row_bf16_core(
    device const bfloat* W,
    threadgroup const bfloat4* x_sh4,
    device void* out_ptr,
    uint32_t row_base,
    uint32_t N_limit,
    ushort K,
    ushort sgid,
    ushort lane)
{
    const ushort k_iters = K >> 7; // K / 128 (18 for K=2304, 24 for K=3072)
    const ushort k_vec4_stride = K >> 2;
    const uint32_t sg_row0 = row_base + uint32_t(sgid) * 16u;

    for (ushort r_off = 0u; r_off < 16u; r_off += 4u) {
        const uint32_t r0 = sg_row0 + uint32_t(r_off);
        if (r0 >= N_limit) {
            return;
        }
        const uint32_t r1 = min(r0 + 1u, N_limit - 1u);
        const uint32_t r2 = min(r0 + 2u, N_limit - 1u);
        const uint32_t r3 = min(r0 + 3u, N_limit - 1u);

        device const bfloat4* w0 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r0) * k_vec4_stride;
        device const bfloat4* w1 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r1) * k_vec4_stride;
        device const bfloat4* w2 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r2) * k_vec4_stride;
        device const bfloat4* w3 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r3) * k_vec4_stride;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (ushort kb = 0u; kb < k_iters; ++kb) {
            const ushort kv = kb * 32u + lane;
            const float4 xv = ink5_bf16x4_to_float4(x_sh4[kv]);

            acc0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
            acc1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
            acc2 += dot(xv, ink5_bf16x4_to_float4(w2[kv]));
            acc3 += dot(xv, ink5_bf16x4_to_float4(w3[kv]));
        }

        acc0 = ink5_simd_sum_f32(acc0);
        acc1 = ink5_simd_sum_f32(acc1);
        acc2 = ink5_simd_sum_f32(acc2);
        acc3 = ink5_simd_sum_f32(acc3);

        if (lane == 0u) {
            if constexpr (OUT_FP32) {
                device float* dst = static_cast<device float*>(out_ptr);
                dst[r0] = acc0;
                if (r0 + 1u < N_limit) dst[r0 + 1u] = acc1;
                if (r0 + 2u < N_limit) dst[r0 + 2u] = acc2;
                if (r0 + 3u < N_limit) dst[r0 + 3u] = acc3;
            } else {
                device bfloat* dst = static_cast<device bfloat*>(out_ptr);
                dst[r0] = bfloat(acc0);
                if (r0 + 1u < N_limit) dst[r0 + 1u] = bfloat(acc1);
                if (r0 + 2u < N_limit) dst[r0 + 2u] = bfloat(acc2);
                if (r0 + 3u < N_limit) dst[r0 + 3u] = bfloat(acc3);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Core 32-Row BF16 GEMV Block Helper (128 threads = 4 SGs x 8 rows/SG)
// -----------------------------------------------------------------------------
template <bool OUT_FP32>
inline void ink5_gemv_32row_bf16_core(
    device const bfloat* W,
    threadgroup const bfloat4* x_sh4,
    device void* out_ptr,
    uint32_t row_base,
    uint32_t N_limit,
    ushort K,
    ushort sgid,
    ushort lane)
{
    const ushort k_iters = K >> 7; // K / 128 (18 for K=2304, 24 for K=3072)
    const ushort k_vec4_stride = K >> 2;
    const uint32_t sg_row0 = row_base + uint32_t(sgid) * 8u;

    for (ushort r_off = 0u; r_off < 8u; r_off += 4u) {
        const uint32_t r0 = sg_row0 + uint32_t(r_off);
        if (r0 >= N_limit) {
            return;
        }
        const uint32_t r1 = min(r0 + 1u, N_limit - 1u);
        const uint32_t r2 = min(r0 + 2u, N_limit - 1u);
        const uint32_t r3 = min(r0 + 3u, N_limit - 1u);

        device const bfloat4* w0 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r0) * k_vec4_stride;
        device const bfloat4* w1 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r1) * k_vec4_stride;
        device const bfloat4* w2 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r2) * k_vec4_stride;
        device const bfloat4* w3 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r3) * k_vec4_stride;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (ushort kb = 0u; kb < k_iters; ++kb) {
            const ushort kv = kb * 32u + lane;
            const float4 xv = ink5_bf16x4_to_float4(x_sh4[kv]);

            acc0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
            acc1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
            acc2 += dot(xv, ink5_bf16x4_to_float4(w2[kv]));
            acc3 += dot(xv, ink5_bf16x4_to_float4(w3[kv]));
        }

        acc0 = ink5_simd_sum_f32(acc0);
        acc1 = ink5_simd_sum_f32(acc1);
        acc2 = ink5_simd_sum_f32(acc2);
        acc3 = ink5_simd_sum_f32(acc3);

        if (lane == 0u) {
            if constexpr (OUT_FP32) {
                device float* dst = static_cast<device float*>(out_ptr);
                dst[r0] = acc0;
                if (r0 + 1u < N_limit) dst[r0 + 1u] = acc1;
                if (r0 + 2u < N_limit) dst[r0 + 2u] = acc2;
                if (r0 + 3u < N_limit) dst[r0 + 3u] = acc3;
            } else {
                device bfloat* dst = static_cast<device bfloat*>(out_ptr);
                dst[r0] = bfloat(acc0);
                if (r0 + 1u < N_limit) dst[r0 + 1u] = bfloat(acc1);
                if (r0 + 2u < N_limit) dst[r0 + 2u] = bfloat(acc2);
                if (r0 + 3u < N_limit) dst[r0 + 3u] = bfloat(acc3);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Core 16-Row BF16 GEMV Block Helper (128 threads = 4 SGs x 4 rows/SG)
// Single 4-row unrolled pass -> fits {144, 1, 1} W_O in 1 single resident wave!
// -----------------------------------------------------------------------------
template <bool OUT_FP32>
inline void ink5_gemv_16row_bf16_core(
    device const bfloat* W,
    threadgroup const bfloat4* x_sh4,
    device void* out_ptr,
    uint32_t row_base,
    uint32_t N_limit,
    ushort K,
    ushort sgid,
    ushort lane)
{
    const ushort k_iters = K >> 7;
    const ushort k_vec4_stride = K >> 2;
    const uint32_t r0 = row_base + uint32_t(sgid) * 4u;
    if (r0 >= N_limit) {
        return;
    }
    const uint32_t r1 = min(r0 + 1u, N_limit - 1u);
    const uint32_t r2 = min(r0 + 2u, N_limit - 1u);
    const uint32_t r3 = min(r0 + 3u, N_limit - 1u);

    device const bfloat4* w0 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r0) * k_vec4_stride;
    device const bfloat4* w1 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r1) * k_vec4_stride;
    device const bfloat4* w2 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r2) * k_vec4_stride;
    device const bfloat4* w3 = reinterpret_cast<device const bfloat4*>(W) + uint64_t(r3) * k_vec4_stride;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const ushort k_even = k_iters & ~ushort(1u);
    for (ushort kb = 0u; kb < k_even; kb += 2u) {
        const ushort kv0 = kb * 32u + lane;
        const ushort kv1 = kv0 + 32u;

        // Dual-kb upfront device loads -> 2x Little's-Law DRAM MLP (0.000000 ULP strict kb, kb+1 order!)
        const bfloat4 w0a = w0[kv0];
        const bfloat4 w1a = w1[kv0];
        const bfloat4 w2a = w2[kv0];
        const bfloat4 w3a = w3[kv0];
        const bfloat4 w0b = w0[kv1];
        const bfloat4 w1b = w1[kv1];
        const bfloat4 w2b = w2[kv1];
        const bfloat4 w3b = w3[kv1];

        const float4 xv0 = ink5_bf16x4_to_float4(x_sh4[kv0]);
        acc0 += dot(xv0, ink5_bf16x4_to_float4(w0a));
        acc1 += dot(xv0, ink5_bf16x4_to_float4(w1a));
        acc2 += dot(xv0, ink5_bf16x4_to_float4(w2a));
        acc3 += dot(xv0, ink5_bf16x4_to_float4(w3a));

        const float4 xv1 = ink5_bf16x4_to_float4(x_sh4[kv1]);
        acc0 += dot(xv1, ink5_bf16x4_to_float4(w0b));
        acc1 += dot(xv1, ink5_bf16x4_to_float4(w1b));
        acc2 += dot(xv1, ink5_bf16x4_to_float4(w2b));
        acc3 += dot(xv1, ink5_bf16x4_to_float4(w3b));
    }
    if (k_even < k_iters) {
        const ushort kv = k_even * 32u + lane;
        const float4 xv = ink5_bf16x4_to_float4(x_sh4[kv]);
        acc0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
        acc1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
        acc2 += dot(xv, ink5_bf16x4_to_float4(w2[kv]));
        acc3 += dot(xv, ink5_bf16x4_to_float4(w3[kv]));
    }

    acc0 = ink5_simd_sum_f32(acc0);
    acc1 = ink5_simd_sum_f32(acc1);
    acc2 = ink5_simd_sum_f32(acc2);
    acc3 = ink5_simd_sum_f32(acc3);

    if (lane == 0u) {
        if constexpr (OUT_FP32) {
            device float* dst = static_cast<device float*>(out_ptr);
            dst[r0] = acc0;
            if (r0 + 1u < N_limit) dst[r0 + 1u] = acc1;
            if (r0 + 2u < N_limit) dst[r0 + 2u] = acc2;
            if (r0 + 3u < N_limit) dst[r0 + 3u] = acc3;
        } else {
            device bfloat* dst = static_cast<device bfloat*>(out_ptr);
            dst[r0] = bfloat(acc0);
            if (r0 + 1u < N_limit) dst[r0 + 1u] = bfloat(acc1);
            if (r0 + 2u < N_limit) dst[r0 + 2u] = bfloat(acc2);
            if (r0 + 3u < N_limit) dst[r0 + 3u] = bfloat(acc3);
        }
    }
}

// -----------------------------------------------------------------------------
// Core 64-Row INT8-g64 Packet GEMV Helper (128 threads = 4 SGs x 2 half-warps)
// -----------------------------------------------------------------------------
template <bool OUT_FP32>
inline void ink5_gemv_64row_int8g64_core(
    device const uchar* W_pkts,
    threadgroup const bfloat4* x_sh4,
    device void* out_ptr,
    uint32_t n_blk,
    uint32_t N_limit,
    ushort K,
    ushort sgid,
    ushort lane)
{
    const ushort k_blks = K >> 6; // K / 64 (36 for K=2304, 48 for K=3072)
    const ushort sub    = lane >> 4;   // 0 or 1 (adjacent row within SIMD group)
    const ushort lane16 = lane & 15u;  // 0..15 (4 K-elements per lane = 64 K total)
    const uint32_t row_base = n_blk * 64u;

    float acc[8];
    #pragma unroll
    for (ushort j = 0u; j < 8u; ++j) {
        acc[j] = 0.0f;
    }

    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    for (ushort kb = 0u; kb < k_blks; ++kb) {
        device const uchar* pkt = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
        device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);

        const float4 xv = ink5_bf16x4_to_float4(x_sh4[kb * 16u + lane16]);

        #pragma unroll
        for (ushort j = 0u; j < 8u; ++j) {
            const ushort local_r = sgid * 16u + j * 2u + sub;
            const char4 w4 = w_c4[local_r * 16u + lane16];
            const float p = dot(xv, float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)));
            acc[j] += p * float(sc[local_r]);
        }
    }

    #pragma unroll
    for (ushort j = 0u; j < 8u; ++j) {
        acc[j] = ink5_halfwarp_sum_f32(acc[j]);
    }

    if (lane16 == 0u) {
        #pragma unroll
        for (ushort j = 0u; j < 8u; ++j) {
            const uint32_t r = row_base + uint32_t(sgid * 16u + j * 2u + sub);
            if (r < N_limit) {
                if constexpr (OUT_FP32) {
                    static_cast<device float*>(out_ptr)[r] = acc[j];
                } else {
                    static_cast<device bfloat*>(out_ptr)[r] = bfloat(acc[j]);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Core 32-Row INT8-g64 Packet GEMV Helper (128 threads = 8 half-warps x 4 rows)
// -----------------------------------------------------------------------------
template <bool OUT_FP32>
inline void ink5_gemv_32row_int8g64_core(
    device const uchar* W_pkts,
    threadgroup const bfloat4* x_sh4,
    device void* out_ptr,
    uint32_t n_blk,
    ushort half_n,
    uint32_t N_limit,
    ushort K,
    ushort sgid,
    ushort lane)
{
    const ushort k_blks = K >> 6; // K / 64 (36 for K=2304, 48 for K=3072)
    const ushort sub    = lane >> 4;   // 0 or 1 (adjacent row within SIMD group)
    const ushort lane16 = lane & 15u;  // 0..15 (4 K-elements per lane = 64 K total)
    const ushort local_base = half_n * 32u + sgid * 8u + sub;
    const uint32_t row_base = n_blk * 64u;

    float acc[4];
    #pragma unroll
    for (ushort j = 0u; j < 4u; ++j) {
        acc[j] = 0.0f;
    }

    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    for (ushort kb = 0u; kb < k_blks; ++kb) {
        device const uchar* pkt = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
        device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);

        const float4 xv = ink5_bf16x4_to_float4(x_sh4[kb * 16u + lane16]);

        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            const ushort local_r = local_base + j * 2u;
            const char4 w4 = w_c4[local_r * 16u + lane16];
            const float p = dot(xv, float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)));
            acc[j] += p * float(sc[local_r]);
        }
    }

    #pragma unroll
    for (ushort j = 0u; j < 4u; ++j) {
        acc[j] = ink5_halfwarp_sum_f32(acc[j]);
    }

    if (lane16 == 0u) {
        #pragma unroll
        for (ushort j = 0u; j < 4u; ++j) {
            const uint32_t r = row_base + uint32_t(local_base + j * 2u);
            if (r < N_limit) {
                if constexpr (OUT_FP32) {
                    static_cast<device float*>(out_ptr)[r] = acc[j];
                } else {
                    static_cast<device bfloat*>(out_ptr)[r] = bfloat(acc[j]);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Core 16-Row INT8-g64 Packet GEMV Helper (128 threads = 8 half-warps x 2 rows)
// Quarter-packet (qtr_n in 0..3) -> fits {144, 1, 1} W_O in 1 single resident wave!
// -----------------------------------------------------------------------------
template <bool OUT_FP32>
inline void ink5_gemv_16row_int8g64_core(
    device const uchar* W_pkts,
    threadgroup const bfloat4* x_sh4,
    device void* out_ptr,
    uint32_t n_blk,
    ushort qtr_n,
    uint32_t N_limit,
    ushort K,
    ushort sgid,
    ushort lane)
{
    const ushort k_blks = K >> 6;
    const ushort sub    = lane >> 4;
    const ushort lane16 = lane & 15u;
    const ushort local_base = qtr_n * 16u + sgid * 4u + sub;
    const uint32_t row_base = n_blk * 64u;

    float acc[2] = {0.0f, 0.0f};
    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    const ushort lr0 = local_base;
    const ushort lr1 = local_base + 2u;
    const ushort w_idx0 = lr0 * 16u + lane16;
    const ushort w_idx1 = lr1 * 16u + lane16;
    const ushort k_even = k_blks & ~ushort(1u);
    for (ushort kb = 0u; kb < k_even; kb += 2u) {
        device const uchar* pkt0 = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const uchar* pkt1 = pkt0 + uint64_t(INK5_INT8_G64_PKT_BYTES);

        // Dual-kb upfront DRAM loads -> 2x Little's-Law MLP (strict kb, kb+1 order -> 0.000000 ULP!)
        const char4 w0a = reinterpret_cast<device const char4*>(pkt0)[w_idx0];
        const char4 w1a = reinterpret_cast<device const char4*>(pkt0)[w_idx1];
        const half  s0a = reinterpret_cast<device const half*>(pkt0 + 4096u)[lr0];
        const half  s1a = reinterpret_cast<device const half*>(pkt0 + 4096u)[lr1];

        const char4 w0b = reinterpret_cast<device const char4*>(pkt1)[w_idx0];
        const char4 w1b = reinterpret_cast<device const char4*>(pkt1)[w_idx1];
        const half  s0b = reinterpret_cast<device const half*>(pkt1 + 4096u)[lr0];
        const half  s1b = reinterpret_cast<device const half*>(pkt1 + 4096u)[lr1];

        const float4 xv0 = ink5_bf16x4_to_float4(x_sh4[kb * 16u + lane16]);
        acc[0] += dot(xv0, float4(float(w0a.x), float(w0a.y), float(w0a.z), float(w0a.w))) * float(s0a);
        acc[1] += dot(xv0, float4(float(w1a.x), float(w1a.y), float(w1a.z), float(w1a.w))) * float(s1a);

        const float4 xv1 = ink5_bf16x4_to_float4(x_sh4[(kb + 1u) * 16u + lane16]);
        acc[0] += dot(xv1, float4(float(w0b.x), float(w0b.y), float(w0b.z), float(w0b.w))) * float(s0b);
        acc[1] += dot(xv1, float4(float(w1b.x), float(w1b.y), float(w1b.z), float(w1b.w))) * float(s1b);
    }
    if (k_even < k_blks) {
        device const uchar* pkt = W_pkts + (n_pkt_base + uint64_t(k_even)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
        const char4 w0 = reinterpret_cast<device const char4*>(pkt)[w_idx0];
        const char4 w1 = reinterpret_cast<device const char4*>(pkt)[w_idx1];
        const half  s0 = reinterpret_cast<device const half*>(pkt + 4096u)[lr0];
        const half  s1 = reinterpret_cast<device const half*>(pkt + 4096u)[lr1];
        const float4 xv = ink5_bf16x4_to_float4(x_sh4[k_even * 16u + lane16]);
        acc[0] += dot(xv, float4(float(w0.x), float(w0.y), float(w0.z), float(w0.w))) * float(s0);
        acc[1] += dot(xv, float4(float(w1.x), float(w1.y), float(w1.z), float(w1.w))) * float(s1);
    }

    acc[0] = ink5_halfwarp_sum_f32(acc[0]);
    acc[1] = ink5_halfwarp_sum_f32(acc[1]);

    if (lane16 == 0u) {
        #pragma unroll
        for (ushort j = 0u; j < 2u; ++j) {
            const uint32_t r = row_base + uint32_t(local_base + j * 2u);
            if (r < N_limit) {
                if constexpr (OUT_FP32) {
                    static_cast<device float*>(out_ptr)[r] = acc[j];
                } else {
                    static_cast<device bfloat*>(out_ptr)[r] = bfloat(acc[j]);
                }
            }
        }
    }
}

// =============================================================================
// 1. BALANCED 256-TG (32-ROW) / 128-TG (64-ROW) Q/G/K/V DECODE GEMV
//    4.5 KiB TGEM (bfloat4 x_sh4[576]) -> 6 TGs/core = 240 resident TGs!
// =============================================================================

inline void qkvg_decode_bf16_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup bfloat4* x_sh4)
{
    const uint32_t tok = tgid.y;
    const bool is_32row = (tgs.x == 256u);
    const uint32_t blk64 = is_32row ? (tgid.x >> 1) : tgid.x;
    const ushort half_n  = is_32row ? ushort(tgid.x & 1u) : 0u;
    if (tok >= args.num_tokens || blk64 >= 128u) {
        return;
    }

    device const bfloat* x_ptr = nullptr;
    device const bfloat* W_ptr = nullptr;
    device bfloat* out_ptr = nullptr;
    uint32_t n_blk = 0u;
    uint32_t N_limit = 0u;

    const bool three_in = (desc.is_3_input != 0u);
    if (blk64 < 48u) {
        x_ptr   = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_ptr   = ink5_as_cptr<bfloat>(desc.va_wq_du);
        out_ptr = ink5_as_ptr<bfloat>(args.va_q_buf) + uint64_t(tok) * INK5_Q_DIM;
        n_blk   = blk64;
        N_limit = INK5_Q_DIM;
    } else if (blk64 < 96u) {
        x_ptr   = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_ptr   = ink5_as_cptr<bfloat>(desc.va_gate_attn);
        out_ptr = ink5_as_ptr<bfloat>(args.va_g_buf) + uint64_t(tok) * INK5_Q_DIM;
        n_blk   = blk64 - 48u;
        N_limit = INK5_Q_DIM;
    } else if (blk64 < 112u) {
        x_ptr   = ink5_as_cptr<bfloat>(three_in ? args.va_x_k : args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_ptr   = ink5_as_cptr<bfloat>(desc.va_wk_dv);
        out_ptr = ink5_as_ptr<bfloat>(args.va_k_buf) + uint64_t(tok) * INK5_KV_DIM;
        n_blk   = blk64 - 96u;
        N_limit = INK5_KV_DIM;
    } else {
        x_ptr   = ink5_as_cptr<bfloat>(three_in ? args.va_x_v : args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_ptr   = ink5_as_cptr<bfloat>(desc.va_wv_dv);
        out_ptr = ink5_as_ptr<bfloat>(args.va_v_buf) + uint64_t(tok) * INK5_KV_DIM;
        n_blk   = blk64 - 112u;
        N_limit = INK5_KV_DIM;
    }

    ink5_stage_bf16_vec(x_ptr, x_sh4, tid, ushort(INK5_D_MODEL));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_32row) {
        ink5_gemv_32row_bf16_core<false>(
            W_ptr, x_sh4, static_cast<device void*>(out_ptr),
            n_blk * 64u + uint32_t(half_n) * 32u, N_limit, ushort(INK5_D_MODEL), sgid, lane);
    } else {
        ink5_gemv_64row_bf16_core<false>(
            W_ptr, x_sh4, static_cast<device void*>(out_ptr),
            n_blk * 64u, N_limit, ushort(INK5_D_MODEL), sgid, lane);
    }
}

kernel void inkling_qkvg_decode_bf16(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_D_MODEL / 4u]; // Exact 4,608 B = 4.5 KiB (6 TGs/core = 240 resident!)
    qkvg_decode_bf16_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

kernel void qkvg_decode_bf16(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_D_MODEL / 4u];
    qkvg_decode_bf16_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

inline void qkvg_decode_int8g64_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup bfloat4* x_sh4)
{
    const uint32_t tok = tgid.y;
    const bool is_32row = (tgs.x == 256u);
    const uint32_t blk64 = is_32row ? (tgid.x >> 1) : tgid.x;
    const ushort half_n  = is_32row ? ushort(tgid.x & 1u) : 0u;
    if (tok >= args.num_tokens || blk64 >= 128u) {
        return;
    }

    device const bfloat* x_ptr = nullptr;
    device const uchar*  W_pkts = nullptr;
    device bfloat* out_ptr = nullptr;
    uint32_t n_blk = 0u;
    uint32_t N_limit = 0u;

    const bool three_in = (desc.is_3_input != 0u);
    if (blk64 < 48u) {
        x_ptr   = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_pkts  = ink5_as_cptr<uchar>(desc.va_wq_du);
        out_ptr = ink5_as_ptr<bfloat>(args.va_q_buf) + uint64_t(tok) * INK5_Q_DIM;
        n_blk   = blk64;
        N_limit = INK5_Q_DIM;
    } else if (blk64 < 96u) {
        x_ptr   = ink5_as_cptr<bfloat>(args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_pkts  = ink5_as_cptr<uchar>(desc.va_gate_attn);
        out_ptr = ink5_as_ptr<bfloat>(args.va_g_buf) + uint64_t(tok) * INK5_Q_DIM;
        n_blk   = blk64 - 48u;
        N_limit = INK5_Q_DIM;
    } else if (blk64 < 112u) {
        x_ptr   = ink5_as_cptr<bfloat>(three_in ? args.va_x_k : args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_pkts  = ink5_as_cptr<uchar>(desc.va_wk_dv);
        out_ptr = ink5_as_ptr<bfloat>(args.va_k_buf) + uint64_t(tok) * INK5_KV_DIM;
        n_blk   = blk64 - 96u;
        N_limit = INK5_KV_DIM;
    } else {
        x_ptr   = ink5_as_cptr<bfloat>(three_in ? args.va_x_v : args.va_x_q) + uint64_t(tok) * INK5_D_MODEL;
        W_pkts  = ink5_as_cptr<uchar>(desc.va_wv_dv);
        out_ptr = ink5_as_ptr<bfloat>(args.va_v_buf) + uint64_t(tok) * INK5_KV_DIM;
        n_blk   = blk64 - 112u;
        N_limit = INK5_KV_DIM;
    }

    ink5_stage_bf16_vec(x_ptr, x_sh4, tid, ushort(INK5_D_MODEL));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_32row) {
        ink5_gemv_32row_int8g64_core<false>(
            W_pkts, x_sh4, static_cast<device void*>(out_ptr),
            n_blk, half_n, N_limit, ushort(INK5_D_MODEL), sgid, lane);
    } else {
        ink5_gemv_64row_int8g64_core<false>(
            W_pkts, x_sh4, static_cast<device void*>(out_ptr),
            n_blk, N_limit, ushort(INK5_D_MODEL), sgid, lane);
    }
}

kernel void inkling_qkvg_decode_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_D_MODEL / 4u]; // Exact 4,608 B = 4.5 KiB (6 TGs/core = 240 resident!)
    qkvg_decode_int8g64_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

kernel void qkvg_decode_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_D_MODEL / 4u];
    qkvg_decode_int8g64_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

// =============================================================================
// 2. W_O DECODE GEMV ([2304, 3072], outputs FP32 to args.va_sublayer_out)
//    6.0 KiB TGEM (bfloat4 x_sh4[768]) -> 5 TGs/core = 200 resident TGs!
//    Grid: (144, M, 1) [16-row, 1 single wave!] | (72, M, 1) [32-row] | (36..40, M, 1) [64-row]
// =============================================================================

inline void wo_decode_bf16_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup bfloat4* x_sh4)
{
    const uint32_t tok = tgid.y;
    const bool is_16row = (tgs.x == 144u);
    const bool is_32row = (tgs.x == 72u);
    const uint32_t max_x = is_16row ? 144u : (is_32row ? 72u : 36u);
    if (tok >= args.num_tokens || tgid.x >= max_x) {
        return;
    }

    device const bfloat* x_ptr = ink5_as_cptr<bfloat>(args.va_attn_out) + uint64_t(tok) * INK5_Q_DIM;
    device const bfloat* W_ptr = ink5_as_cptr<bfloat>(desc.va_wo_ud);
    device float* out_ptr      = ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * INK5_D_MODEL;

    ink5_stage_bf16_vec(x_ptr, x_sh4, tid, ushort(INK5_Q_DIM));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_16row) {
        ink5_gemv_16row_bf16_core<true>(
            W_ptr, x_sh4, static_cast<device void*>(out_ptr),
            tgid.x * 16u, INK5_D_MODEL, ushort(INK5_Q_DIM), sgid, lane);
    } else if (is_32row) {
        const uint32_t n_blk = tgid.x >> 1;
        const ushort half_n  = ushort(tgid.x & 1u);
        ink5_gemv_32row_bf16_core<true>(
            W_ptr, x_sh4, static_cast<device void*>(out_ptr),
            n_blk * 64u + uint32_t(half_n) * 32u, INK5_D_MODEL, ushort(INK5_Q_DIM), sgid, lane);
    } else {
        for (uint32_t n_blk = tgid.x; n_blk < 36u; n_blk += tgs.x) {
            ink5_gemv_64row_bf16_core<true>(
                W_ptr, x_sh4, static_cast<device void*>(out_ptr),
                n_blk * 64u, INK5_D_MODEL, ushort(INK5_Q_DIM), sgid, lane);
        }
    }
}

kernel void inkling_wo_decode_bf16(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_Q_DIM / 4u]; // Exact 6,144 B = 6.0 KiB (5 TGs/core = 200 resident!)
    wo_decode_bf16_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

kernel void wo_decode_bf16(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_Q_DIM / 4u];
    wo_decode_bf16_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

inline void wo_decode_int8g64_impl(
    constant LayerDescriptor& desc,
    constant Ink5VisitArgs& args,
    uint2 tgid,
    uint2 tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup bfloat4* x_sh4)
{
    const uint32_t tok = tgid.y;
    const bool is_16row = (tgs.x == 144u);
    const bool is_32row = (tgs.x == 72u);
    const uint32_t max_x = is_16row ? 144u : (is_32row ? 72u : 36u);
    if (tok >= args.num_tokens || tgid.x >= max_x) {
        return;
    }

    device const bfloat* x_ptr  = ink5_as_cptr<bfloat>(args.va_attn_out) + uint64_t(tok) * INK5_Q_DIM;
    device const uchar*  W_pkts = ink5_as_cptr<uchar>(desc.va_wo_ud);
    device float* out_ptr       = ink5_as_ptr<float>(args.va_sublayer_out) + uint64_t(tok) * INK5_D_MODEL;

    ink5_stage_bf16_vec(x_ptr, x_sh4, tid, ushort(INK5_Q_DIM));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_16row) {
        const uint32_t n_blk = tgid.x >> 2;
        const ushort qtr_n   = ushort(tgid.x & 3u);
        ink5_gemv_16row_int8g64_core<true>(
            W_pkts, x_sh4, static_cast<device void*>(out_ptr),
            n_blk, qtr_n, INK5_D_MODEL, ushort(INK5_Q_DIM), sgid, lane);
    } else if (is_32row) {
        const uint32_t n_blk = tgid.x >> 1;
        const ushort half_n  = ushort(tgid.x & 1u);
        ink5_gemv_32row_int8g64_core<true>(
            W_pkts, x_sh4, static_cast<device void*>(out_ptr),
            n_blk, half_n, INK5_D_MODEL, ushort(INK5_Q_DIM), sgid, lane);
    } else {
        for (uint32_t n_blk = tgid.x; n_blk < 36u; n_blk += tgs.x) {
            ink5_gemv_64row_int8g64_core<true>(
                W_pkts, x_sh4, static_cast<device void*>(out_ptr),
                n_blk, INK5_D_MODEL, ushort(INK5_Q_DIM), sgid, lane);
        }
    }
}

kernel void inkling_wo_decode_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_Q_DIM / 4u]; // Exact 6,144 B = 6.0 KiB (5 TGs/core = 200 resident!)
    wo_decode_int8g64_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

kernel void wo_decode_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 x_sh4[INK5_Q_DIM / 4u];
    wo_decode_int8g64_impl(desc, args, tgid, tgs, tid, sgid, lane, x_sh4);
}

// =============================================================================
// 3. PREFILL / BATCHED (M >= 4) DENSE NEURAL ACCELERATOR GEMM (mpp::matmul2d)
//    MANDATORY requiredThreadsPerThreadgroup = (128, 1, 1) [execution_simdgroups<4>]
//
//    Includes:
//      - inkling_dense_gemm_fp16_na    (visit-integrated BF16xBF16->FP32/BF16 NA)
//      - inkling_dense_gemm_int8g64_na (visit-integrated TG-staged FP16xFP16 NA)
//      - dense_gemm_fp16_na            (standalone NT half x half -> float/half)
//      - dense_gemm_bf16_na            (standalone NT bfloat x bfloat -> float/bf16,
//                                       covers Q/G/K/V, W_O, wr_du [384,2304],
//                                       attn_sink_proj [24,2304])
//      - dense_gemm_rel_logits_na      (standalone NN bfloat [M,16] @ [16,1024] -> fp32)
//      - dense_gemm_int8g64_na         (standalone NT INT8-g64 64x64 pkts -> fp32/bf16)
// =============================================================================

#if defined(__HAVE_TENSOR__)

// Shared 16 KiB TGEM union for TG-staged NA matmul2d + K=128 bfloat B staging + epilogue
union alignas(16) Ink5DenseTg64 {
    struct {
        half a[64 * 64]; // 8 KiB (stride 64 half = 128 B exact alignment!)
        half b[64 * 64]; // 8 KiB (stride 64 half = 128 B exact alignment!)
    } ab;
    bfloat b_bf16[64 * 128]; // 16 KiB exact (stride 128 bfloat = 256 B alignment -> 2 TGs/core!)
    float  c[64 * 64];       // 16 KiB epilogue staging (16-B aligned for float4)
};

// Exact 8.0 KiB TGEM union for M in 2..32 SmallNA kernels (4 TGs/core = 160 TGs/wave on M5 Max!)
union alignas(16) Ink5DenseTg32 {
    bfloat b_bf16[32 * 128]; // 8,192 B exact (stride 128 bfloat = 256 B aligned!)
    float  c[32 * 64];       // 8,192 B exact (covers M_TILE <= 32 x N_TILE <= 64, 16-B aligned!)
};
static_assert(sizeof(Ink5DenseTg32) == 8192u, "Ink5DenseTg32 must be exact 8.0 KiB (4 TGs/core)");

// Templated adaptive M_TILE in {16, 32, 64} NT BF16xBF16 -> FP32/BF16 NA matmul2d
template <int M_TILE, typename TgT>
inline void ink5_na_bf16_nt_tile_m(
    device const bfloat* A,
    device const bfloat* B,
    device void* C_out,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t n0,
    int32_t m_rem,
    int32_t n_rem,
    bool out_is_bf16,
    ushort tid,
    threadgroup TgT& tg)
{
    // Non-const tensor_inline (Apple MPP const-bug workaround), innermost-first extents(cols, rows)
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(A) + int64_t(m0) * K,
        dextents<int32_t, 2>(K, m_rem),
        array<int32_t, 2>{1, K});

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(B) + int64_t(n0) * K,
        dextents<int32_t, 2>(K, n_rem),
        array<int32_t, 2>{1, K});

    constexpr auto desc_mm = matmul2d_descriptor(
        M_TILE, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mm, execution_simdgroups<4>> op;

    if (!out_is_bf16) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
            static_cast<device float*>(C_out) + int64_t(m0) * N + n0,
            dextents<int32_t, 2>(n_rem, m_rem),
            array<int32_t, 2>{1, N});
        op.run(tA, tB, tC);
    } else {
        tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
            tg.c,
            extents<int32_t, 64, M_TILE>(),
            array<int32_t, 2>{1, 64});
        op.run(tA, tB, tC_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* dst = static_cast<device bfloat*>(C_out);
        if (n_rem == 64 && ((N & 3) == 0) && ((n0 & 3) == 0)) {
            threadgroup const float4* c4_tg = reinterpret_cast<threadgroup const float4*>(tg.c);
            const uint32_t c4 = uint32_t(tid) & 15u; // 0..15 (16 lanes x bfloat4 = 128 B full cacheline!)
            const int32_t  r0 = int32_t(tid >> 4);   // 0..7  (8 rows/iter across 128 threads)
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                const float4 v = c4_tg[uint32_t(lm) * 16u + c4];
                *reinterpret_cast<device bfloat4*>(dst + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
            }
        } else {
            constexpr ushort C_ELEMS = ushort(M_TILE * 64);
            for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
                const int32_t lm = int32_t(idx >> 6);
                const int32_t ln = int32_t(idx & 63u);
                if (lm < m_rem && ln < n_rem) {
                    dst[int64_t(m0 + lm) * N + (n0 + ln)] = bfloat(tg.c[idx]);
                }
            }
        }
    }
}

// Helper: execute adaptive {16,32,64}x64 NT BF16xBF16 -> FP32/BF16 matmul2d
inline void ink5_na_bf16_nt_tile64(
    device const bfloat* A,
    device const bfloat* B,
    device void* C_out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t n0,
    bool out_is_bf16,
    ushort tid,
    threadgroup Ink5DenseTg64& tg)
{
    if (m0 >= M || n0 >= N) {
        return;
    }
    const int32_t m_rem = min(64, M - m0);
    const int32_t n_rem = min(64, N - n0);

    if (m_rem <= 16) {
        ink5_na_bf16_nt_tile_m<16>(A, B, C_out, N, K, m0, n0, m_rem, n_rem, out_is_bf16, tid, tg);
    } else if (m_rem <= 32) {
        ink5_na_bf16_nt_tile_m<32>(A, B, C_out, N, K, m0, n0, m_rem, n_rem, out_is_bf16, tid, tg);
    } else {
        ink5_na_bf16_nt_tile_m<64>(A, B, C_out, N, K, m0, n0, m_rem, n_rem, out_is_bf16, tid, tg);
    }
}

// Fast zero-copy-A K_TILE=128 bfloat x bfloat INT8-g64 NA GEMM (requires (K & 127) == 0: covers Q/G/K/V K=2304 & W_O K=3072!)
template <int M_TILE>
inline void ink5_na_int8g64_nt_tile_k128_m(
    device const bfloat* A,
    device const uchar*  B_pkts,
    device void* C_out,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t n_blk,
    int32_t m_rem,
    int32_t n_rem,
    bool out_is_bf16,
    ushort tid,
    threadgroup Ink5DenseTg64& tg)
{
    const int32_t n0    = n_blk * 64;
    const ushort k_blks = ushort(K >> 6); // K / 64 (even since (K & 127) == 0)

    constexpr auto desc_k128 = matmul2d_descriptor(
        M_TILE, 64, 128,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k128, execution_simdgroups<4>> op;

    using TA_Dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline> tB_tg(
        tg.b_bf16, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});

    auto cT = op.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    for (ushort kb = 0u; kb < k_blks; kb += 2u) {
        // Dequantize 2 consecutive 64x64 INT8-g64 packets -> tg.b_bf16 [64, 128] (exact 16 KiB!)
        device const uchar* pkt0 = B_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const uchar* pkt1 = pkt0 + uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const char4* w0_c4 = reinterpret_cast<device const char4*>(pkt0);
        device const half*  sc0   = reinterpret_cast<device const half*>(pkt0 + 4096u);
        device const char4* w1_c4 = reinterpret_cast<device const char4*>(pkt1);
        device const half*  sc1   = reinterpret_cast<device const half*>(pkt1 + 4096u);

        for (ushort idx = tid; idx < 1024u; idx += 128u) {
            const ushort ln = idx >> 4;         // 0..63
            const ushort lk = (idx & 15u) << 2; // 0,4..60

            const float s0 = float(sc0[ln]);
            const char4 c0 = w0_c4[idx];
            *reinterpret_cast<threadgroup bfloat4*>(tg.b_bf16 + ln * 128u + lk) =
                bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                        bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

            const float s1 = float(sc1[ln]);
            const char4 c1 = w1_c4[idx];
            *reinterpret_cast<threadgroup bfloat4*>(tg.b_bf16 + ln * 128u + 64u + lk) =
                bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                        bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero-copy device bfloat A directly from SLC x threadgroup bfloat B -> FP32 NA accumulate!
        TA_Dev tA_dev(
            const_cast<device bfloat*>(A) + int64_t(m0) * K + int32_t(kb) * 64,
            dextents<int32_t, 2>(128, m_rem),
            array<int32_t, 2>{1, K});
        op.run(tA_dev, tB_tg, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store cooperative_tensor -> reused 16 KiB TGEM -> full-cacheline vectorized write to C_out
    tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
        tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
    cT.store(tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_rem == 64 && ((N & 3) == 0)) {
        threadgroup const float4* c4_tg = reinterpret_cast<threadgroup const float4*>(tg.c);
        const uint32_t c4 = uint32_t(tid) & 15u; // 0..15 (128 B BF16 or 256 B FP32 full cacheline bursts!)
        const int32_t  r0 = int32_t(tid >> 4);   // 0..7  (8 rows/iter across 128 threads)
        if (out_is_bf16) {
            device bfloat* dst = static_cast<device bfloat*>(C_out);
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                const float4 v = c4_tg[uint32_t(lm) * 16u + c4];
                *reinterpret_cast<device bfloat4*>(dst + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
            }
        } else {
            device float* dst = static_cast<device float*>(C_out);
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                *reinterpret_cast<device float4*>(dst + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    c4_tg[uint32_t(lm) * 16u + c4];
            }
        }
    } else {
        constexpr ushort C_ELEMS = ushort(M_TILE * 64);
        if (out_is_bf16) {
            device bfloat* dst = static_cast<device bfloat*>(C_out);
            for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
                const int32_t lm = int32_t(idx >> 6);
                const int32_t ln = int32_t(idx & 63u);
                if (lm < m_rem && ln < n_rem) {
                    dst[int64_t(m0 + lm) * N + (n0 + ln)] = bfloat(tg.c[idx]);
                }
            }
        } else {
            device float* dst = static_cast<device float*>(C_out);
            for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
                const int32_t lm = int32_t(idx >> 6);
                const int32_t ln = int32_t(idx & 63u);
                if (lm < m_rem && ln < n_rem) {
                    dst[int64_t(m0 + lm) * N + (n0 + ln)] = tg.c[idx];
                }
            }
        }
    }
}

// Helper: INT8-g64 64x64 packet NA GEMM (fast zero-copy-A K=128 bfloatxbf16 when K%128==0, K=64 FP16 fallback otherwise)
inline void ink5_na_int8g64_nt_tile64(
    device const bfloat* A,
    device const uchar*  B_pkts,
    device void* C_out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t n_blk,
    bool out_is_bf16,
    ushort tid,
    threadgroup Ink5DenseTg64& tg)
{
    const int32_t n0 = n_blk * 64;
    if (m0 >= M || n0 >= N) {
        return;
    }
    const int32_t m_rem = min(64, M - m0);
    const int32_t n_rem = min(64, N - n0);

    if ((K & 127) == 0) {
        if (m_rem <= 16) {
            ink5_na_int8g64_nt_tile_k128_m<16>(A, B_pkts, C_out, N, K, m0, n_blk, m_rem, n_rem, out_is_bf16, tid, tg);
        } else if (m_rem <= 32) {
            ink5_na_int8g64_nt_tile_k128_m<32>(A, B_pkts, C_out, N, K, m0, n_blk, m_rem, n_rem, out_is_bf16, tid, tg);
        } else {
            ink5_na_int8g64_nt_tile_k128_m<64>(A, B_pkts, C_out, N, K, m0, n_blk, m_rem, n_rem, out_is_bf16, tid, tg);
        }
        return;
    }

    const ushort k_blks = ushort(K >> 6); // K / 64

    constexpr auto desc_k64 = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k64, execution_simdgroups<4>> op;

    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tA_tg(
        tg.ab.a, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB_tg(
        tg.ab.b, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});

    auto cT = op.get_destination_cooperative_tensor<decltype(tA_tg), decltype(tB_tg), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    for (ushort kb = 0u; kb < k_blks; ++kb) {
        const int32_t k0 = int32_t(kb) * 64;

        for (ushort idx = tid; idx < 1024u; idx += 128u) {
            const int32_t lm = int32_t(idx >> 4);
            const int32_t lk = int32_t((idx & 15u) << 2);
            half4 ah = half4(0.0h);
            if (lm < m_rem) {
                device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(
                    A + int64_t(m0 + lm) * K + (k0 + lk));
                const float4 af = ink5_bf16x4_to_float4(*a4);
                ah = half4(half(af.x), half(af.y), half(af.z), half(af.w));
            }
            *reinterpret_cast<threadgroup half4*>(tg.ab.a + lm * 64 + lk) = ah;
        }

        device const uchar* pkt = B_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
        device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);

        for (ushort idx = tid; idx < 1024u; idx += 128u) {
            const ushort ln = idx >> 4;
            const ushort lk = (idx & 15u) << 2;
            const half s = sc[ln];
            const char4 w4 = w_c4[idx];
            const half4 bh = half4(half(w4.x) * s, half(w4.y) * s, half(w4.z) * s, half(w4.w) * s);
            *reinterpret_cast<threadgroup half4*>(tg.ab.b + ln * 64 + lk) = bh;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA_tg, tB_tg, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline> tC_tg(
        tg.c, extents<int32_t, 64, 64>(), array<int32_t, 2>{1, 64});
    cT.store(tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (out_is_bf16) {
        device bfloat* dst = static_cast<device bfloat*>(C_out);
        for (ushort idx = tid; idx < 4096u; idx += 128u) {
            const int32_t lm = int32_t(idx >> 6);
            const int32_t ln = int32_t(idx & 63u);
            if (lm < m_rem && ln < n_rem) {
                dst[int64_t(m0 + lm) * N + (n0 + ln)] = bfloat(tg.c[idx]);
            }
        }
    } else {
        device float* dst = static_cast<device float*>(C_out);
        for (ushort idx = tid; idx < 4096u; idx += 128u) {
            const int32_t lm = int32_t(idx >> 6);
            const int32_t ln = int32_t(idx & 63u);
            if (lm < m_rem && ln < n_rem) {
                dst[int64_t(m0 + lm) * N + (n0 + ln)] = tg.c[idx];
            }
        }
    }
}

// N_TILE=32 BF16 NA GEMM for M in 4..32 W_O ({72, 1, 1} -> 90% single-wave residency!)
template <int M_TILE>
inline void ink5_na_bf16_nt_tile32_f32_m(
    device const bfloat* A,
    device const bfloat* B,
    device float* C_out,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t n0,
    int32_t m_rem,
    int32_t n_rem)
{
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(A) + int64_t(m0) * K,
        dextents<int32_t, 2>(K, m_rem),
        array<int32_t, 2>{1, K});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(B) + int64_t(n0) * K,
        dextents<int32_t, 2>(K, n_rem),
        array<int32_t, 2>{1, K});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
        C_out + int64_t(m0) * N + n0,
        dextents<int32_t, 2>(n_rem, m_rem),
        array<int32_t, 2>{1, N});

    constexpr auto desc_mm = matmul2d_descriptor(
        M_TILE, 32, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mm, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

inline void ink5_prefetch_int8g64_k128_tile32(
    device const uchar* pkt0,
    device const uchar* pkt1,
    ushort half_n,
    ushort tid,
    thread char4 w_out[8],
    thread half  s_out[8])
{
    device const char4* w0_c4 = reinterpret_cast<device const char4*>(pkt0);
    device const half*  sc0   = reinterpret_cast<device const half*>(pkt0 + 4096u);
    device const char4* w1_c4 = reinterpret_cast<device const char4*>(pkt1);
    device const half*  sc1   = reinterpret_cast<device const half*>(pkt1 + 4096u);
    #pragma unroll
    for (ushort it = 0u; it < 4u; ++it) {
        const ushort idx     = tid + it * 128u;
        const ushort ln_loc  = idx >> 4;              // 0..31
        const ushort ln_pkt  = half_n * 32u + ln_loc; // 0..31 or 32..63
        const ushort col4    = idx & 15u;             // 0..15
        const uint32_t w_idx = uint32_t(ln_pkt) * 16u + uint32_t(col4);
        w_out[it * 2u + 0u] = w0_c4[w_idx];
        s_out[it * 2u + 0u] = sc0[ln_pkt];
        w_out[it * 2u + 1u] = w1_c4[w_idx];
        s_out[it * 2u + 1u] = sc1[ln_pkt];
    }
}

inline void ink5_dequant_int8g64_k128_tile32_to_tg(
    thread const char4 w_in[8],
    thread const half  s_in[8],
    ushort tid,
    threadgroup bfloat* dst_32x128)
{
    #pragma unroll
    for (ushort it = 0u; it < 4u; ++it) {
        const ushort idx    = tid + it * 128u;
        const ushort ln_loc = idx >> 4;  // 0..31
        const ushort lk     = (idx & 15u) << 2;

        const float s0 = float(s_in[it * 2u + 0u]);
        const char4 c0 = w_in[it * 2u + 0u];
        *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + ln_loc * 128u + lk) =
            bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                    bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

        const float s1 = float(s_in[it * 2u + 1u]);
        const char4 c1 = w_in[it * 2u + 1u];
        *reinterpret_cast<threadgroup bfloat4*>(dst_32x128 + ln_loc * 128u + 64u + lk) =
            bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                    bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
    }
}

// N_TILE=32 K_TILE=128 Occupancy-Safe INT8-g64 NA GEMM for ALL M >= 2 (M_TILE in {16, 32, 64})
// PREFETCH_W = true on WoProj (tgs.x == 72, ALL M!); PREFETCH_W = false on Qkvg (tgs.x == 256, 4 TGs/core)!
template <int M_TILE, bool PREFETCH_W = false, typename TgT>
inline void ink5_na_int8g64_nt_tile32_k128_m(
    device const bfloat* A,
    device const uchar*  B_pkts,
    device void* C_out,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t n_blk,
    ushort  half_n,
    int32_t m_rem,
    int32_t n_rem,
    bool out_is_bf16,
    ushort tid,
    threadgroup TgT& tg)
{
    const int32_t n0    = n_blk * 64 + int32_t(half_n) * 32;
    const ushort k_blks = ushort(K >> 6);

    constexpr auto desc_k128 = matmul2d_descriptor(
        M_TILE, 32, 128,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k128, execution_simdgroups<4>> op;

    using TA_Dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tB_tg(
        tg.b_bf16, extents<int32_t, 128, 32>(), array<int32_t, 2>{1, 128});

    auto cT = op.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    if constexpr (PREFETCH_W) {
        char4 w_pref[8];
        half  s_pref[8];
        if (k_blks > 0u) {
            device const uchar* p0 = B_pkts + n_pkt_base * uint64_t(INK5_INT8_G64_PKT_BYTES);
            ink5_prefetch_int8g64_k128_tile32(p0, p0 + uint64_t(INK5_INT8_G64_PKT_BYTES), half_n, tid, w_pref, s_pref);
        }

        for (ushort kb = 0u; kb < k_blks; kb += 2u) {
            ink5_dequant_int8g64_k128_tile32_to_tg(w_pref, s_pref, tid, tg.b_bf16);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kb + 2u < k_blks) {
                device const uchar* np0 = B_pkts + (n_pkt_base + uint64_t(kb + 2u)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
                ink5_prefetch_int8g64_k128_tile32(np0, np0 + uint64_t(INK5_INT8_G64_PKT_BYTES), half_n, tid, w_pref, s_pref);
            }

            TA_Dev tA_dev(
                const_cast<device bfloat*>(A) + int64_t(m0) * K + int32_t(kb) * 64,
                dextents<int32_t, 2>(128, m_rem),
                array<int32_t, 2>{1, K});
            op.run(tA_dev, tB_tg, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (ushort kb = 0u; kb < k_blks; kb += 2u) {
            device const uchar* pkt0 = B_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
            device const uchar* pkt1 = pkt0 + uint64_t(INK5_INT8_G64_PKT_BYTES);
            device const char4* w0_c4 = reinterpret_cast<device const char4*>(pkt0);
            device const half*  sc0   = reinterpret_cast<device const half*>(pkt0 + 4096u);
            device const char4* w1_c4 = reinterpret_cast<device const char4*>(pkt1);
            device const half*  sc1   = reinterpret_cast<device const half*>(pkt1 + 4096u);

            for (ushort idx = tid; idx < 512u; idx += 128u) {
                const ushort ln_loc = idx >> 4;              // 0..31
                const ushort ln_pkt = half_n * 32u + ln_loc; // 0..31 or 32..63
                const ushort col4   = idx & 15u;             // 0..15
                const ushort lk     = col4 << 2;             // 0,4..60
                const uint32_t w_idx = uint32_t(ln_pkt) * 16u + uint32_t(col4);

                const float s0 = float(sc0[ln_pkt]);
                const char4 c0 = w0_c4[w_idx];
                *reinterpret_cast<threadgroup bfloat4*>(tg.b_bf16 + ln_loc * 128u + lk) =
                    bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                            bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

                const float s1 = float(sc1[ln_pkt]);
                const char4 c1 = w1_c4[w_idx];
                *reinterpret_cast<threadgroup bfloat4*>(tg.b_bf16 + ln_loc * 128u + 64u + lk) =
                    bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                            bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            TA_Dev tA_dev(
                const_cast<device bfloat*>(A) + int64_t(m0) * K + int32_t(kb) * 64,
                dextents<int32_t, 2>(128, m_rem),
                array<int32_t, 2>{1, K});
            op.run(tA_dev, tB_tg, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    tensor<threadgroup float, extents<int32_t, 32, M_TILE>, tensor_inline> tC_tg(
        tg.c, extents<int32_t, 32, M_TILE>(), array<int32_t, 2>{1, 32});
    cT.store(tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_rem == 32 && ((N & 3) == 0)) {
        threadgroup const float4* c4_tg = reinterpret_cast<threadgroup const float4*>(tg.c);
        const uint32_t c4 = uint32_t(tid) & 7u; // 0..7  (8 lanes x float4 = 128 B WoProj / 64 B Qkvg!)
        const int32_t  r0 = int32_t(tid >> 3);  // 0..15 (16 rows/iter -> 1 single pass for M_TILE=16!)
        if (out_is_bf16) {
            device bfloat* dst = static_cast<device bfloat*>(C_out);
            for (int32_t lm = r0; lm < m_rem; lm += 16) {
                const float4 v = c4_tg[uint32_t(lm) * 8u + c4];
                *reinterpret_cast<device bfloat4*>(dst + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
            }
        } else {
            device float* dst = static_cast<device float*>(C_out);
            for (int32_t lm = r0; lm < m_rem; lm += 16) {
                *reinterpret_cast<device float4*>(dst + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    c4_tg[uint32_t(lm) * 8u + c4];
            }
        }
    } else {
        constexpr ushort C_ELEMS = ushort(M_TILE * 32);
        if (out_is_bf16) {
            device bfloat* dst = static_cast<device bfloat*>(C_out);
            for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
                const int32_t lm = int32_t(idx >> 5);
                const int32_t ln = int32_t(idx & 31u);
                if (lm < m_rem && ln < n_rem) {
                    dst[int64_t(m0 + lm) * N + (n0 + ln)] = bfloat(tg.c[idx]);
                }
            }
        } else {
            device float* dst = static_cast<device float*>(C_out);
            for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
                const int32_t lm = int32_t(idx >> 5);
                const int32_t ln = int32_t(idx & 31u);
                if (lm < m_rem && ln < n_rem) {
                    dst[int64_t(m0 + lm) * N + (n0 + ln)] = tg.c[idx];
                }
            }
        }
    }
}

// Visit-integrated Dense NA GEMM (exact BF16 profile)
// requiredThreadsPerThreadgroup = (128, 1, 1)
// Dispatch grid:
//   tgs.x == 128 -> Fused Q/G/K/V prefill (48 Q + 48 G + 16 K + 16 V, out BF16)
//   tgs.x == 72  -> W_O M in 4..32 (72 x 32 = 2304 rows, out FP32 va_sublayer_out)
//   tgs.x == 36  -> W_O prefill (36 x 64 = 2304 rows, out FP32 va_sublayer_out)
kernel void inkling_dense_gemm_fp16_na(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup Ink5DenseTg64 tg; // 16 KiB
    const int32_t M  = int32_t(args.num_tokens);
    const int32_t m0 = int32_t(tgid.y) * 64;
    // turbo-safe M >= 256: B comes from the once-per-visit dequantized BF16 copy in dead args.va_moe_slot_buf
    const bool from_slot = (desc.attn_proj_format != INK5_ATTN_FMT_BF16) && (args.va_moe_slot_buf != nullptr);
    device const bfloat* slot_w = ink5_as_cptr<bfloat>(args.va_moe_slot_buf);

    if (tgs.x == 128u) {
        const bool three_in = (desc.is_3_input != 0u);
        device const bfloat* A = nullptr;
        device const bfloat* B = nullptr;
        device void* C = nullptr;
        int32_t N = 0;
        int32_t n0 = 0;

        if (tgid.x < 48u) {
            A  = ink5_as_cptr<bfloat>(args.va_x_q);
            B  = from_slot ? slot_w : ink5_as_cptr<bfloat>(desc.va_wq_du);
            C  = args.va_q_buf;
            N  = int32_t(INK5_Q_DIM);
            n0 = int32_t(tgid.x) * 64;
        } else if (tgid.x < 96u) {
            A  = ink5_as_cptr<bfloat>(args.va_x_q);
            B  = from_slot ? (slot_w + 3072ull * 2304ull) : ink5_as_cptr<bfloat>(desc.va_gate_attn);
            C  = args.va_g_buf;
            N  = int32_t(INK5_Q_DIM);
            n0 = int32_t(tgid.x - 48u) * 64;
        } else if (tgid.x < 112u) {
            A  = ink5_as_cptr<bfloat>(three_in ? args.va_x_k : args.va_x_q);
            B  = from_slot ? (slot_w + 6144ull * 2304ull) : ink5_as_cptr<bfloat>(desc.va_wk_dv);
            C  = args.va_k_buf;
            N  = int32_t(INK5_KV_DIM);
            n0 = int32_t(tgid.x - 96u) * 64;
        } else {
            A  = ink5_as_cptr<bfloat>(three_in ? args.va_x_v : args.va_x_q);
            B  = from_slot ? (slot_w + 7168ull * 2304ull) : ink5_as_cptr<bfloat>(desc.va_wv_dv);
            C  = args.va_v_buf;
            N  = int32_t(INK5_KV_DIM);
            n0 = int32_t(tgid.x - 112u) * 64;
        }

        ink5_na_bf16_nt_tile64(A, B, C, M, N, int32_t(INK5_D_MODEL), m0, n0, true, tid, tg);
    } else if (tgs.x == 72u) {
        // W_O [2304, 3072] N_TILE=32 for M in 4..32 -> FP32 va_sublayer_out
        const int32_t n0 = int32_t(tgid.x) * 32;
        if (m0 >= M || n0 >= int32_t(INK5_D_MODEL)) return;
        const int32_t m_rem = min(32, M - m0);
        const int32_t n_rem = min(32, int32_t(INK5_D_MODEL) - n0);
        if (m_rem <= 16) {
            ink5_na_bf16_nt_tile32_f32_m<16>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<bfloat>(desc.va_wo_ud),
                ink5_as_ptr<float>(args.va_sublayer_out),
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n0, m_rem, n_rem);
        } else {
            ink5_na_bf16_nt_tile32_f32_m<32>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<bfloat>(desc.va_wo_ud),
                ink5_as_ptr<float>(args.va_sublayer_out),
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n0, m_rem, n_rem);
        }
    } else {
        // W_O [2304, 3072] -> FP32 va_sublayer_out
        ink5_na_bf16_nt_tile64(
            ink5_as_cptr<bfloat>(args.va_attn_out),
            from_slot ? slot_w : ink5_as_cptr<bfloat>(desc.va_wo_ud),
            args.va_sublayer_out,
            M, int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM),
            m0, int32_t(tgid.x) * 64, false, tid, tg);
    }
}

// Visit-integrated Dense NA GEMM (turbo-safe INT8-g64 64x64 packets -> pure bfloat x bfloat NA)
// requiredThreadsPerThreadgroup = (128, 1, 1)
kernel void inkling_dense_gemm_int8g64_na(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup Ink5DenseTg64 tg; // 16 KiB
    const int32_t M  = int32_t(args.num_tokens);
    const int32_t m0 = int32_t(tgid.y) * 64;

    if (tgs.x == 128u) {
        const bool three_in = (desc.is_3_input != 0u);
        device const bfloat* A = nullptr;
        device const uchar*  B = nullptr;
        device void* C = nullptr;
        int32_t N = 0;
        int32_t n_blk = 0;

        if (tgid.x < 48u) {
            A     = ink5_as_cptr<bfloat>(args.va_x_q);
            B     = ink5_as_cptr<uchar>(desc.va_wq_du);
            C     = args.va_q_buf;
            N     = int32_t(INK5_Q_DIM);
            n_blk = int32_t(tgid.x);
        } else if (tgid.x < 96u) {
            A     = ink5_as_cptr<bfloat>(args.va_x_q);
            B     = ink5_as_cptr<uchar>(desc.va_gate_attn);
            C     = args.va_g_buf;
            N     = int32_t(INK5_Q_DIM);
            n_blk = int32_t(tgid.x - 48u);
        } else if (tgid.x < 112u) {
            A     = ink5_as_cptr<bfloat>(three_in ? args.va_x_k : args.va_x_q);
            B     = ink5_as_cptr<uchar>(desc.va_wk_dv);
            C     = args.va_k_buf;
            N     = int32_t(INK5_KV_DIM);
            n_blk = int32_t(tgid.x - 96u);
        } else {
            A     = ink5_as_cptr<bfloat>(three_in ? args.va_x_v : args.va_x_q);
            B     = ink5_as_cptr<uchar>(desc.va_wv_dv);
            C     = args.va_v_buf;
            N     = int32_t(INK5_KV_DIM);
            n_blk = int32_t(tgid.x - 112u);
        }

        ink5_na_int8g64_nt_tile64(A, B, C, M, N, int32_t(INK5_D_MODEL), m0, n_blk, true, tid, tg);
    } else if (tgs.x == 72u) {
        // W_O [2304, 3072] INT8-g64 N_TILE=32 for M in 2..32 -> FP32 va_sublayer_out
        const int32_t n_blk  = int32_t(tgid.x >> 1);
        const ushort  half_n = ushort(tgid.x & 1u);
        const int32_t n0     = int32_t(tgid.x) * 32;
        if (m0 >= M || n0 >= int32_t(INK5_D_MODEL)) return;
        const int32_t m_rem = min(32, M - m0);
        const int32_t n_rem = min(32, int32_t(INK5_D_MODEL) - n0);
        if (m_rem <= 16) {
            ink5_na_int8g64_nt_tile32_k128_m<16>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<uchar>(desc.va_wo_ud),
                args.va_sublayer_out,
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n_blk, half_n, m_rem, n_rem, false, tid, tg);
        } else {
            ink5_na_int8g64_nt_tile32_k128_m<32>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<uchar>(desc.va_wo_ud),
                args.va_sublayer_out,
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n_blk, half_n, m_rem, n_rem, false, tid, tg);
        }
    } else {
        // W_O [2304, 3072] INT8-g64 -> FP32 va_sublayer_out
        ink5_na_int8g64_nt_tile64(
            ink5_as_cptr<bfloat>(args.va_attn_out),
            ink5_as_cptr<uchar>(desc.va_wo_ud),
            args.va_sublayer_out,
            M, int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM),
            m0, int32_t(tgid.x), false, tid, tg);
    }
}

// 8.0 KiB (4 TGs/core = 160 TGs/wave!) Dense SmallNA GEMM for M in 2..32 (exact BF16 profile)
// requiredThreadsPerThreadgroup = (128, 1, 1)
// Dispatch grid:
//   tgs.x == 128 -> Fused Q/G/K/V (128 TGs in ONE single 160-TG resident wave! N_TILE=64, out BF16)
//   tgs.x == 72  -> W_O (72 TGs in ONE single 160-TG wave, N_TILE=32, out FP32 va_sublayer_out)
kernel void inkling_dense_gemm_fp16_small_na(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup Ink5DenseTg32 tg; // Exact 8.0 KiB (4 TGs/core = 160 TGs/wave!)
    const int32_t M  = int32_t(args.num_tokens);
    const int32_t m0 = int32_t(tgid.y) * 32;
    if (m0 >= M) return;
    const int32_t m_rem = min(32, M - m0);

    if (tgs.x == 128u) {
        const bool three_in = (desc.is_3_input != 0u);
        device const bfloat* A = nullptr;
        device const bfloat* B = nullptr;
        device void* C = nullptr;
        int32_t N = 0;
        int32_t n0 = 0;

        if (tgid.x < 48u) {
            A  = ink5_as_cptr<bfloat>(args.va_x_q);
            B  = ink5_as_cptr<bfloat>(desc.va_wq_du);
            C  = args.va_q_buf;
            N  = int32_t(INK5_Q_DIM);
            n0 = int32_t(tgid.x) * 64;
        } else if (tgid.x < 96u) {
            A  = ink5_as_cptr<bfloat>(args.va_x_q);
            B  = ink5_as_cptr<bfloat>(desc.va_gate_attn);
            C  = args.va_g_buf;
            N  = int32_t(INK5_Q_DIM);
            n0 = int32_t(tgid.x - 48u) * 64;
        } else if (tgid.x < 112u) {
            A  = ink5_as_cptr<bfloat>(three_in ? args.va_x_k : args.va_x_q);
            B  = ink5_as_cptr<bfloat>(desc.va_wk_dv);
            C  = args.va_k_buf;
            N  = int32_t(INK5_KV_DIM);
            n0 = int32_t(tgid.x - 96u) * 64;
        } else {
            A  = ink5_as_cptr<bfloat>(three_in ? args.va_x_v : args.va_x_q);
            B  = ink5_as_cptr<bfloat>(desc.va_wv_dv);
            C  = args.va_v_buf;
            N  = int32_t(INK5_KV_DIM);
            n0 = int32_t(tgid.x - 112u) * 64;
        }
        if (n0 >= N) return;
        const int32_t n_rem = min(64, N - n0);
        if (m_rem <= 16) {
            ink5_na_bf16_nt_tile_m<16>(A, B, C, N, int32_t(INK5_D_MODEL), m0, n0, m_rem, n_rem, true, tid, tg);
        } else {
            ink5_na_bf16_nt_tile_m<32>(A, B, C, N, int32_t(INK5_D_MODEL), m0, n0, m_rem, n_rem, true, tid, tg);
        }
    } else {
        // W_O [2304, 3072] N_TILE=32 -> direct FP32 va_sublayer_out
        const int32_t n0 = int32_t(tgid.x) * 32;
        if (n0 >= int32_t(INK5_D_MODEL)) return;
        const int32_t n_rem = min(32, int32_t(INK5_D_MODEL) - n0);
        if (m_rem <= 16) {
            ink5_na_bf16_nt_tile32_f32_m<16>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<bfloat>(desc.va_wo_ud),
                ink5_as_ptr<float>(args.va_sublayer_out),
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n0, m_rem, n_rem);
        } else {
            ink5_na_bf16_nt_tile32_f32_m<32>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<bfloat>(desc.va_wo_ud),
                ink5_as_ptr<float>(args.va_sublayer_out),
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n0, m_rem, n_rem);
        }
    }
}

// 8.0 KiB (4 TGs/core = 160 TGs/wave!) Occupancy-Safe Dense SmallNA GEMM for ALL M >= 2 (turbo-safe INT8-g64)
// requiredThreadsPerThreadgroup = (128, 1, 1)
// Dispatch grid:
//   tgs.x == 256 -> Fused Q/G/K/V N_TILE=32 K_TILE=128 (PREFETCH_W=false -> 4 TGs/core = 160 TGs/wave!)
//   tgs.x == 72  -> W_O N_TILE=32 K_TILE=128 (PREFETCH_W=true across ALL M -> hides DRAM latency!)
kernel void inkling_dense_gemm_int8g64_small_na(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup Ink5DenseTg32 tg; // Exact 8.0 KiB (4 TGs/core = 160 TGs/wave; c[64*32] == 8,192 B exact!)
    const int32_t M  = int32_t(args.num_tokens);
    const int32_t m0 = int32_t(tgid.y) * 64;
    if (m0 >= M) return;
    const int32_t m_rem = min(64, M - m0);

    if (tgs.x == 256u) {
        const bool three_in = (desc.is_3_input != 0u);
        device const bfloat* A = nullptr;
        device const uchar*  B = nullptr;
        device void* C = nullptr;
        int32_t N = 0;
        uint32_t loc = 0u;

        if (tgid.x < 96u) {
            A   = ink5_as_cptr<bfloat>(args.va_x_q);
            B   = ink5_as_cptr<uchar>(desc.va_wq_du);
            C   = args.va_q_buf;
            N   = int32_t(INK5_Q_DIM);
            loc = tgid.x;
        } else if (tgid.x < 192u) {
            A   = ink5_as_cptr<bfloat>(args.va_x_q);
            B   = ink5_as_cptr<uchar>(desc.va_gate_attn);
            C   = args.va_g_buf;
            N   = int32_t(INK5_Q_DIM);
            loc = tgid.x - 96u;
        } else if (tgid.x < 224u) {
            A   = ink5_as_cptr<bfloat>(three_in ? args.va_x_k : args.va_x_q);
            B   = ink5_as_cptr<uchar>(desc.va_wk_dv);
            C   = args.va_k_buf;
            N   = int32_t(INK5_KV_DIM);
            loc = tgid.x - 192u;
        } else {
            A   = ink5_as_cptr<bfloat>(three_in ? args.va_x_v : args.va_x_q);
            B   = ink5_as_cptr<uchar>(desc.va_wv_dv);
            C   = args.va_v_buf;
            N   = int32_t(INK5_KV_DIM);
            loc = tgid.x - 224u;
        }

        const int32_t n_blk  = int32_t(loc >> 1);
        const ushort  half_n = ushort(loc & 1u);
        const int32_t n0     = int32_t(loc) * 32;
        if (n0 >= N) return;
        const int32_t n_rem = min(32, N - n0);
        if (m_rem <= 16) {
            ink5_na_int8g64_nt_tile32_k128_m<16, false>(
                A, B, C, N, int32_t(INK5_D_MODEL), m0, n_blk, half_n, m_rem, n_rem, true, tid, tg);
        } else if (m_rem <= 32) {
            ink5_na_int8g64_nt_tile32_k128_m<32, false>(
                A, B, C, N, int32_t(INK5_D_MODEL), m0, n_blk, half_n, m_rem, n_rem, true, tid, tg);
        } else {
            ink5_na_int8g64_nt_tile32_k128_m<64, false>(
                A, B, C, N, int32_t(INK5_D_MODEL), m0, n_blk, half_n, m_rem, n_rem, true, tid, tg);
        }
    } else {
        // W_O [2304, 3072] INT8-g64 N_TILE=32 -> FP32 va_sublayer_out (PREFETCH_W=true across ALL M!)
        const int32_t n_blk  = int32_t(tgid.x >> 1);
        const ushort  half_n = ushort(tgid.x & 1u);
        const int32_t n0     = int32_t(tgid.x) * 32;
        if (n0 >= int32_t(INK5_D_MODEL)) return;
        const int32_t n_rem = min(32, int32_t(INK5_D_MODEL) - n0);
        if (m_rem <= 16) {
            ink5_na_int8g64_nt_tile32_k128_m<16, true>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<uchar>(desc.va_wo_ud),
                args.va_sublayer_out,
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n_blk, half_n, m_rem, n_rem, false, tid, tg);
        } else if (m_rem <= 32) {
            ink5_na_int8g64_nt_tile32_k128_m<32, true>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<uchar>(desc.va_wo_ud),
                args.va_sublayer_out,
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n_blk, half_n, m_rem, n_rem, false, tid, tg);
        } else {
            ink5_na_int8g64_nt_tile32_k128_m<64, true>(
                ink5_as_cptr<bfloat>(args.va_attn_out),
                ink5_as_cptr<uchar>(desc.va_wo_ud),
                args.va_sublayer_out,
                int32_t(INK5_D_MODEL), int32_t(INK5_Q_DIM), m0, n_blk, half_n, m_rem, n_rem, false, tid, tg);
        }
    }
}

// =============================================================================
// Once-per-Visit Coalesced INT8-g64 -> BF16 Dequant into dead args.va_moe_slot_buf
//   (0 B TGEM, 0 barriers; 1 TG = 1 packet [64 rows x 64 cols], 8 char4 -> bfloat4 per thread)
//   tgs.y == 128 -> Fused Q/G/K/V [8192, 2304] BF16 (grid {36, 128, 1}) = 36.00 MiB exact
//   tgs.y == 36  -> W_O           [2304, 3072] BF16 (grid {48, 36, 1})  = 13.50 MiB
//   Dequant values bit-identical to SmallNA staging: bfloat(float(c) * float(s))
// =============================================================================
kernel void inkling_dense_dequant_int8g64(
    constant LayerDescriptor& desc [[buffer(0)]],
    constant Ink5VisitArgs&   args [[buffer(1)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    if (args.va_moe_slot_buf == nullptr) return;
    const bool     is_qkvg = (tgs.y == 128u);
    const uint32_t K       = is_qkvg ? INK5_D_MODEL : INK5_Q_DIM;
    const uint32_t k_blks  = K >> 6;
    const uint32_t kb      = tgid.x;
    const uint32_t n_blk   = tgid.y;
    if (kb >= k_blks) return;

    device const uchar* B_pkts = nullptr;
    uint32_t local_n = 0u;
    if (is_qkvg) {
        if (n_blk < 48u) {
            B_pkts = ink5_as_cptr<uchar>(desc.va_wq_du);     local_n = n_blk;
        } else if (n_blk < 96u) {
            B_pkts = ink5_as_cptr<uchar>(desc.va_gate_attn); local_n = n_blk - 48u;
        } else if (n_blk < 112u) {
            B_pkts = ink5_as_cptr<uchar>(desc.va_wk_dv);     local_n = n_blk - 96u;
        } else if (n_blk < 128u) {
            B_pkts = ink5_as_cptr<uchar>(desc.va_wv_dv);     local_n = n_blk - 112u;
        } else {
            return;
        }
    } else {
        if (n_blk >= 36u) return;
        B_pkts  = ink5_as_cptr<uchar>(desc.va_wo_ud);
        local_n = n_blk;
    }
    if (B_pkts == nullptr) return;

    device const uchar* pkt  = B_pkts + (uint64_t(local_n) * uint64_t(k_blks) + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
    device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
    device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);
    device bfloat* dst_base  = ink5_as_ptr<bfloat>(args.va_moe_slot_buf)
                             + uint64_t(n_blk) * 64ull * uint64_t(K) + uint64_t(kb) * 64ull;

    char4 c_reg[8];
    half  s_reg[8];
    #pragma unroll
    for (ushort it = 0u; it < 8u; ++it) {
        const ushort idx  = tid + it * 128u;
        const ushort ln   = idx >> 4;   // 0..63 (packet row)
        const ushort col4 = idx & 15u;  // 0..15 (char4 column)
        c_reg[it] = w_c4[uint32_t(ln) * 16u + uint32_t(col4)];
        s_reg[it] = sc[ln];
    }
    #pragma unroll
    for (ushort it = 0u; it < 8u; ++it) {
        const ushort idx  = tid + it * 128u;
        const ushort ln   = idx >> 4;   // 0..63 (packet row)
        const ushort col4 = idx & 15u;  // 0..15 (char4 column)
        const float  s    = float(s_reg[it]);
        const char4  c    = c_reg[it];
        *reinterpret_cast<device bfloat4*>(dst_base + uint64_t(ln) * uint64_t(K) + uint64_t(col4 << 2)) =
            bfloat4(bfloat(float(c.x) * s), bfloat(float(c.y) * s),
                    bfloat(float(c.z) * s), bfloat(float(c.w) * s));
    }
}

// Standalone Generic NT FP16xFP16 -> FP32 NA GEMM: C[M, N] = A[M, K] @ B[N, K]^T
// requiredThreadsPerThreadgroup = (128, 1, 1)
kernel void dense_gemm_fp16_na(
    device const half* A           [[buffer(0)]],
    device const half* B           [[buffer(1)]],
    device float* C                [[buffer(2)]],
    constant Ink5DenseGemmDims& d  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int32_t m0 = int32_t(tgid.y) * 64;
    const int32_t n0 = int32_t(tgid.x) * 64;
    if (m0 >= d.M || n0 >= d.N) {
        return;
    }
    const int32_t m_rem = min(64, d.M - m0);
    const int32_t n_rem = min(64, d.N - n0);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device half*>(A) + int64_t(m0) * d.K,
        dextents<int32_t, 2>(d.K, m_rem),
        array<int32_t, 2>{1, d.K});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device half*>(B) + int64_t(n0) * d.K,
        dextents<int32_t, 2>(d.K, n_rem),
        array<int32_t, 2>{1, d.K});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
        C + int64_t(m0) * d.N + n0,
        dextents<int32_t, 2>(n_rem, m_rem),
        array<int32_t, 2>{1, d.N});

    constexpr auto desc_mm = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mm, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

// Standalone Generic NT BF16xBF16 -> FP32/BF16 NA GEMM
// Covers Q/G/K/V, W_O, wr_du [384,2304], attn_sink_proj [24,2304] directly in BF16!
// requiredThreadsPerThreadgroup = (128, 1, 1)
kernel void dense_gemm_bf16_na(
    device const bfloat* A         [[buffer(0)]],
    device const bfloat* B         [[buffer(1)]],
    device void* C                 [[buffer(2)]],
    constant Ink5DenseGemmDims& d  [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup Ink5DenseTg64 tg;
    ink5_na_bf16_nt_tile64(
        A, B, C, d.M, d.N, d.K,
        int32_t(tgid.y) * 64, int32_t(tgid.x) * 64,
        (d.flags & 1u) != 0u, tid, tg);
}

// Standalone NN BF16xBF16 -> FP32 NA GEMM for rel_logits_proj [16, 1024]:
//   C[M, N] = A[M, K] @ B[K, N]  (transpose_left=false, transpose_right=false)
// requiredThreadsPerThreadgroup = (128, 1, 1)
kernel void dense_gemm_rel_logits_na(
    device const bfloat* A         [[buffer(0)]],
    device const bfloat* B         [[buffer(1)]],
    device float* C                [[buffer(2)]],
    constant Ink5DenseGemmDims& d  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int32_t m0 = int32_t(tgid.y) * 64;
    const int32_t n0 = int32_t(tgid.x) * 64;
    if (m0 >= d.M || n0 >= d.N) {
        return;
    }
    const int32_t m_rem = min(64, d.M - m0);
    const int32_t n_rem = min(64, d.N - n0);

    // NN layout: A[M, K] has extents(K, m_rem); B[K, N] has extents(n_rem, K) stride {1, N}
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(A) + int64_t(m0) * d.K,
        dextents<int32_t, 2>(d.K, m_rem),
        array<int32_t, 2>{1, d.K});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(B) + n0,
        dextents<int32_t, 2>(n_rem, d.K),
        array<int32_t, 2>{1, d.N});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(
        C + int64_t(m0) * d.N + n0,
        dextents<int32_t, 2>(n_rem, m_rem),
        array<int32_t, 2>{1, d.N});

    constexpr auto desc_nn = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_nn, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

// Standalone Generic NT INT8-g64 64x64 Packet -> FP32/BF16 NA GEMM
// requiredThreadsPerThreadgroup = (128, 1, 1)
kernel void dense_gemm_int8g64_na(
    device const bfloat* A         [[buffer(0)]],
    device const uchar*  B_pkts    [[buffer(1)]],
    device void* C                 [[buffer(2)]],
    constant Ink5DenseGemmDims& d  [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    threadgroup Ink5DenseTg64 tg;
    ink5_na_int8g64_nt_tile64(
        A, B_pkts, C, d.M, d.N, d.K,
        int32_t(tgid.y) * 64, int32_t(tgid.x),
        (d.flags & 1u) != 0u, tid, tg);
}

#endif // defined(__HAVE_TENSOR__)

// =============================================================================
// 4. 201,088-PADDED LM HEAD (STRICT FP32 OUTPUT + SOFTCAP 30.0 + >=200,058 -INF)
//
//    Binding layout (exact match to src/engine/target_graph.cpp:605-617):
//      buffer(0): constant Ink5GlobalDescriptor& gdesc
//      buffer(1): device const void* attn_res_blocks (unused)
//      buffer(2): device const bfloat* hidden_b      ([B_log, 2304] BF16)
//      buffer(3): device float* logits_fp32          ([B_log, 201088] FP32)
//      buffer(4): device const uint32_t* logit_indices (unused; hidden_b compacted)
//
//    Grid: (1571, B_log, 1)  |  TG: (128, 1, 1)
//    Each TG computes 128 vocabulary rows (2 x 64-row blocks) reusing x_sh[2304].
//    CRITICAL: Checkpoint rows 200,058..201,023 are NON-ZERO in unembed.weight,
//    and rows 201,024..201,087 are alignment padding. Every vocab_id >= valid_limit
//    (200,058) MUST be hard-masked to -INFINITY in epilogue!
// =============================================================================

inline void lm_head_bf16_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device const bfloat* hidden_b,
    device float* logits_fp32,
    uint2 tgid,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup float* x_sh)
{
    const uint32_t padded_rows = gdesc.lm_head_padded_rows; // 201088
    const uint32_t valid_limit = gdesc.valid_vocab_limit;   // 200058
    const uint32_t row_idx     = tgid.y;
    const uint32_t vocab_base  = tgid.x * 128u;
    if (vocab_base >= padded_rows) {
        return;
    }

    device float* out_row = logits_fp32 + uint64_t(row_idx) * padded_rows;

    // Fast skip for pure padding TGs (vocab_base >= 200,058 -> zero weight DRAM read!)
    if (vocab_base >= valid_limit) {
        const uint32_t vid = vocab_base + uint32_t(tid);
        if (vid < padded_rows) {
            out_row[vid] = -INFINITY;
        }
        return;
    }

    device const bfloat* x_ptr = hidden_b + uint64_t(row_idx) * INK5_D_MODEL;
    ink5_stage_bf16_vec_f32(x_ptr, x_sh, tid, ushort(INK5_D_MODEL));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(ink5_as_cptr<bfloat>(gdesc.va_lm_head));
    const ushort k_iters = ushort(INK5_D_MODEL >> 7); // 18
    const uint32_t k_vec4_stride = INK5_D_MODEL >> 2; // 576

    // 128 rows / 4 SGs = 32 rows per SG, 4 rows unrolled in registers
    const uint32_t sg_row0 = vocab_base + uint32_t(sgid) * 32u;
    for (ushort r_off = 0u; r_off < 32u; r_off += 4u) {
        const uint32_t r0 = sg_row0 + uint32_t(r_off);
        if (r0 >= valid_limit) {
            if (lane == 0u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (r0 + j < padded_rows) {
                        out_row[r0 + j] = -INFINITY;
                    }
                }
            }
            continue;
        }

        const uint32_t r1 = min(r0 + 1u, valid_limit - 1u);
        const uint32_t r2 = min(r0 + 2u, valid_limit - 1u);
        const uint32_t r3 = min(r0 + 3u, valid_limit - 1u);

        device const bfloat4* w0 = W4 + uint64_t(r0) * k_vec4_stride;
        device const bfloat4* w1 = W4 + uint64_t(r1) * k_vec4_stride;
        device const bfloat4* w2 = W4 + uint64_t(r2) * k_vec4_stride;
        device const bfloat4* w3 = W4 + uint64_t(r3) * k_vec4_stride;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (ushort kb = 0u; kb < k_iters; ++kb) {
            const ushort kv = kb * 32u + lane;
            const ushort x_idx = kv << 2;
            const float4 xv = float4(
                x_sh[x_idx + 0u], x_sh[x_idx + 1u], x_sh[x_idx + 2u], x_sh[x_idx + 3u]);

            acc0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
            acc1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
            acc2 += dot(xv, ink5_bf16x4_to_float4(w2[kv]));
            acc3 += dot(xv, ink5_bf16x4_to_float4(w3[kv]));
        }

        acc0 = ink5_simd_sum_f32(acc0);
        acc1 = ink5_simd_sum_f32(acc1);
        acc2 = ink5_simd_sum_f32(acc2);
        acc3 = ink5_simd_sum_f32(acc3);

        if (lane == 0u) {
            out_row[r0] = ink5_tanh_softcap(acc0, INK5_FINAL_LOGIT_SOFTCAP);
            if (r0 + 1u < padded_rows) {
                out_row[r0 + 1u] = (r0 + 1u < valid_limit)
                    ? ink5_tanh_softcap(acc1, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY;
            }
            if (r0 + 2u < padded_rows) {
                out_row[r0 + 2u] = (r0 + 2u < valid_limit)
                    ? ink5_tanh_softcap(acc2, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY;
            }
            if (r0 + 3u < padded_rows) {
                out_row[r0 + 3u] = (r0 + 3u < valid_limit)
                    ? ink5_tanh_softcap(acc3, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY;
            }
        }
    }
}

kernel void inkling_lm_head_bf16(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const void*   _unused_b1      [[buffer(1)]],
    device const bfloat* hidden_b        [[buffer(2)]],
    device float*        logits_fp32     [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_unused_b1;
    threadgroup float x_sh[INK5_D_MODEL]; // 9 KiB
    lm_head_bf16_impl(gdesc, hidden_b, logits_fp32, tgid, tid, sgid, lane, x_sh);
}

kernel void lm_head_bf16(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const void*   _unused_b1      [[buffer(1)]],
    device const bfloat* hidden_b        [[buffer(2)]],
    device float*        logits_fp32     [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_unused_b1;
    threadgroup float x_sh[INK5_D_MODEL];
    lm_head_bf16_impl(gdesc, hidden_b, logits_fp32, tgid, tid, sgid, lane, x_sh);
}

inline void lm_head_int8g64_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device const bfloat* hidden_b,
    device float* logits_fp32,
    uint2 tgid,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup float* x_sh)
{
    const uint32_t padded_rows = gdesc.lm_head_padded_rows; // 201088
    const uint32_t valid_limit = gdesc.valid_vocab_limit;   // 200058
    const uint32_t row_idx     = tgid.y;
    const uint32_t vocab_base  = tgid.x * 128u;
    if (vocab_base >= padded_rows) {
        return;
    }

    device float* out_row = logits_fp32 + uint64_t(row_idx) * padded_rows;

    // Fast skip for pure padding TGs (>= 200,058 -> -INFINITY)
    if (vocab_base >= valid_limit) {
        const uint32_t vid = vocab_base + uint32_t(tid);
        if (vid < padded_rows) {
            out_row[vid] = -INFINITY;
        }
        return;
    }

    device const bfloat* x_ptr = hidden_b + uint64_t(row_idx) * INK5_D_MODEL;
    ink5_stage_bf16_vec_f32(x_ptr, x_sh, tid, ushort(INK5_D_MODEL));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* W_pkts = ink5_as_cptr<uchar>(gdesc.va_lm_head);
    const ushort k_blks = ushort(INK5_D_MODEL >> 6); // 36
    const ushort sub    = lane >> 4;
    const ushort lane16 = lane & 15u;

    // Process 2 consecutive 64-row INT8-g64 blocks (= 128 rows) reusing x_sh[2304]
    for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
        const uint32_t n_blk = tgid.x * 2u + half_blk;
        const uint32_t blk_vocab0 = n_blk * 64u;
        if (blk_vocab0 >= padded_rows) {
            break;
        }
        if (blk_vocab0 >= valid_limit) {
            if (tid < 64u && (blk_vocab0 + uint32_t(tid) < padded_rows)) {
                out_row[blk_vocab0 + uint32_t(tid)] = -INFINITY;
            }
            continue;
        }

        float acc[8];
        #pragma unroll
        for (ushort j = 0u; j < 8u; ++j) {
            acc[j] = 0.0f;
        }

        const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
        for (ushort kb = 0u; kb < k_blks; ++kb) {
            device const uchar* pkt = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
            device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
            device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);

            const ushort x_idx = kb * 64u + lane16 * 4u;
            const float4 xv = float4(
                x_sh[x_idx + 0u], x_sh[x_idx + 1u], x_sh[x_idx + 2u], x_sh[x_idx + 3u]);

            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                const ushort local_r = sgid * 16u + j * 2u + sub;
                const char4 w4 = w_c4[local_r * 16u + lane16];
                const float p = dot(xv, float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)));
                acc[j] += p * float(sc[local_r]);
            }
        }

        #pragma unroll
        for (ushort j = 0u; j < 8u; ++j) {
            acc[j] = ink5_halfwarp_sum_f32(acc[j]);
        }

        if (lane16 == 0u) {
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                const uint32_t vid = blk_vocab0 + uint32_t(sgid * 16u + j * 2u + sub);
                if (vid < padded_rows) {
                    out_row[vid] = (vid < valid_limit)
                        ? ink5_tanh_softcap(acc[j], INK5_FINAL_LOGIT_SOFTCAP)
                        : -INFINITY;
                }
            }
        }
    }
}

kernel void inkling_lm_head_int8g64(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const void*   _unused_b1      [[buffer(1)]],
    device const bfloat* hidden_b        [[buffer(2)]],
    device float*        logits_fp32     [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_unused_b1;
    threadgroup float x_sh[INK5_D_MODEL];
    lm_head_int8g64_impl(gdesc, hidden_b, logits_fp32, tgid, tid, sgid, lane, x_sh);
}

kernel void lm_head_int8g64(
    constant Ink5GlobalDescriptor& gdesc [[buffer(0)]],
    device const void*   _unused_b1      [[buffer(1)]],
    device const bfloat* hidden_b        [[buffer(2)]],
    device float*        logits_fp32     [[buffer(3)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_unused_b1;
    threadgroup float x_sh[INK5_D_MODEL];
    lm_head_int8g64_impl(gdesc, hidden_b, logits_fp32, tgid, tid, sgid, lane, x_sh);
}

// =============================================================================
// 5. BATCHED (B_log >= 4 / SPECULATIVE VERIFY) ADAPTIVE M_TILE={16,32,64} NA LM HEADS
//    requiredThreadsPerThreadgroup = (128, 1, 1) [execution_simdgroups<4>]
//    Grid: (3142, ceil(B_log / 64), 1)  |  TG: (128, 1, 1)  |  Exact 16 KiB TGEM
//    Bindings match TargetGraph post-FinalNormAndTap argument table:
//      buffer(0) = gdesc, buffer(2) = hidden_b, buffer(3) = logits_fp32, buffer(5) = last_args
// =============================================================================
#if defined(__HAVE_TENSOR__)

template <int M_TILE>
inline void ink5_lm_head_bf16_na_tile_m(
    device const bfloat* hidden_b,
    device const bfloat* W_lm_head,
    device float*        logits_fp32,
    int32_t  N,
    uint32_t valid_limit,
    int32_t  m0,
    int32_t  n0,
    int32_t  m_rem,
    int32_t  n_rem,
    ushort   tid,
    threadgroup Ink5DenseTg64& tg)
{
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(hidden_b) + int64_t(m0) * int32_t(INK5_D_MODEL),
        dextents<int32_t, 2>(int32_t(INK5_D_MODEL), m_rem),
        array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(W_lm_head) + int64_t(n0) * int32_t(INK5_D_MODEL),
        dextents<int32_t, 2>(int32_t(INK5_D_MODEL), n_rem),
        array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
    tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
        tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});

    constexpr auto desc_mm = matmul2d_descriptor(
        M_TILE, 64, static_cast<int>(dynamic_extent),
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mm, execution_simdgroups<4>> op;
    op.run(tA, tB, tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_rem == 64 && ((N & 3) == 0)) {
        threadgroup const float4* c4_tg = reinterpret_cast<threadgroup const float4*>(tg.c);
        const uint32_t c4   = uint32_t(tid) & 15u; // 0..15 (16 lanes x float4 = 256 B = 2 full cachelines)
        const int32_t  r0   = int32_t(tid >> 4);   // 0..7  (8 rows/iter across 128 threads)
        const uint32_t vid0 = uint32_t(n0) + (c4 << 2);
        if (uint32_t(n0 + 64) <= valid_limit) {
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                const float4 v = c4_tg[uint32_t(lm) * 16u + c4];
                *reinterpret_cast<device float4*>(logits_fp32 + int64_t(m0 + lm) * N + int64_t(vid0)) = float4(
                    ink5_tanh_softcap(v.x, INK5_FINAL_LOGIT_SOFTCAP),
                    ink5_tanh_softcap(v.y, INK5_FINAL_LOGIT_SOFTCAP),
                    ink5_tanh_softcap(v.z, INK5_FINAL_LOGIT_SOFTCAP),
                    ink5_tanh_softcap(v.w, INK5_FINAL_LOGIT_SOFTCAP));
            }
        } else {
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                const float4 v = c4_tg[uint32_t(lm) * 16u + c4];
                *reinterpret_cast<device float4*>(logits_fp32 + int64_t(m0 + lm) * N + int64_t(vid0)) = float4(
                    (vid0 + 0u < valid_limit) ? ink5_tanh_softcap(v.x, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY,
                    (vid0 + 1u < valid_limit) ? ink5_tanh_softcap(v.y, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY,
                    (vid0 + 2u < valid_limit) ? ink5_tanh_softcap(v.z, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY,
                    (vid0 + 3u < valid_limit) ? ink5_tanh_softcap(v.w, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY);
            }
        }
    } else {
        constexpr ushort C_ELEMS = ushort(M_TILE * 64);
        for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
            const int32_t lm = int32_t(idx >> 6);
            const int32_t ln = int32_t(idx & 63u);
            if (lm < m_rem && ln < n_rem) {
                const uint32_t vid = uint32_t(n0 + ln);
                logits_fp32[int64_t(m0 + lm) * N + int64_t(vid)] = (vid < valid_limit)
                    ? ink5_tanh_softcap(tg.c[idx], INK5_FINAL_LOGIT_SOFTCAP)
                    : -INFINITY;
            }
        }
    }
}

kernel void inkling_lm_head_bf16_na(
    constant Ink5GlobalDescriptor& gdesc      [[buffer(0)]],
    device const void*             _unused_b1 [[buffer(1)]],
    device const bfloat*           hidden_b   [[buffer(2)]],
    device float*                  logits_fp32 [[buffer(3)]],
    device const void*             _unused_b4 [[buffer(4)]],
    constant Ink5VisitArgs&        last_args  [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_unused_b1;
    (void)_unused_b4;
    threadgroup Ink5DenseTg64 tg; // Exact 16 KiB
    const int32_t M  = int32_t(last_args.logit_rows);
    const int32_t N  = int32_t(gdesc.lm_head_padded_rows);
    const int32_t m0 = int32_t(tgid.y) * 64;
    const int32_t n0 = int32_t(tgid.x) * 64;
    if (m0 >= M || n0 >= N) {
        return;
    }
    const int32_t m_rem = min(64, M - m0);
    const int32_t n_rem = min(64, N - n0);
    const uint32_t valid_limit = gdesc.valid_vocab_limit;

    if (uint32_t(n0) >= valid_limit) {
        if (n_rem == 64 && ((N & 3) == 0)) {
            const uint32_t c4 = uint32_t(tid) & 15u;
            const int32_t  r0 = int32_t(tid >> 4);
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                *reinterpret_cast<device float4*>(logits_fp32 + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    float4(-INFINITY);
            }
        } else {
            const ushort total = ushort(m_rem) * 64u;
            for (ushort idx = tid; idx < total; idx += 128u) {
                const int32_t lm = int32_t(idx >> 6);
                const int32_t ln = int32_t(idx & 63u);
                if (ln < n_rem) {
                    logits_fp32[int64_t(m0 + lm) * N + (n0 + ln)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const bfloat* W_lm = ink5_as_cptr<bfloat>(gdesc.va_lm_head);
    if (m_rem <= 16) {
        ink5_lm_head_bf16_na_tile_m<16>(hidden_b, W_lm, logits_fp32, N, valid_limit, m0, n0, m_rem, n_rem, tid, tg);
    } else if (m_rem <= 32) {
        ink5_lm_head_bf16_na_tile_m<32>(hidden_b, W_lm, logits_fp32, N, valid_limit, m0, n0, m_rem, n_rem, tid, tg);
    } else {
        ink5_lm_head_bf16_na_tile_m<64>(hidden_b, W_lm, logits_fp32, N, valid_limit, m0, n0, m_rem, n_rem, tid, tg);
    }
}

template <int M_TILE>
inline void ink5_lm_head_int8g64_na_tile_k128_m(
    device const bfloat* hidden_b,
    device const uchar*  W_pkts,
    device float*        logits_fp32,
    int32_t  N,
    uint32_t valid_limit,
    int32_t  m0,
    uint32_t n_blk,
    int32_t  m_rem,
    int32_t  n_rem,
    ushort   tid,
    threadgroup Ink5DenseTg64& tg)
{
    const int32_t n0 = int32_t(n_blk) * 64;
    constexpr ushort k_blks = ushort(INK5_D_MODEL >> 6); // 36 (even -> 18 K=128 steps!)

    constexpr auto desc_k128 = matmul2d_descriptor(
        M_TILE, 64, 128,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k128, execution_simdgroups<4>> op;

    using TA_Dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline> tB_tg(
        tg.b_bf16, extents<int32_t, 128, 64>(), array<int32_t, 2>{1, 128});

    auto cT = op.template get_destination_cooperative_tensor<TA_Dev, decltype(tB_tg), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
    char4 w0_pref[8], w1_pref[8];
    half  s0_pref[8], s1_pref[8];
    {
        device const uchar* pkt0  = W_pkts + n_pkt_base * uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const uchar* pkt1  = pkt0 + uint64_t(INK5_INT8_G64_PKT_BYTES);
        device const char4* w0_c4 = reinterpret_cast<device const char4*>(pkt0);
        device const half*  sc0   = reinterpret_cast<device const half*>(pkt0 + 4096u);
        device const char4* w1_c4 = reinterpret_cast<device const char4*>(pkt1);
        device const half*  sc1   = reinterpret_cast<device const half*>(pkt1 + 4096u);
        #pragma unroll
        for (ushort it = 0u; it < 8u; ++it) {
            const ushort idx = tid + it * 128u;
            const ushort ln  = idx >> 4;
            w0_pref[it] = w0_c4[idx];
            s0_pref[it] = sc0[ln];
            w1_pref[it] = w1_c4[idx];
            s1_pref[it] = sc1[ln];
        }
    }

    for (ushort kb = 0u; kb < k_blks; kb += 2u) {
        // Dequantize prefetched 2 consecutive 64x64 INT8-g64 packets -> tg.b_bf16 [64, 128] (exact 16 KiB!)
        #pragma unroll
        for (ushort it = 0u; it < 8u; ++it) {
            const ushort idx = tid + it * 128u;
            const ushort ln  = idx >> 4;         // 0..63
            const ushort lk  = (idx & 15u) << 2; // 0,4..60

            const float s0 = float(s0_pref[it]);
            const char4 c0 = w0_pref[it];
            *reinterpret_cast<threadgroup bfloat4*>(tg.b_bf16 + ln * 128u + lk) =
                bfloat4(bfloat(float(c0.x) * s0), bfloat(float(c0.y) * s0),
                        bfloat(float(c0.z) * s0), bfloat(float(c0.w) * s0));

            const float s1 = float(s1_pref[it]);
            const char4 c1 = w1_pref[it];
            *reinterpret_cast<threadgroup bfloat4*>(tg.b_bf16 + ln * 128u + 64u + lk) =
                bfloat4(bfloat(float(c1.x) * s1), bfloat(float(c1.y) * s1),
                        bfloat(float(c1.z) * s1), bfloat(float(c1.w) * s1));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Software-pipeline next K=128 packet pair DRAM loads across NA op.run (0.000000 ULP!)
        if (kb + 2u < k_blks) {
            device const uchar* pkt0  = W_pkts + (n_pkt_base + uint64_t(kb + 2u)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
            device const uchar* pkt1  = pkt0 + uint64_t(INK5_INT8_G64_PKT_BYTES);
            device const char4* w0_c4 = reinterpret_cast<device const char4*>(pkt0);
            device const half*  sc0   = reinterpret_cast<device const half*>(pkt0 + 4096u);
            device const char4* w1_c4 = reinterpret_cast<device const char4*>(pkt1);
            device const half*  sc1   = reinterpret_cast<device const half*>(pkt1 + 4096u);
            #pragma unroll
            for (ushort it = 0u; it < 8u; ++it) {
                const ushort idx = tid + it * 128u;
                const ushort ln  = idx >> 4;
                w0_pref[it] = w0_c4[idx];
                s0_pref[it] = sc0[ln];
                w1_pref[it] = w1_c4[idx];
                s1_pref[it] = sc1[ln];
            }
        }

        // Zero-copy device bfloat A directly from SLC x threadgroup bfloat B -> FP32 NA accumulate!
        TA_Dev tA_dev(
            const_cast<device bfloat*>(hidden_b) + int64_t(m0) * int32_t(INK5_D_MODEL) + int32_t(kb) * 64,
            dextents<int32_t, 2>(128, m_rem),
            array<int32_t, 2>{1, int32_t(INK5_D_MODEL)});
        op.run(tA_dev, tB_tg, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, extents<int32_t, 64, M_TILE>, tensor_inline> tC_tg(
        tg.c, extents<int32_t, 64, M_TILE>(), array<int32_t, 2>{1, 64});
    cT.store(tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_rem == 64 && ((N & 3) == 0)) {
        threadgroup const float4* c4_tg = reinterpret_cast<threadgroup const float4*>(tg.c);
        const uint32_t c4   = uint32_t(tid) & 15u; // 0..15 (16 lanes x float4 = 256 B = 2 full cachelines)
        const int32_t  r0   = int32_t(tid >> 4);   // 0..7  (8 rows/iter across 128 threads)
        const uint32_t vid0 = uint32_t(n0) + (c4 << 2);
        if (uint32_t(n0 + 64) <= valid_limit) {
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                const float4 v = c4_tg[uint32_t(lm) * 16u + c4];
                *reinterpret_cast<device float4*>(logits_fp32 + int64_t(m0 + lm) * N + int64_t(vid0)) = float4(
                    ink5_tanh_softcap(v.x, INK5_FINAL_LOGIT_SOFTCAP),
                    ink5_tanh_softcap(v.y, INK5_FINAL_LOGIT_SOFTCAP),
                    ink5_tanh_softcap(v.z, INK5_FINAL_LOGIT_SOFTCAP),
                    ink5_tanh_softcap(v.w, INK5_FINAL_LOGIT_SOFTCAP));
            }
        } else {
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                const float4 v = c4_tg[uint32_t(lm) * 16u + c4];
                *reinterpret_cast<device float4*>(logits_fp32 + int64_t(m0 + lm) * N + int64_t(vid0)) = float4(
                    (vid0 + 0u < valid_limit) ? ink5_tanh_softcap(v.x, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY,
                    (vid0 + 1u < valid_limit) ? ink5_tanh_softcap(v.y, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY,
                    (vid0 + 2u < valid_limit) ? ink5_tanh_softcap(v.z, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY,
                    (vid0 + 3u < valid_limit) ? ink5_tanh_softcap(v.w, INK5_FINAL_LOGIT_SOFTCAP) : -INFINITY);
            }
        }
    } else {
        constexpr ushort C_ELEMS = ushort(M_TILE * 64);
        for (ushort idx = tid; idx < C_ELEMS; idx += 128u) {
            const int32_t lm = int32_t(idx >> 6);
            const int32_t ln = int32_t(idx & 63u);
            if (lm < m_rem && ln < n_rem) {
                const uint32_t vid = uint32_t(n0 + ln);
                logits_fp32[int64_t(m0 + lm) * N + int64_t(vid)] = (vid < valid_limit)
                    ? ink5_tanh_softcap(tg.c[idx], INK5_FINAL_LOGIT_SOFTCAP)
                    : -INFINITY;
            }
        }
    }
}

kernel void inkling_lm_head_int8g64_na(
    constant Ink5GlobalDescriptor& gdesc      [[buffer(0)]],
    device const void*             _unused_b1 [[buffer(1)]],
    device const bfloat*           hidden_b   [[buffer(2)]],
    device float*                  logits_fp32 [[buffer(3)]],
    device const void*             _unused_b4 [[buffer(4)]],
    constant Ink5VisitArgs&        last_args  [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]])
{
    (void)_unused_b1;
    (void)_unused_b4;
    threadgroup Ink5DenseTg64 tg; // Exact 16 KiB
    const int32_t M  = int32_t(last_args.logit_rows);
    const int32_t N  = int32_t(gdesc.lm_head_padded_rows);
    const int32_t m0 = int32_t(tgid.y) * 64;
    const int32_t n0 = int32_t(tgid.x) * 64;
    if (m0 >= M || n0 >= N) {
        return;
    }
    const int32_t m_rem = min(64, M - m0);
    const int32_t n_rem = min(64, N - n0);
    const uint32_t valid_limit = gdesc.valid_vocab_limit;

    if (uint32_t(n0) >= valid_limit) {
        if (n_rem == 64 && ((N & 3) == 0)) {
            const uint32_t c4 = uint32_t(tid) & 15u;
            const int32_t  r0 = int32_t(tid >> 4);
            for (int32_t lm = r0; lm < m_rem; lm += 8) {
                *reinterpret_cast<device float4*>(logits_fp32 + int64_t(m0 + lm) * N + n0 + int32_t(c4 << 2)) =
                    float4(-INFINITY);
            }
        } else {
            const ushort total = ushort(m_rem) * 64u;
            for (ushort idx = tid; idx < total; idx += 128u) {
                const int32_t lm = int32_t(idx >> 6);
                const int32_t ln = int32_t(idx & 63u);
                if (ln < n_rem) {
                    logits_fp32[int64_t(m0 + lm) * N + (n0 + ln)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const uchar* W_pkts = ink5_as_cptr<uchar>(gdesc.va_lm_head);
    if (m_rem <= 16) {
        ink5_lm_head_int8g64_na_tile_k128_m<16>(hidden_b, W_pkts, logits_fp32, N, valid_limit, m0, tgid.x, m_rem, n_rem, tid, tg);
    } else if (m_rem <= 32) {
        ink5_lm_head_int8g64_na_tile_k128_m<32>(hidden_b, W_pkts, logits_fp32, N, valid_limit, m0, tgid.x, m_rem, n_rem, tid, tg);
    } else {
        ink5_lm_head_int8g64_na_tile_k128_m<64>(hidden_b, W_pkts, logits_fp32, N, valid_limit, m0, tgid.x, m_rem, n_rem, tid, tg);
    }
}

#endif // defined(__HAVE_TENSOR__)
