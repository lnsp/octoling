#pragma once
#ifndef OCTOLING_INK5_MATH_METAL
#define OCTOLING_INK5_MATH_METAL

#ifdef SAFE_MATH_BUILD
#pragma STDC FP_CONTRACT OFF
#endif

// =============================================================================
// shaders/common/ink5_math.metal
// Shared Metal 4.0 / 4.1 Mathematical, Quantization & Deterministic Reduction
// Primitives for Inkling 2 Mini on 128 GB Apple M5 Max (40-Core GPU)
//
// Compatible with BOTH:
//   - inkling_safe library (MTLMathModeSafe + Precise + SAFE_MATH_BUILD=1)
//   - inkling_gemm library (MTLMathModeRelaxed + Fast)
//
// Zero-placeholder production implementation reconciled with:
//   - docs/model_ground_truth.md
//   - docs/ink5_spec.md
//   - ref/inkling_ref.py
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// -----------------------------------------------------------------------------
// 1. Safe vs Relaxed Elementary Math Wrappers
// -----------------------------------------------------------------------------

inline float ink5_exp(float x) {
#ifdef SAFE_MATH_BUILD
    return metal::precise::exp(x);
#else
    return metal::exp(x);
#endif
}

inline float ink5_log(float x) {
#ifdef SAFE_MATH_BUILD
    return metal::precise::log(x);
#else
    return metal::log(x);
#endif
}

inline float ink5_sqrt(float x) {
#ifdef SAFE_MATH_BUILD
    return metal::precise::sqrt(x);
#else
    return metal::sqrt(x);
#endif
}

inline float ink5_rsqrt(float x) {
#ifdef SAFE_MATH_BUILD
    return metal::precise::rsqrt(x);
#else
    return metal::rsqrt(x);
#endif
}

inline float ink5_tanh(float x) {
    // IEEE-754 FP32 tanh saturates to +/-1.0f at |x| >= 10.0f; guarding at 18.0f
    // is 0-ULP exact in Safe mode and prevents exp(2x) overflow->NaN in Relaxed mode.
    // Comparisons are false for NaN, preserving NaN propagation cleanly.
    if (x >= 18.0f) return 1.0f;
    if (x <= -18.0f) return -1.0f;
#ifdef SAFE_MATH_BUILD
    return metal::precise::tanh(x);
#else
    return metal::tanh(x);
#endif
}

inline float ink5_sigmoid(float x) {
    // Overflow-free branch split (safe in both Safe and Relaxed math modes)
    if (x >= 0.0f) {
        float z = ink5_exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = ink5_exp(x);
        return z / (1.0f + z);
    }
}

inline float ink5_silu(float x) {
    return x * ink5_sigmoid(x);
}

// Exact softcap: cap * tanh(x / cap)
inline float ink5_tanh_softcap(float x, float cap) {
    return cap * ink5_tanh(x / cap);
}

// Alias matching brief naming
inline float tanh_softcap(float x, float cap) {
    return ink5_tanh_softcap(x, cap);
}

// Exact Inkling 2 Mini MoE Softcapped SwiGLU (ref/inkling_ref.py:759):
//   act = softcap(g, 4.0) * sigmoid(RAW g) * softcap(u, 25.0)
// CRITICAL: sigmoid() takes RAW gate `g`, NOT softcapped `g`!
inline float ink5_softcapped_swiglu(
    float gate,
    float up,
    float gate_cap = 4.0f,
    float up_cap   = 25.0f)
{
    float g_cap = ink5_tanh_softcap(gate, gate_cap);
    float g_sig = ink5_sigmoid(gate);
    float u_cap = ink5_tanh_softcap(up, up_cap);
    return (g_cap * g_sig) * u_cap;
}

// Global attention long-context log-scaling factor (L5, L11, L17, L23):
//   scale(pos) = 1.0 + alpha * log(max(1.0, (pos + 1) / n_floor))
// Applied identically to Q and rel-pos query r after scaled_l2_clip.
inline float ink5_log_scale_factor(
    uint32_t pos,
    uint32_t n_floor = 8192u,
    float alpha      = 0.1f)
{
    float ratio = float(pos + 1u) / float(n_floor);
    if (ratio <= 1.0f) {
        return 1.0f;
    }
    return 1.0f + alpha * ink5_log(ratio);
}

// -----------------------------------------------------------------------------
// 2. BF16 Conversion Helpers (Native MSL `bfloat` + Raw `ushort` RNE Bit Ops)
// -----------------------------------------------------------------------------

inline float ink5_bf16_bits_to_float(ushort bits) {
    return as_type<float>(uint32_t(bits) << 16);
}

inline ushort ink5_float_to_bf16_bits_rne(float x) {
    uint32_t u = as_type<uint32_t>(x);
    // Preserve NaN as quiet NaN
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16);
}

inline float ink5_bf16_to_float(bfloat x) {
    return float(x);
}

inline bfloat ink5_float_to_bf16(float x) {
    return bfloat(x);
}

inline float2 ink5_bf16x2_to_float2(bfloat2 v) {
    return float2(float(v.x), float(v.y));
}

inline float4 ink5_bf16x4_to_float4(bfloat4 v) {
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

inline bfloat2 ink5_float2_to_bf16x2(float2 v) {
    return bfloat2(bfloat(v.x), bfloat(v.y));
}

inline bfloat4 ink5_float4_to_bf16x4(float4 v) {
    return bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

// -----------------------------------------------------------------------------
// 3. NVFP4 E2M1 Dequantization: Exact LUT + `half2` Subnormal Bit-Trick Decode
//
// Nibble layout (4-bit FP4 E2M1, bias = 1):
//   0..7:   { 0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0 }
//   8..15:  {-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 }
// Packed byte layout along K:
//   low  nibble (b & 0xF)  -> even k
//   high nibble (b >> 4)   -> odd  k
// -----------------------------------------------------------------------------

constant static constexpr float nvfp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant static constexpr half nvfp4_e2m1_lut_h[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

// Exact LUT decode (0-ULP, immune to any subnormal FTZ)
inline float ink5_nvfp4_nibble_to_float(uchar nibble) {
    return nvfp4_e2m1_lut[nibble & 0xFu];
}

inline float2 ink5_nvfp4_byte_to_float2_lut(uchar packed) {
    return float2(nvfp4_e2m1_lut[packed & 0xFu], nvfp4_e2m1_lut[packed >> 4]);
}

inline half2 ink5_nvfp4_byte_to_half2_lut(uchar packed) {
    return half2(nvfp4_e2m1_lut_h[packed & 0xFu], nvfp4_e2m1_lut_h[packed >> 4]);
}

// Unscaled `half2` subnormal bit-trick decode:
// Places E2M1 nibble (s, e1, e0, m0) directly into IEEE-754 FP16 bits:
//   bit 15 = s, bits 11..10 = e1..e0, bit 9 = m0 -> exact value * 2^-14.
//   nibble=0 -> 0.0; nibble=1 -> 0.5*2^-14 (subnormal); nibble=2 -> 1.0*2^-14;
//   nibble=3 -> 1.5*2^-14; nibble=4 -> 2.0*2^-14; ...; nibble=7 -> 6.0*2^-14.
// WARNING: callers MUST fold 2^14 into an FP32 scale (e.g. `float(x) * (s * 16384.0f)`).
// NEVER multiply the result by `half(16384.0h)` and then by another FP16 scale: under
// MTLMathModeRelaxed the compiler may reassociate `(u * 16384.0h) * s` into
// `u * (16384.0h * s)`, which overflows FP16 to +Inf for any s >= 4.0 (-> 0 * Inf = NaN).
inline half2 ink5_nvfp4_byte_to_half2_unscaled(uchar packed) {
    ushort b  = ushort(packed);
    ushort lo = ((b & 0x0008u) << 12) | ((b & 0x0007u) << 9);
    ushort hi = ((b & 0x0080u) <<  8) | ((b & 0x0070u) << 5);
    return as_type<half2>(ushort2(lo, hi));
}

// Scaled `half2` decode -> exact {-6..6} FP16 values via PURE INTEGER bit construction.
// Zero floating-point ops => immune to MTLMathModeRelaxed reassociation / FTZ / overflow.
//   E2M1 magnitude m = (e1 e0 m0):
//     m == 0      -> 0x0000 (+/-0.0)
//     m == 1      -> 0x3800 (0.5, E2M1 subnormal)
//     m in 2..7   -> (m << 9) + 0x3800  ==  ((e + 14) << 10) | (m0 << 9)
//                    {1.0, 1.5, 2.0, 3.0, 4.0, 6.0} = {0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600}
//   sign bit 3 -> FP16 bit 15 (nibble 8 -> -0.0, matching nvfp4_e2m1_lut_h exactly).
inline half2 ink5_nvfp4_byte_to_half2(uchar packed) {
    const ushort  b      = ushort(packed);
    const ushort2 n      = ushort2(b & 0x000Fu, (b >> 4) & 0x000Fu);
    const ushort2 sign   = (n & ushort2(0x0008u)) << ushort2(12u);
    const ushort2 mag    = n & ushort2(0x0007u);
    const ushort2 normal = (mag << ushort2(9u)) + ushort2(0x3800u);
    const ushort2 sub    = select(ushort2(0x0000u), ushort2(0x3800u), mag == ushort2(1u));
    const ushort2 bits   = sign | select(sub, normal, mag >= ushort2(2u));
    return as_type<half2>(bits);
}

// Vectorized 4-byte (8x FP4 E2M1) unpack -> two half4 vectors (exact {-6..6})
inline void ink5_nvfp4_u32_to_half4x2(uint32_t packed4, thread half4& out0, thread half4& out1) {
    half2 h0 = ink5_nvfp4_byte_to_half2(uchar( packed4        & 0xFFu));
    half2 h1 = ink5_nvfp4_byte_to_half2(uchar((packed4 >>  8) & 0xFFu));
    half2 h2 = ink5_nvfp4_byte_to_half2(uchar((packed4 >> 16) & 0xFFu));
    half2 h3 = ink5_nvfp4_byte_to_half2(uchar((packed4 >> 24) & 0xFFu));
    out0 = half4(h0.x, h0.y, h1.x, h1.y);
    out1 = half4(h2.x, h2.y, h3.x, h3.y);
}

// Vectorized 4-byte (8x FP4 E2M1) unscaled unpack (caller folds 16384.0f into outer_scale)
inline void ink5_nvfp4_u32_to_half4x2_unscaled(uint32_t packed4, thread half4& out0, thread half4& out1) {
    half2 h0 = ink5_nvfp4_byte_to_half2_unscaled(uchar( packed4        & 0xFFu));
    half2 h1 = ink5_nvfp4_byte_to_half2_unscaled(uchar((packed4 >>  8) & 0xFFu));
    half2 h2 = ink5_nvfp4_byte_to_half2_unscaled(uchar((packed4 >> 16) & 0xFFu));
    half2 h3 = ink5_nvfp4_byte_to_half2_unscaled(uchar((packed4 >> 24) & 0xFFu));
    out0 = half4(h0.x, h0.y, h1.x, h1.y);
    out1 = half4(h2.x, h2.y, h3.x, h3.y);
}

// Signed INT4 (W4-g64 two's-complement nibble in [-8..7]) unpack helpers
inline half2 ink5_int4_byte_to_half2(uchar packed) {
    int lo = int(char(packed << 4)) >> 4;
    int hi = int(char(packed))      >> 4;
    return half2(half(lo), half(hi));
}

// -----------------------------------------------------------------------------
// 4. OCP FP8 E4M3FN (`float8_e4m3fn`) & MXFP8 UE8M0 Conversions
//
// E4M3FN spec (no infinities; only 0x7F and 0xFF are NaN; max finite = +/-448.0):
//   bit 7     = sign
//   bits 6..3 = exponent (bias 7; exp==0 -> subnormal m * 2^-9)
//   bits 2..0 = mantissa (3 bits)
// -----------------------------------------------------------------------------

inline float e4m3_to_float(uchar bits) {
    const uint32_t u    = uint32_t(bits);
    const uint32_t sign = (u & 0x80u) << 24;
    const uint32_t exp  = (u >> 3) & 0xFu;
    const uint32_t mant =  u & 0x7u;
    const uint32_t norm_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    const uint32_t sub_bits  = sign | as_type<uint32_t>(float(mant) * (1.0f / 512.0f));
    const uint32_t nan_bits  = sign | 0x7FC00000u;
    const uint32_t res = select(select(norm_bits, nan_bits, (exp == 15u) && (mant == 7u)),
                                sub_bits, exp == 0u);
    return as_type<float>(res);
}

// 3-bitop + 1-cycle hardware FP16->FP32 E4M3FN decode:
// Decodes every finite E4M3FN byte (0x00..0x7E & 0x80..0xFE, both normal e=1..15 AND subnormal e=0!)
// to exact `value * 2^-8` (0.000000 ULP). Caller folds `* 256.0f` (e.g. `16384.0f * 256.0f = 4194304.0f`)!
inline float ink5_e4m3_to_float_2m8(uchar bits) {
    const ushort u = ushort(bits);
    const ushort h = ushort(((u & 0x0080u) << 8) | ((u & 0x007Fu) << 7));
    return float(as_type<half>(h));
}

// Vectorized 4-lane hardware FP16->FP32 E4M3FN decode (exact `value * 2^-8`, 0.000000 ULP; caller folds `* 256.0f`!)
inline float4 ink5_e4m3x4_to_float4_2m8(uchar4 v) {
    const ushort4 u = ushort4(v);
    const ushort4 h = ((u & ushort4(0x0080u)) << ushort4(8u)) | ((u & ushort4(0x007Fu)) << ushort4(7u));
    return float4(as_type<half4>(h));
}

inline half e4m3_to_half(uchar bits) {
    return half(e4m3_to_float(bits));
}

inline float4 ink5_e4m3x4_to_float4(uchar4 v) {
    return float4(e4m3_to_float(v.x), e4m3_to_float(v.y),
                  e4m3_to_float(v.z), e4m3_to_float(v.w));
}

inline half4 ink5_e4m3x4_to_half4(uchar4 v) {
    return half4(e4m3_to_half(v.x), e4m3_to_half(v.y),
                 e4m3_to_half(v.z), e4m3_to_half(v.w));
}

// NaN-safe RNE encoder FP32 -> float8_e4m3fn (strictly clamped to +/-448.0 -> 0x7E/0xFE!)
// Guarantees zero E4M3 > 448 -> 0x7F NaN corruption in T1 KV cache.
inline uchar float_to_e4m3fn_clamped(float x) {
    if (isnan(x)) {
        return 0x00u;
    }
    uint32_t u = as_type<uint32_t>(x);
    uchar sign = uchar((u >> 24) & 0x80u);
    float ax = fabs(x);

    if (ax >= 448.0f) {
        return sign | 0x7Eu; // +/-448.0 max finite E4M3FN (NEVER 0x7F NaN!)
    }
    if (ax < 0.015625f) {
        // Subnormal range [0, 2^-6): step = 2^-9 = 1/512
        uint32_t m = uint32_t(rint(ax * 512.0f));
        if (m >= 8u) {
            return sign | 0x08u; // Rounded up to smallest normal 2^-6
        }
        return sign | uchar(m);
    }

    // Normal range [2^-6, 448.0)
    uint32_t au = as_type<uint32_t>(ax);
    uint32_t e  = ((au >> 23) & 0xFFu) - 120u; // in [1..15]
    uint32_t mant23 = au & 0x7FFFFFu;
    uint32_t top3   = mant23 >> 20;
    uint32_t rem20  = mant23 & 0xFFFFFu;
    // Round-to-nearest-even on the 20 dropped mantissa bits
    if (rem20 > 0x80000u || (rem20 == 0x80000u && ((top3 & 1u) != 0u))) {
        top3 += 1u;
        if (top3 == 8u) {
            top3 = 0u;
            e += 1u;
        }
    }
    // Final NaN barrier: clamp (e=15, top3=7) -> (15, 6) = 448.0
    if (e > 15u || (e == 15u && top3 >= 7u)) {
        return sign | 0x7Eu;
    }
    return sign | uchar((e << 3) | top3);
}

// OCP MXFP8 UE8M0 scale decode: 2^(byte - 127)
//   byte == 0   -> 2^-127 (FP32 subnormal 0x00400000)
//   1..254      -> 2^(byte - 127) exact normal FP32
//   byte == 255 -> NaN per OCP MX specification
inline float ue8m0_to_float(uchar bits) {
    if (bits == 0u) {
        return as_type<float>(0x00400000u);
    }
    if (bits == 255u) {
        return as_type<float>(0x7FC00000u);
    }
    return as_type<float>(uint32_t(bits) << 23);
}

// Symmetric INT8 quantization helpers (T1 V-INT8 KV & INT8-g64 activations)
inline int8_t ink5_quant_int8_sym(float x, float inv_scale) {
    float q = rint(x * inv_scale);
    q = clamp(q, -127.0f, 127.0f);
    return int8_t(int(q));
}

// -----------------------------------------------------------------------------
// 5. Deterministic 0-ULP Simdgroup & Threadgroup Reductions
//
// Fixed butterfly order (16, 8, 4, 2, 1) within each 32-lane Apple Silicon
// simdgroup, followed by fixed ascending simdgroup-index accumulation across
// threadgroup memory. Guarantees 0-ULP deterministic replay across runs.
// -----------------------------------------------------------------------------

inline float ink5_simd_sum_f32(float v) {
    v = v + simd_shuffle_xor(v, 16);
    v = v + simd_shuffle_xor(v,  8);
    v = v + simd_shuffle_xor(v,  4);
    v = v + simd_shuffle_xor(v,  2);
    v = v + simd_shuffle_xor(v,  1);
    return v;
}

inline float ink5_simd_max_f32(float v) {
    v = max(v, simd_shuffle_xor(v, 16));
    v = max(v, simd_shuffle_xor(v,  8));
    v = max(v, simd_shuffle_xor(v,  4));
    v = max(v, simd_shuffle_xor(v,  2));
    v = max(v, simd_shuffle_xor(v,  1));
    return v;
}

inline float ink5_simd_min_f32(float v) {
    v = min(v, simd_shuffle_xor(v, 16));
    v = min(v, simd_shuffle_xor(v,  8));
    v = min(v, simd_shuffle_xor(v,  4));
    v = min(v, simd_shuffle_xor(v,  2));
    v = min(v, simd_shuffle_xor(v,  1));
    return v;
}

inline uint32_t ink5_simd_sum_u32(uint32_t v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v,  8);
    v += simd_shuffle_xor(v,  4);
    v += simd_shuffle_xor(v,  2);
    v += simd_shuffle_xor(v,  1);
    return v;
}

// Deterministic threadgroup FP32 sum (all threads receive identical sum)
// Requires smem[num_sg] and num_sg <= 32.
inline float ink5_tg_sum_f32(
    float val,
    threadgroup float* smem,
    ushort sg_id,
    ushort lane_id,
    ushort num_sg)
{
    float sg_val = ink5_simd_sum_f32(val);
    if (lane_id == 0u) {
        smem[sg_id] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (ushort s = 0u; s < num_sg; ++s) {
        total = total + smem[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// Deterministic threadgroup FP32 max (all threads receive identical max)
inline float ink5_tg_max_f32(
    float val,
    threadgroup float* smem,
    ushort sg_id,
    ushort lane_id,
    ushort num_sg)
{
    float sg_val = ink5_simd_max_f32(val);
    if (lane_id == 0u) {
        smem[sg_id] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = -INFINITY;
    for (ushort s = 0u; s < num_sg; ++s) {
        best = max(best, smem[s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return best;
}

// Deterministic (val, idx) argmax with STRICT lowest-ID tie-break
struct Ink5ValIdx {
    float    val;
    uint32_t idx;
};

inline bool ink5_better_val_idx(float va, uint32_t ia, float vb, uint32_t ib) {
    if (isnan(va)) return false;
    if (isnan(vb)) return true;
    return (va > vb) || ((va == vb) && (ia < ib));
}

inline Ink5ValIdx ink5_simd_argmax_f32(float val, uint32_t idx) {
    for (ushort delta = 16u; delta >= 1u; delta >>= 1u) {
        float    ov = simd_shuffle_xor(val, delta);
        uint32_t oi = simd_shuffle_xor(idx, delta);
        if (ink5_better_val_idx(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
    return Ink5ValIdx{val, idx};
}

inline Ink5ValIdx ink5_tg_argmax_f32(
    float val,
    uint32_t idx,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx,
    ushort sg_id,
    ushort lane_id,
    ushort num_sg)
{
    Ink5ValIdx sg_best = ink5_simd_argmax_f32(val, idx);
    if (lane_id == 0u) {
        s_val[sg_id] = sg_best.val;
        s_idx[sg_id] = sg_best.idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float    best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (ushort s = 0u; s < num_sg; ++s) {
        float    cv = s_val[s];
        uint32_t ci = s_idx[s];
        if (ink5_better_val_idx(cv, ci, best_v, best_i)) {
            best_v = cv;
            best_i = ci;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return Ink5ValIdx{best_v, best_i};
}

// -----------------------------------------------------------------------------
// 6. RMSNorm & L2-Clip Building Blocks (FP32 Accumulation)
// -----------------------------------------------------------------------------

// Compute inv_rms = rsqrt(mean(x^2) + eps) across a threadgroup
inline float ink5_rmsnorm_inv_rms_tg(
    float partial_sum_sq,
    uint32_t dim,
    float eps,
    threadgroup float* smem,
    ushort sg_id,
    ushort lane_id,
    ushort num_sg)
{
    float total_sq = ink5_tg_sum_f32(partial_sum_sq, smem, sg_id, lane_id, num_sg);
    float mean_sq  = total_sq / float(dim);
    return ink5_rsqrt(mean_sq + eps);
}

// Compute inv_rms across a single 32-lane simdgroup (e.g. head_dim = 128 ValueNorm)
inline float ink5_rmsnorm_inv_rms_simd(
    float partial_sum_sq,
    uint32_t dim,
    float eps)
{
    float total_sq = ink5_simd_sum_f32(partial_sum_sq);
    float mean_sq  = total_sq / float(dim);
    return ink5_rsqrt(mean_sq + eps);
}

// Exact L2-Clip multiplier matching ref/inkling_ref.py:222,229:
//   factor = min(1.0f, threshold / (sqrt(sum_sq) + 1e-6f))
inline float ink5_l2_clip_scale(float sum_sq, float threshold) {
    float norm = ink5_sqrt(sum_sq);
    float ratio = threshold / (norm + 1e-6f);
    return min(1.0f, ratio);
}

// -----------------------------------------------------------------------------
// 7. Generic Device Pointer Helper (Works with INK5_GPU_PTR / device void*)
// -----------------------------------------------------------------------------

template <typename T>
inline device T* ink5_as_ptr(device void* p) {
    return static_cast<device T*>(p);
}

template <typename T>
inline device const T* ink5_as_cptr(device const void* p) {
    return static_cast<device const T*>(p);
}

#endif // OCTOLING_INK5_MATH_METAL
