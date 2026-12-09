// =============================================================================
// shaders/gemm/inkling_dspark.metal
// Production Metal 4.0 / 4.1 DSpark / MTP Draft Engine Shaders
// (DFlare 4-Tap Fusion + 3-Layer Context-KV Transformer + Markov RNN Head +
//  Safe Top-32k W4 Draft Head + Full-201k Empty-Intersection Bypass)
// Target: Inkling 2 Mini (`mtp.safetensors`, N == 3 Locked) on 128 GB M5 Max
//
// Compiled at runtime via MTL4Compiler (MTLMathModeRelaxed,
// MTLMathFloatingPointFunctionsFast, MTLLanguageVersion4_1 w/ 4_0 compat guard).
//
// VERIFIED GROUND-TRUTH ARCHITECTURE (docs/model_ground_truth.md, ref/inkling_ref.py):
//   - Tap Fusion: fuse_weight [4, 4] BF16 -> row-wise FP32 softmax mixing taps
//     [5, 23, 41, 48] into 4 streams normalized by 4 dflare_norm weights
//     (layers.{0,1,2}.dflare_norm + markov_head.dflare_norm).
//   - 3 DFlare Layers (layers.0..2, d_model=2304, 24 Q / 8 KV heads, head_dim=128,
//     d_ff=9216 standard SwiGLU, RoPE NeoX theta=1e6, QK-Norm q/k/k_ctx, SWA
//     window=1024 on local_layer_ids=[0,2], Global on layer 1, cross-context
//     k_proj_ctx / v_proj_ctx). Supports BOTH BF16 (exact) and W4-g64 (turbo-safe).
//   - Markov RNN Head (locked BF16): mask_embed [2304], markov_w1 [201024, 256]
//     sparse 1-row token lookup, rnn_proj [768, 5120] + bias [768] over
//     [state(256), prev_emb(256), draft_h(2304), ctx_feat3(2304)], rank-256
//     official SGLang RNNHead state update, hidden_out [2304, 256] + bias [2304].
//   - Top-32k W4-g64 Draft Head (32,768 rows + 128 KB remap LUT in SLC pinning
//     199,998..200,057 + ASCII JSON delimiters, hard-masking invalid & grammar-
//     disallowed tokens to -INFINITY, softcap=30.0) + Full-201k Bypass sharing
//     main unembed (BF16 or INT8-g64) when Top32k & V_allowed == 0.
//
// =============================================================================
// REQUIRED THREADGROUP SIZES (requiredThreadsPerThreadgroup) FOR ALL KERNELS
// =============================================================================
//   Kernel Name                      | matmul2d? | requiredThreadsPerThreadgroup | Dispatch Grid
//   ---------------------------------+-----------+-------------------------------+---------------------------
//   inkling_dspark_tap_fuse          | No        | (0, 0, 0) [launch (256,1,1)]  | (B, 1, 1)
//   dspark_tap_fuse                  | No        | (0, 0, 0) [launch (256,1,1)]  | (B, 1, 1)
//   inkling_dspark_qkv_ctx           | No        | (0, 0, 0) [launch (128,1,1)]  | (40, B, 1)
//   dspark_layer_qkv_ctx             | No        | (0, 0, 0) [launch (128,1,1)]  | (40, B, 1)
//   inkling_dspark_attn              | No        | (0, 0, 0) [launch (128,1,1)]  | (24, B, 1)
//   dspark_attn                      | No        | (0, 0, 0) [launch (128,1,1)]  | (24, B, 1)
//   inkling_dspark_mlp               | No        | (0, 0, 0) [launch (128,1,1)]  | (40, B, 1) [3 subphases: 0,1,2]
//   dspark_mlp                       | No        | (0, 0, 0) [launch (128,1,1)]  | (40, B, 1)
//   inkling_dspark_markov_rnn_step   | No        | (0, 0, 0) [launch (256,1,1)]  | (B, 1, 1)
//   dspark_markov_step               | No        | (0, 0, 0) [launch (256,1,1)]  | (B, 1, 1)
//   inkling_dspark_top32k_head_w4    | No        | (0, 0, 0) [launch (128,1,1)]  | (256, B, 1)
//   dspark_head_top32k_w4            | No        | (0, 0, 0) [launch (128,1,1)]  | (256, B, 1)
//   inkling_dspark_full201k_head     | No        | (0, 0, 0) [launch (128,1,1)]  | (1571, B, 1)
//   dspark_head_full201k             | No        | (0, 0, 0) [launch (128,1,1)]  | (1571, B, 1)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>

#ifndef OCTOLING_INK5_GPU_DEFS_H
#include "octoling/ink5_gpu_defs.h"
#endif
#ifndef OCTOLING_INK5_MATH_METAL
#include "common/ink5_math.metal"
#endif

using namespace metal;

// -----------------------------------------------------------------------------
// ABI-Locked DSpark Step & Metadata Structs (exact match to dspark_loop.cpp)
// -----------------------------------------------------------------------------
struct alignas(16) DSparkLayerParams {
    uint32_t      batch_size;
    uint32_t      step_k;
    uint32_t      layer_idx;
    uint32_t      logits_stride;
    uint32_t      need_full_201k;
    uint32_t      reserved[3];    // reserved[0]=subphase (mlp:0/1/2, markov:0/1/2/3/4, head:0/1/2/3), [1]=tap_stride, [2]=tap_offset
    device void*  va_kv_base;     // Optional 3-layer DFlare KV cache (exact 8 B ABI w/ uint64_t)
    device void*  va_rnn_state;   // Optional Markov RNN state [B, 256] FP32
    device void*  va_blk8_base;   // Optional Block-8 parallel DFlare scratch or U_256 (exact 8 B ABI w/ reserved_va[0])
    device void*  va_aux_buf;     // Optional aux buffer (U_256 out or base_logits, exact 8 B ABI w/ reserved_va[1])
};
static_assert(sizeof(DSparkLayerParams) == 64, "DSparkLayerParams must be 64 B");

struct alignas(16) DSparkSeqMetaBlock {
    uint32_t seq_pos[16];
    uint32_t ctx_len[16];
    int32_t  cur_tok[16];
    uint32_t has_grammar_mask[16];
};
static_assert(sizeof(DSparkSeqMetaBlock) == 256, "DSparkSeqMetaBlock must be 256 B");

// Per-sequence working scratchpad layout starting at va_draft_work + 256 B
// Total per sequence = 72,192 B (564 CL) -> 16 seqs + 896 B hdr = 1,155,968 B <= 1,179,648 B
constant constexpr uint32_t kDSparkMetaBytes     = 256u;
constant constexpr uint32_t kDSparkSeqWorkBytes  = 72192u;
constant constexpr uint32_t kOffDSparkH          = 0u;      // [2304] BF16 (4,608 B)
constant constexpr uint32_t kOffDSparkHNorm      = 4608u;   // [2304] BF16 (4,608 B)
constant constexpr uint32_t kOffDSparkCtxFeat    = 9216u;   // [4][2304] BF16 (18,432 B)
constant constexpr uint32_t kOffDSparkQ          = 27648u;  // [3072] BF16 (6,144 B)
constant constexpr uint32_t kOffDSparkK          = 33792u;  // [1024] BF16 (2,048 B)
constant constexpr uint32_t kOffDSparkV          = 35840u;  // [1024] BF16 (2,048 B)
constant constexpr uint32_t kOffDSparkKCtx       = 37888u;  // [1024] BF16 (2,048 B)
constant constexpr uint32_t kOffDSparkVCtx       = 39936u;  // [1024] BF16 (2,048 B)
constant constexpr uint32_t kOffDSparkAttnOut    = 41984u;  // [3072] BF16 (6,144 B)
constant constexpr uint32_t kOffDSparkMlpH       = 48128u;  // [9216] BF16 (18,432 B)
constant constexpr uint32_t kOffDSparkFinalH     = 66560u;  // [2304] BF16 (4,608 B)
constant constexpr uint32_t kOffDSparkRnnState   = 71168u;  // [256]  FP32 (1,024 B fallback state)

// Per-sequence Block-8 parallel DFlare scratchpad layout inside params.va_blk8_base (128 B aligned)
constant constexpr uint32_t kDSparkBlk8HOff        = 0u;       // [8][2304] BF16 =  36,864 B (288 CL)
constant constexpr uint32_t kDSparkBlk8QOff        = 36864u;   // [8][3072] BF16 =  49,152 B (384 CL)
constant constexpr uint32_t kDSparkBlk8KOff        = 86016u;   // [8][1024] BF16 =  16,384 B (128 CL)
constant constexpr uint32_t kDSparkBlk8VOff        = 102400u;  // [8][1024] BF16 =  16,384 B (128 CL)
constant constexpr uint32_t kDSparkBlk8AttnOutOff  = 118784u;  // [8][3072] BF16 =  49,152 B (384 CL)
constant constexpr uint32_t kDSparkBlk8MlpHOff     = 167936u;  // [8][9216] BF16 = 147,456 B (1152 CL)
constant constexpr uint32_t kDSparkBlk8PickedOff   = 315392u;  // [8] int32      =      32 B (padded to 128 B)
constant constexpr uint32_t kDSparkBlk8SeqBytes    = 315520u;  // 2,465 CL (~308.1 KiB/seq)
// Post-DFlare dead Q/K/V region [36864..101376) reused for pre-normed Block-8 Markov slots (0 extra bytes!)
constant constexpr uint32_t kDSparkBlk8DraftHOff   = kDSparkBlk8QOff;          // [7][2304] BF16 = 32,256 B (252 CL)
constant constexpr uint32_t kDSparkBlk8TildeHOff   = kDSparkBlk8QOff + 32256u; // [7][2304] BF16 = 32,256 B (252 CL)
constant constexpr uint32_t kDSparkFactoredVocabStride = 200064u;              // ceil(200058/128)*128 = 1563*128

inline device uchar* dspark_blk8_seq_ptr(device void* blk8_base, uint32_t seq) {
    return static_cast<device uchar*>(blk8_base) + uint64_t(seq) * kDSparkBlk8SeqBytes;
}

// Grammar bitmask stride per sequence (ceil(201088 / 64) = 3142 u64 words)
constant constexpr uint32_t kDSparkGrammarU64Words = 3142u;

// DFlare KV cache layout inside va_kv_base (when non-null):
// Per seq, per layer (3 layers), 2 planes (K, V), 1024 ring slots x 8 KV heads x 128 head_dim BF16
// = 1024 * 1024 * 2 B = 2 MiB per plane = 4 MiB/layer = 12 MiB/seq
constant constexpr uint32_t kDSparkKvSlots          = 1024u;
constant constexpr uint64_t kDSparkKvPlaneElems     = uint64_t(kDSparkKvSlots) * INK5_KV_DIM;
constant constexpr uint64_t kDSparkKvLayerElems     = 2ull * kDSparkKvPlaneElems;
constant constexpr uint64_t kDSparkKvSeqElems       = 3ull * kDSparkKvLayerElems;

inline device uchar* dspark_seq_work_ptr(device void* draft_work, uint32_t seq) {
    return static_cast<device uchar*>(draft_work) + kDSparkMetaBytes + uint64_t(seq) * kDSparkSeqWorkBytes;
}

inline device const DSparkSeqMetaBlock* dspark_meta_ptr(device const void* draft_work) {
    return static_cast<device const DSparkSeqMetaBlock*>(draft_work);
}

inline bool dspark_grammar_allows(
    device const uint64_t* grammar_mask,
    uint32_t seq,
    uint32_t vocab_id)
{
    const uint32_t word_idx = vocab_id >> 6;
    if (word_idx >= kDSparkGrammarU64Words) {
        return false;
    }
    const uint64_t word = grammar_mask[uint64_t(seq) * kDSparkGrammarU64Words + word_idx];
    return ((word >> (vocab_id & 63u)) & 1ull) != 0ull;
}

// -----------------------------------------------------------------------------
// Shared GEMV Building Blocks for DSpark: BF16, W4-g64, and INT8-g64
// -----------------------------------------------------------------------------

// 8-lane deterministic butterfly sum (for W4-g64 64x64 packets: 8 lanes x 4 bytes = 64 nibbles)
inline float dspark_lane8_sum_f32(float v) {
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// 16-lane deterministic butterfly sum (for INT8-g64 64x64 packets)
inline float dspark_lane16_sum_f32(float v) {
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// Dot 8 signed INT4 weights (packed in u32) with FP32 x_sh[k_off..k_off+7]
inline float dspark_w4_u32_dot_f32(uint32_t packed4, threadgroup const float* x_sh, ushort k_off) {
    half2 h0 = ink5_int4_byte_to_half2(uchar( packed4        & 0xFFu));
    half2 h1 = ink5_int4_byte_to_half2(uchar((packed4 >>  8) & 0xFFu));
    half2 h2 = ink5_int4_byte_to_half2(uchar((packed4 >> 16) & 0xFFu));
    half2 h3 = ink5_int4_byte_to_half2(uchar((packed4 >> 24) & 0xFFu));
    float4 w0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
    float4 w1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
    float4 x0 = float4(x_sh[k_off + 0u], x_sh[k_off + 1u], x_sh[k_off + 2u], x_sh[k_off + 3u]);
    float4 x1 = float4(x_sh[k_off + 4u], x_sh[k_off + 5u], x_sh[k_off + 6u], x_sh[k_off + 7u]);
    return dot(w0, x0) + dot(w1, x1);
}

// Dot 8 signed INT4 weights (packed in u32) with threadgroup bfloat x_bf[k_off..k_off+7]
inline float dspark_w4_u32_dot_bf16(uint32_t packed4, threadgroup const bfloat* x_bf, ushort k_off) {
    half2 h0 = ink5_int4_byte_to_half2(uchar( packed4        & 0xFFu));
    half2 h1 = ink5_int4_byte_to_half2(uchar((packed4 >>  8) & 0xFFu));
    half2 h2 = ink5_int4_byte_to_half2(uchar((packed4 >> 16) & 0xFFu));
    half2 h3 = ink5_int4_byte_to_half2(uchar((packed4 >> 24) & 0xFFu));
    float4 w0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
    float4 w1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
    float4 x0 = float4(float(x_bf[k_off + 0u]), float(x_bf[k_off + 1u]),
                       float(x_bf[k_off + 2u]), float(x_bf[k_off + 3u]));
    float4 x1 = float4(float(x_bf[k_off + 4u]), float(x_bf[k_off + 5u]),
                       float(x_bf[k_off + 6u]), float(x_bf[k_off + 7u]));
    return dot(w0, x0) + dot(w1, x1);
}

// Compute 64 rows of W (either BF16 [N, K] or W4-g64 64x64 packets) dotted with x_sh[K] (FP32)
// into threadgroup float dst_64[64]. K must be a multiple of 128. TG = 128 threads (4 SGs).
inline void dspark_gemv_64row_to_tg_f32(
    device const void*       W_va,
    uint32_t                 weight_format,
    threadgroup const float* x_sh,
    threadgroup float*       dst_64,
    uint32_t                 n_blk,
    ushort                   K,
    ushort                   sgid,
    ushort                   lane)
{
    if (weight_format == INK5_FMT_W4_G64_PKT_64x64) {
        // W4-g64 64x64 packets (2,176 B = 2,048 B nibbles + 128 B FP16 scales)
        // 4 SGs x 16 rows/SG; 8 lanes/row -> 4 rows in parallel = 128 B cacheline load!
        device const uchar* W_pkts = ink5_as_cptr<uchar>(W_va);
        const ushort k_blks    = K >> 6;
        const ushort row_in_sg = lane >> 3;  // 0..3
        const ushort lane8     = lane & 7u;  // 0..7
        const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (ushort kb = 0u; kb < k_blks; ++kb) {
            device const uchar* pkt   = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_W4_G64_PKT_BYTES);
            device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
            device const half*     sc  = reinterpret_cast<device const half*>(pkt + 2048u);
            const ushort k_off = kb * 64u + lane8 * 8u;

            #pragma unroll
            for (ushort p = 0u; p < 4u; ++p) {
                const ushort lr = sgid * 16u + p * 4u + row_in_sg;
                acc[p] += dspark_w4_u32_dot_f32(w32[lr * 8u + lane8], x_sh, k_off) * float(sc[lr]);
            }
        }
        #pragma unroll
        for (ushort p = 0u; p < 4u; ++p) {
            const float sum = dspark_lane8_sum_f32(acc[p]);
            if (lane8 == 0u) {
                dst_64[sgid * 16u + p * 4u + row_in_sg] = sum;
            }
        }
    } else {
        // Row-major BF16 [N, K]
        device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(ink5_as_cptr<bfloat>(W_va));
        const ushort k_iters = K >> 7;
        const uint32_t k_vec4 = uint32_t(K >> 2);
        const uint32_t row_base = n_blk * 64u + uint32_t(sgid) * 16u;

        for (ushort r_off = 0u; r_off < 16u; r_off += 4u) {
            device const bfloat4* w0 = W4 + uint64_t(row_base + r_off + 0u) * k_vec4;
            device const bfloat4* w1 = W4 + uint64_t(row_base + r_off + 1u) * k_vec4;
            device const bfloat4* w2 = W4 + uint64_t(row_base + r_off + 2u) * k_vec4;
            device const bfloat4* w3 = W4 + uint64_t(row_base + r_off + 3u) * k_vec4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (ushort kb = 0u; kb < k_iters; ++kb) {
                const ushort kv = kb * 32u + lane;
                const ushort x_idx = kv << 2;
                const float4 xv = float4(x_sh[x_idx], x_sh[x_idx + 1u], x_sh[x_idx + 2u], x_sh[x_idx + 3u]);
                a0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
                a1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
                a2 += dot(xv, ink5_bf16x4_to_float4(w2[kv]));
                a3 += dot(xv, ink5_bf16x4_to_float4(w3[kv]));
            }
            a0 = ink5_simd_sum_f32(a0);
            a1 = ink5_simd_sum_f32(a1);
            a2 = ink5_simd_sum_f32(a2);
            a3 = ink5_simd_sum_f32(a3);
            if (lane == 0u) {
                const ushort base = sgid * 16u + r_off;
                dst_64[base + 0u] = a0;
                dst_64[base + 1u] = a1;
                dst_64[base + 2u] = a2;
                dst_64[base + 3u] = a3;
            }
        }
    }
}

// Compute 64 rows of W dotted with threadgroup bfloat x_bf[K] (for K=9216 down_proj in 18 KiB TGEM!)
inline void dspark_gemv_64row_bf16in_to_tg_f32(
    device const void*        W_va,
    uint32_t                  weight_format,
    threadgroup const bfloat* x_bf,
    threadgroup float*        dst_64,
    uint32_t                  n_blk,
    ushort                    K,
    ushort                    sgid,
    ushort                    lane)
{
    if (weight_format == INK5_FMT_W4_G64_PKT_64x64) {
        device const uchar* W_pkts = ink5_as_cptr<uchar>(W_va);
        const ushort k_blks    = K >> 6;
        const ushort row_in_sg = lane >> 3;
        const ushort lane8     = lane & 7u;
        const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (ushort kb = 0u; kb < k_blks; ++kb) {
            device const uchar* pkt   = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_W4_G64_PKT_BYTES);
            device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
            device const half*     sc  = reinterpret_cast<device const half*>(pkt + 2048u);
            const ushort k_off = kb * 64u + lane8 * 8u;

            #pragma unroll
            for (ushort p = 0u; p < 4u; ++p) {
                const ushort lr = sgid * 16u + p * 4u + row_in_sg;
                acc[p] += dspark_w4_u32_dot_bf16(w32[lr * 8u + lane8], x_bf, k_off) * float(sc[lr]);
            }
        }
        #pragma unroll
        for (ushort p = 0u; p < 4u; ++p) {
            const float sum = dspark_lane8_sum_f32(acc[p]);
            if (lane8 == 0u) {
                dst_64[sgid * 16u + p * 4u + row_in_sg] = sum;
            }
        }
    } else {
        device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(ink5_as_cptr<bfloat>(W_va));
        const ushort k_iters  = K >> 7;
        const uint32_t k_vec4 = uint32_t(K >> 2);
        const uint32_t row_base = n_blk * 64u + uint32_t(sgid) * 16u;

        for (ushort r_off = 0u; r_off < 16u; r_off += 4u) {
            device const bfloat4* w0 = W4 + uint64_t(row_base + r_off + 0u) * k_vec4;
            device const bfloat4* w1 = W4 + uint64_t(row_base + r_off + 1u) * k_vec4;
            device const bfloat4* w2 = W4 + uint64_t(row_base + r_off + 2u) * k_vec4;
            device const bfloat4* w3 = W4 + uint64_t(row_base + r_off + 3u) * k_vec4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (ushort kb = 0u; kb < k_iters; ++kb) {
                const ushort kv = kb * 32u + lane;
                const ushort x_idx = kv << 2;
                const float4 xv = float4(float(x_bf[x_idx]), float(x_bf[x_idx + 1u]),
                                         float(x_bf[x_idx + 2u]), float(x_bf[x_idx + 3u]));
                a0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
                a1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
                a2 += dot(xv, ink5_bf16x4_to_float4(w2[kv]));
                a3 += dot(xv, ink5_bf16x4_to_float4(w3[kv]));
            }
            a0 = ink5_simd_sum_f32(a0);
            a1 = ink5_simd_sum_f32(a1);
            a2 = ink5_simd_sum_f32(a2);
            a3 = ink5_simd_sum_f32(a3);
            if (lane == 0u) {
                const ushort base = sgid * 16u + r_off;
                dst_64[base + 0u] = a0;
                dst_64[base + 1u] = a1;
                dst_64[base + 2u] = a2;
                dst_64[base + 3u] = a3;
            }
        }
    }
}

// Compute 64 rows of W (BF16 or W4-g64 64x64 packets) dotted simultaneously with 4 tokens in
// threadgroup bfloat x_blk4[4][x_stride] (4x weight reuse!) over K-tile [k_start .. k_start + k_len).
// K_total, k_start, k_len must be multiples of 128; x_stride must be a multiple of 4. TG = 128 (4 SGs).
inline void dspark_gemm_4x64_bf16in_to_tg_f32(
    device const void*        W_va,
    uint32_t                  weight_format,
    threadgroup const bfloat* x_blk4,
    uint32_t                  x_stride,
    threadgroup float*        dst_4x64,
    uint32_t                  dst_stride,
    uint32_t                  n_blk,
    ushort                    K_total,
    ushort                    k_start,
    ushort                    k_len,
    bool                      accumulate,
    ushort                    sgid,
    ushort                    lane)
{
    threadgroup const bfloat4* x_bf4 = reinterpret_cast<threadgroup const bfloat4*>(x_blk4);
    const uint32_t x_stride_v4 = x_stride >> 2;

    if (weight_format == INK5_FMT_W4_G64_PKT_64x64) {
        device const uchar* W_pkts = ink5_as_cptr<uchar>(W_va);
        const ushort k_blks_total  = K_total >> 6;
        const ushort kb_start      = k_start >> 6;
        const ushort kb_count      = k_len >> 6;
        const ushort row_in_sg     = lane >> 3;  // 0..3
        const ushort lane8         = lane & 7u;  // 0..7
        const uint64_t n_pkt_base  = uint64_t(n_blk) * uint64_t(k_blks_total);

        float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        for (ushort kbi = 0u; kbi < kb_count; ++kbi) {
            const ushort kb = kb_start + kbi;
            device const uchar*    pkt = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_W4_G64_PKT_BYTES);
            device const uint32_t* w32 = reinterpret_cast<device const uint32_t*>(pkt);
            device const half*     sc  = reinterpret_cast<device const half*>(pkt + 2048u);
            const uint32_t local_v4    = uint32_t(kbi) * 16u + uint32_t(lane8) * 2u;

            float4 x0[4], x1[4];
            #pragma unroll
            for (ushort m = 0u; m < 4u; ++m) {
                const uint32_t base = uint32_t(m) * x_stride_v4 + local_v4;
                x0[m] = ink5_bf16x4_to_float4(x_bf4[base + 0u]);
                x1[m] = ink5_bf16x4_to_float4(x_bf4[base + 1u]);
            }

            #pragma unroll
            for (ushort p = 0u; p < 4u; ++p) {
                const ushort lr = sgid * 16u + p * 4u + row_in_sg;
                const uint32_t packed4 = w32[lr * 8u + lane8];
                const half2 h0 = ink5_int4_byte_to_half2(uchar( packed4        & 0xFFu));
                const half2 h1 = ink5_int4_byte_to_half2(uchar((packed4 >>  8) & 0xFFu));
                const half2 h2 = ink5_int4_byte_to_half2(uchar((packed4 >> 16) & 0xFFu));
                const half2 h3 = ink5_int4_byte_to_half2(uchar((packed4 >> 24) & 0xFFu));
                const float4 w0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
                const float4 w1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
                const float  s  = float(sc[lr]);

                acc[p] += float4(
                    dot(w0, x0[0]) + dot(w1, x1[0]),
                    dot(w0, x0[1]) + dot(w1, x1[1]),
                    dot(w0, x0[2]) + dot(w1, x1[2]),
                    dot(w0, x0[3]) + dot(w1, x1[3])) * s;
            }
        }

        #pragma unroll
        for (ushort p = 0u; p < 4u; ++p) {
            const ushort r = sgid * 16u + p * 4u + row_in_sg;
            const float s0 = dspark_lane8_sum_f32(acc[p].x);
            const float s1 = dspark_lane8_sum_f32(acc[p].y);
            const float s2 = dspark_lane8_sum_f32(acc[p].z);
            const float s3 = dspark_lane8_sum_f32(acc[p].w);
            if (lane8 == 0u) {
                if (accumulate) {
                    dst_4x64[0u * dst_stride + uint32_t(r)] += s0;
                    dst_4x64[1u * dst_stride + uint32_t(r)] += s1;
                    dst_4x64[2u * dst_stride + uint32_t(r)] += s2;
                    dst_4x64[3u * dst_stride + uint32_t(r)] += s3;
                } else {
                    dst_4x64[0u * dst_stride + uint32_t(r)] = s0;
                    dst_4x64[1u * dst_stride + uint32_t(r)] = s1;
                    dst_4x64[2u * dst_stride + uint32_t(r)] = s2;
                    dst_4x64[3u * dst_stride + uint32_t(r)] = s3;
                }
            }
        }
    } else {
        device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(ink5_as_cptr<bfloat>(W_va));
        const ushort k_iters      = k_len >> 7;
        const uint32_t k_vec4_tot = uint32_t(K_total >> 2);
        const uint32_t kv_start   = uint32_t(k_start >> 2);
        const uint32_t row_base   = n_blk * 64u + uint32_t(sgid) * 16u;

        for (ushort r_off = 0u; r_off < 16u; r_off += 4u) {
            device const bfloat4* w0 = W4 + uint64_t(row_base + r_off + 0u) * k_vec4_tot + kv_start;
            device const bfloat4* w1 = W4 + uint64_t(row_base + r_off + 1u) * k_vec4_tot + kv_start;
            device const bfloat4* w2 = W4 + uint64_t(row_base + r_off + 2u) * k_vec4_tot + kv_start;
            device const bfloat4* w3 = W4 + uint64_t(row_base + r_off + 3u) * k_vec4_tot + kv_start;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            for (ushort kb = 0u; kb < k_iters; ++kb) {
                const uint32_t kv = uint32_t(kb) * 32u + uint32_t(lane);
                const float4 wv0 = ink5_bf16x4_to_float4(w0[kv]);
                const float4 wv1 = ink5_bf16x4_to_float4(w1[kv]);
                const float4 wv2 = ink5_bf16x4_to_float4(w2[kv]);
                const float4 wv3 = ink5_bf16x4_to_float4(w3[kv]);

                const float4 xm0 = ink5_bf16x4_to_float4(x_bf4[0u * x_stride_v4 + kv]);
                const float4 xm1 = ink5_bf16x4_to_float4(x_bf4[1u * x_stride_v4 + kv]);
                const float4 xm2 = ink5_bf16x4_to_float4(x_bf4[2u * x_stride_v4 + kv]);
                const float4 xm3 = ink5_bf16x4_to_float4(x_bf4[3u * x_stride_v4 + kv]);

                a0 += float4(dot(xm0, wv0), dot(xm1, wv0), dot(xm2, wv0), dot(xm3, wv0));
                a1 += float4(dot(xm0, wv1), dot(xm1, wv1), dot(xm2, wv1), dot(xm3, wv1));
                a2 += float4(dot(xm0, wv2), dot(xm1, wv2), dot(xm2, wv2), dot(xm3, wv2));
                a3 += float4(dot(xm0, wv3), dot(xm1, wv3), dot(xm2, wv3), dot(xm3, wv3));
            }
            const ushort rbase = sgid * 16u + r_off;
            const float4 s0 = float4(ink5_simd_sum_f32(a0.x), ink5_simd_sum_f32(a0.y),
                                     ink5_simd_sum_f32(a0.z), ink5_simd_sum_f32(a0.w));
            const float4 s1 = float4(ink5_simd_sum_f32(a1.x), ink5_simd_sum_f32(a1.y),
                                     ink5_simd_sum_f32(a1.z), ink5_simd_sum_f32(a1.w));
            const float4 s2 = float4(ink5_simd_sum_f32(a2.x), ink5_simd_sum_f32(a2.y),
                                     ink5_simd_sum_f32(a2.z), ink5_simd_sum_f32(a2.w));
            const float4 s3 = float4(ink5_simd_sum_f32(a3.x), ink5_simd_sum_f32(a3.y),
                                     ink5_simd_sum_f32(a3.z), ink5_simd_sum_f32(a3.w));
            if (lane == 0u) {
                const float rows_m0[4] = {s0.x, s1.x, s2.x, s3.x};
                const float rows_m1[4] = {s0.y, s1.y, s2.y, s3.y};
                const float rows_m2[4] = {s0.z, s1.z, s2.z, s3.z};
                const float rows_m3[4] = {s0.w, s1.w, s2.w, s3.w};
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint32_t r = uint32_t(rbase + j);
                    if (accumulate) {
                        dst_4x64[0u * dst_stride + r] += rows_m0[j];
                        dst_4x64[1u * dst_stride + r] += rows_m1[j];
                        dst_4x64[2u * dst_stride + r] += rows_m2[j];
                        dst_4x64[3u * dst_stride + r] += rows_m3[j];
                    } else {
                        dst_4x64[0u * dst_stride + r] = rows_m0[j];
                        dst_4x64[1u * dst_stride + r] = rows_m1[j];
                        dst_4x64[2u * dst_stride + r] = rows_m2[j];
                        dst_4x64[3u * dst_stride + r] = rows_m3[j];
                    }
                }
            }
        }
    }
}

// =============================================================================
// 1. DSPARK TAP FUSION (`dspark_tap_fuse` / `inkling_dspark_tap_fuse`)
//    Fuses 4 target taps [5, 23, 41, 48] via row-softmax(fuse_weight [4,4]) +
//    4 dflare_norms (layers.{0,1,2}.dflare_norm + markov_head.dflare_norm),
//    and initializes draft prediction token h[2304] strictly from mask_embed.
//    Grid: (B, 1, 1)  |  TG: (256, 1, 1)
// =============================================================================

inline void dspark_tap_fuse_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device const bfloat*           target_taps,
    device void*                   draft_work,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup float*             smem_red,  // [8]
    threadgroup float*             alpha_sh)  // [16] = [4][4] softmax weights
{
    const uint32_t seq = tgid.x;
    if (seq >= params.batch_size) {
        return;
    }

    const bool split_5 = (tgs.y == 5u);
    device uchar* work = dspark_seq_work_ptr(draft_work, seq);

    if (!split_5 || tgid.y < 4u) {
        // 1. Compute row-wise FP32 softmax of fuse_weight [4, 4] rounded through BF16 (ref/inkling_ref.py:1133)
        if (tid < 4u) {
            device const bfloat* fw = ink5_as_cptr<bfloat>(gdesc.va_mtp_fuse_weight) + uint32_t(tid) * 4u;
            float v0 = float(fw[0]), v1 = float(fw[1]), v2 = float(fw[2]), v3 = float(fw[3]);
            float mx = max(max(v0, v1), max(v2, v3));
            float e0 = ink5_exp(v0 - mx);
            float e1 = ink5_exp(v1 - mx);
            float e2 = ink5_exp(v2 - mx);
            float e3 = ink5_exp(v3 - mx);
            float inv_s = 1.0f / (e0 + e1 + e2 + e3);
            alpha_sh[tid * 4u + 0u] = float(bfloat(e0 * inv_s));
            alpha_sh[tid * 4u + 1u] = float(bfloat(e1 * inv_s));
            alpha_sh[tid * 4u + 2u] = float(bfloat(e2 * inv_s));
            alpha_sh[tid * 4u + 3u] = float(bfloat(e3 * inv_s));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* ctx_feat_all = reinterpret_cast<device bfloat*>(work + kOffDSparkCtxFeat);

        // Unified [4, M, 2304] BF16 tap layout (inkling_safe.metal:1917,2072 & ScratchpadLayout):
        //   params.reserved[1] = optional tap token stride M (defaults to params.batch_size when 0)
        //   params.reserved[2] = optional base token offset inside each tap plane (defaults to 0)
        const uint64_t tap_stride = uint64_t((params.reserved[1] > 0u) ? params.reserved[1] : params.batch_size);
        const uint64_t tap_tok    = uint64_t(params.reserved[2]) + uint64_t(seq);
        device const bfloat* tap0 = target_taps + (0ull * tap_stride + tap_tok) * INK5_D_MODEL;
        device const bfloat* tap1 = target_taps + (1ull * tap_stride + tap_tok) * INK5_D_MODEL;
        device const bfloat* tap2 = target_taps + (2ull * tap_stride + tap_tok) * INK5_D_MODEL;
        device const bfloat* tap3 = target_taps + (3ull * tap_stride + tap_tok) * INK5_D_MODEL;

        // 2. Mix + RMSNorm each of the 4 DFlare streams (rows 0..2 -> layers 0..2, row 3 -> markov_head)
        const ushort r_begin = split_5 ? ushort(tgid.y) : 0u;
        const ushort r_end   = split_5 ? ushort(tgid.y + 1u) : 4u;
        for (ushort r = r_begin; r < r_end; ++r) {
            const float a0 = alpha_sh[r * 4u + 0u];
            const float a1 = alpha_sh[r * 4u + 1u];
            const float a2 = alpha_sh[r * 4u + 2u];
            const float a3 = alpha_sh[r * 4u + 3u];

            // Pass A: sum of squares over 2304 dims (256 threads x 9 elements = 2304 exact!)
            float vals[9];
            float sum_sq = 0.0f;
            #pragma unroll
            for (ushort k = 0u; k < 9u; ++k) {
                const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                const float m = a0 * float(tap0[d]) + a1 * float(tap1[d]) +
                                a2 * float(tap2[d]) + a3 * float(tap3[d]);
                vals[k] = m;
                sum_sq += m * m;
            }
            const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 8u);

            device const bfloat* norm_w = (r < 3u)
                ? ink5_as_cptr<bfloat>(gdesc.mtp_layers[r].va_dflare_norm)
                : ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_dflare_norm);
            device bfloat* dst = ctx_feat_all + uint64_t(r) * INK5_D_MODEL;

            #pragma unroll
            for (ushort k = 0u; k < 9u; ++k) {
                const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                dst[d] = bfloat(vals[k] * inv_rms * float(norm_w[d]));
            }
        }
    }

    if (!split_5 || tgid.y == 4u) {
        // 3. Initialize draft block embeddings:
        //    - Block-8 mode (params.va_blk8_base != nullptr): exact ref/inkling_ref.py:1207-1211:
        //        h_blk[0]    = bfloat(rms_norm(embed[anchor_tok], embed_norm, 1e-6))
        //        h_blk[1..7] = mask_embed
        //    - Legacy mode (params.va_blk8_base == nullptr, e.g. prefill_dspark_ctx_kv): untouched!
        device const bfloat* mask_e = ink5_as_cptr<bfloat>(gdesc.va_mtp_mask_embed);
        if (params.va_blk8_base != nullptr) {
            device uchar*  blk8  = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
            device bfloat* h_blk = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8HOff);
            device const bfloat* embed_w = ink5_as_cptr<bfloat>(gdesc.va_embed);
            device const bfloat* norm_w  = ink5_as_cptr<bfloat>(gdesc.va_embed_norm);

            if (embed_w != nullptr && norm_w != nullptr) {
                device const DSparkSeqMetaBlock* meta = dspark_meta_ptr(draft_work);
                const int32_t raw_id = (seq < 16u) ? meta->cur_tok[seq] : 0;
                const uint32_t tid_clamped = (raw_id < 0)
                    ? 0u
                    : min(uint32_t(raw_id), uint32_t(INK5_VOCAB_SIZE - 1u));
                device const bfloat* src_row = embed_w + uint64_t(tid_clamped) * uint64_t(INK5_D_MODEL);

                float vals[9];
                float sum_sq = 0.0f;
                #pragma unroll
                for (ushort k = 0u; k < 9u; ++k) {
                    const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                    const float v = float(src_row[d]);
                    vals[k] = v;
                    sum_sq += v * v;
                }
                const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 8u);
                #pragma unroll
                for (ushort k = 0u; k < 9u; ++k) {
                    const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                    h_blk[d] = bfloat(vals[k] * inv_rms * float(norm_w[d]));
                }
            } else {
                #pragma unroll
                for (ushort k = 0u; k < 9u; ++k) {
                    const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                    h_blk[d] = mask_e[d];
                }
            }

            #pragma unroll
            for (ushort k = 0u; k < 9u; ++k) {
                const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                const bfloat mv = mask_e[d];
                #pragma unroll
                for (ushort m = 1u; m < INK5_MTP_BLOCK_SIZE; ++m) {
                    h_blk[uint64_t(m) * INK5_D_MODEL + d] = mv;
                }
            }
        } else {
            device bfloat* h_dst = reinterpret_cast<device bfloat*>(work + kOffDSparkH);
            #pragma unroll
            for (ushort k = 0u; k < 9u; ++k) {
                const uint32_t d = uint32_t(tid) + uint32_t(k) * 256u;
                h_dst[d] = mask_e[d];
            }
        }
    }
}

kernel void inkling_dspark_tap_fuse(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           target_taps [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_logits; (void)_mask;
    threadgroup float smem_red[8];
    threadgroup float alpha_sh[16];
    dspark_tap_fuse_impl(gdesc, target_taps, draft_work, params, tgid, tgs, tid, sgid, lane, smem_red, alpha_sh);
}

kernel void dspark_tap_fuse(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           target_taps [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_logits; (void)_mask;
    threadgroup float smem_red[8];
    threadgroup float alpha_sh[16];
    dspark_tap_fuse_impl(gdesc, target_taps, draft_work, params, tgid, tgs, tid, sgid, lane, smem_red, alpha_sh);
}

// =============================================================================
// 2. DSPARK LAYER Q/K/V + CROSS-CONTEXT K_ctx/V_ctx + QK-NORM + RoPE (1e6)
//    Grid: (40, B, 1)  |  TG: (128, 1, 1)
//    Work split into 56 complete 128-dim head tasks:
//      [ 0..23]: Q     (q_proj -> q_norm [128] -> NeoX RoPE(theta=1e6, seq_pos))
//      [24..31]: K     (k_proj -> k_norm [128] -> NeoX RoPE(theta=1e6, seq_pos) + KV write)
//      [32..39]: V     (v_proj -> KV write)
//      [40..47]: K_ctx (k_proj_ctx -> k_norm_ctx [128] -> NeoX RoPE(theta=1e6, ctx_pos) + KV write)
//      [48..55]: V_ctx (v_proj_ctx -> KV write)
//    Supports BOTH BF16 (exact) and W4-g64 (turbo-safe)!
// =============================================================================

inline void dspark_apply_head_rmsnorm_and_rope_neox(
    threadgroup float*   head_128, // [128] FP32
    device const bfloat* norm_w,   // [128] BF16 (nullable for V)
    uint32_t             pos,
    bool                 apply_rope,
    ushort               tid,
    ushort               sgid,
    ushort               lane,
    threadgroup float*   smem_red)
{
    if (norm_w != nullptr) {
        const float v = head_128[tid];
        const float inv_rms = ink5_rmsnorm_inv_rms_tg(v * v, INK5_HEAD_DIM, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 4u);
        head_128[tid] = v * inv_rms * float(norm_w[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (apply_rope) {
        // Exact NeoX RoPE (ref/inkling_ref.py:1066-1078): pairs (j, j + 64) for j in 0..63
        // inv_freq[j] = 1.0 / (1e6 ^ (2*j / 128)) = exp(-ln(1e6) * (2*j / 128))
        if (tid < 64u) {
            const float freq_exp = -float(tid * 2u) / float(INK5_HEAD_DIM);
            const float inv_freq = metal::pow(INK5_MTP_ROPE_THETA, freq_exp);
            const float angle    = float(pos) * inv_freq;
            const float c        = metal::cos(angle);
            const float s        = metal::sin(angle);
            const float x1       = head_128[tid];
            const float x2       = head_128[tid + 64u];
            head_128[tid]        = x1 * c - x2 * s;
            head_128[tid + 64u]  = x2 * c + x1 * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

union alignas(8) Ink5DSparkQkvTg {
    float  x_f32[INK5_D_MODEL];       //  9,216 B (legacy & ctx_feat single-token path)
    bfloat x_blk4[4 * INK5_D_MODEL];  // 18,432 B (18.0 KiB, Block-8 4-token input_layernorm tile)
};

inline void dspark_qkv_ctx_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device void*                   draft_work,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DSparkQkvTg&   tg,
    threadgroup float*             head_4x128, // [4 * 128] = 2,048 B
    threadgroup float*             smem_red)   // [4]
{
    const uint32_t seq = tgid.y;
    const uint32_t layer_idx = params.layer_idx;
    if (seq >= params.batch_size || layer_idx >= INK5_MTP_N_LAYERS || tgid.x >= 56u) {
        return;
    }

    constant DSparkLayerDescriptor& layer = gdesc.mtp_layers[layer_idx];
    device const DSparkSeqMetaBlock* meta = dspark_meta_ptr(draft_work);
    const uint32_t seq_pos = (seq < 16u) ? meta->seq_pos[seq] : params.step_k;
    const uint32_t ctx_len = (seq < 16u) ? meta->ctx_len[seq] : 1u;
    const uint32_t ctx_pos = (ctx_len > 0u) ? (ctx_len - 1u) : 0u;

    device uchar* work = dspark_seq_work_ptr(draft_work, seq);
    device bfloat* k_ctx_dst = reinterpret_cast<device bfloat*>(work + kOffDSparkKCtx);
    device bfloat* v_ctx_dst = reinterpret_cast<device bfloat*>(work + kOffDSparkVCtx);
    device const bfloat* ctx_feat = reinterpret_cast<device const bfloat*>(work + kOffDSparkCtxFeat) +
                                    uint64_t(layer_idx) * INK5_D_MODEL;

    device bfloat* kv_layer_base = (params.va_kv_base != nullptr)
        ? (static_cast<device bfloat*>(params.va_kv_base) +
           uint64_t(seq) * kDSparkKvSeqElems + uint64_t(layer_idx) * kDSparkKvLayerElems)
        : nullptr;

    // --- Block-8 Parallel DFlare Path (params.va_blk8_base != nullptr, Grid {56, B, 1}) ---
    if (params.va_blk8_base != nullptr) {
        if (tgid.x >= 40u) {
            // Tasks 40..55: project ctx_feat[layer] -> va_kv_base[ctx_len - 1] (unchanged single-token path)
            for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
                tg.x_f32[d] = float(ctx_feat[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool is_k_ctx          = (tgid.x < 48u);
            const uint32_t head_id       = is_k_ctx ? (tgid.x - 40u) : (tgid.x - 48u);
            device const void* W_va      = is_k_ctx ? layer.va_k_proj_ctx : layer.va_v_proj_ctx;
            device const bfloat* norm_w  = is_k_ctx ? ink5_as_cptr<bfloat>(layer.va_k_norm_ctx) : nullptr;
            device bfloat* out_dst       = (is_k_ctx ? k_ctx_dst : v_ctx_dst) + uint64_t(head_id) * INK5_HEAD_DIM;

            dspark_gemv_64row_to_tg_f32(
                W_va, layer.weight_format, tg.x_f32, head_4x128 + 0u,
                head_id * 2u + 0u, ushort(INK5_D_MODEL), sgid, lane);
            dspark_gemv_64row_to_tg_f32(
                W_va, layer.weight_format, tg.x_f32, head_4x128 + 64u,
                head_id * 2u + 1u, ushort(INK5_D_MODEL), sgid, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dspark_apply_head_rmsnorm_and_rope_neox(
                head_4x128, norm_w, ctx_pos, is_k_ctx, tid, sgid, lane, smem_red);

            const bfloat val_bf = bfloat(head_4x128[tid]);
            out_dst[tid] = val_bf;
            if (kv_layer_base != nullptr && ctx_len > 0u) {
                const uint32_t slot_p = ctx_pos & (kDSparkKvSlots - 1u);
                const uint64_t kv_off = uint64_t(slot_p) * INK5_KV_DIM + uint64_t(head_id) * INK5_HEAD_DIM + tid;
                if (is_k_ctx) {
                    kv_layer_base[kv_off] = val_bf;
                } else {
                    kv_layer_base[kDSparkKvPlaneElems + kv_off] = val_bf;
                }
            }
            return;
        }

        // Tasks 0..39: project h_blk[0..7] in two 4-token 18 KiB TGEM tiles (4x weight reuse!)
        // + input_layernorm + QK-norm + NeoX RoPE(pos = ctx_len + m) into q_blk/k_blk/v_blk
        // (NEVER writes k_blk/v_blk into va_kv_base!)
        device uchar*        blk8  = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
        device const bfloat* h_blk = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8HOff);
        device const bfloat* in_ln = ink5_as_cptr<bfloat>(layer.va_input_layernorm);

        device const void*   W_va           = nullptr;
        uint32_t             head_id        = 0u;
        device const bfloat* norm_w         = nullptr;
        bool                 apply_rope     = false;
        device bfloat*       blk_dst        = nullptr;
        uint32_t             blk_row_stride = INK5_Q_DIM;

        if (tgid.x < 24u) {
            head_id        = tgid.x;
            W_va           = layer.va_q_proj;
            norm_w         = ink5_as_cptr<bfloat>(layer.va_q_norm);
            apply_rope     = true;
            blk_dst        = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8QOff);
            blk_row_stride = INK5_Q_DIM;
        } else if (tgid.x < 32u) {
            head_id        = tgid.x - 24u;
            W_va           = layer.va_k_proj;
            norm_w         = ink5_as_cptr<bfloat>(layer.va_k_norm);
            apply_rope     = true;
            blk_dst        = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8KOff);
            blk_row_stride = INK5_KV_DIM;
        } else {
            head_id        = tgid.x - 32u;
            W_va           = layer.va_v_proj;
            norm_w         = nullptr;
            apply_rope     = false;
            blk_dst        = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8VOff);
            blk_row_stride = INK5_KV_DIM;
        }

        for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
            const uint32_t m_base = half_blk * 4u;
            for (ushort m = 0u; m < 4u; ++m) {
                device const bfloat* hm = h_blk + uint64_t(m_base + uint32_t(m)) * INK5_D_MODEL;
                float vals[18];
                float sum_sq = 0.0f;
                #pragma unroll
                for (ushort j = 0u; j < 18u; ++j) {
                    const ushort d = tid + j * 128u;
                    const float v = float(hm[d]);
                    vals[j] = v;
                    sum_sq += v * v;
                }
                const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 4u);
                #pragma unroll
                for (ushort j = 0u; j < 18u; ++j) {
                    const ushort d = tid + j * 128u;
                    tg.x_blk4[uint32_t(m) * INK5_D_MODEL + uint32_t(d)] = bfloat(vals[j] * inv_rms * float(in_ln[d]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dspark_gemm_4x64_bf16in_to_tg_f32(
                W_va, layer.weight_format, tg.x_blk4, INK5_D_MODEL,
                head_4x128 + 0u, 128u, head_id * 2u + 0u,
                ushort(INK5_D_MODEL), 0u, ushort(INK5_D_MODEL), false, sgid, lane);
            dspark_gemm_4x64_bf16in_to_tg_f32(
                W_va, layer.weight_format, tg.x_blk4, INK5_D_MODEL,
                head_4x128 + 64u, 128u, head_id * 2u + 1u,
                ushort(INK5_D_MODEL), 0u, ushort(INK5_D_MODEL), false, sgid, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (ushort m = 0u; m < 4u; ++m) {
                const uint32_t tok_m = m_base + uint32_t(m);
                threadgroup float* h_ptr = head_4x128 + uint32_t(m) * 128u;
                dspark_apply_head_rmsnorm_and_rope_neox(
                    h_ptr, norm_w, ctx_len + tok_m, apply_rope, tid, sgid, lane, smem_red);
                blk_dst[uint64_t(tok_m) * blk_row_stride + uint64_t(head_id) * INK5_HEAD_DIM + tid] = bfloat(h_ptr[tid]);
            }
            if (half_blk == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Fast Path: ctx-only KV prefill (params.reserved[0] == 1u, Grid {16, B, 1} or {56, B, 1})
    // Projects ONLY tasks 40..55 (K_ctx/V_ctx) at ctx_pos -> 0 dummy Q/K/V loads, 0 writes to seq_pos,
    // and 0 dead cross-layer WAW writes to k_ctx_dst/v_ctx_dst!
    if (params.reserved[0] == 1u) {
        const uint32_t task = (tgs.x <= 16u) ? (40u + tgid.x) : tgid.x;
        if (task < 40u || task >= 56u) {
            return;
        }
        for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
            tg.x_f32[d] = float(ctx_feat[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_k_ctx         = (task < 48u);
        const uint32_t head_id      = is_k_ctx ? (task - 40u) : (task - 48u);
        device const void* W_va     = is_k_ctx ? layer.va_k_proj_ctx : layer.va_v_proj_ctx;
        device const bfloat* norm_w = is_k_ctx ? ink5_as_cptr<bfloat>(layer.va_k_norm_ctx) : nullptr;

        dspark_gemv_64row_to_tg_f32(
            W_va, layer.weight_format, tg.x_f32, head_4x128 + 0u,
            head_id * 2u + 0u, ushort(INK5_D_MODEL), sgid, lane);
        dspark_gemv_64row_to_tg_f32(
            W_va, layer.weight_format, tg.x_f32, head_4x128 + 64u,
            head_id * 2u + 1u, ushort(INK5_D_MODEL), sgid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dspark_apply_head_rmsnorm_and_rope_neox(
            head_4x128, norm_w, ctx_pos, is_k_ctx, tid, sgid, lane, smem_red);

        const bfloat val_bf = bfloat(head_4x128[tid]);
        if (kv_layer_base != nullptr && (params.step_k == 0u) && (ctx_len > 0u) && (ctx_pos != seq_pos)) {
            const uint32_t slot_p = ctx_pos & (kDSparkKvSlots - 1u);
            const uint64_t kv_off = uint64_t(slot_p) * INK5_KV_DIM + uint64_t(head_id) * INK5_HEAD_DIM + tid;
            if (is_k_ctx) {
                kv_layer_base[kv_off] = val_bf;
            } else {
                kv_layer_base[kDSparkKvPlaneElems + kv_off] = val_bf;
            }
        }
        return;
    }

    // --- Legacy Single-Token Path (params.va_blk8_base == nullptr, e.g. prefill_dspark_ctx_kv) ---
    threadgroup float* x_sh     = tg.x_f32;
    threadgroup float* head_128 = head_4x128;
    device bfloat* h_buf = reinterpret_cast<device bfloat*>(work + kOffDSparkH);

    // When launched with {56, B, 1}, TGs 40..55 only execute K_ctx/V_ctx -> skip h_buf + input_layernorm (-2 barriers)!
    // (TG 0 still resets h_buf[d] = vb on layer_idx == 0 && step_k > 0.)
    const bool ctx_only_tg = (tgid.x >= 40u) && (tgs.x >= 56u);
    if (!ctx_only_tg) {
        // On step_k > 0 at layer 0, reset draft prediction token h strictly from gdesc.va_mtp_mask_embed
        // before projecting Q/K/V (keeping meta->cur_tok[seq] exclusively for markov_w1[cur_tok]!).
        if (layer_idx == 0u && params.step_k > 0u) {
            device const bfloat* src_h = ink5_as_cptr<bfloat>(gdesc.va_mtp_mask_embed);
            for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
                const bfloat vb = src_h[d];
                x_sh[d] = float(vb);
                if (tgid.x == 0u) {
                    h_buf[d] = vb;
                }
            }
        } else {
            for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
                x_sh[d] = float(h_buf[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute input_layernorm(h) in-place inside x_sh[2304]
        {
            float sum_sq = 0.0f;
            for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
                float v = x_sh[d];
                sum_sq += v * v;
            }
            const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 4u);
            device const bfloat* in_ln = ink5_as_cptr<bfloat>(layer.va_input_layernorm);
            for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
                x_sh[d] = x_sh[d] * inv_rms * float(in_ln[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* q_dst = reinterpret_cast<device bfloat*>(work + kOffDSparkQ);
    device bfloat* k_dst = reinterpret_cast<device bfloat*>(work + kOffDSparkK);
    device bfloat* v_dst = reinterpret_cast<device bfloat*>(work + kOffDSparkV);

    bool x_has_ctx = false;

    // 56 head tasks: 0..23 Q, 24..31 K, 32..39 V, 40..47 K_ctx, 48..55 V_ctx
    for (uint32_t task = tgid.x; task < 56u; task += tgs.x) {
        const bool is_ctx = (task >= 40u);
        if (is_ctx && !x_has_ctx) {
            for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
                x_sh[d] = float(ctx_feat[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            x_has_ctx = true;
        }

        device const void* W_va = nullptr;
        uint32_t head_id = 0u;
        device const bfloat* norm_w = nullptr;
        bool apply_rope = false;
        uint32_t rope_pos = seq_pos;
        device bfloat* out_dst = nullptr;
        bool write_k_cache = false;
        bool write_v_cache = false;
        uint32_t cache_pos = seq_pos;

        if (task < 24u) {
            head_id    = task;
            W_va       = layer.va_q_proj;
            norm_w     = ink5_as_cptr<bfloat>(layer.va_q_norm);
            apply_rope = true;
            rope_pos   = seq_pos;
            out_dst    = q_dst + uint64_t(head_id) * INK5_HEAD_DIM;
        } else if (task < 32u) {
            head_id       = task - 24u;
            W_va          = layer.va_k_proj;
            norm_w        = ink5_as_cptr<bfloat>(layer.va_k_norm);
            apply_rope    = true;
            rope_pos      = seq_pos;
            out_dst       = k_dst + uint64_t(head_id) * INK5_HEAD_DIM;
            write_k_cache = true;
            cache_pos     = seq_pos;
        } else if (task < 40u) {
            head_id       = task - 32u;
            W_va          = layer.va_v_proj;
            norm_w        = nullptr;
            apply_rope    = false;
            out_dst       = v_dst + uint64_t(head_id) * INK5_HEAD_DIM;
            write_v_cache = true;
            cache_pos     = seq_pos;
        } else if (task < 48u) {
            head_id       = task - 40u;
            W_va          = layer.va_k_proj_ctx;
            norm_w        = ink5_as_cptr<bfloat>(layer.va_k_norm_ctx);
            apply_rope    = true;
            rope_pos      = ctx_pos;
            out_dst       = k_ctx_dst + uint64_t(head_id) * INK5_HEAD_DIM;
            write_k_cache = (params.step_k == 0u) && (ctx_len > 0u) && (ctx_pos != seq_pos);
            cache_pos     = ctx_pos;
        } else {
            head_id       = task - 48u;
            W_va          = layer.va_v_proj_ctx;
            norm_w        = nullptr;
            apply_rope    = false;
            out_dst       = v_ctx_dst + uint64_t(head_id) * INK5_HEAD_DIM;
            write_v_cache = (params.step_k == 0u) && (ctx_len > 0u) && (ctx_pos != seq_pos);
            cache_pos     = ctx_pos;
        }

        // Compute 128-dim head = 2 x 64-row blocks
        dspark_gemv_64row_to_tg_f32(
            W_va, layer.weight_format, x_sh, head_128 + 0u,
            head_id * 2u + 0u, ushort(INK5_D_MODEL), sgid, lane);
        dspark_gemv_64row_to_tg_f32(
            W_va, layer.weight_format, x_sh, head_128 + 64u,
            head_id * 2u + 1u, ushort(INK5_D_MODEL), sgid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dspark_apply_head_rmsnorm_and_rope_neox(
            head_128, norm_w, rope_pos, apply_rope, tid, sgid, lane, smem_red);

        const bfloat val_bf = bfloat(head_128[tid]);
        out_dst[tid] = val_bf;

        if (kv_layer_base != nullptr) {
            const uint32_t slot_p = cache_pos & (kDSparkKvSlots - 1u);
            if (write_k_cache) {
                kv_layer_base[uint64_t(slot_p) * INK5_KV_DIM + uint64_t(head_id) * INK5_HEAD_DIM + tid] = val_bf;
            }
            if (write_v_cache) {
                kv_layer_base[kDSparkKvPlaneElems + uint64_t(slot_p) * INK5_KV_DIM + uint64_t(head_id) * INK5_HEAD_DIM + tid] = val_bf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void inkling_dspark_qkv_ctx(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           _taps       [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_logits; (void)_mask;
    threadgroup Ink5DSparkQkvTg tg;              // 18,432 B
    threadgroup float           head_4x128[512]; //  2,048 B -> Total 20,496 B <= 32 KiB
    threadgroup float           smem_red[4];
    dspark_qkv_ctx_impl(gdesc, draft_work, params, tgid, tgs, tid, sgid, lane, tg, head_4x128, smem_red);
}

kernel void dspark_layer_qkv_ctx(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           _taps       [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_logits; (void)_mask;
    threadgroup Ink5DSparkQkvTg tg;
    threadgroup float           head_4x128[512];
    threadgroup float           smem_red[4];
    dspark_qkv_ctx_impl(gdesc, draft_work, params, tgid, tgs, tid, sgid, lane, tg, head_4x128, smem_red);
}

// =============================================================================
// 3. DSPARK 3:1 GQA ATTENTION (SWA=1024 on Layers [0,2], Global on Layer 1)
//    Grid: (192, B, 1) Block-8 or (24, B, 1) Legacy  |  TG: (128, 1, 1) (4 warps)
//    1-Barrier 4-Warp KV-Striped bfloat4 Online FP32 Softmax -> attn_out[3072]
// =============================================================================

struct alignas(16) Ink5DSparkAttnTg {
    float4 o_part[4u * 32u]; // 2,048 B (4 warps x 32 lanes x float4 = 128 head_dim)
    float  m_part[4u];       //    16 B
    float  l_part[4u];       //    16 B -> Total 2,080 B
};
static_assert(sizeof(Ink5DSparkAttnTg) == 2080u, "Ink5DSparkAttnTg must be exact 2,080 B");

inline void dspark_attn_merge_store(
    float                          m_sg,
    float                          l_sg,
    float4                         o_sg,
    ushort                         sgid,
    ushort                         lane,
    ushort                         d0,
    device bfloat*                 o_ptr,
    threadgroup Ink5DSparkAttnTg&  tg)
{
    tg.o_part[uint32_t(sgid) * 32u + uint32_t(lane)] = o_sg;
    if (lane == 0u) {
        tg.m_part[sgid] = m_sg;
        tg.l_part[sgid] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const float m0 = tg.m_part[0u];
        const float m1 = tg.m_part[1u];
        const float m2 = tg.m_part[2u];
        const float m3 = tg.m_part[3u];
        const float m_all = max(max(m0, m1), max(m2, m3));
        float4 out_f4 = float4(0.0f);
        if (m_all > -INFINITY) {
            const float w0 = (m0 > -INFINITY) ? ink5_exp(m0 - m_all) : 0.0f;
            const float w1 = (m1 > -INFINITY) ? ink5_exp(m1 - m_all) : 0.0f;
            const float w2 = (m2 > -INFINITY) ? ink5_exp(m2 - m_all) : 0.0f;
            const float w3 = (m3 > -INFINITY) ? ink5_exp(m3 - m_all) : 0.0f;
            const float l_all = (w0 * tg.l_part[0u] + w1 * tg.l_part[1u])
                              + (w2 * tg.l_part[2u] + w3 * tg.l_part[3u]);
            if (l_all > 0.0f) {
                const float4 o_all = (w0 * tg.o_part[0u * 32u + uint32_t(lane)]
                                    + w1 * tg.o_part[1u * 32u + uint32_t(lane)])
                                   + (w2 * tg.o_part[2u * 32u + uint32_t(lane)]
                                    + w3 * tg.o_part[3u * 32u + uint32_t(lane)]);
                out_f4 = o_all / l_all;
            }
        }
        *reinterpret_cast<device bfloat4*>(o_ptr + d0) = bfloat4(
            bfloat(out_f4.x), bfloat(out_f4.y), bfloat(out_f4.z), bfloat(out_f4.w));
    }
}

inline void dspark_attn_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device void*                   draft_work,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DSparkAttnTg&  tg)
{
    const uint32_t seq       = tgid.y;
    const uint32_t layer_idx = params.layer_idx;
    if (seq >= params.batch_size || layer_idx >= INK5_MTP_N_LAYERS) {
        return;
    }

    constant DSparkLayerDescriptor& layer = gdesc.mtp_layers[layer_idx];
    device const DSparkSeqMetaBlock* meta = dspark_meta_ptr(draft_work);
    const uint32_t seq_pos = (seq < 16u) ? meta->seq_pos[seq] : params.step_k;
    const uint32_t ctx_len = (seq < 16u) ? meta->ctx_len[seq] : 1u;
    const uint32_t ctx_pos = (ctx_len > 0u) ? (ctx_len - 1u) : 0u;
    device uchar* work     = dspark_seq_work_ptr(draft_work, seq);
    const float scale      = 0.08838834764831845f; // 1 / sqrt(128)
    const ushort d0        = lane * 4u;

    // --- Block-8 Parallel Bidirectional Attention Path (Grid {192, B, 1} = 8 * 24 TGs) ---
    if (params.va_blk8_base != nullptr) {
        const uint32_t m      = tgid.x / INK5_N_HEADS;
        const uint32_t q_head = tgid.x % INK5_N_HEADS;
        if (m >= INK5_MTP_BLOCK_SIZE) {
            return;
        }
        const uint32_t kv_head = q_head / INK5_GQA_GROUP_SIZE; // 3:1 GQA
        device uchar* blk8 = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
        device const bfloat* q_ptr = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8QOff) +
                                     uint64_t(m) * INK5_Q_DIM + uint64_t(q_head) * INK5_HEAD_DIM;
        device bfloat*       o_ptr = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8AttnOutOff) +
                                     uint64_t(m) * INK5_Q_DIM + uint64_t(q_head) * INK5_HEAD_DIM;
        device const bfloat* k_blk = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8KOff);
        device const bfloat* v_blk = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8VOff);

        const float4 qv = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(q_ptr + d0));
        float  m_sg = -INFINITY;
        float  l_sg = 0.0f;
        float4 o_sg = float4(0.0f);

        // 1. Attend over target context KV: p in [kv_start .. ctx_len) — 4-warp KV-striped, 0 barriers!
        if (params.va_kv_base != nullptr && ctx_len > 0u) {
            device const bfloat* kv_layer_base = static_cast<device const bfloat*>(params.va_kv_base) +
                                                 uint64_t(seq) * kDSparkKvSeqElems +
                                                 uint64_t(layer_idx) * kDSparkKvLayerElems;
            const uint32_t win      = (layer.is_local_swa != 0u) ? INK5_SWA_WINDOW : kDSparkKvSlots;
            const uint32_t kv_start = (ctx_len > win) ? (ctx_len - win) : 0u;

            for (uint32_t p = kv_start + uint32_t(sgid); p < ctx_len; p += 4u) {
                const uint32_t slot_p = p & (kDSparkKvSlots - 1u);
                const uint64_t off    = uint64_t(slot_p) * INK5_KV_DIM + uint64_t(kv_head) * INK5_HEAD_DIM + uint64_t(d0);
                const float4   kv     = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(kv_layer_base + off));
                const float    k_sq   = ink5_simd_sum_f32(dot(kv, kv));
                if (k_sq == 0.0f) {
                    continue; // Skip unpopulated zero KV slots so they never dilute softmax!
                }
                const float  score   = ink5_simd_sum_f32(dot(qv, kv)) * scale;
                const float4 vv      = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(kv_layer_base + kDSparkKvPlaneElems + off));
                const float  new_max = max(m_sg, score);
                const float  alpha   = (m_sg == -INFINITY) ? 0.0f : ink5_exp(m_sg - new_max);
                const float  beta    = ink5_exp(score - new_max);
                l_sg = l_sg * alpha + beta;
                o_sg = o_sg * alpha + beta * vv;
                m_sg = new_max;
            }
        } else if (sgid == 0u) {
            // Fallback when va_kv_base == nullptr or ctx_len == 0: include work K_ctx/V_ctx if populated
            device const bfloat* k_ctx = reinterpret_cast<device const bfloat*>(work + kOffDSparkKCtx) +
                                         uint64_t(kv_head) * INK5_HEAD_DIM;
            device const bfloat* v_ctx = reinterpret_cast<device const bfloat*>(work + kOffDSparkVCtx) +
                                         uint64_t(kv_head) * INK5_HEAD_DIM;
            const float4 kv    = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(k_ctx + d0));
            const float  kc_sq = ink5_simd_sum_f32(dot(kv, kv));
            if (kc_sq > 0.0f) {
                const float4 vv    = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(v_ctx + d0));
                const float  score = ink5_simd_sum_f32(dot(qv, kv)) * scale;
                m_sg = score;
                l_sg = 1.0f;
                o_sg = vv;
            }
        }

        // 2. Attend bidirectionally over all 8 transient block_kv slots b_m in 0..7 (4-warp striped, 0 barriers!)
        static_assert(INK5_MTP_BLOCK_SIZE == 8u, "DSpark Block-8 striped attention expects INK5_MTP_BLOCK_SIZE == 8");
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t bm   = uint32_t(sgid) + pass * 4u;
            const uint64_t boff = uint64_t(bm) * INK5_KV_DIM + uint64_t(kv_head) * INK5_HEAD_DIM + uint64_t(d0);
            const float4   kv   = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(k_blk + boff));
            const float4   vv   = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(v_blk + boff));
            const float    score   = ink5_simd_sum_f32(dot(qv, kv)) * scale;
            const float    new_max = max(m_sg, score);
            const float    alpha   = (m_sg == -INFINITY) ? 0.0f : ink5_exp(m_sg - new_max);
            const float    beta    = ink5_exp(score - new_max);
            l_sg = l_sg * alpha + beta;
            o_sg = o_sg * alpha + beta * vv;
            m_sg = new_max;
        }

        dspark_attn_merge_store(m_sg, l_sg, o_sg, sgid, lane, d0, o_ptr, tg);
        return;
    }

    // --- Legacy Single-Token Path (params.va_blk8_base == nullptr) ---
    const uint32_t q_head = tgid.x;
    if (q_head >= INK5_N_HEADS) {
        return;
    }
    const uint32_t kv_head = q_head / INK5_GQA_GROUP_SIZE; // 3:1 GQA

    device const bfloat* q_ptr = reinterpret_cast<device const bfloat*>(work + kOffDSparkQ) + uint64_t(q_head) * INK5_HEAD_DIM;
    device bfloat*       o_ptr = reinterpret_cast<device bfloat*>(work + kOffDSparkAttnOut) + uint64_t(q_head) * INK5_HEAD_DIM;

    const float4 qv = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(q_ptr + d0));
    float  m_sg = -INFINITY;
    float  l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    if (params.va_kv_base != nullptr) {
        device const bfloat* kv_layer_base = static_cast<device const bfloat*>(params.va_kv_base) +
                                             uint64_t(seq) * kDSparkKvSeqElems +
                                             uint64_t(layer_idx) * kDSparkKvLayerElems;
        const uint32_t total_kv = seq_pos + 1u;
        // SWA window = 1024 on layers [0, 2]; ring-capped at kDSparkKvSlots for layer 1
        const uint32_t win      = (layer.is_local_swa != 0u) ? INK5_SWA_WINDOW : kDSparkKvSlots;
        const uint32_t kv_start = (total_kv > win) ? (total_kv - win) : 0u;

        // Include draft_work (K_ctx, V_ctx) directly whenever K_ctx/V_ctx was not written to kv_layer_base
        // (ctx_len == 0 at step 0 => ctx_len <= step_k on all steps, OR ctx_pos == seq_pos) so fused
        // target context is NEVER dropped!
        if ((ctx_len <= params.step_k || ctx_pos == seq_pos) && sgid == 0u) {
            device const bfloat* k_ctx = reinterpret_cast<device const bfloat*>(work + kOffDSparkKCtx) + uint64_t(kv_head) * INK5_HEAD_DIM;
            device const bfloat* v_ctx = reinterpret_cast<device const bfloat*>(work + kOffDSparkVCtx) + uint64_t(kv_head) * INK5_HEAD_DIM;
            const float4 kv    = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(k_ctx + d0));
            const float  kc_sq = ink5_simd_sum_f32(dot(kv, kv));
            if (kc_sq > 0.0f) {
                const float4 vv    = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(v_ctx + d0));
                const float  score = ink5_simd_sum_f32(dot(qv, kv)) * scale;
                m_sg = score;
                l_sg = 1.0f;
                o_sg = vv;
            }
        }

        for (uint32_t p = kv_start + uint32_t(sgid); p < total_kv; p += 4u) {
            const uint32_t slot_p = p & (kDSparkKvSlots - 1u);
            const uint64_t off    = uint64_t(slot_p) * INK5_KV_DIM + uint64_t(kv_head) * INK5_HEAD_DIM + uint64_t(d0);
            const float4   kv     = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(kv_layer_base + off));
            const float    k_sq   = ink5_simd_sum_f32(dot(kv, kv));
            if (k_sq == 0.0f) {
                continue; // Skip unpopulated zero KV slots so they never dilute softmax!
            }
            const float  score   = ink5_simd_sum_f32(dot(qv, kv)) * scale;
            const float4 vv      = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(kv_layer_base + kDSparkKvPlaneElems + off));
            const float  new_max = max(m_sg, score);
            const float  alpha   = (m_sg == -INFINITY) ? 0.0f : ink5_exp(m_sg - new_max);
            const float  beta    = ink5_exp(score - new_max);
            l_sg = l_sg * alpha + beta;
            o_sg = o_sg * alpha + beta * vv;
            m_sg = new_max;
        }
    } else {
        // Fallback when va_kv_base == nullptr: attend over [ctx_kv, cur_kv] in draft_work (0 barriers!)
        if (sgid == 0u) {
            device const bfloat* k0 = reinterpret_cast<device const bfloat*>(work + kOffDSparkKCtx) + uint64_t(kv_head) * INK5_HEAD_DIM;
            device const bfloat* v0 = reinterpret_cast<device const bfloat*>(work + kOffDSparkVCtx) + uint64_t(kv_head) * INK5_HEAD_DIM;
            const float4 kv = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(k0 + d0));
            const float4 vv = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(v0 + d0));
            m_sg = ink5_simd_sum_f32(dot(qv, kv)) * scale;
            l_sg = 1.0f;
            o_sg = vv;
        } else if (sgid == 1u) {
            device const bfloat* k1 = reinterpret_cast<device const bfloat*>(work + kOffDSparkK) + uint64_t(kv_head) * INK5_HEAD_DIM;
            device const bfloat* v1 = reinterpret_cast<device const bfloat*>(work + kOffDSparkV) + uint64_t(kv_head) * INK5_HEAD_DIM;
            const float4 kv = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(k1 + d0));
            const float4 vv = ink5_bf16x4_to_float4(*reinterpret_cast<device const bfloat4*>(v1 + d0));
            m_sg = ink5_simd_sum_f32(dot(qv, kv)) * scale;
            l_sg = 1.0f;
            o_sg = vv;
        }
    }

    dspark_attn_merge_store(m_sg, l_sg, o_sg, sgid, lane, d0, o_ptr, tg);
}

kernel void inkling_dspark_attn(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           _taps       [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_logits; (void)_mask; (void)tid;
    threadgroup Ink5DSparkAttnTg tg;
    dspark_attn_impl(gdesc, draft_work, params, tgid, sgid, lane, tg);
}

kernel void dspark_attn(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           _taps       [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_logits; (void)_mask; (void)tid;
    threadgroup Ink5DSparkAttnTg tg;
    dspark_attn_impl(gdesc, draft_work, params, tgid, sgid, lane, tg);
}

// =============================================================================
// 4. DSPARK O_PROJ + DENSE SwiGLU MLP (`inkling_dspark_mlp` / `dspark_mlp`)
//    3 barrier-separated subphases encoded via params.reserved[0] (dspark_loop.cpp:743):
//      subphase == 0: o_proj(attn_out [3072]) + residual h -> h [2304]
//      subphase == 1: post_attention_layernorm(h) -> silu(gate_proj) * up_proj -> mlp_h [9216]
//      subphase == 2: down_proj(mlp_h [9216]) + residual h -> h [2304]
//    Supports BOTH BF16 (exact) and W4-g64 (turbo-safe)!
//    Grid: (40, B, 1)  |  TG: (128, 1, 1)  |  TGEM <= 18.5 KiB
// =============================================================================

union alignas(8) Ink5DSparkMlpTg {
    float  x_f32[INK5_Q_DIM];       // 12,288 B (12.0 KiB, holds K=3072 or K=2304 legacy)
    bfloat h_bf16[INK5_MTP_D_FF];   // 18,432 B (18.0 KiB, holds K=9216 legacy down_proj input)
    bfloat x_blk4[4 * INK5_Q_DIM];  // 24,576 B (24.0 KiB, Block-8 4-token x 3072 BF16 tile!)
};

inline void dspark_mlp_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device void*                   draft_work,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup Ink5DSparkMlpTg&   tg,
    threadgroup float*             out_g,    // [4 * 64] = 1,024 B
    threadgroup float*             out_u,    // [4 * 64] = 1,024 B
    threadgroup float*             smem_red) // [4]
{
    const uint32_t layer_idx = params.layer_idx;
    if (layer_idx >= INK5_MTP_N_LAYERS) {
        return;
    }

    constant DSparkLayerDescriptor& layer = gdesc.mtp_layers[layer_idx];
    const uint32_t subphase = params.reserved[0];

    // --- Block-8 Parallel 4-Token MLP Path (params.va_blk8_base != nullptr, tgid.y = seq*2 + half_blk) ---
    if (params.va_blk8_base != nullptr) {
        const uint32_t seq      = tgid.y >> 1;
        const uint32_t half_blk = tgid.y & 1u;
        const uint32_t m_base   = half_blk * 4u;
        if (seq >= params.batch_size) {
            return;
        }

        device uchar*        blk8         = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
        device bfloat*       h_blk        = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8HOff);
        device const bfloat* attn_out_blk = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8AttnOutOff);
        device bfloat*       mlp_h_blk    = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8MlpHOff);

        if (subphase == 0u) {
            // Subphase 0: o_proj [2304, 3072] + residual add into h_blk (Grid {36, 2*B, 1})
            if (tgid.x >= 36u) {
                return;
            }
            for (ushort m = 0u; m < 4u; ++m) {
                device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
                    attn_out_blk + uint64_t(m_base + uint32_t(m)) * INK5_Q_DIM);
                threadgroup bfloat4*  dst4 = reinterpret_cast<threadgroup bfloat4*>(
                    tg.x_blk4 + uint32_t(m) * INK5_Q_DIM);
                for (ushort i = tid; i < (INK5_Q_DIM >> 2); i += 128u) {
                    dst4[i] = src4[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ushort r_local = tid & 63u;
            const ushort m0      = tid >> 6; // 0 or 1
            for (uint32_t n_blk = tgid.x; n_blk < 36u; n_blk += tgs.x) {
                dspark_gemm_4x64_bf16in_to_tg_f32(
                    layer.va_o_proj, layer.weight_format, tg.x_blk4, INK5_Q_DIM,
                    out_g, 64u, n_blk, ushort(INK5_Q_DIM), 0u, ushort(INK5_Q_DIM), false, sgid, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint32_t r = n_blk * 64u + uint32_t(r_local);
                #pragma unroll
                for (ushort pass = 0u; pass < 2u; ++pass) {
                    const ushort m = m0 + pass * 2u;
                    device bfloat* hm = h_blk + uint64_t(m_base + uint32_t(m)) * INK5_D_MODEL;
                    hm[r] = bfloat(float(hm[r]) + out_g[uint32_t(m) * 64u + uint32_t(r_local)]);
                }
                if (n_blk + tgs.x < 36u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else if (subphase == 1u) {
            // Subphase 1: post_attention_layernorm(h_blk) -> silu(gate_proj) * up_proj -> mlp_h_blk (Grid {72, 2*B, 1})
            const uint32_t N_BLKS = INK5_MTP_D_FF / 64u; // 144 blocks
            if (tgid.x >= N_BLKS) {
                return;
            }
            device const bfloat* post_ln = ink5_as_cptr<bfloat>(layer.va_post_attn_layernorm);
            for (ushort m = 0u; m < 4u; ++m) {
                device const bfloat* hm = h_blk + uint64_t(m_base + uint32_t(m)) * INK5_D_MODEL;
                float vals[18];
                float sum_sq = 0.0f;
                #pragma unroll
                for (ushort j = 0u; j < 18u; ++j) {
                    const ushort d = tid + j * 128u;
                    const float v = float(hm[d]);
                    vals[j] = v;
                    sum_sq += v * v;
                }
                const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 4u);
                #pragma unroll
                for (ushort j = 0u; j < 18u; ++j) {
                    const ushort d = tid + j * 128u;
                    tg.x_blk4[uint32_t(m) * INK5_D_MODEL + uint32_t(d)] = bfloat(vals[j] * inv_rms * float(post_ln[d]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ushort r_local = tid & 63u;
            const ushort m0      = tid >> 6;
            for (uint32_t n_blk = tgid.x; n_blk < N_BLKS; n_blk += tgs.x) {
                dspark_gemm_4x64_bf16in_to_tg_f32(
                    layer.va_gate_proj, layer.weight_format, tg.x_blk4, INK5_D_MODEL,
                    out_g, 64u, n_blk, ushort(INK5_D_MODEL), 0u, ushort(INK5_D_MODEL), false, sgid, lane);
                dspark_gemm_4x64_bf16in_to_tg_f32(
                    layer.va_up_proj, layer.weight_format, tg.x_blk4, INK5_D_MODEL,
                    out_u, 64u, n_blk, ushort(INK5_D_MODEL), 0u, ushort(INK5_D_MODEL), false, sgid, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint32_t r = n_blk * 64u + uint32_t(r_local);
                #pragma unroll
                for (ushort pass = 0u; pass < 2u; ++pass) {
                    const ushort m = m0 + pass * 2u;
                    const uint32_t idx = uint32_t(m) * 64u + uint32_t(r_local);
                    mlp_h_blk[uint64_t(m_base + uint32_t(m)) * INK5_MTP_D_FF + r] =
                        bfloat(ink5_silu(out_g[idx]) * out_u[idx]);
                }
                if (n_blk + tgs.x < N_BLKS) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            // Subphase 2: down_proj [2304, 9216] via 3 K-tiles of 3072 + residual add into h_blk (Grid {36, 2*B, 1})
            if (tgid.x >= 36u) {
                return;
            }
            const ushort r_local = tid & 63u;
            const ushort m0      = tid >> 6;
            for (uint32_t n_blk = tgid.x; n_blk < 36u; n_blk += tgs.x) {
                for (ushort kt = 0u; kt < 3u; ++kt) {
                    const ushort k_start = kt * ushort(INK5_Q_DIM); // 0, 3072, 6144
                    for (ushort m = 0u; m < 4u; ++m) {
                        device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(
                            mlp_h_blk + uint64_t(m_base + uint32_t(m)) * INK5_MTP_D_FF + uint32_t(k_start));
                        threadgroup bfloat4*  dst4 = reinterpret_cast<threadgroup bfloat4*>(
                            tg.x_blk4 + uint32_t(m) * INK5_Q_DIM);
                        for (ushort i = tid; i < (INK5_Q_DIM >> 2); i += 128u) {
                            dst4[i] = src4[i];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    dspark_gemm_4x64_bf16in_to_tg_f32(
                        layer.va_down_proj, layer.weight_format, tg.x_blk4, INK5_Q_DIM,
                        out_g, 64u, n_blk, ushort(INK5_MTP_D_FF), k_start, ushort(INK5_Q_DIM),
                        kt > 0u, sgid, lane);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const uint32_t r = n_blk * 64u + uint32_t(r_local);
                #pragma unroll
                for (ushort pass = 0u; pass < 2u; ++pass) {
                    const ushort m = m0 + pass * 2u;
                    device bfloat* hm = h_blk + uint64_t(m_base + uint32_t(m)) * INK5_D_MODEL;
                    hm[r] = bfloat(float(hm[r]) + out_g[uint32_t(m) * 64u + uint32_t(r_local)]);
                }
                if (n_blk + tgs.x < 36u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        return;
    }

    // --- Legacy Single-Token MLP Path (params.va_blk8_base == nullptr) ---
    const uint32_t seq = tgid.y;
    if (seq >= params.batch_size) {
        return;
    }
    device uchar* work   = dspark_seq_work_ptr(draft_work, seq);
    device bfloat* h_buf = reinterpret_cast<device bfloat*>(work + kOffDSparkH);

    if (subphase == 0u) {
        // Subphase 0: o_proj [2304, 3072] + residual add into h
        if (tgid.x >= 36u) {
            return;
        }
        device const bfloat* attn_out = reinterpret_cast<device const bfloat*>(work + kOffDSparkAttnOut);
        for (ushort d = tid; d < INK5_Q_DIM; d += 128u) {
            tg.x_f32[d] = float(attn_out[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t n_blk = tgid.x; n_blk < 36u; n_blk += tgs.x) {
            dspark_gemv_64row_to_tg_f32(
                layer.va_o_proj, layer.weight_format, tg.x_f32, out_g,
                n_blk, ushort(INK5_Q_DIM), sgid, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                const uint32_t r = n_blk * 64u + uint32_t(tid);
                h_buf[r] = bfloat(float(h_buf[r]) + out_g[tid]);
            }
            if (n_blk + tgs.x < 36u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (subphase == 1u) {
        // Subphase 1: post_attention_layernorm(h) -> silu(gate_proj) * up_proj -> mlp_h [9216]
        // (Note: DSpark dense SwiGLU uses standard silu(gate) * up with NO softcap; ref/inkling_ref.py:1253)
        const uint32_t N_BLKS = INK5_MTP_D_FF / 64u; // 144 blocks
        if (tgid.x >= N_BLKS) {
            return;
        }
        float sum_sq = 0.0f;
        for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
            const float v = float(h_buf[d]);
            tg.x_f32[d] = v;
            sum_sq += v * v;
        }
        const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 4u);
        device const bfloat* post_ln = ink5_as_cptr<bfloat>(layer.va_post_attn_layernorm);
        for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
            tg.x_f32[d] = tg.x_f32[d] * inv_rms * float(post_ln[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* mlp_h = reinterpret_cast<device bfloat*>(work + kOffDSparkMlpH);

        for (uint32_t n_blk = tgid.x; n_blk < N_BLKS; n_blk += tgs.x) {
            dspark_gemv_64row_to_tg_f32(
                layer.va_gate_proj, layer.weight_format, tg.x_f32, out_g,
                n_blk, ushort(INK5_D_MODEL), sgid, lane);
            dspark_gemv_64row_to_tg_f32(
                layer.va_up_proj, layer.weight_format, tg.x_f32, out_u,
                n_blk, ushort(INK5_D_MODEL), sgid, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 64u) {
                const uint32_t r = n_blk * 64u + uint32_t(tid);
                mlp_h[r] = bfloat(ink5_silu(out_g[tid]) * out_u[tid]);
            }
            if (n_blk + tgs.x < N_BLKS) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Subphase 2: down_proj [2304, 9216] + residual add into h
        if (tgid.x >= 36u) {
            return;
        }
        device const bfloat4* mlp4 = reinterpret_cast<device const bfloat4*>(work + kOffDSparkMlpH);
        threadgroup bfloat4*  dst4 = reinterpret_cast<threadgroup bfloat4*>(tg.h_bf16);
        for (ushort i = tid; i < (INK5_MTP_D_FF >> 2); i += 128u) {
            dst4[i] = mlp4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t n_blk = tgid.x; n_blk < 36u; n_blk += tgs.x) {
            dspark_gemv_64row_bf16in_to_tg_f32(
                layer.va_down_proj, layer.weight_format, tg.h_bf16, out_g,
                n_blk, ushort(INK5_MTP_D_FF), sgid, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                const uint32_t r = n_blk * 64u + uint32_t(tid);
                h_buf[r] = bfloat(float(h_buf[r]) + out_g[tid]);
            }
            if (n_blk + tgs.x < 36u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void inkling_dspark_mlp(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           _taps       [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_logits; (void)_mask;
    threadgroup Ink5DSparkMlpTg tg;          // 24,576 B (24.0 KiB)
    threadgroup float           out_g[256];  //  1,024 B
    threadgroup float           out_u[256];  //  1,024 B -> Total 26,640 B (26.02 KiB <= 32 KiB)
    threadgroup float           smem_red[4];
    dspark_mlp_impl(gdesc, draft_work, params, tgid, tgs, tid, sgid, lane, tg, out_g, out_u, smem_red);
}

kernel void dspark_mlp(
    constant Ink5GlobalDescriptor& gdesc       [[buffer(0)]],
    device const bfloat*           _taps       [[buffer(1)]],
    device void*                   draft_work  [[buffer(2)]],
    device float*                  _logits     [[buffer(3)]],
    device const uint64_t*         _mask       [[buffer(4)]],
    constant DSparkLayerParams&    params      [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_logits; (void)_mask;
    threadgroup Ink5DSparkMlpTg tg;
    threadgroup float           out_g[256];
    threadgroup float           out_u[256];
    threadgroup float           smem_red[4];
    dspark_mlp_impl(gdesc, draft_work, params, tgid, tgs, tid, sgid, lane, tg, out_g, out_u, smem_red);
}

// =============================================================================
// 5. DSPARK MARKOV RNN HEAD STEP (`inkling_dspark_markov_rnn_step` / `dspark_markov_step`)
//    1. draft_h = rms_norm(h, gdesc.va_mtp_norm, 1e-6)
//    2. prev_emb[256] = markov_w1[cur_tok, 0..255] (sparse 512 B lookup)
//    3. rnn_in[5120] = [state(256), prev_emb(256), draft_h(2304), ctx_feat[3](2304)]
//    4. proj[768] = rnn_proj [768, 5120] @ rnn_in + rnn_proj_bias [768]
//    5. Official SGLang RNNHead update (verified #50, ref/inkling_ref.py:1145-1153):
//         gate = sigmoid(a), cand = tanh(b)
//         new_state = gate * state + (1.0 - gate) * cand;  latent = tanh(c)
//    6. delta_h[2304] = hidden_out [2304, 256] @ latent + hidden_out_bias [2304]
//    7. final_h[2304] = bfloat(draft_h + delta_h) -> feeds Top-32k or Full-201k head!
//    Grid: (B, 1, 1)  |  TG: (256, 1, 1)  |  TGEM: 24.0 KiB <= 32 KiB
// =============================================================================

inline void dspark_markov_step_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device void*                   draft_work,
    device const float*            draft_logits,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    uint2  tgs,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup float*             rnn_in,    // [5120] = 20.0 KiB
    threadgroup float*             latent_sh, // [256]  =  1.0 KiB
    threadgroup float*             proj_sh,   // [768]  =  3.0 KiB -> Total 24.0 KiB
    threadgroup float*             smem_red)  // [8]
{
    // Subphase 2: Deterministic 256-thread GPU argmax over previous step's draft_logits (Grid {B, 1, 1})
    // Updates BOTH meta->cur_tok[seq] (for next step's markov_w1 lookup) AND blk8.picked_toks[params.step_k]!
    if (params.reserved[0] == 2u) {
        const uint32_t seq = tgid.x;
        if (seq >= params.batch_size || draft_logits == nullptr) {
            return;
        }
        const uint32_t V_limit = (params.need_full_201k != 0u)
            ? min(gdesc.valid_vocab_limit, params.logits_stride)
            : min(uint32_t(INK5_TOP32K_VOCAB), params.logits_stride);
        device const float* row = draft_logits + uint64_t(seq) * params.logits_stride;

        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        if (params.reserved[1] == 1u) {
            // Fused Per-TG Argmax reduction over 1,563 (val, idx) pairs (7 iters vs 782 -> 112x less 1-core work, 0 ULP!)
            const uint32_t n_blks = (V_limit + 127u) >> 7;
            device const uint32_t* idx_row = reinterpret_cast<device const uint32_t*>(row + 2048u);
            for (uint32_t i = uint32_t(tid); i < n_blks; i += 256u) {
                const float    v   = row[i];
                const uint32_t idx = idx_row[i];
                if (idx < V_limit && ink5_better_val_idx(v, idx, best_v, best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
        } else if ((params.logits_stride & 3u) == 0u) {
            const uint32_t vec_limit = V_limit & ~3u;
            const uint32_t vec_cnt   = vec_limit >> 2;
            device const float4* row4 = reinterpret_cast<device const float4*>(row);
            for (uint32_t i4 = uint32_t(tid); i4 < vec_cnt; i4 += 256u) {
                const float4   v4       = row4[i4];
                const uint32_t base_idx = i4 << 2;
                const float vals[4]     = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const float    v   = vals[c];
                    const uint32_t idx = base_idx + c;
                    if (!isnan(v) && (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && idx < best_i))) {
                        best_v = v;
                        best_i = idx;
                    }
                }
            }
            for (uint32_t i = vec_limit + uint32_t(tid); i < V_limit; i += 256u) {
                const float v = row[i];
                if (!isnan(v) && (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i))) {
                    best_v = v;
                    best_i = i;
                }
            }
        } else {
            for (uint32_t i = uint32_t(tid); i < V_limit; i += 256u) {
                const float v = row[i];
                if (!isnan(v) && (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i))) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        threadgroup uint32_t* s_idx = reinterpret_cast<threadgroup uint32_t*>(latent_sh);
        const Ink5ValIdx tg_best = ink5_tg_argmax_f32(best_v, best_i, smem_red, s_idx, sgid, lane, 8u);
        if (tid == 0u) {
            const uint32_t win_idx = (tg_best.idx < V_limit) ? tg_best.idx : 0u;
            int32_t win_tok = int32_t(win_idx);
            if (params.need_full_201k == 0u) {
                device const uint32_t* remap_lut = ink5_as_cptr<uint32_t>(gdesc.va_mtp_top32k_remap_lut);
                if (remap_lut != nullptr) {
                    win_tok = int32_t(remap_lut[win_idx]);
                }
            }
            if (seq < 16u) {
                static_cast<device DSparkSeqMetaBlock*>(draft_work)->cur_tok[seq] = win_tok;
            }
            if (params.va_blk8_base != nullptr && params.step_k < INK5_MTP_BLOCK_SIZE) {
                device uchar* blk8 = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
                device int32_t* picked = reinterpret_cast<device int32_t*>(blk8 + kDSparkBlk8PickedOff);
                picked[params.step_k] = win_tok;
            }
        }
        return;
    }

    // Subphase 3: Batch RMSNorm of h_blk[1..opt_k] -> draft_h_blk[s] & tilde_h_blk[s] (ho_b folded!)
    // Grid: {opt_k, B, 1}, TG: {256, 1, 1}
    if (params.reserved[0] == 3u) {
        const uint32_t s   = tgid.x;
        const uint32_t seq = tgid.y;
        if (seq >= params.batch_size || s >= params.step_k || s >= (INK5_MTP_BLOCK_SIZE - 1u) ||
            params.va_blk8_base == nullptr) {
            return;
        }
        device uchar* blk8 = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
        device const bfloat* h_in = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8HOff) +
                                    uint64_t(s + 1u) * INK5_D_MODEL;
        device bfloat* draft_h_out = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8DraftHOff) +
                                     uint64_t(s) * INK5_D_MODEL;
        device bfloat* tilde_h_out = reinterpret_cast<device bfloat*>(blk8 + kDSparkBlk8TildeHOff) +
                                     uint64_t(s) * INK5_D_MODEL;
        device const bfloat* mtp_norm = ink5_as_cptr<bfloat>(gdesc.va_mtp_norm);
        device const bfloat* ho_b     = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_hidden_out_b);

        float vals[9];
        float sum_sq = 0.0f;
        #pragma unroll
        for (ushort k = 0u; k < 9u; ++k) {
            const ushort d = tid + k * 256u;
            const float v = float(h_in[d]);
            vals[k] = v;
            sum_sq += v * v;
        }
        const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 8u);
        #pragma unroll
        for (ushort k = 0u; k < 9u; ++k) {
            const ushort d = tid + k * 256u;
            const float dh = vals[k] * inv_rms * float(mtp_norm[d]);
            draft_h_out[d] = bfloat(dh);
            tilde_h_out[d] = bfloat(dh + float(ho_b[d]));
        }
        return;
    }

    // Subphase 4: Rank-256 Markov state update + latent_out[256] BF16 (skips 2304x256 hidden_out GEMV!)
    // Grid: {B, 1, 1}, TG: {256, 1, 1} (1 thread per rank dim, 0 barriers!)
    if (params.reserved[0] == 4u) {
        const uint32_t seq = tgid.x;
        if (seq >= params.batch_size) {
            return;
        }
        device uchar* work = dspark_seq_work_ptr(draft_work, seq);
        device const float* proj_dev = reinterpret_cast<device const float*>(work + kOffDSparkAttnOut) + INK5_D_MODEL;
        device float* latent_out     = reinterpret_cast<device float*>(work + kOffDSparkFinalH);
        device float* rnn_state_buf  = (params.va_rnn_state != nullptr)
            ? (static_cast<device float*>(params.va_rnn_state) + uint64_t(seq) * INK5_MTP_MARKOV_RANK)
            : reinterpret_cast<device float*>(work + kOffDSparkRnnState);

        const float prev_st = (params.step_k > 0u) ? rnn_state_buf[tid] : 0.0f;
        const float a = proj_dev[tid];
        const float b = proj_dev[256u + tid];
        const float c = proj_dev[512u + tid];
        const float gate = ink5_sigmoid(a);
        const float cand = ink5_tanh(b);
        rnn_state_buf[tid] = gate * prev_st + (1.0f - gate) * cand;
        latent_out[tid]    = ink5_tanh(c);
        return;
    }

    const bool is_multicore = (tgs.x == 48u || tgs.x == 36u || tgs.x == 32u);
    const uint32_t seq = is_multicore ? tgid.y : tgid.x;
    if (seq >= params.batch_size) {
        return;
    }

    device const DSparkSeqMetaBlock* meta = dspark_meta_ptr(draft_work);
    const int32_t cur_tok = (seq < 16u) ? meta->cur_tok[seq] : 0;
    device uchar* work    = dspark_seq_work_ptr(draft_work, seq);

    // Block-8 mode: Markov step k reads draft block slot k + 1 (slots 1..7, ref/inkling_ref.py:1296)!
    device const bfloat* h_in = nullptr;
    if (params.va_blk8_base != nullptr) {
        const uint32_t blk_slot = min(params.step_k + 1u, INK5_MTP_BLOCK_SIZE - 1u);
        device uchar* blk8 = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
        h_in = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8HOff) +
               uint64_t(blk_slot) * INK5_D_MODEL;
    } else {
        h_in = reinterpret_cast<device const bfloat*>(work + kOffDSparkH);
    }
    device const bfloat* ctx_feat3 = reinterpret_cast<device const bfloat*>(work + kOffDSparkCtxFeat) +
                                     3ull * INK5_D_MODEL;
    device bfloat*       final_h   = reinterpret_cast<device bfloat*>(work + kOffDSparkFinalH);
    device const bfloat* mtp_norm  = ink5_as_cptr<bfloat>(gdesc.va_mtp_norm);
    device float* rnn_state_buf    = (params.va_rnn_state != nullptr)
        ? (static_cast<device float*>(params.va_rnn_state) + uint64_t(seq) * INK5_MTP_MARKOV_RANK)
        : reinterpret_cast<device float*>(work + kOffDSparkRnnState);

    // --- Fast Multi-Core 2-Subphase Path ({48, B, 1} rnn_proj -> {36, B, 1} state + hidden_out, 0 ULP!) ---
    if (is_multicore) {
        // Dead [kOffDSparkAttnOut .. kOffDSparkFinalH) = 24,576 B free after the 3 DFlare layers!
        // draft_h_dev [2304] FP32 (9,216 B) + proj_dev [768] FP32 (3,072 B) = 12,288 B <= 24,576 B.
        device float* draft_h_dev = reinterpret_cast<device float*>(work + kOffDSparkAttnOut);
        device float* proj_dev    = draft_h_dev + INK5_D_MODEL;

        if (params.reserved[0] == 0u) {
            // Subphase 0: Grid {48, B, 1}, TG {256, 1, 1} -> 48 TGs x 16 rows/TG = 768 exact!
            if (tgid.x >= 48u) {
                return;
            }
            if (params.layer_idx == 1u && params.va_blk8_base != nullptr) {
                // Factored path: read pre-normed draft_h_blk[step_k] directly (0 redundant RMSNorms!)
                device uchar* blk8 = dspark_blk8_seq_ptr(params.va_blk8_base, seq);
                const uint32_t s = min(params.step_k, INK5_MTP_BLOCK_SIZE - 2u);
                device const bfloat* dh_pre = reinterpret_cast<device const bfloat*>(blk8 + kDSparkBlk8DraftHOff) +
                                              uint64_t(s) * INK5_D_MODEL;
                #pragma unroll
                for (ushort k = 0u; k < 9u; ++k) {
                    const ushort d = tid + k * 256u;
                    rnn_in[512u + d] = float(dh_pre[d]);
                }
            } else {
                float sum_sq = 0.0f;
                #pragma unroll
                for (ushort k = 0u; k < 9u; ++k) {
                    const ushort d = tid + k * 256u;
                    const float v = float(h_in[d]);
                    rnn_in[512u + d] = v;
                    sum_sq += v * v;
                }
                const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 8u);
                #pragma unroll
                for (ushort k = 0u; k < 9u; ++k) {
                    const ushort d = tid + k * 256u;
                    const float nv = rnn_in[512u + d] * inv_rms * float(mtp_norm[d]);
                    rnn_in[512u + d] = nv;
                    if (tgid.x == 0u) {
                        draft_h_dev[d] = nv;
                    }
                }
            }

            const float prev_st = (params.step_k > 0u) ? rnn_state_buf[tid] : 0.0f;
            rnn_in[tid] = prev_st;

            if (cur_tok >= 0 && uint32_t(cur_tok) < gdesc.valid_vocab_limit) {
                device const bfloat* mw1 = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_w1) +
                                           uint64_t(cur_tok) * INK5_MTP_MARKOV_RANK;
                rnn_in[256u + tid] = float(mw1[tid]);
            } else {
                rnn_in[256u + tid] = 0.0f;
            }

            #pragma unroll
            for (ushort k = 0u; k < 9u; ++k) {
                const ushort d = tid + k * 256u;
                rnn_in[2816u + d] = float(ctx_feat3[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const bfloat4* rp_w4 = reinterpret_cast<device const bfloat4*>(
                ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_rnn_proj_w));
            device const bfloat* rp_b = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_rnn_proj_b);
            const uint32_t k_vec4 = 5120u >> 2; // 1280

            if (tgs.x == 32u) {
                // 1-Wave {32, B, 1}: 32 TGs x 24 rows/TG (3 rows/warp) = 768 exact, dual-kb load-ahead (0 ULP!)
                const uint32_t r0 = tgid.x * 24u + uint32_t(sgid) * 3u;
                const uint32_t r1 = r0 + 1u;
                const uint32_t r2 = r0 + 2u;
                device const bfloat4* w0 = rp_w4 + uint64_t(r0) * k_vec4;
                device const bfloat4* w1 = rp_w4 + uint64_t(r1) * k_vec4;
                device const bfloat4* w2 = rp_w4 + uint64_t(r2) * k_vec4;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                for (ushort kb = 0u; kb < 40u; kb += 2u) {
                    const ushort kv0 = kb * 32u + lane;
                    const ushort kv1 = kv0 + 32u;
                    const bfloat4 w0_0 = w0[kv0], w1_0 = w1[kv0], w2_0 = w2[kv0];
                    const bfloat4 w0_1 = w0[kv1], w1_1 = w1[kv1], w2_1 = w2[kv1];

                    const ushort xi0 = kv0 << 2;
                    const float4 xv0 = float4(rnn_in[xi0], rnn_in[xi0 + 1u], rnn_in[xi0 + 2u], rnn_in[xi0 + 3u]);
                    a0 += dot(xv0, ink5_bf16x4_to_float4(w0_0));
                    a1 += dot(xv0, ink5_bf16x4_to_float4(w1_0));
                    a2 += dot(xv0, ink5_bf16x4_to_float4(w2_0));

                    const ushort xi1 = kv1 << 2;
                    const float4 xv1 = float4(rnn_in[xi1], rnn_in[xi1 + 1u], rnn_in[xi1 + 2u], rnn_in[xi1 + 3u]);
                    a0 += dot(xv1, ink5_bf16x4_to_float4(w0_1));
                    a1 += dot(xv1, ink5_bf16x4_to_float4(w1_1));
                    a2 += dot(xv1, ink5_bf16x4_to_float4(w2_1));
                }
                a0 = ink5_simd_sum_f32(a0) + float(rp_b[r0]);
                a1 = ink5_simd_sum_f32(a1) + float(rp_b[r1]);
                a2 = ink5_simd_sum_f32(a2) + float(rp_b[r2]);
                if (lane == 0u) {
                    proj_dev[r0] = a0;
                    proj_dev[r1] = a1;
                    proj_dev[r2] = a2;
                }
            } else {
                const uint32_t r0 = tgid.x * 16u + uint32_t(sgid) * 2u;
                const uint32_t r1 = r0 + 1u;
                device const bfloat4* w0 = rp_w4 + uint64_t(r0) * k_vec4;
                device const bfloat4* w1 = rp_w4 + uint64_t(r1) * k_vec4;
                float a0 = 0.0f, a1 = 0.0f;
                for (ushort kb = 0u; kb < 40u; ++kb) {
                    const ushort kv = kb * 32u + lane;
                    const ushort xi = kv << 2;
                    const float4 xv = float4(rnn_in[xi], rnn_in[xi + 1u], rnn_in[xi + 2u], rnn_in[xi + 3u]);
                    a0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
                    a1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
                }
                a0 = ink5_simd_sum_f32(a0) + float(rp_b[r0]);
                a1 = ink5_simd_sum_f32(a1) + float(rp_b[r1]);
                if (lane == 0u) {
                    proj_dev[r0] = a0;
                    proj_dev[r1] = a1;
                }
            }
            return;
        } else {
            // Subphase 1: Grid {36, B, 1}, TG {256, 1, 1} -> state update (tgid.x==0) + 36 TGs x 64 rows = 2304!
            if (tgid.x >= 36u) {
                return;
            }
            const float c = proj_dev[512u + tid];
            latent_sh[tid] = ink5_tanh(c);
            if (tgid.x == 0u) {
                const float prev_st = (params.step_k > 0u) ? rnn_state_buf[tid] : 0.0f;
                const float a = proj_dev[tid];
                const float b = proj_dev[256u + tid];
                const float gate = ink5_sigmoid(a);
                const float cand = ink5_tanh(b);
                rnn_state_buf[tid] = gate * prev_st + (1.0f - gate) * cand;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 64u) {
                device const bfloat4* ho_w4 = reinterpret_cast<device const bfloat4*>(
                    ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_hidden_out_w));
                device const bfloat* ho_b = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_hidden_out_b);
                const uint32_t row = tgid.x * 64u + uint32_t(tid);
                device const bfloat4* wr = ho_w4 + uint64_t(row) * 64u;
                float acc = float(ho_b[row]);
                for (ushort j = 0u; j < 64u; ++j) {
                    const ushort lj = j << 2;
                    const float4 lv = float4(latent_sh[lj], latent_sh[lj + 1u],
                                             latent_sh[lj + 2u], latent_sh[lj + 3u]);
                    acc += dot(lv, ink5_bf16x4_to_float4(wr[j]));
                }
                final_h[row] = bfloat(draft_h_dev[row] + acc);
            }
            return;
        }
    }

    // --- Legacy Single-TG Path ({B, 1, 1}) ---
    // 1. Final DSpark RMSNorm(h) -> rnn_in[512 .. 2815] (256 threads x 9 = 2304 exact!)
    float sum_sq = 0.0f;
    #pragma unroll
    for (ushort k = 0u; k < 9u; ++k) {
        const ushort d = tid + k * 256u;
        const float v = float(h_in[d]);
        rnn_in[512u + d] = v;
        sum_sq += v * v;
    }
    const float inv_rms = ink5_rmsnorm_inv_rms_tg(sum_sq, INK5_D_MODEL, INK5_RMS_NORM_EPS, smem_red, sgid, lane, 8u);
    #pragma unroll
    for (ushort k = 0u; k < 9u; ++k) {
        const ushort d = tid + k * 256u;
        rnn_in[512u + d] = rnn_in[512u + d] * inv_rms * float(mtp_norm[d]);
    }

    // 2. Load state[0..255] -> rnn_in[0..255] & markov_w1[cur_tok] -> rnn_in[256..511]
    const float prev_st = (params.step_k > 0u) ? rnn_state_buf[tid] : 0.0f;
    rnn_in[tid] = prev_st;

    if (cur_tok >= 0 && uint32_t(cur_tok) < gdesc.valid_vocab_limit) {
        device const bfloat* mw1 = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_w1) +
                                   uint64_t(cur_tok) * INK5_MTP_MARKOV_RANK;
        rnn_in[256u + tid] = float(mw1[tid]);
    } else {
        rnn_in[256u + tid] = 0.0f;
    }

    // 3. Load ctx_feat[3] -> rnn_in[2816 .. 5119]
    #pragma unroll
    for (ushort k = 0u; k < 9u; ++k) {
        const ushort d = tid + k * 256u;
        rnn_in[2816u + d] = float(ctx_feat3[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. rnn_proj [768, 5120] @ rnn_in + rnn_proj_bias [768]
    //    8 SIMD groups x 96 rows/SG = 768 rows; K = 5120 = 40 x 128 exact!
    device const bfloat4* rp_w4 = reinterpret_cast<device const bfloat4*>(
        ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_rnn_proj_w));
    device const bfloat* rp_b = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_rnn_proj_b);
    const uint32_t k_vec4 = 5120u >> 2; // 1280

    for (ushort r_off = 0u; r_off < 96u; r_off += 2u) {
        const uint32_t r0 = uint32_t(sgid) * 96u + uint32_t(r_off);
        const uint32_t r1 = r0 + 1u;
        device const bfloat4* w0 = rp_w4 + uint64_t(r0) * k_vec4;
        device const bfloat4* w1 = rp_w4 + uint64_t(r1) * k_vec4;
        float a0 = 0.0f, a1 = 0.0f;
        for (ushort kb = 0u; kb < 40u; ++kb) {
            const ushort kv = kb * 32u + lane;
            const ushort xi = kv << 2;
            const float4 xv = float4(rnn_in[xi], rnn_in[xi + 1u], rnn_in[xi + 2u], rnn_in[xi + 3u]);
            a0 += dot(xv, ink5_bf16x4_to_float4(w0[kv]));
            a1 += dot(xv, ink5_bf16x4_to_float4(w1[kv]));
        }
        a0 = ink5_simd_sum_f32(a0) + float(rp_b[r0]);
        a1 = ink5_simd_sum_f32(a1) + float(rp_b[r1]);
        if (lane == 0u) {
            proj_sh[r0] = a0;
            proj_sh[r1] = a1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Official SGLang Rank-256 RNNHead gate update (1 thread per rank dim tid in 0..255)
    {
        const float a = proj_sh[tid];
        const float b = proj_sh[256u + tid];
        const float c = proj_sh[512u + tid];
        const float gate   = ink5_sigmoid(a);
        const float cand   = ink5_tanh(b);
        const float new_st = gate * prev_st + (1.0f - gate) * cand;
        latent_sh[tid]     = ink5_tanh(c);
        rnn_state_buf[tid] = new_st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. delta_h [2304] = hidden_out [2304, 256] @ latent [256] + hidden_out_bias [2304]
    device const bfloat4* ho_w4 = reinterpret_cast<device const bfloat4*>(
        ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_hidden_out_w));
    device const bfloat* ho_b = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_hidden_out_b);

    for (ushort k = 0u; k < 9u; ++k) {
        const uint32_t row = uint32_t(tid) + uint32_t(k) * 256u;
        device const bfloat4* wr = ho_w4 + uint64_t(row) * 64u; // 256 / 4 = 64
        float acc = float(ho_b[row]);
        for (ushort j = 0u; j < 64u; ++j) {
            const ushort lj = j << 2;
            const float4 lv = float4(latent_sh[lj], latent_sh[lj + 1u], latent_sh[lj + 2u], latent_sh[lj + 3u]);
            acc += dot(lv, ink5_bf16x4_to_float4(wr[j]));
        }
        final_h[row] = bfloat(rnn_in[512u + row] + acc);
    }
}

kernel void inkling_dspark_markov_rnn_step(
    constant Ink5GlobalDescriptor& gdesc        [[buffer(0)]],
    device const bfloat*           _taps        [[buffer(1)]],
    device void*                   draft_work   [[buffer(2)]],
    device float*                  draft_logits [[buffer(3)]],
    device const uint64_t*         _mask        [[buffer(4)]],
    constant DSparkLayerParams&    params       [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_mask;
    threadgroup float rnn_in[5120];   // 20.0 KiB
    threadgroup float latent_sh[256]; //  1.0 KiB
    threadgroup float proj_sh[768];   //  3.0 KiB -> Total 24.0 KiB <= 32 KiB
    threadgroup float smem_red[8];
    dspark_markov_step_impl(gdesc, draft_work, draft_logits, params, tgid, tgs, tid, sgid, lane, rnn_in, latent_sh, proj_sh, smem_red);
}

kernel void dspark_markov_step(
    constant Ink5GlobalDescriptor& gdesc        [[buffer(0)]],
    device const bfloat*           _taps        [[buffer(1)]],
    device void*                   draft_work   [[buffer(2)]],
    device float*                  draft_logits [[buffer(3)]],
    device const uint64_t*         _mask        [[buffer(4)]],
    constant DSparkLayerParams&    params       [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  tgs  [[threadgroups_per_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps; (void)_mask;
    threadgroup float rnn_in[5120];
    threadgroup float latent_sh[256];
    threadgroup float proj_sh[768];
    threadgroup float smem_red[8];
    dspark_markov_step_impl(gdesc, draft_work, draft_logits, params, tgid, tgs, tid, sgid, lane, rnn_in, latent_sh, proj_sh, smem_red);
}

// =============================================================================
// 6. DSPARK TOP-32K W4-g64 DRAFT HEAD (`inkling_dspark_top32k_head_w4`)
//    32,768 rows (W4-g64 64x64 packets, 40.11 MB) + 128 KB remap LUT in SLC
//    pinning 199,998..200,057 + ASCII JSON delimiters.
//    Applies final_logit_softcapping = 30.0 and hard-masks invalid (>=200,058)
//    and grammar-disallowed tokens to -INFINITY.
//    Grid: (256, B, 1)  |  TG: (128, 1, 1)  [128 rows = 2 x 64-row blocks/TG]
// =============================================================================

inline void dspark_top32k_head_w4_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device void*                   draft_work,
    device float*                  draft_logits,
    device const uint64_t*         grammar_mask,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup float*             x_sh,    // [2304]
    threadgroup float*             out_64)  // [64]
{
    const uint32_t seq        = tgid.y;
    const uint32_t out_limit  = min(uint32_t(INK5_TOP32K_VOCAB), params.logits_stride);
    const uint32_t local_base = tgid.x * 128u;
    if (seq >= params.batch_size || local_base >= out_limit) {
        return;
    }

    device const DSparkSeqMetaBlock* meta = dspark_meta_ptr(draft_work);
    const bool use_mask = (seq < 16u && meta->has_grammar_mask[seq] != 0u && grammar_mask != nullptr);
    device uchar* work  = dspark_seq_work_ptr(draft_work, seq);
    device const bfloat* x_ptr = reinterpret_cast<device const bfloat*>(work + kOffDSparkFinalH);

    for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
        x_sh[d] = float(x_ptr[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint32_t* remap_lut = ink5_as_cptr<uint32_t>(gdesc.va_mtp_top32k_remap_lut);
    device float* out_row = draft_logits + uint64_t(seq) * params.logits_stride;

    for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
        const uint32_t n_blk = tgid.x * 2u + half_blk;
        const uint32_t base  = n_blk * 64u;
        if (base >= out_limit) {
            break;
        }
        dspark_gemv_64row_to_tg_f32(
            gdesc.va_mtp_top32k_head, INK5_FMT_W4_G64_PKT_64x64,
            x_sh, out_64, n_blk, ushort(INK5_D_MODEL), sgid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            const uint32_t local_id = base + uint32_t(tid);
            if (local_id < out_limit) {
                const uint32_t full_vid = (remap_lut != nullptr) ? remap_lut[local_id] : local_id;
                bool allowed = (full_vid < gdesc.valid_vocab_limit);
                if (allowed && use_mask) {
                    allowed = dspark_grammar_allows(grammar_mask, seq, full_vid);
                }
                out_row[local_id] = allowed
                    ? ink5_tanh_softcap(out_64[tid], INK5_FINAL_LOGIT_SOFTCAP)
                    : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void inkling_dspark_top32k_head_w4(
    constant Ink5GlobalDescriptor& gdesc        [[buffer(0)]],
    device const bfloat*           _taps        [[buffer(1)]],
    device void*                   draft_work   [[buffer(2)]],
    device float*                  draft_logits [[buffer(3)]],
    device const uint64_t*         grammar_mask [[buffer(4)]],
    constant DSparkLayerParams&    params       [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps;
    threadgroup float x_sh[INK5_D_MODEL];
    threadgroup float out_64[64];
    dspark_top32k_head_w4_impl(gdesc, draft_work, draft_logits, grammar_mask, params, tgid, tid, sgid, lane, x_sh, out_64);
}

kernel void dspark_head_top32k_w4(
    constant Ink5GlobalDescriptor& gdesc        [[buffer(0)]],
    device const bfloat*           _taps        [[buffer(1)]],
    device void*                   draft_work   [[buffer(2)]],
    device float*                  draft_logits [[buffer(3)]],
    device const uint64_t*         grammar_mask [[buffer(4)]],
    constant DSparkLayerParams&    params       [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps;
    threadgroup float x_sh[INK5_D_MODEL];
    threadgroup float out_64[64];
    dspark_top32k_head_w4_impl(gdesc, draft_work, draft_logits, grammar_mask, params, tgid, tid, sgid, lane, x_sh, out_64);
}

// =============================================================================
// 7. DSPARK FULL-201K BYPASS HEAD (`inkling_dspark_full201k_head`)
//    Empty-Intersection Guard bypass sharing main LLM `gdesc.va_lm_head`
//    (supports BOTH BF16 `exact` and INT8-g64 `turbo-safe`!).
//    Applies final_logit_softcapping = 30.0, hard-masks vocab_id >= 200,058
//    and grammar-disallowed tokens to -INFINITY.
//    Grid: (1571, B, 1)  |  TG: (128, 1, 1)
// =============================================================================

// Exact 9.0 KiB (3 TGs/core = 120 resident TGs = 480 warps!) TGEM union shared across all 4 modes:
//   Mode 0 (legacy/fallback):   x_f32[2304]          = 9,216 B
//   Mode 1 (batched 4-slot):    x_h4[4 * 288]        = 9,216 B (half-K 1152 x 4 slots -> 1.0x DRAM weight read!)
//   Mode 2 (Rank-256 U_256):    x_f32[0..255]        = 1,024 B (all 256 floats register-resident inside loop!)
//   Mode 3 (1-time U_256 init): x_c2[2 * 576]        = 9,216 B (full-K 2304 x 2 cols, inner col-pair pins SLC!)
union DSparkFull201kTg {
    bfloat4 x_h4[4u * (INK5_D_MODEL / 8u)]; // 4 x 288 bfloat4 = 9,216 B
    bfloat4 x_c2[2u * (INK5_D_MODEL / 4u)]; // 2 x 576 bfloat4 = 9,216 B
    bfloat  x_c2_s[2u * INK5_D_MODEL];      // 2 x 2304 bfloat = 9,216 B
    float   x_f32[INK5_D_MODEL];            // 2304 float      = 9,216 B
};
static_assert(sizeof(DSparkFull201kTg) == 9216u, "DSparkFull201kTg must be exact 9.0 KiB (3 TGs/core)");

inline void dspark_full201k_head_impl(
    constant Ink5GlobalDescriptor& gdesc,
    device void*                   draft_work,
    device float*                  draft_logits,
    device const uint64_t*         grammar_mask,
    constant DSparkLayerParams&    params,
    uint2  tgid,
    ushort tid,
    ushort sgid,
    ushort lane,
    threadgroup DSparkFull201kTg&  tg)
{
    const bool is_int8 = (gdesc.lm_head_format == INK5_FMT_INT8_G64_PKT_64x64);

    // -------------------------------------------------------------------------
    // Mode 3: 1-Time Lazy Precompute of U_256 = W_unembed @ W_hidden_out [200064, 256] BF16
    // Grid: {128 col-pairs, 1563 vocab-blks, 1}, TG: {128, 1, 1}
    // Inner tgid.x = col_pair keeps each 128-row va_lm_head slice pinned in 48 MB SLC!
    // -------------------------------------------------------------------------
    if (params.reserved[0] == 3u && params.va_aux_buf != nullptr) {
        const uint32_t col_base    = tgid.x * 2u;
        const uint32_t vocab_blk   = tgid.y;
        const uint32_t vocab_base  = vocab_blk * 128u;
        const uint32_t valid_limit = gdesc.valid_vocab_limit; // 200058
        if (col_base >= INK5_MTP_MARKOV_RANK || vocab_base >= kDSparkFactoredVocabStride ||
            gdesc.va_mtp_markov_hidden_out_w == nullptr || gdesc.va_lm_head == nullptr) {
            return;
        }

        device const bfloat* ho_w = ink5_as_cptr<bfloat>(gdesc.va_mtp_markov_hidden_out_w);
        for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
            const uint64_t off = uint64_t(d) * uint64_t(INK5_MTP_MARKOV_RANK) + uint64_t(col_base);
            tg.x_c2_s[d]                = ho_w[off + 0u];
            tg.x_c2_s[INK5_D_MODEL + d] = ho_w[off + 1u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device half* u256 = static_cast<device half*>(params.va_aux_buf);
        const uint32_t k_vec4_stride = INK5_D_MODEL >> 2; // 576

        if (!is_int8) {
            device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(
                ink5_as_cptr<bfloat>(gdesc.va_lm_head));
            const ushort k_iters   = ushort(INK5_D_MODEL >> 7); // 18
            const uint32_t sg_row0 = vocab_base + uint32_t(sgid) * 32u;

            for (ushort r_off = 0u; r_off < 32u; r_off += 2u) {
                const uint32_t r0 = sg_row0 + uint32_t(r_off);
                if (r0 >= kDSparkFactoredVocabStride) {
                    break;
                }
                if (r0 >= valid_limit) {
                    if (lane == 0u) {
                        for (uint32_t j = 0u; j < 2u; ++j) {
                            const uint32_t vid = r0 + j;
                            if (vid < kDSparkFactoredVocabStride) {
                                u256[uint64_t(vid) * INK5_MTP_MARKOV_RANK + col_base + 0u] = half(0.0h);
                                u256[uint64_t(vid) * INK5_MTP_MARKOV_RANK + col_base + 1u] = half(0.0h);
                            }
                        }
                    }
                    continue;
                }

                const uint32_t r1 = min(r0 + 1u, valid_limit - 1u);
                device const bfloat4* w0 = W4 + uint64_t(r0) * k_vec4_stride;
                device const bfloat4* w1 = W4 + uint64_t(r1) * k_vec4_stride;

                float a00 = 0.0f, a01 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f;
                for (ushort kb = 0u; kb < k_iters; ++kb) {
                    const ushort kv = kb * 32u + lane;
                    const float4 x0  = ink5_bf16x4_to_float4(tg.x_c2[kv]);
                    const float4 x1  = ink5_bf16x4_to_float4(tg.x_c2[k_vec4_stride + kv]);
                    const float4 wv0 = ink5_bf16x4_to_float4(w0[kv]);
                    const float4 wv1 = ink5_bf16x4_to_float4(w1[kv]);
                    a00 += dot(x0, wv0);
                    a01 += dot(x1, wv0);
                    a10 += dot(x0, wv1);
                    a11 += dot(x1, wv1);
                }
                const float s00 = ink5_simd_sum_f32(a00);
                const float s01 = ink5_simd_sum_f32(a01);
                const float s10 = ink5_simd_sum_f32(a10);
                const float s11 = ink5_simd_sum_f32(a11);
                if (lane == 0u) {
                    u256[uint64_t(r0) * INK5_MTP_MARKOV_RANK + col_base + 0u] = half(clamp(s00, -65504.0f, 65504.0f));
                    u256[uint64_t(r0) * INK5_MTP_MARKOV_RANK + col_base + 1u] = half(clamp(s01, -65504.0f, 65504.0f));
                    if (r0 + 1u < kDSparkFactoredVocabStride) {
                        const bool ok1 = (r0 + 1u < valid_limit);
                        u256[uint64_t(r0 + 1u) * INK5_MTP_MARKOV_RANK + col_base + 0u] = ok1 ? half(clamp(s10, -65504.0f, 65504.0f)) : half(0.0h);
                        u256[uint64_t(r0 + 1u) * INK5_MTP_MARKOV_RANK + col_base + 1u] = ok1 ? half(clamp(s11, -65504.0f, 65504.0f)) : half(0.0h);
                    }
                }
            }
            return;
        }

        // INT8-g64 64x64 packet path for U_256 precompute
        const ushort k_blks = ushort(INK5_D_MODEL >> 6); // 36
        const ushort sub    = lane >> 4;
        const ushort lane16 = lane & 15u;
        device const uchar* W_pkts = ink5_as_cptr<uchar>(gdesc.va_lm_head);

        for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
            const uint32_t n_blk = vocab_blk * 2u + half_blk;
            const uint32_t base  = n_blk * 64u;
            if (base >= kDSparkFactoredVocabStride) {
                break;
            }
            if (base >= valid_limit) {
                if (tid < 64u && (base + uint32_t(tid) < kDSparkFactoredVocabStride)) {
                    const uint32_t vid = base + uint32_t(tid);
                    u256[uint64_t(vid) * INK5_MTP_MARKOV_RANK + col_base + 0u] = half(0.0h);
                    u256[uint64_t(vid) * INK5_MTP_MARKOV_RANK + col_base + 1u] = half(0.0h);
                }
                continue;
            }

            float acc0[8] = {0,0,0,0,0,0,0,0};
            float acc1[8] = {0,0,0,0,0,0,0,0};
            const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
            for (ushort kb = 0u; kb < k_blks; ++kb) {
                device const uchar* pkt  = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
                device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
                device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);
                const ushort xv4 = kb * 16u + lane16;
                const float4 x0  = ink5_bf16x4_to_float4(tg.x_c2[xv4]);
                const float4 x1  = ink5_bf16x4_to_float4(tg.x_c2[k_vec4_stride + xv4]);
                #pragma unroll
                for (ushort j = 0u; j < 8u; ++j) {
                    const ushort lr = sgid * 16u + j * 2u + sub;
                    const char4 w4  = w_c4[lr * 16u + lane16];
                    const float4 wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w));
                    const float s   = float(sc[lr]);
                    acc0[j] += dot(x0, wf) * s;
                    acc1[j] += dot(x1, wf) * s;
                }
            }
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                const float s0 = dspark_lane16_sum_f32(acc0[j]);
                const float s1 = dspark_lane16_sum_f32(acc1[j]);
                if (lane16 == 0u) {
                    const uint32_t vid = base + uint32_t(sgid * 16u + j * 2u + sub);
                    if (vid < kDSparkFactoredVocabStride) {
                        const bool ok = (vid < valid_limit);
                        u256[uint64_t(vid) * INK5_MTP_MARKOV_RANK + col_base + 0u] = ok ? half(clamp(s0, -65504.0f, 65504.0f)) : half(0.0h);
                        u256[uint64_t(vid) * INK5_MTP_MARKOV_RANK + col_base + 1u] = ok ? half(clamp(s1, -65504.0f, 65504.0f)) : half(0.0h);
                    }
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Mode 1: Batched 4-Slot Raw Base Logits (`va_lm_head` streamed ONCE across opt_k <= 4!)
    // Grid: {1563, ceil(opt_k / 4), 1}, TG: {128, 1, 1}, Exact 9.0 KiB half-K staging (3 TGs/core!)
    // Writes raw un-softcapped base_logits[s * 200064 + vid] for vid < valid_limit.
    // -------------------------------------------------------------------------
    if (params.reserved[0] == 1u && params.va_aux_buf != nullptr) {
        const uint32_t vocab_base  = tgid.x * 128u;
        const uint32_t slot_base   = tgid.y * 4u;
        const uint32_t opt_k       = params.step_k;
        const uint32_t valid_limit = gdesc.valid_vocab_limit; // 200058
        if (slot_base >= opt_k || vocab_base >= valid_limit ||
            params.va_blk8_base == nullptr || gdesc.va_lm_head == nullptr) {
            return;
        }
        const uint32_t slot_cnt = min(4u, opt_k - slot_base);
        device uchar* blk8 = dspark_blk8_seq_ptr(params.va_blk8_base, 0u);
        device const bfloat4* tilde_base4 = reinterpret_cast<device const bfloat4*>(blk8 + kDSparkBlk8TildeHOff);
        device float* base_out = static_cast<device float*>(params.va_aux_buf);
        const uint32_t k_vec4_stride = INK5_D_MODEL >> 2; // 576
        const uint32_t half_vec4     = INK5_D_MODEL >> 3; // 288

        for (uint32_t k_half = 0u; k_half < 2u; ++k_half) {
            const uint32_t kv_off = k_half * half_vec4;
            for (uint32_t m = 0u; m < slot_cnt; ++m) {
                device const bfloat4* src4 = tilde_base4 + uint64_t(slot_base + m) * k_vec4_stride + kv_off;
                threadgroup bfloat4*  dst4 = tg.x_h4 + m * half_vec4;
                for (ushort i = tid; i < ushort(half_vec4); i += 128u) {
                    dst4[i] = src4[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!is_int8) {
                device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(
                    ink5_as_cptr<bfloat>(gdesc.va_lm_head));
                const uint32_t sg_row0 = vocab_base + uint32_t(sgid) * 32u;
                for (ushort r_off = 0u; r_off < 32u; r_off += 2u) {
                    const uint32_t r0 = sg_row0 + uint32_t(r_off);
                    if (r0 >= valid_limit) {
                        break;
                    }
                    const uint32_t r1 = min(r0 + 1u, valid_limit - 1u);
                    device const bfloat4* w0 = W4 + uint64_t(r0) * k_vec4_stride + kv_off;
                    device const bfloat4* w1 = W4 + uint64_t(r1) * k_vec4_stride + kv_off;

                    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
                    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
                    for (ushort kb = 0u; kb < 9u; ++kb) {
                        const ushort kv = kb * 32u + lane;
                        const float4 wv0 = ink5_bf16x4_to_float4(w0[kv]);
                        const float4 wv1 = ink5_bf16x4_to_float4(w1[kv]);

                        const float4 x0 = ink5_bf16x4_to_float4(tg.x_h4[0u * half_vec4 + kv]);
                        a0_0 += dot(x0, wv0);
                        a1_0 += dot(x0, wv1);
                        if (slot_cnt > 1u) {
                            const float4 x1 = ink5_bf16x4_to_float4(tg.x_h4[1u * half_vec4 + kv]);
                            a0_1 += dot(x1, wv0);
                            a1_1 += dot(x1, wv1);
                        }
                        if (slot_cnt > 2u) {
                            const float4 x2 = ink5_bf16x4_to_float4(tg.x_h4[2u * half_vec4 + kv]);
                            a0_2 += dot(x2, wv0);
                            a1_2 += dot(x2, wv1);
                        }
                        if (slot_cnt > 3u) {
                            const float4 x3 = ink5_bf16x4_to_float4(tg.x_h4[3u * half_vec4 + kv]);
                            a0_3 += dot(x3, wv0);
                            a1_3 += dot(x3, wv1);
                        }
                    }
                    const float s0[4] = {
                        ink5_simd_sum_f32(a0_0),
                        (slot_cnt > 1u) ? ink5_simd_sum_f32(a0_1) : 0.0f,
                        (slot_cnt > 2u) ? ink5_simd_sum_f32(a0_2) : 0.0f,
                        (slot_cnt > 3u) ? ink5_simd_sum_f32(a0_3) : 0.0f
                    };
                    const float s1[4] = {
                        ink5_simd_sum_f32(a1_0),
                        (slot_cnt > 1u) ? ink5_simd_sum_f32(a1_1) : 0.0f,
                        (slot_cnt > 2u) ? ink5_simd_sum_f32(a1_2) : 0.0f,
                        (slot_cnt > 3u) ? ink5_simd_sum_f32(a1_3) : 0.0f
                    };
                    if (lane == 0u) {
                        for (uint32_t m = 0u; m < slot_cnt; ++m) {
                            const uint64_t row_off = uint64_t(slot_base + m) * kDSparkFactoredVocabStride;
                            if (k_half == 0u) {
                                base_out[row_off + r0] = s0[m];
                                if (r0 + 1u < valid_limit) {
                                    base_out[row_off + r0 + 1u] = s1[m];
                                }
                            } else {
                                base_out[row_off + r0] += s0[m];
                                if (r0 + 1u < valid_limit) {
                                    base_out[row_off + r0 + 1u] += s1[m];
                                }
                            }
                        }
                    }
                }
            } else {
                const ushort k_blks   = ushort(INK5_D_MODEL >> 6); // 36
                const ushort kb_start = ushort(k_half * 18u);
                const ushort sub      = lane >> 4;
                const ushort lane16   = lane & 15u;
                device const uchar* W_pkts = ink5_as_cptr<uchar>(gdesc.va_lm_head);

                for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
                    const uint32_t n_blk = tgid.x * 2u + half_blk;
                    const uint32_t base  = n_blk * 64u;
                    if (base >= valid_limit) {
                        break;
                    }
                    const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
                    for (ushort grp4 = 0u; grp4 < 2u; ++grp4) {
                        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                        for (ushort kb_loc = 0u; kb_loc < 18u; ++kb_loc) {
                            const ushort kb = kb_start + kb_loc;
                            device const uchar* pkt  = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
                            device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
                            device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);

                            const ushort xv4 = kb_loc * 16u + lane16;
                            const float4 x0 = ink5_bf16x4_to_float4(tg.x_h4[0u * half_vec4 + xv4]);
                            const float4 x1 = (slot_cnt > 1u) ? ink5_bf16x4_to_float4(tg.x_h4[1u * half_vec4 + xv4]) : float4(0.0f);
                            const float4 x2 = (slot_cnt > 2u) ? ink5_bf16x4_to_float4(tg.x_h4[2u * half_vec4 + xv4]) : float4(0.0f);
                            const float4 x3 = (slot_cnt > 3u) ? ink5_bf16x4_to_float4(tg.x_h4[3u * half_vec4 + xv4]) : float4(0.0f);

                            #pragma unroll
                            for (ushort j = 0u; j < 4u; ++j) {
                                const ushort lr = sgid * 16u + (grp4 * 4u + j) * 2u + sub;
                                const char4 w4  = w_c4[lr * 16u + lane16];
                                const float4 wf = float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w));
                                const float s   = float(sc[lr]);
                                a0[j] += dot(x0, wf) * s;
                                if (slot_cnt > 1u) a1[j] += dot(x1, wf) * s;
                                if (slot_cnt > 2u) a2[j] += dot(x2, wf) * s;
                                if (slot_cnt > 3u) a3[j] += dot(x3, wf) * s;
                            }
                        }

                        #pragma unroll
                        for (ushort j = 0u; j < 4u; ++j) {
                            const float sv[4] = {
                                dspark_lane16_sum_f32(a0[j]),
                                (slot_cnt > 1u) ? dspark_lane16_sum_f32(a1[j]) : 0.0f,
                                (slot_cnt > 2u) ? dspark_lane16_sum_f32(a2[j]) : 0.0f,
                                (slot_cnt > 3u) ? dspark_lane16_sum_f32(a3[j]) : 0.0f
                            };
                            if (lane16 == 0u) {
                                const uint32_t vid = base + uint32_t(sgid * 16u + (grp4 * 4u + j) * 2u + sub);
                                if (vid < valid_limit) {
                                    for (uint32_t m = 0u; m < slot_cnt; ++m) {
                                        const uint64_t off = uint64_t(slot_base + m) * kDSparkFactoredVocabStride + uint64_t(vid);
                                        if (k_half == 0u) {
                                            base_out[off] = sv[m];
                                        } else {
                                            base_out[off] += sv[m];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (k_half == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Mode 2: Rank-256 Factored Markov Head (U_256 @ latent[256] + base_logits -> softcap!)
    // Grid: {1563, 1, 1}, TG: {128, 1, 1}, 3 TGs/core (120 resident TGs = 480 warps!)
    // K = 256 = 2 * 128 (9x smaller than 2304; all 256 latent floats register-resident!)
    // -------------------------------------------------------------------------
    if (params.reserved[0] == 2u && params.va_aux_buf != nullptr) {
        const uint32_t seq         = tgid.y;
        const uint32_t padded_rows = gdesc.lm_head_padded_rows; // 201088
        const uint32_t out_limit   = min(padded_rows, params.logits_stride);
        const uint32_t valid_limit = gdesc.valid_vocab_limit;   // 200058
        const uint32_t vocab_base  = tgid.x * 128u;
        if (seq >= params.batch_size || vocab_base >= out_limit || params.va_blk8_base == nullptr) {
            return;
        }

        device float* out_row = draft_logits + uint64_t(seq) * params.logits_stride;
        const bool fused_argmax = (params.reserved[1] == 1u);
        if (vocab_base >= valid_limit) {
            if (fused_argmax) {
                if (tid == 0u) {
                    out_row[tgid.x] = -INFINITY;
                    reinterpret_cast<device uint32_t*>(out_row + 2048u)[tgid.x] = 0xFFFFFFFFu;
                }
            } else {
                const uint32_t vid = vocab_base + uint32_t(tid);
                if (vid < out_limit) {
                    out_row[vid] = -INFINITY;
                }
            }
            return;
        }

        device uchar* work = dspark_seq_work_ptr(draft_work, seq);
        device const float* proj_dev = reinterpret_cast<device const float*>(work + kOffDSparkAttnOut) + INK5_D_MODEL;
        // Compute FP32 latent directly from SLC-resident proj_dev[512..767] (eliminates Subphase 4 dispatch + barrier!)
        tg.x_f32[tid]        = ink5_tanh(proj_dev[512u + tid]);
        tg.x_f32[128u + tid] = ink5_tanh(proj_dev[640u + tid]);
        if (tgid.x == 0u) {
            device float* rnn_state_buf = (params.va_rnn_state != nullptr)
                ? (static_cast<device float*>(params.va_rnn_state) + uint64_t(seq) * INK5_MTP_MARKOV_RANK)
                : reinterpret_cast<device float*>(work + kOffDSparkRnnState);
            for (ushort d = tid; d < ushort(INK5_MTP_MARKOV_RANK); d += 128u) {
                const float prev_st = (params.step_k > 0u) ? rnn_state_buf[d] : 0.0f;
                const float gate    = ink5_sigmoid(proj_dev[d]);
                const float cand    = ink5_tanh(proj_dev[256u + d]);
                rnn_state_buf[d]    = gate * prev_st + (1.0f - gate) * cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ushort x0_idx = lane << 2;
        const ushort x1_idx = (32u + lane) << 2;
        const float4 lx0 = float4(tg.x_f32[x0_idx], tg.x_f32[x0_idx + 1u], tg.x_f32[x0_idx + 2u], tg.x_f32[x0_idx + 3u]);
        const float4 lx1 = float4(tg.x_f32[x1_idx], tg.x_f32[x1_idx + 1u], tg.x_f32[x1_idx + 2u], tg.x_f32[x1_idx + 3u]);

        device const half4* U4       = reinterpret_cast<device const half4*>(params.va_blk8_base);
        device const float* base_row = static_cast<device const float*>(params.va_aux_buf);
        const uint32_t sg_row0 = vocab_base + uint32_t(sgid) * 32u;

        float    sg_v = -INFINITY;
        uint32_t sg_i = 0xFFFFFFFFu;

        for (ushort r_off = 0u; r_off < 32u; r_off += 4u) {
            const uint32_t r0 = sg_row0 + uint32_t(r_off);
            if (r0 >= out_limit) {
                break;
            }
            if (r0 >= valid_limit) {
                if (fused_argmax) {
                    break;
                }
                if (lane == 0u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (r0 + j < out_limit) {
                            out_row[r0 + j] = -INFINITY;
                        }
                    }
                }
                continue;
            }

            const uint32_t r1 = min(r0 + 1u, valid_limit - 1u);
            const uint32_t r2 = min(r0 + 2u, valid_limit - 1u);
            const uint32_t r3 = min(r0 + 3u, valid_limit - 1u);

            device const half4* u0 = U4 + uint64_t(r0) * 64u;
            device const half4* u1 = U4 + uint64_t(r1) * 64u;
            device const half4* u2 = U4 + uint64_t(r2) * 64u;
            device const half4* u3 = U4 + uint64_t(r3) * 64u;

            const float acc0 = dot(lx0, float4(u0[lane])) + dot(lx1, float4(u0[32u + lane]));
            const float acc1 = dot(lx0, float4(u1[lane])) + dot(lx1, float4(u1[32u + lane]));
            const float acc2 = dot(lx0, float4(u2[lane])) + dot(lx1, float4(u2[32u + lane]));
            const float acc3 = dot(lx0, float4(u3[lane])) + dot(lx1, float4(u3[32u + lane]));

            const float s0 = ink5_simd_sum_f32(acc0);
            const float s1 = ink5_simd_sum_f32(acc1);
            const float s2 = ink5_simd_sum_f32(acc2);
            const float s3 = ink5_simd_sum_f32(acc3);

            if (fused_argmax) {
                if (lane < 4u) {
                    const uint32_t vid = r0 + uint32_t(lane);
                    if (vid < valid_limit && vid < out_limit) {
                        const float my_s = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : s3));
                        const float z = ink5_tanh_softcap(base_row[vid] + my_s, INK5_FINAL_LOGIT_SOFTCAP);
                        if (ink5_better_val_idx(z, vid, sg_v, sg_i)) {
                            sg_v = z;
                            sg_i = vid;
                        }
                    }
                }
            } else if (lane == 0u) {
                if (r0 + 4u <= valid_limit && r0 + 4u <= out_limit && ((params.logits_stride & 3u) == 0u)) {
                    const float4 b4 = *reinterpret_cast<device const float4*>(base_row + r0);
                    *reinterpret_cast<device float4*>(out_row + r0) = float4(
                        ink5_tanh_softcap(b4.x + s0, INK5_FINAL_LOGIT_SOFTCAP),
                        ink5_tanh_softcap(b4.y + s1, INK5_FINAL_LOGIT_SOFTCAP),
                        ink5_tanh_softcap(b4.z + s2, INK5_FINAL_LOGIT_SOFTCAP),
                        ink5_tanh_softcap(b4.w + s3, INK5_FINAL_LOGIT_SOFTCAP));
                } else {
                    const float vals[4] = {s0, s1, s2, s3};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t vid = r0 + j;
                        if (vid < out_limit) {
                            out_row[vid] = (vid < valid_limit)
                                ? ink5_tanh_softcap(base_row[vid] + vals[j], INK5_FINAL_LOGIT_SOFTCAP)
                                : -INFINITY;
                        }
                    }
                }
            }
        }

        if (fused_argmax) {
            for (ushort delta = 2u; delta >= 1u; delta >>= 1u) {
                const float    ov = simd_shuffle_xor(sg_v, delta);
                const uint32_t oi = simd_shuffle_xor(sg_i, delta);
                if (ink5_better_val_idx(ov, oi, sg_v, sg_i)) {
                    sg_v = ov;
                    sg_i = oi;
                }
            }
            if (lane == 0u) {
                tg.x_f32[256u + uint32_t(sgid)] = sg_v;
                reinterpret_cast<threadgroup uint32_t*>(tg.x_f32 + 260u)[sgid] = sg_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float    best_v = -INFINITY;
                uint32_t best_i = 0xFFFFFFFFu;
                threadgroup const uint32_t* s_idx = reinterpret_cast<threadgroup const uint32_t*>(tg.x_f32 + 260u);
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float    cv = tg.x_f32[256u + s];
                    const uint32_t ci = s_idx[s];
                    if (ink5_better_val_idx(cv, ci, best_v, best_i)) {
                        best_v = cv;
                        best_i = ci;
                    }
                }
                out_row[tgid.x] = best_v;
                reinterpret_cast<device uint32_t*>(out_row + 2048u)[tgid.x] = best_i;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Mode 0 (Default / Legacy Fallback when va_aux_buf == nullptr):
    // Standard single-vector Full-201k head (grammar / stochastic / B > 1 / opt_k == 1)
    // -------------------------------------------------------------------------
    threadgroup float* x_sh    = tg.x_f32;
    const uint32_t seq         = tgid.y;
    const uint32_t padded_rows = gdesc.lm_head_padded_rows; // 201088
    const uint32_t out_limit   = min(padded_rows, params.logits_stride);
    const uint32_t valid_limit = gdesc.valid_vocab_limit;   // 200058
    const uint32_t vocab_base  = tgid.x * 128u;
    if (seq >= params.batch_size || vocab_base >= out_limit) {
        return;
    }

    device float* out_row = draft_logits + uint64_t(seq) * params.logits_stride;

    // Fast skip for pure padding TGs (>= 200,058 -> -INFINITY)
    if (vocab_base >= valid_limit) {
        const uint32_t vid = vocab_base + uint32_t(tid);
        if (vid < out_limit) {
            out_row[vid] = -INFINITY;
        }
        return;
    }

    device const DSparkSeqMetaBlock* meta = dspark_meta_ptr(draft_work);
    const bool use_mask = (seq < 16u && meta->has_grammar_mask[seq] != 0u && grammar_mask != nullptr);
    device uchar* work  = dspark_seq_work_ptr(draft_work, seq);
    device const bfloat* x_ptr = reinterpret_cast<device const bfloat*>(work + kOffDSparkFinalH);

    for (ushort d = tid; d < INK5_D_MODEL; d += 128u) {
        x_sh[d] = float(x_ptr[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct 32-row/SG unrolled BF16 path (0 inner barriers, exact 9.0 KiB TGEM!)
    if (!is_int8) {
        device const bfloat4* W4 = reinterpret_cast<device const bfloat4*>(
            ink5_as_cptr<bfloat>(gdesc.va_lm_head));
        const ushort k_iters = ushort(INK5_D_MODEL >> 7); // 18
        const uint32_t k_vec4_stride = INK5_D_MODEL >> 2; // 576
        const uint32_t sg_row0 = vocab_base + uint32_t(sgid) * 32u;

        for (ushort r_off = 0u; r_off < 32u; r_off += 4u) {
            const uint32_t r0 = sg_row0 + uint32_t(r_off);
            if (r0 >= out_limit) {
                break;
            }
            if (r0 >= valid_limit) {
                if (lane == 0u) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (r0 + j < out_limit) {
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

            const float s0 = ink5_simd_sum_f32(acc0);
            const float s1 = ink5_simd_sum_f32(acc1);
            const float s2 = ink5_simd_sum_f32(acc2);
            const float s3 = ink5_simd_sum_f32(acc3);

            if (lane == 0u) {
                const float vals[4] = {s0, s1, s2, s3};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t vid = r0 + j;
                    if (vid < out_limit) {
                        bool allowed = (vid < valid_limit);
                        if (allowed && use_mask) {
                            allowed = dspark_grammar_allows(grammar_mask, seq, vid);
                        }
                        out_row[vid] = allowed
                            ? ink5_tanh_softcap(vals[j], INK5_FINAL_LOGIT_SOFTCAP)
                            : -INFINITY;
                    }
                }
            }
        }
        return;
    }

    // Direct INT8-g64 64x64 packet path (0 inner barriers, hoisted shuffles)
    const ushort k_blks = ushort(INK5_D_MODEL >> 6); // 36
    const ushort sub    = lane >> 4;
    const ushort lane16 = lane & 15u;
    device const uchar* W_pkts = ink5_as_cptr<uchar>(gdesc.va_lm_head);

    for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
        const uint32_t n_blk = tgid.x * 2u + half_blk;
        const uint32_t base  = n_blk * 64u;
        if (base >= out_limit) {
            break;
        }
        if (base >= valid_limit) {
            if (tid < 64u && (base + uint32_t(tid) < out_limit)) {
                out_row[base + uint32_t(tid)] = -INFINITY;
            }
            continue;
        }

        float acc[8] = {0,0,0,0,0,0,0,0};
        const uint64_t n_pkt_base = uint64_t(n_blk) * uint64_t(k_blks);
        for (ushort kb = 0u; kb < k_blks; ++kb) {
            device const uchar* pkt  = W_pkts + (n_pkt_base + uint64_t(kb)) * uint64_t(INK5_INT8_G64_PKT_BYTES);
            device const char4* w_c4 = reinterpret_cast<device const char4*>(pkt);
            device const half*  sc   = reinterpret_cast<device const half*>(pkt + 4096u);
            const ushort xi = kb * 64u + lane16 * 4u;
            const float4 xv = float4(x_sh[xi], x_sh[xi + 1u], x_sh[xi + 2u], x_sh[xi + 3u]);
            #pragma unroll
            for (ushort j = 0u; j < 8u; ++j) {
                const ushort lr = sgid * 16u + j * 2u + sub;
                const char4 w4 = w_c4[lr * 16u + lane16];
                float p = dot(xv, float4(float(w4.x), float(w4.y), float(w4.z), float(w4.w)));
                acc[j] += p * float(sc[lr]);
            }
        }
        #pragma unroll
        for (ushort j = 0u; j < 8u; ++j) {
            const float s = dspark_lane16_sum_f32(acc[j]);
            if (lane16 == 0u) {
                const uint32_t vid = base + uint32_t(sgid * 16u + j * 2u + sub);
                if (vid < out_limit) {
                    bool allowed = (vid < valid_limit);
                    if (allowed && use_mask) {
                        allowed = dspark_grammar_allows(grammar_mask, seq, vid);
                    }
                    out_row[vid] = allowed
                        ? ink5_tanh_softcap(s, INK5_FINAL_LOGIT_SOFTCAP)
                        : -INFINITY;
                }
            }
        }
    }
}

kernel void inkling_dspark_full201k_head(
    constant Ink5GlobalDescriptor& gdesc        [[buffer(0)]],
    device const bfloat*           _taps        [[buffer(1)]],
    device void*                   draft_work   [[buffer(2)]],
    device float*                  draft_logits [[buffer(3)]],
    device const uint64_t*         grammar_mask [[buffer(4)]],
    constant DSparkLayerParams&    params       [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps;
    threadgroup DSparkFull201kTg tg; // Exact 9.0 KiB (3 TGs/core across all 4 modes!)
    dspark_full201k_head_impl(gdesc, draft_work, draft_logits, grammar_mask, params, tgid, tid, sgid, lane, tg);
}

kernel void dspark_head_full201k(
    constant Ink5GlobalDescriptor& gdesc        [[buffer(0)]],
    device const bfloat*           _taps        [[buffer(1)]],
    device void*                   draft_work   [[buffer(2)]],
    device float*                  draft_logits [[buffer(3)]],
    device const uint64_t*         grammar_mask [[buffer(4)]],
    constant DSparkLayerParams&    params       [[buffer(5)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    ushort tid  [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    (void)_taps;
    threadgroup DSparkFull201kTg tg; // Exact 9.0 KiB (3 TGs/core across all 4 modes!)
    dspark_full201k_head_impl(gdesc, draft_work, draft_logits, grammar_mask, params, tgid, tid, sgid, lane, tg);
}
