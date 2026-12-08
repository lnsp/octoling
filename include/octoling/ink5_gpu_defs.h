#ifndef OCTOLING_INK5_GPU_DEFS_H
#define OCTOLING_INK5_GPU_DEFS_H

// =============================================================================
// Shared C11 / C++23 / Metal Shading Language (MSL 4.0 / 4.1) ABI Definitions
// Ground-Truth Reconciled: Inkling 2 Mini (thinkingmachines/Inkling-2-Mini)
// Specs: docs/model_ground_truth.md, docs/ink5_spec.md, docs/env_capabilities.md
// =============================================================================

#ifdef __METAL_VERSION__
    #include <metal_stdlib>
    #define INK5_ALIGN(n) __attribute__((aligned(n)))
    #define INK5_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
    // MSL forbids uint64_t -> device T* casts; bindless GPU addresses are typed
    // as 64-bit device pointers in MSL (exact 8 B ABI match with host uint64_t).
    #define INK5_GPU_CPTR device const void*
    #define INK5_GPU_PTR  device void*
#elif defined(__cplusplus)
    #include <cstddef>
    #include <cstdint>
    #define INK5_ALIGN(n) __attribute__((aligned(n)))
    #define INK5_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
    #define INK5_GPU_CPTR uint64_t
    #define INK5_GPU_PTR  uint64_t
#else
    #include <stddef.h>
    #include <stdint.h>
    #define INK5_ALIGN(n) __attribute__((aligned(n)))
    #define INK5_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
    #define INK5_GPU_CPTR uint64_t
    #define INK5_GPU_PTR  uint64_t
#endif

// -----------------------------------------------------------------------------
// Model Geometry & Quantization Constants (Verified Against Checkpoint)
// -----------------------------------------------------------------------------
#define INK5_MAGIC_U32                  0x354B4E49u  // "INK5" little-endian
#define INK5_FORMAT_VERSION             1u
#define INK5_PAGE_BYTES                 16384u       // 16 KiB Apple Silicon VM page
#define INK5_CACHELINE_BYTES            128u         // 128 B M5 Max SLC cacheline
#define INK5_GPU_CORES                  40u          // Unbinned 128 GB M5 Max

// Backbone & Looped Depth
#define INK5_D_MODEL                    2304u
#define INK5_N_PHYSICAL_LAYERS          24u
#define INK5_N_LOGICAL_VISITS           48u
#define INK5_CORE_START                 6u
#define INK5_CORE_END                   18u
#define INK5_CORE_LEN                   12u
#define INK5_DEFAULT_PASSES             3u
#define INK5_GATE_RANK                  64u
#define INK5_GATE_IN_DIM                4608u        // 2 * 2304
#define INK5_ATTNRES_BLOCK_LAYERS       6u
#define INK5_ATTNRES_NUM_BLOCKS         8u           // 48 / 6

// Hybrid 5:1 Attention (NO RoPE in main LLM)
#define INK5_N_HEADS                    24u
#define INK5_N_KV_HEADS                 8u
#define INK5_GQA_GROUP_SIZE             3u
#define INK5_HEAD_DIM                   128u
#define INK5_Q_DIM                      3072u        // 24 * 128
#define INK5_KV_DIM                     1024u        // 8 * 128
#define INK5_D_REL                      16u
#define INK5_WR_DIM                     384u         // 24 * 16
#define INK5_REL_EXTENT                 1024u
#define INK5_SWA_WINDOW                 1024u
#define INK5_N_SWA_VISITS               40u
#define INK5_N_GLOBAL_VISITS            8u
#define INK5_LOCAL_LAYER_MASK           0x007DF7DFu  // 20 local layers
#define INK5_GLOBAL_LAYER_MASK          0x00820820u  // L5, L11, L17, L23

// All 4 SConv(k=4) Modules per Layer -> 192 per-visit BF16 states = 1,872 KiB/seq
#define INK5_SCONV_K                    4u
#define INK5_SCONV_HIST                 3u           // k - 1
#define INK5_SCONV_PER_LAYER            4u           // attn, mlp, k, v
#define INK5_SCONV_CH_PER_VISIT         6656u        // 2304 + 2304 + 1024 + 1024
#define INK5_SCONV_SEQ_STATE_BYTES      1916928u     // 48 * 6656 * 3 * 2 = 117 * 16 KiB

// Sparse MoE (128 routed experts, Top-8, 0 shared)
// NOTE: Raw HF w13_weight rows are even/odd interleaved [gate_0, up_0, gate_1, up_1, ...].
// Packer splits w13[0::2] (Gate) and w13[1::2] (Up) into Arena 1 [Gate_pkt, Up_pkt]
// and Arena 3 [Gate(0..1151), Up(1152..2303)].
#define INK5_N_EXPERTS                  128u
#define INK5_TOP_K                      8u
#define INK5_D_FF                       1152u
#define INK5_W13_ROWS                   2304u        // 2 * 1152 (Gate + Up)
#define INK5_NVFP4_LAYER_END            20u          // L0..L19 NVFP4, L20..L23 MXFP8/INT8-g64
#define INK5_MOE_COLD_MAX_TOKENS        3u
#define INK5_MOE_MED_MAX_TOKENS         8u
#define INK5_MOE_HOT_MIN_TOKENS         9u
#define INK5_ARENA3_MIN_M               64u

// Vocabulary & Special Tokens (0..199997 BPE, 199998..200057 special, 200058..201023 unmapped pad!)
#define INK5_REAL_BPE_VOCAB             199998u
#define INK5_SPECIAL_VOCAB_START        199998u
#define INK5_SPECIAL_VOCAB_COUNT        60u
#define INK5_UNPADDED_VOCAB             200058u      // Hard-mask vocab_id >= 200058 to -INFINITY!
#define INK5_VOCAB_SIZE                 201024u      // Checkpoint embed/unembed rows
#define INK5_PADDED_LM_HEAD_VOCAB       201088u      // 128 * 1571
#define INK5_EOS_TOKEN_ID               200006u      // <|content_model_end_sampling|>
#define INK5_PAD_TOKEN_ID               199999u      // <|endoftext|>
#define INK5_END_MESSAGE_TOKEN_ID       200010u      // <|end_message|>
#define INK5_IMAGE_TOKEN_ID             200054u      // <|unused_200054|>
#define INK5_TOP32K_VOCAB               32768u
#define INK5_TOP32K_BITMAP_WORDS        6272u        // ceil(200058/32) rounded to 128B CL (25,088 B)

// Mandatory Numerics (Verified Against config.json & hf_quant_config.json)
#define INK5_RMS_NORM_EPS               1e-6f
#define INK5_FINAL_LOGIT_SOFTCAP        30.0f
#define INK5_MLP_GATE_SOFTCAP           4.0f         // SwiGLU: softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0)
#define INK5_MLP_UP_SOFTCAP             25.0f
#define INK5_ROUTE_SCALE                8.0f
#define INK5_QK_L2_CLIP_THRESH          22.627416997969522f  // 16 * sqrt(2)
#define INK5_REL_L2_CLIP_THRESH         8.0f
#define INK5_LOG_SCALING_N_FLOOR        8192u
#define INK5_LOG_SCALING_ALPHA          0.1f
#define INK5_NVFP4_OUTER_DENOM          2688.0f              // 448.0 * 6.0

// DSpark / MTP (mtp.safetensors: DFlare + Markov RNN)
#define INK5_MTP_N_LAYERS               3u
#define INK5_MTP_D_FF                   9216u
#define INK5_MTP_BLOCK_SIZE             8u
#define INK5_MTP_MARKOV_RANK            256u
#define INK5_MTP_ROPE_THETA             1000000.0f
#define INK5_MTP_LOCAL_MASK             0x5u         // Layers 0 & 2 SWA; Layer 1 Global
#define INK5_MTP_NUM_TAPS               4u           // [5, 23, 41, 48]

// Packed Weight Tile Constants (Exact Multiples of 128 B Cacheline)
#define INK5_NVFP4_PKT_BYTES            1152u        // 9 CL: 32x64 tile (1024B U8 + 128B E4M3 [1,16])
#define INK5_MXFP8_PKT_BYTES            4224u        // 33 CL: 64x64 tile (4096B E4M3 + 128B UE8M0 [1,32])
#define INK5_INT8_G64_PKT_BYTES         4224u        // 33 CL: 64x64 tile (4096B INT8 + 128B FP16 [1,64])
#define INK5_W4_G64_PKT_BYTES           2176u        // 17 CL: 64x64 tile (2048B W4 + 128B FP16 [1,64])
#define INK5_NVFP4_W13_EXPERT_STRIDE    2985984u     // 36 * 36 * 2 * 1152
#define INK5_NVFP4_W2_EXPERT_STRIDE     1492992u     // 72 * 18 * 1152
#define INK5_8BIT_W13_EXPERT_STRIDE     5474304u     // 18 * 36 * 2 * 4224 (MXFP8 & INT8-g64)
#define INK5_8BIT_W2_EXPERT_STRIDE      2737152u     // 36 * 18 * 4224 (MXFP8 & INT8-g64)
#define INK5_ARENA3_W13_EXPERT_STRIDE   5317632u     // 2304*2304 + 2304*4
#define INK5_ARENA3_W2_EXPERT_STRIDE    2663424u     // 2304*1152 + 2304*4

// KV Cache Formats & Exact 16 KiB-Multiple Page Geometry
#define INK5_KV_FMT_T1_FP8K_INT8V       0u           // 16.25 KiB/tok across 8 Global streams
#define INK5_KV_FMT_BF16                1u           // 32.0 KiB/tok reference
#define INK5_KV_PAGE_TOKENS             64u
#define INK5_KV_T1_PAGE_BYTES           65536u       // 64 * 8 * 128 * 1 B = 64 KiB (K or V plane)
#define INK5_KV_T1_SCALE_PAGE_BYTES     1024u        // 64 * 8 * 2 B FP16 per-head/per-tok scales
#define INK5_KV_BF16_PAGE_BYTES         131072u      // 64 * 8 * 128 * 2 B = 128 KiB (K or V plane)

// Format & Mode Enum Constants
#define INK5_FMT_F32                    0u
#define INK5_FMT_BF16                   1u
#define INK5_FMT_FP16                   2u
#define INK5_FMT_NVFP4_PKT_32x64        3u
#define INK5_FMT_MXFP8_PKT_64x64        4u
#define INK5_FMT_INT8_G64_PKT_64x64     5u
#define INK5_FMT_INT8_ROW_WIDE          6u
#define INK5_FMT_W4_G64_PKT_64x64       7u
#define INK5_FMT_U32                    8u

// LayerDescriptor::attn_proj_format & expert_quant_format
#define INK5_ATTN_FMT_BF16              0u
#define INK5_ATTN_FMT_INT8_G64          1u
#define INK5_EXPERT_FMT_NVFP4_32x64     0u
#define INK5_EXPERT_FMT_MXFP8_64x64     1u
#define INK5_EXPERT_FMT_INT8_G64_64x64  2u

// LayerDescriptor::stage
#define INK5_STAGE_PRELUDE              0u
#define INK5_STAGE_CORE                 1u
#define INK5_STAGE_CODA                 2u

// LayerDescriptor::visit_flags
#define INK5_VFLAG_GLOBAL               (1u << 0)
#define INK5_VFLAG_3_INPUT              (1u << 1)
#define INK5_VFLAG_HAS_CONTROLLERS      (1u << 2)
#define INK5_VFLAG_DYNAMIC_KV_SCONV     (1u << 3)
#define INK5_VFLAG_HAS_ARENA3           (1u << 4)
#define INK5_VFLAG_SKIP_ATTNRES_ATTN    (1u << 5)    // L0 (visit 0) reads embed directly
#define INK5_VFLAG_ATTNRES_BLOCK_END    (1u << 6)    // visit_idx % 6 == 5

// MoePlanHeader::regime
#define INK5_MOE_REGIME_DECODE_2PASS    0u           // B = 1..5 coalesced 40-80 TG
#define INK5_MOE_REGIME_BATCHED         1u           // B >= 6 / prefill indirect cold/med/hot

// Ink5VisitArgs::flags
#define INK5_ARGS_FLAG_PREFILL          (1u << 0)
#define INK5_ARGS_FLAG_CAPTURE_TAPS     (1u << 1)    // N == 3 locked DSpark dual-write
#define INK5_ARGS_FLAG_CASCADE_ATTN     (1u << 2)    // Multi-agent shared radix prefix
#define INK5_ARGS_FLAG_VARLOOP          (1u << 3)    // Isolated varloop N in [1..10]
#define INK5_ARGS_FLAG_FUSE_SCONV_RES   (1u << 4)    // Fuse single-tok SConvAttn/Mlp into ResidualAddCommit
#define INK5_ARGS_FLAG_SPLIT_PASS_GATE     (1u << 5)    // M <= 8 multi-core decomposed PassGate + fused MLP prep
#define INK5_ARGS_FLAG_PARALLEL_SCONV      (1u << 6)    // Parallel {36, M, 1} O(1) FIR SConvAttn/Mlp via AttnRes slot 6
#define INK5_ARGS_FLAG_FUSE_M1_TOPK        (1u << 7)    // M==1: Safe sigmoid+bias in RouterTop8 + Top-8 argmax in MoeDecodeC2a
#define INK5_ARGS_FLAG_FUSE_PRE_ATTN       (1u << 8)    // Fuse Visit 0 Pre-Attn into EmbedLookupNorm
#define INK5_ARGS_FLAG_FUSE_NEXT_PRE_ATTN  (1u << 9)    // Fuse Visit i+1 Pre-Attn into ResidualAddCommitMlp
#define INK5_ARGS_FLAG_USE_ARENA3          (1u << 10)   // Caller explicitly enabled Arena 3 INT8 prefill mirror
#define INK5_ARGS_FLAG_STAGED_KV_HALF      (1u << 11)   // Once-per-visit SLC half KV staging into dead va_moe_slot_buf
#define INK5_ARGS_FLAG_LINEAR_SWA_KV       (1u << 12)   // Direct-SLC linear SWA KV staging [prior_swa + M] (zero ring WAW race)

// =============================================================================
// 1. LayerDescriptor (512 B = 4 CL; LayerDescriptor[48] = 24 KiB in SLC)
// =============================================================================
typedef struct INK5_ALIGN(16) LayerDescriptor {
    // --- Input Norms (40 B) ---
    INK5_GPU_CPTR va_attn_norm;                 // Local layers only: BF16 [2304]; 0 on Global
    INK5_GPU_CPTR va_q_input_norm;              // Global layers only: BF16 [2304]; 0 on Local
    INK5_GPU_CPTR va_k_input_norm;              // Global layers only: BF16 [2304]; 0 on Local
    INK5_GPU_CPTR va_v_input_norm;              // Global layers only: BF16 [2304]; 0 on Local
    INK5_GPU_CPTR va_mlp_norm;                  // All 48 visits: BF16 [2304]

    // --- AttnRes & Cross-Pass Queries (32 B, ProtectedFP32) ---
    INK5_GPU_CPTR va_attn_res_attn_q;           // 0 on L0; F32 [2304] on Local L1..22; F32 [3,2304] on Global L5,11,17,23
    INK5_GPU_CPTR va_attn_res_mlp_q;            // F32 [2304] on all 48 visits
    INK5_GPU_CPTR va_cross_pass_attn_mlp_q;     // Core P2/P3 only: F32 [2,2304] slice; else 0
    INK5_GPU_CPTR va_cross_pass_kv_q;           // Core P2/P3 only: F32 [2,2304] slice; else 0

    // --- Rank-64 Pass-Gate Controllers (96 B, BF16, Core P2/P3 only; else 0) ---
    INK5_GPU_CPTR va_ctrl_attn_down;            // BF16 [64, 4608]
    INK5_GPU_CPTR va_ctrl_attn_forget;          // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_attn_gain;            // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_k_down;               // BF16 [64, 4608]
    INK5_GPU_CPTR va_ctrl_k_forget;             // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_k_gain;               // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_v_down;               // BF16 [64, 4608]
    INK5_GPU_CPTR va_ctrl_v_forget;             // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_v_gain;               // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_mlp_down;             // BF16 [64, 4608]
    INK5_GPU_CPTR va_ctrl_mlp_forget;           // BF16 [2304, 64]
    INK5_GPU_CPTR va_ctrl_mlp_gain;             // BF16 [2304, 64]

    // --- Attention Projections (40 B, BF16 in exact / INT8-g64 in turbo-safe) ---
    INK5_GPU_CPTR va_wq_du;                     // [3072, 2304] (reads x_q)
    INK5_GPU_CPTR va_gate_attn;                 // [3072, 2304] (reads x_q; per-element output gate)
    INK5_GPU_CPTR va_wk_dv;                     // [1024, 2304] (reads x_k)
    INK5_GPU_CPTR va_wv_dv;                     // [1024, 2304] (reads x_v)
    INK5_GPU_CPTR va_wo_ud;                     // [2304, 3072]

    // --- Attention RelPos / L2-Clip / Sink (40 B, BF16 locked) ---
    INK5_GPU_CPTR va_wr_du;                     // BF16 [384, 2304] (reads x_q)
    INK5_GPU_CPTR va_q_l2_clip_scale;           // BF16 [24, 128]
    INK5_GPU_CPTR va_rel_l2_clip_scale;         // BF16 [24, 16]
    INK5_GPU_CPTR va_rel_logits_proj;           // BF16 [16, 1024]
    INK5_GPU_CPTR va_attn_sink_proj;            // BF16 [24, 2304] (reads x_q)

    // --- All 4 SConv(k=4) Weights (48 B, BF16 locked) ---
    INK5_GPU_CPTR va_attn_sconv;                // BF16 [2304, 1, 4] (tap 3 = current token)
    INK5_GPU_CPTR va_mlp_sconv;                 // BF16 [2304, 1, 4] (tap 3 = current token)
    INK5_GPU_CPTR va_k_sconv_w;                 // Local: [1024,1,4]; Global: static_w [4,1024] (lag-indexed!)
    INK5_GPU_CPTR va_k_sconv_proj;              // Local: 0; Global: weight_proj [32, 2304]
    INK5_GPU_CPTR va_v_sconv_w;                 // Local: [1024,1,4]; Global: static_w [4,1024] (lag-indexed!)
    INK5_GPU_CPTR va_v_sconv_proj;              // Local: 0; Global: weight_proj [32, 2304]

    // --- MoE Router & Experts (64 B) ---
    INK5_GPU_CPTR va_router_weight;             // BF16 [128, 2304]
    INK5_GPU_CPTR va_router_bias;               // F32  [128]
    INK5_GPU_CPTR va_experts_w13;               // Arena 1 base VA (128 experts, interleaved Gate/Up)
    INK5_GPU_CPTR va_experts_w2;                // Arena 1 base VA (128 experts, Down)
    INK5_GPU_CPTR va_experts_w13_outer_scale;   // L0..L19: F32 [128] (= amax / 2688.0); L20..L23: 0
    INK5_GPU_CPTR va_experts_w2_outer_scale;    // L0..L19: F32 [128] (= amax / 2688.0); L20..L23: 0
    INK5_GPU_CPTR va_arena3_w13_int8;           // L0..L19 Arena 3 prefill mirror VA if present; else 0
    INK5_GPU_CPTR va_arena3_w2_int8;            // L0..L19 Arena 3 prefill mirror VA if present; else 0

    // --- Expert Strides (16 B) ---
    uint32_t expert_w13_stride_bytes;           // 2,985,984 (NVFP4) | 5,474,304 (MXFP8 / INT8-g64)
    uint32_t expert_w2_stride_bytes;            // 1,492,992 (NVFP4) | 2,737,152 (MXFP8 / INT8-g64)
    uint32_t arena3_w13_stride_bytes;           // 5,317,632 (L0..L19 w/ Arena 3) | 0
    uint32_t arena3_w2_stride_bytes;            // 2,663,424 (L0..L19 w/ Arena 3) | 0

    // --- Logical Visit Topology, Cache & State Indices (16 B) ---
    uint8_t  visit_idx;                         // 0..47
    uint8_t  physical_layer_id;                 // 0..23
    uint8_t  stage;                             // 0=PRELUDE, 1=CORE, 2=CODA
    uint8_t  pass_idx;                          // 0 (Pre/Core-P1/Coda), 1 (Core-P2), 2 (Core-P3)
    uint8_t  is_global;                         // 0=SWA(1024), 1=Global (L5,11,17,23)
    uint8_t  is_3_input;                        // 1 iff (is_global || pass_idx > 0)
    uint8_t  has_controllers;                   // 1 iff (stage == CORE && pass_idx > 0)
    uint8_t  is_dynamic_kv_sconv;               // 1 iff is_global
    uint8_t  attn_proj_format;                  // 0=BF16, 1=INT8_G64
    uint8_t  expert_quant_format;               // 0=NVFP4_32x64, 1=MXFP8_64x64, 2=INT8_G64_64x64
    uint8_t  kv_cache_idx;                      // 0..39 (SWA) if !is_global; 0..7 (Global) if is_global
    uint8_t  sconv_state_idx;                   // 0..47 (indexes all 4 per-visit SConv state buffers)
    uint8_t  attn_res_block_idx;                // 0..7 (visit_idx / 6)
    uint8_t  is_attn_res_block_end;             // 1 iff (visit_idx % 6 == 5)
    int8_t   attn_res_query_idx;                // -1 for L0; physical_layer_id - 1 for L1..L23
    int8_t   dspark_tap_slot;                   // -1=none, 0..3 per mtp_tap_index_mode

    // --- Flags & Cacheline Alignment Tail (120 B -> exact 512 B = 4 CL) ---
    uint32_t visit_flags;                       // INK5_VFLAG_*
    uint32_t cross_pass_query_row_offset;       // 2*(physical_layer_id - 6) on Core P2/P3; 0xFFFFFFFF else
    uint64_t _pad[14];
} LayerDescriptor;
INK5_STATIC_ASSERT(sizeof(LayerDescriptor) == 512, "LayerDescriptor must be 512 B");

// =============================================================================
// 2. DSparkLayerDescriptor (144 B) & Ink5GlobalDescriptor (640 B = 5 CL)
// =============================================================================
typedef struct INK5_ALIGN(16) DSparkLayerDescriptor {
    INK5_GPU_CPTR va_dflare_norm;               // BF16 [2304]
    INK5_GPU_CPTR va_input_layernorm;           // BF16 [2304]
    INK5_GPU_CPTR va_post_attn_layernorm;       // BF16 [2304]
    INK5_GPU_CPTR va_q_norm;                    // BF16 [128]
    INK5_GPU_CPTR va_k_norm;                    // BF16 [128]
    INK5_GPU_CPTR va_k_norm_ctx;                // BF16 [128]
    INK5_GPU_CPTR va_q_proj;                    // [3072, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_k_proj;                    // [1024, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_v_proj;                    // [1024, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_k_proj_ctx;                // [1024, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_v_proj_ctx;                // [1024, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_o_proj;                    // [2304, 3072] BF16 or W4-g64
    INK5_GPU_CPTR va_gate_proj;                 // [9216, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_up_proj;                   // [9216, 2304] BF16 or W4-g64
    INK5_GPU_CPTR va_down_proj;                 // [2304, 9216] BF16 or W4-g64
    uint32_t layer_idx;                         // 0, 1, 2
    uint32_t is_local_swa;                      // 1 for layers 0 & 2; 0 for layer 1
    uint32_t weight_format;                     // INK5_FMT_BF16 or INK5_FMT_W4_G64_PKT_64x64
    uint32_t reserved0;
    uint64_t _pad;
} DSparkLayerDescriptor;
INK5_STATIC_ASSERT(sizeof(DSparkLayerDescriptor) == 144, "DSparkLayerDescriptor must be 144 B");

typedef struct INK5_ALIGN(16) Ink5GlobalDescriptor {
    INK5_GPU_CPTR va_embed;                     // BF16 [201024, 2304]
    INK5_GPU_CPTR va_embed_norm;                // BF16 [2304]
    INK5_GPU_CPTR va_attn_res_output_query;     // F32  [2304]
    INK5_GPU_CPTR va_final_norm;                // BF16 [2304]
    INK5_GPU_CPTR va_lm_head;                   // BF16 or INT8-g64 [201088, 2304]
    INK5_GPU_CPTR va_layer_descriptors;         // GPU VA of LayerDescriptor[48]
    // DSpark / MTP top-level & Markov RNN head (mtp.safetensors)
    INK5_GPU_CPTR va_mtp_fuse_weight;           // BF16 [4, 4]
    INK5_GPU_CPTR va_mtp_mask_embed;            // BF16 [2304]
    INK5_GPU_CPTR va_mtp_norm;                  // BF16 [2304]
    INK5_GPU_CPTR va_mtp_markov_dflare_norm;    // BF16 [2304]
    INK5_GPU_CPTR va_mtp_markov_w1;             // BF16 [201024, 256] (sparse token lookup)
    INK5_GPU_CPTR va_mtp_markov_rnn_proj_w;     // BF16 [768, 5120]
    INK5_GPU_CPTR va_mtp_markov_rnn_proj_b;     // BF16 [768]
    INK5_GPU_CPTR va_mtp_markov_hidden_out_w;   // BF16 [2304, 256]
    INK5_GPU_CPTR va_mtp_markov_hidden_out_b;   // BF16 [2304]
    INK5_GPU_CPTR va_mtp_top32k_head;           // W4-g64 [32768, 2304] (0 in exact)
    INK5_GPU_CPTR va_mtp_top32k_remap_lut;      // U32 [32768] valid IDs in [0..200057] (0 in exact)
    INK5_GPU_CPTR va_mtp_top32k_bitmap;         // U32 [6272] (200,058 bits) for xgrammar guard
    uint32_t lm_head_format;                    // INK5_FMT_BF16 or INK5_FMT_INT8_G64_PKT_64x64
    uint32_t lm_head_padded_rows;               // 201088
    uint32_t valid_vocab_limit;                 // 200058 (hard-mask vocab_id >= 200058 to -INFINITY!)
    int32_t  dspark_post_norm_tap_slot;         // 3 in mode 0 (post-norm after V47); -1 in mode 1
    DSparkLayerDescriptor mtp_layers[3];        // 3 * 144 = 432 B
    uint64_t _pad[6];
} Ink5GlobalDescriptor;
INK5_STATIC_ASSERT(sizeof(Ink5GlobalDescriptor) == 640, "Ink5GlobalDescriptor must be 640 B");

// =============================================================================
// 3. MoePlanHeader (128 B = 1 CL; GPU Indirect Dispatch Planner Output)
// Layout of each *_dispatch[3] matches MTLDispatchThreadgroupsIndirectArguments.
// =============================================================================
typedef struct INK5_ALIGN(16) MoePlanHeader {
    // Indirect dispatch tuples {threadgroupsPerGrid.x, .y, .z} (5 * 12 = 60 B)
    uint32_t decode_c2a_dispatch[3];            // B=1..5 coalesced Gate/Up+SwiGLU (40-80 TGs)
    uint32_t decode_c2b_dispatch[3];            // B=1..5 coalesced Down+SerialCombine (40-80 TGs)
    uint32_t cold_dispatch[3];                  // B>=6 cold experts (m_e <= 3, TGEM SwiGLU)
    uint32_t med_dispatch[3];                   // B>=6 medium experts (4 <= m_e <= 8, SIMD micro-GEMM)
    uint32_t hot_dispatch[3];                   // B>=6 hot experts (m_e >= 9, LPT-sorted NA matmul2d)

    // Regime & bucket counts (9 * 4 = 36 B)
    uint32_t num_tokens;                        // M (batch or chunk tokens)
    uint32_t regime;                            // INK5_MOE_REGIME_DECODE_2PASS or BATCHED
    uint32_t use_arena3_int8;                   // 1 iff M >= 64 and Arena 3 mirror present
    uint32_t num_active_experts;                // U <= 128
    uint32_t num_hot_experts;                   // Count of experts with m_e >= 9 (first in bucket_expert_ids)
    uint32_t num_med_experts;                   // Count of experts with 4 <= m_e <= 8
    uint32_t num_cold_experts;                  // Count of experts with 1 <= m_e <= 3
    uint32_t total_hot_tiles;                   // Total M-tiles across hot experts
    uint32_t _pad_u32;

    // Companion GPU read/write buffers (4 * 8 = 32 B -> total 128 B)
    INK5_GPU_PTR va_expert_counts;              // uint32_t[128]: m_e tokens routed to expert e
    INK5_GPU_PTR va_expert_offsets;             // uint32_t[129]: prefix sum into sorted_token_slots
    INK5_GPU_PTR va_sorted_token_slots;         // uint32_t[M * 8]: packed (token_idx << 3) | slot_idx
    INK5_GPU_PTR va_bucket_expert_ids;          // uint32_t[128]: [hot (LPT-desc) | med | cold]
} MoePlanHeader;
INK5_STATIC_ASSERT(sizeof(MoePlanHeader) == 128, "MoePlanHeader must be 128 B");

// =============================================================================
// 4. KvPageMeta (128 B = 1 CL; Full 1M T1/BF16 Global KV + Pinned SWA + 192 SConv)
// =============================================================================
typedef struct INK5_ALIGN(16) KvPageMeta {
    // Global KV pools (8 streams: L5, L11x3, L17x3, L23) & page tables (40 B)
    INK5_GPU_PTR  va_global_k_pool;             // Physical pages: T1 FP8 E4M3 (64 KiB/pg) or BF16 (128 KiB/pg)
    INK5_GPU_PTR  va_global_v_pool;             // Physical pages: T1 INT8 (64 KiB/pg) or BF16 (128 KiB/pg)
    INK5_GPU_PTR  va_global_k_scales;           // T1 FP16 scale slab (1,024 B/pg); 0 in BF16
    INK5_GPU_PTR  va_global_v_scales;           // T1 FP16 scale slab (1,024 B/pg); 0 in BF16
    INK5_GPU_CPTR va_page_tables;               // int32_t[max_seqs][8][max_pages_per_seq]

    // Pinned per-agent SWA rings (40 x 1024) & 192 SConv(k=4) states (56 B)
    INK5_GPU_PTR  va_swa_k_rings;               // [max_seqs][40][1024][8][128] FP8 or BF16
    INK5_GPU_PTR  va_swa_v_rings;               // [max_seqs][40][1024][8][128] INT8 or BF16
    INK5_GPU_PTR  va_swa_k_scales;              // [max_seqs][40][1024][8] FP16 (0 in BF16)
    INK5_GPU_PTR  va_swa_v_scales;              // [max_seqs][40][1024][8] FP16 (0 in BF16)
    INK5_GPU_PTR  va_sconv_states;              // [max_seqs][192 states] BF16 (1,916,928 B/seq = 117 * 16 KiB)
    INK5_GPU_CPTR va_seq_lens;                  // uint32_t[max_seqs]: total tokens in KV per seq
    INK5_GPU_CPTR va_radix_prefix_lens;         // uint32_t[max_seqs]: shared prefix len for Cascade Attn

    // Geometry & Strides (8 * 4 = 32 B -> total 128 B)
    uint32_t kv_format;                         // INK5_KV_FMT_T1_FP8K_INT8V or INK5_KV_FMT_BF16
    uint32_t page_tokens;                       // 64
    uint32_t swa_window;                        // 1024
    uint32_t max_pages_per_seq;                 // 16384 (for 1,048,576 context)
    uint32_t page_stride_k_bytes;               // 65,536 (T1) or 131,072 (BF16)
    uint32_t page_stride_v_bytes;               // 65,536 (T1) or 131,072 (BF16)
    uint32_t scale_page_stride_bytes;           // 1,024 (T1) or 0 (BF16)
    uint32_t sconv_seq_stride_bytes;            // 1,916,928 (1,872 KiB = 117 * 16 KiB)
} KvPageMeta;
INK5_STATIC_ASSERT(sizeof(KvPageMeta) == 128, "KvPageMeta must be 128 B");

// =============================================================================
// 5. Ink5VisitArgs (256 B = 2 CL; Per-Dispatch Argument Struct for Families A/B/C)
// =============================================================================
typedef struct INK5_ALIGN(16) Ink5VisitArgs {
    // Residual & AttnRes Spine (24 B)
    INK5_GPU_PTR  va_x_residual;                // FP32 [M, 2304] current running residual
    INK5_GPU_PTR  va_attn_res_blocks;           // FP32 [M, 8, 2304] completed AttnRes blocks
    INK5_GPU_PTR  va_prev_pass_blocks;          // FP32 [M, 2, 2304] prior-pass blocks for Core P2/P3

    // Family A: Pre-Attention & Q/G/K/V/R/Sink Scratchpad (72 B)
    INK5_GPU_PTR  va_x_q;                       // BF16/F32 [M, 2304] Q/G/R/Sink input (shared if !is_3_input)
    INK5_GPU_PTR  va_x_k;                       // BF16/F32 [M, 2304] K input
    INK5_GPU_PTR  va_x_v;                       // BF16/F32 [M, 2304] V input
    INK5_GPU_PTR  va_q_buf;                     // BF16/FP16 [M, 24, 128]
    INK5_GPU_PTR  va_g_buf;                     // BF16/FP16 [M, 24, 128] output gate
    INK5_GPU_PTR  va_k_buf;                     // BF16/FP16 [M, 8, 128]
    INK5_GPU_PTR  va_v_buf;                     // BF16/FP16 [M, 8, 128]
    INK5_GPU_PTR  va_r_buf;                     // FP32 [M, 24, 16] wr_du relative query
    INK5_GPU_PTR  va_sink_buf;                  // FP32 [M, 24] token-dependent sink logits

    // Family B: Attention Output & Split-K Scratch (16 B)
    INK5_GPU_PTR  va_attn_out;                  // BF16/FP16 [M, 3072] gated attn output -> W_O
    INK5_GPU_PTR  va_splitk_scratch;            // FP32 partial (m, l, o) per (token, head, split)

    // Family C: MoE Routing, SLC h_ff, Sublayer Delta & DSpark Taps (48 B)
    INK5_GPU_PTR  va_moe_in;                    // BF16/F32 [M, 2304] MoE input
    INK5_GPU_PTR  va_router_topk_ids;           // uint32_t [M, 8] Top-8 expert IDs
    INK5_GPU_PTR  va_router_topk_weights;       // FP32 [M, 8] normalized x8 router scores
    INK5_GPU_PTR  va_moe_h_ff;                  // FP16/BF16 [M, 8, 1152] SLC SwiGLU hidden (18 KB @ B=1)
    INK5_GPU_PTR  va_sublayer_out;              // FP32 [M, 2304] W_O or MoE combined delta
    INK5_GPU_PTR  va_dspark_tap_buf;            // BF16 [M, 4, 2304] DSpark taps [5, 23, 41, 48]

    // Batch Metadata & Companion Struct VAs (32 B)
    INK5_GPU_CPTR va_token_positions;           // uint32_t [M] absolute sequence position per token
    INK5_GPU_CPTR va_token_seq_ids;             // uint32_t [M] sequence slot id per token
    INK5_GPU_PTR  va_moe_plan;                  // GPU VA of MoePlanHeader
    INK5_GPU_CPTR va_kv_meta;                   // GPU VA of KvPageMeta

    // Scalar Control Fields (24 B)
    uint32_t visit_idx;                         // 0..47
    uint32_t num_tokens;                        // M (decode B or prefill chunk C)
    uint32_t num_seqs;                          // Active sequences in batch (1..16+)
    uint32_t split_k_partitions;                // 5 (SWA 40-TG) or 8..40 (Global)
    uint32_t active_num_passes;                 // 3 (default) or 1..10 (varloop)
    uint32_t flags;                             // INK5_ARGS_FLAG_*

    // Optional FP32 [M, 128] router logits staging for 32-TG RouterTop8 -> MoeBuildPlan (M <= 16)
    INK5_GPU_PTR  va_router_logits;

    // Number of output logit rows (B_log) for batched NA LM Head (buffer(5) last_args)
    uint32_t      logit_rows;
    uint32_t      kv_stage_valid_len; // max_pos + 1 when INK5_ARGS_FLAG_STAGED_KV_HALF active, else 0

    // Dead-scratchpad reuse inside off_moe_slot_buf (unused by Decode2PassCoalesced when M <= 8):
    INK5_GPU_PTR  va_moe_slot_buf; // [0..256 KiB): M <= 8 multi-core PassGate m_buf & h_buf
    INK5_GPU_PTR  va_sconv_trace;  // [256 KiB..5.125 MiB): [48][M][6656] BF16 pre-SConv trace (M in 2..8)

    // Dead-scratchpad reuse during all V visits (exact [M, 4608] BF16 for PassGate cat_ptr local_k == 2 -> 0 cross-TG hazard!):
    INK5_GPU_PTR  va_hidden_b;
} Ink5VisitArgs;
INK5_STATIC_ASSERT(sizeof(Ink5VisitArgs) == 256, "Ink5VisitArgs must be 256 B");

// =============================================================================
// 6. Runtime GGUF LoRA Adapter Descriptors (Bound at buffer(6) ONLY when active)
//    Zero changes to existing descriptors -> 0% no-LoRA overhead!
// =============================================================================
#define INK5_LORA_MAX_RANK              64u

typedef struct INK5_ALIGN(16) Ink5LoraLayerDesc {
    INK5_GPU_CPTR va_wo_a;                      // FP32 [wo_rank, 3072] (0 if absent)
    INK5_GPU_CPTR va_wo_b;                      // FP32 [2304, wo_rank] (0 if absent)
    INK5_GPU_CPTR va_moe_down_a;                // FP32 [128, moe_down_rank, 1152] (0 if absent)
    INK5_GPU_CPTR va_moe_down_b;                // FP32 [128, 2304, moe_down_rank] (0 if absent)
    uint32_t      wo_rank;                      // 0 if absent, else 1..64
    uint32_t      moe_down_rank;                // 0 if absent, else 1..64
    float         wo_scale;                     // user_scale * (alpha / wo_rank)
    float         moe_down_scale;               // user_scale * (alpha / moe_down_rank)
} Ink5LoraLayerDesc;
INK5_STATIC_ASSERT(sizeof(Ink5LoraLayerDesc) == 48, "Ink5LoraLayerDesc must be 48 B");

typedef struct INK5_ALIGN(16) Ink5LoraDescriptor {
    INK5_GPU_CPTR     va_emb_a;                 // FP32 [201024, emb_rank] (0 if absent)
    INK5_GPU_CPTR     va_emb_b;                 // FP32 [2304, emb_rank] (0 if absent)
    uint32_t          emb_rank;                 // 0 if absent, else 1..64
    float             emb_scale;                // user_scale * (alpha / emb_rank)
    uint32_t          max_moe_rank;             // max(moe_down_rank) across layers (stride for lora_z)
    uint32_t          reserved;                 // 0
    Ink5LoraLayerDesc layers[INK5_N_PHYSICAL_LAYERS]; // 24 * 48 = 1152 B
} Ink5LoraDescriptor;
INK5_STATIC_ASSERT(sizeof(Ink5LoraDescriptor) == 1184, "Ink5LoraDescriptor must be 1184 B");

#endif // OCTOLING_INK5_GPU_DEFS_H
