#pragma once

#include "octoling/metal4_hal.hpp"
#include "octoling/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace octoling {

class LoraAdapter;

// -----------------------------------------------------------------------------
// Static Scratchpad Budget (Hard Pillar 4 Ceiling: <= 350 MiB @ 1M Context)
// -----------------------------------------------------------------------------
inline constexpr size_t kMaxScratchpadBytes = 350ull * 1024ull * 1024ull; // 350 MiB

struct ScratchpadLayout {
    uint32_t max_chunk_tokens = 1024;
    uint32_t max_logit_rows = 64;
    uint32_t max_loop_passes = ModelConfig::default_loop_passes;
    uint32_t max_attn_res_blocks = 8; // Fixed 8 slots (slots 0..3 active + 4 L23 mirror + 7 local pre-gate tmp)

    // 128 B-aligned byte offsets inside the static untracked scratchpad buffer
    size_t off_hidden_a = 0;         // [M, 2304] FP32
    size_t off_hidden_b = 0;         // [M, 2304] FP32
    size_t off_x_q = 0;              // [M, 2304] BF16 (3-input Q/G stream)
    size_t off_x_k = 0;              // [M, 2304] BF16 (3-input K stream)
    size_t off_x_v = 0;              // [M, 2304] BF16 (3-input V stream)
    size_t off_x_mlp = 0;            // [M, 2304] BF16 (MoE input stream)
    size_t off_attn_res_blocks = 0;  // [8, M, 2304] FP32
    size_t off_prev_pass_blocks = 0; // [2, M, 2304] FP32 prior-pass blocks for Core P2/P3
    size_t off_prelude_hidden = 0;   // [M, 2304] FP32 Prelude L5 output snapshot
    size_t off_q = 0;                // [M, 3072] BF16
    size_t off_gate_attn = 0;        // [M, 3072] BF16
    size_t off_k = 0;                // [M, 1024] BF16
    size_t off_v = 0;                // [M, 1024] BF16
    size_t off_wr = 0;               // [M, 384]  FP32 (24 heads x 16 d_rel)
    size_t off_sink = 0;             // [M, 24]   FP32 (token-dependent sink logits)
    size_t off_attn_out = 0;         // [M, 3072] BF16
    size_t off_splitk_partial = 0;   // [min(M,3), 40, 24, 130] FP32 packed (o[128], m, l) for M < 4
    size_t off_splitk_lse = 0;       // Alias / unused when packed into off_splitk_partial
    size_t off_router_logits = 0;    // [M, 128]  FP32
    size_t off_topk_indices = 0;     // [M, 8]    U32
    size_t off_topk_weights = 0;     // [M, 8]    FP32
    size_t off_moe_plan = 0;         // Indirect planner headers + cold/medium/hot buckets
    size_t off_moe_h_ff = 0;         // Decode SLC 18 KiB / batched SwiGLU intermediate
    size_t off_moe_slot_buf = 0;     // [M, 8, 2304] BF16 per-slot outputs for atomic-free batched serial combine
    size_t off_moe_expert_out = 0;   // [M, 2304] FP32 combined sublayer delta (args.va_sublayer_out)
    size_t off_act_int8 = 0;         // [M, 2304] INT8 (Arena 3 row-wide prefill activations)
    size_t off_act_int8_scales = 0;  // [M]       FP32
    size_t off_dspark_taps = 0;      // [4, M, 2304] BF16 (sized to M so prefill never overflows)
    size_t off_logits_fp32 = 0;      // [max_logit_rows, 201088] FP32
    size_t off_token_meta = 0;       // Input token_ids, positions, seq_indices, logit_indices
    size_t off_visit_args = 0;       // [max_visits] 256 B constant arg slots (zero-overwrite in 1 CB)
    size_t total_bytes = 0;

    [[nodiscard]] static Result<ScratchpadLayout> compute(
        uint32_t max_chunk_tokens = 1024,
        uint32_t max_logit_rows = 64,
        uint32_t max_loop_passes = ModelConfig::default_loop_passes);
};

// -----------------------------------------------------------------------------
// Logical Visit Schedule (Supports N = 3 Default [48 visits] & varloop N in [1..10])
// -----------------------------------------------------------------------------
enum class VisitStage : uint8_t {
    Prelude = 0, // L0..L5
    Core = 1,    // L6..L17 (repeated N times)
    Coda = 2,    // L18..L23
};

struct VisitScheduleEntry {
    uint32_t visit_idx = 0;
    uint32_t physical_layer_id = 0;
    VisitStage stage = VisitStage::Prelude;
    uint32_t pass_idx = 0;                  // 0=Prelude/Core-P1/Coda, 1..N-1=Core Passes 2..N
    bool is_global = false;                 // L5, L11, L17, L23
    bool is_3_input = false;                // is_global || (pass_idx > 0)
    bool has_controllers = false;           // stage == Core && pass_idx > 0
    bool is_dynamic_kv_sconv = false;       // is_global
    uint32_t kv_cache_idx = 0;              // SWA[0..39+] or GLOB[0..7+]
    uint32_t sconv_state_idx = 0;           // 0..total_visits-1 (4 SConv caches each)
    uint32_t attn_res_block_idx = 0;        // visit_idx / 6
    bool is_attn_res_block_end = false;     // visit_idx % 6 == 5
    int32_t attn_res_query_idx = -1;        // -1 for L0; physical_layer_id - 1 for L1..L23
    uint32_t cross_pass_query_row = ~0u;    // 2*(phys - 6) for Core pass>=1; ~0u otherwise
    int8_t dspark_tap_slot = -1;            // 0..2 on target tap visits (ONLY when N==3), else -1
    bool is_nvfp4_experts = true;           // physical_layer_id < 20
};

// Builds the complete logical visit schedule for num_passes in [1..10].
// mtp_tap_index_mode (matches Ink5PackOptions / Ink5Loader #53):
//   1 (default, verified SGLang ground truth #50) = post-{V4, V22, V40} -> slots {0,1,2} + post-final-norm(48) -> slot 3
//   0 (legacy post-visit)                         = post-{V5, V23, V41} -> slots {0,1,2} + post-final-norm(48) -> slot 3
//   2 (legacy all-4 in-visit)                     = post-{V4, V22, V40, V47} -> slots {0,1,2,3}
// DSpark taps are STRICTLY disabled (-1 everywhere) whenever num_passes != 3!
[[nodiscard]] Result<std::vector<VisitScheduleEntry>> build_visit_schedule(
    uint32_t num_passes = ModelConfig::default_loop_passes,
    uint32_t mtp_tap_index_mode = 1);

// -----------------------------------------------------------------------------
// Dual-Library Metal 4.1 Pipeline Registry (Safe vs GEMM + MTL4Archive Cache)
// -----------------------------------------------------------------------------
enum class KernelId : uint32_t {
    // --- Safe Library (MTLMathModeSafe, Precise, SAFE_MATH_BUILD=1, FP_CONTRACT OFF) ---
    EmbedLookupNorm = 0,
    AttnResReduce1In,
    AttnResReduce3In,
    PassGate3In,           // [64, 4608] (1 - tanh(W_forget h)) * in + tanh(W_gain h) * msg
    PassGateMlp,
    PassGatePrep3In,       // Decomposed 3In AttnRes+Msg+RMSNorm prep (32 B TGEM)
    PassGateDown,          // Decomposed multi-core coalesced W_down (8.0 KiB TGEM)
    PassGateUp,            // Decomposed multi-core coalesced W_forget/W_gain (6.0 KiB TGEM)
    PassGateDownNA,        // M > 32 0-B TGEM BF16 NA matmul2d rank-64 Down projection
    PassGateUpNA,          // M > 32 8.0 KiB 2-BF16 Ozaki-exact NA matmul2d Up projection + Safe FP32 gate
    PassGateNorm,          // Decomposed post-gate RMSNorm -> BF16 (32 B TGEM, M > 16 {256})
    PassGateNorm768,       // Decomposed post-gate RMSNorm -> BF16 (96 B TGEM, M <= 16 pure <3,24> {768})
    SConvAttn,             // attn_sconv [2304, 1, 4] (runs AFTER W_O, before post-attn residual)
    SConvMlp,              // mlp_sconv  [2304, 1, 4] (runs AFTER MoE, before post-mlp residual)
    SConvKVStaticValueNorm,// Local SWA k/v_sconv + gamma-free ValueNorm + KV write
    SConvKVDynamicValueNorm,// Global dynamic k/v_sconv + gamma-free ValueNorm + KV write
    RelPosClipAndSink,     // wr_du + q_l2_clip + rel_l2_clip + attn_sink_proj (M < 4)
    RelPosClipSinkNA,      // Fused M >= 4 NA matmul2d wr_du/attn_sink_proj + 4-SG bfloat4 Q clip (8 KiB TGEM)
    AttnSwaDecode40TG,     // 3:1 GQA 40-TG (8 KV heads x 5 splits) SWA decode
    AttnGlobalSplitK,      // Split-K Global attention decode
    AttnFlashPrefillNA,    // Chunked NA FlashAttention (<= 16 KiB TGEM; fuses sink + gate)
    AttnStageKvHalf,       // Once-per-visit SLC half KV staging into dead va_moe_slot_buf (0 B TGEM)
    AttnFlashPrefillStagedNA,// Zero-TG-barrier per-SG direct-SLC NA FlashAttention (15,056 B TGEM)
    AttnCascadeMultiAgentNA,// Per-row rel-logit Cascade Multi-Agent NA FlashAttention
    AttnSinkReduceAndGate, // Stage-2-only learned sink LSE reduce + output gate (M < 4 only)
    ResidualAddCommitAttn,    // Post-Attn FP32 residual update (M > 16 {256})
    ResidualAddCommitAttn768, // Post-Attn FP32 residual update (M <= 16 pure <3,24> {768})
    ResidualAddCommitMlp,     // Post-MoE FP32 residual update + block commit + prev_pass save + DSpark tap (M > 16 {256})
    ResidualAddCommitMlp768,  // Post-MoE FP32 residual update + block commit + prev_pass save + DSpark tap (M <= 16 pure <3,24> {768})
    RouterTop8,            // Parallel [M] Router GEMV + bias + deterministic Top-8 (x8)
    RouterTop8NA,          // M > 32 8.0 KiB (4 TGs/core) BF16 NA matmul2d Router + Top-8
    MoeBuildPlan,          // Single-TG [1,1,1] GPU indirect planner -> MoePlanHeader
    FinalNormAndTap,       // attn_res.output_query -> model.llm.norm -> bfloat hidden_b + tap slot 3

    // --- GEMM / Relaxed Library (MTLMathModeRelaxed, Fast) ---
    QkvgDecodeBf16,        // 128-TG balanced 64-row Q/G/K/V decode (exact)
    QkvgDecodeInt8G64,     // 128-TG balanced 64-row Q/G/K/V decode (turbo-safe)
    DenseGemmFp16NA,       // M > 32 NA matmul2d BF16xBF16 (16 KiB TGEM)
    DenseGemmInt8G64NA,    // M > 32 NA matmul2d INT8-g64 (16 KiB TGEM)
    DenseGemmFp16SmallNA,  // M in 2..32 8.0 KiB TGEM (4 TGs/core = 160 TGs/wave) BF16 NA
    DenseGemmInt8G64SmallNA,// M in 2..32 8.0 KiB TGEM (4 TGs/core = 160 TGs/wave) N_TILE=32 INT8-g64 NA
    DenseDequantInt8G64,   // turbo M >= 256: once-per-visit INT8-g64 -> BF16 Q/G/K/V or W_O into dead va_moe_slot_buf (0 B TGEM)
    WoDecodeBf16,
    WoDecodeInt8G64,
    LmHeadBf16,            // 201,088-padded FP32 logits + softcap 30.0 + >=200,058 -inf mask
    LmHeadInt8G64,
    LmHeadBf16NA,          // Batched (B_log >= 4) M_TILE={16,32,64} NA LM Head (exact BF16)
    LmHeadInt8G64NA,       // Batched (B_log >= 4) M_TILE={16,32,64} K=128 NA LM Head (turbo-safe INT8-g64)

    // MoE B=1..5 (2-pass coalesced 40-80 TG + atomic-free serial combine)
    MoeDecodeC2aNvfp4,
    MoeDecodeC2aMxfp8,
    MoeDecodeC2aInt8G64,
    MoeDecodeC2bCombineNvfp4,
    MoeDecodeC2bCombineMxfp8,
    MoeDecodeC2bCombineInt8G64,

    // MoE B>=6 / Prefill indirect regimes
    MoeGatherSortedIn,     // Pre-gather Hot moe_in rows into dead moe_slot_buf (zero-copy-A NA Hot MoE)
    MoeQuantizeArena3In,   // Dedicated Arena 3 once-per-slot Phase 1 (moe_in) & Phase 2 (h_ff in-place) INT8 quant
    MoeColdTgemSwiglu,
    MoeMediumSimdGemm,
    MoeHotNaFp16Nvfp4,
    MoeHotNaMxfp8,
    MoeHotNaInt8Mirror,    // Arena 3 row-wide INT8xINT8 NA matmul2d (M >= 64)
    MoeBatchedSerialCombine,

    // DSpark Draft (DFlare + Markov RNN, separate encoder loop, N==3 locked)
    DSparkTapFuse,
    DSparkQkvCtx,
    DSparkAttn,
    DSparkMlp,
    DSparkMarkovRnnStep,
    DSparkTop32kHeadW4,
    DSparkFull201kHead,

    // Runtime GGUF LoRA Adapter (Safe Library, 6th parallel compile unit; 0% no-LoRA overhead)
    LoraEmbedLookupNorm,
    LoraWoAdd,
    LoraMoeDownDecodeAdd,
    LoraMoeDownBatchedProj,
    LoraMoeDownBatchedAdd,

    Count
};

struct KernelSpec {
    KernelId id;
    const char* function_name;
    bool is_safe_library;
    Size3D required_tg; // Non-zero for CooperativeTensor / matmul2d kernels (e.g. {128,1,1})
};

[[nodiscard]] const KernelSpec& kernel_spec(KernelId id) noexcept;

struct PipelineRegistryConfig {
    std::filesystem::path shader_root = "shaders";
    std::filesystem::path archive_cache_dir;
    PrecisionProfile profile = PrecisionProfile::TurboSafe;
    bool enable_arena3_int8_mirror = false;
    bool enable_dspark = true;
    bool allow_partial_shaders = false; // Allow compiling subset of shaders during staged bring-up
};

class PipelineRegistry {
public:
    PipelineRegistry() noexcept = default;
    ~PipelineRegistry() = default;
    PipelineRegistry(PipelineRegistry&&) noexcept = default;
    PipelineRegistry& operator=(PipelineRegistry&&) noexcept = default;
    PipelineRegistry(const PipelineRegistry&) = delete;
    PipelineRegistry& operator=(const PipelineRegistry&) = delete;

    [[nodiscard]] static Result<PipelineRegistry> compile_from_directory(
        Metal4Device& device,
        const PipelineRegistryConfig& cfg);

    [[nodiscard]] static Result<PipelineRegistry> compile_from_sources(
        Metal4Device& device,
        std::string_view safe_source,
        std::string_view gemm_source,
        const PipelineRegistryConfig& cfg);

    [[nodiscard]] const ComputePipeline* find(KernelId id) const noexcept;
    [[nodiscard]] bool has(KernelId id) const noexcept { return find(id) != nullptr; }
    [[nodiscard]] size_t compiled_count() const noexcept;
    [[nodiscard]] LanguageVersion safe_msl_version() const noexcept { return safe_msl_version_; }
    [[nodiscard]] LanguageVersion gemm_msl_version() const noexcept { return gemm_msl_version_; }

    [[nodiscard]] const std::vector<std::string>& missing_kernels() const noexcept {
        return missing_kernels_;
    }

private:
    struct ShaderUnitSpec {
        std::string name;
        std::string source;
        bool is_safe = false;
    };

    [[nodiscard]] static Result<PipelineRegistry> compile_units_parallel(
        Metal4Device& device,
        const std::vector<ShaderUnitSpec>& units,
        const PipelineRegistryConfig& cfg);

    std::vector<ShaderCompiler> compilers_;
    std::vector<ShaderLibrary> libs_;
    LanguageVersion safe_msl_version_ = LanguageVersion::MSL_4_0;
    LanguageVersion gemm_msl_version_ = LanguageVersion::MSL_4_0;
    std::array<ComputePipeline, static_cast<size_t>(KernelId::Count)> pipelines_{};
    std::vector<std::string> missing_kernels_;
};

// -----------------------------------------------------------------------------
// Target Graph Execution Types (Consumed by Scheduler & CLI Bench)
// -----------------------------------------------------------------------------
enum class MoeRegime : uint8_t {
    Decode2PassCoalesced = 0, // B = 1..5 (40-80 TG C2a + C2b serial combine)
    BatchedIndirectSplit = 1, // B >= 6 / Prefill (cold/medium/hot indirect)
    PrefillArena3Int8Mirror = 2, // M >= 64 with optional Arena 3 calibrated INT8 mirror
};

// Per-sequence pinned GPU state addresses (populated from KVCacheManager / RadixPool)
struct SequenceSlotState {
    uint32_t seq_id = 0;
    uint32_t kv_seq_len = 0;          // Tokens already in KV cache BEFORE this step
    uint32_t num_new_tokens = 1;      // Tokens processed for this sequence in this step
    uint32_t shared_prefix_len = 0;   // Shared prefix length for Cascade Multi-Agent Attention
    GPUAddress va_swa_k = 0;          // 40 x SWA K rings
    GPUAddress va_swa_v = 0;          // 40 x SWA V rings
    GPUAddress va_swa_scales = 0;     // 40 x SWA K FP16 scales (0 if BF16)
    GPUAddress va_global_page_table = 0; // int32_t[max_pages]
    GPUAddress va_global_kv_pool = 0; // Base VA of Global K payload pages
    GPUAddress va_global_scale_pool = 0; // Base VA of Global K FP16 scale slab
    GPUAddress va_sconv_states = 0;   // All 48x4 = 192 per-visit BF16 SConv states (1,872 KiB)
    GPUAddress va_attn_res_state = 0; // Prior-pass residual block state
    // Separate V plane/scale pools for local KvPageMeta fallback (non-aliasing with K)
    GPUAddress va_swa_v_scales = 0;      // 40 x SWA V FP16 scales (0 if BF16)
    GPUAddress va_global_v_pool = 0;     // Base VA of Global V payload pages
    GPUAddress va_global_v_scale_pool = 0; // Base VA of Global V FP16 scale slab
};

// Optional Tier 1 Golden Parity & varloop Oscillation Inspection Hook
struct GoldenDumpData {
    bool capture_hidden_states = false; // Capture P0..P(N_visits-1) [M, 2304] FP32
    bool capture_router_top8 = false;   // Capture per-visit top-8 expert indices & weights
    bool capture_pass_end_states = false; // Capture end of each Core pass for rho_osc check
    std::vector<std::vector<float>> visit_hidden_states;   // [n_visits][M * 2304]
    std::vector<std::vector<uint32_t>> visit_router_topk;  // [n_visits][M * 8]
    std::vector<std::vector<float>> visit_router_weights;  // [n_visits][M * 8]
    std::vector<std::vector<float>> core_pass_end_states;  // [num_passes][M * 2304]
};

// Optional Zero-Overhead-When-Off Per-Stage GPU Timestamp Profile (MTL4CounterHeap Precise)
enum class ProfileStage : uint32_t {
    Embed = 0,
    AttnRes,
    PassGateAttn,
    Qkvg,
    RelPosSink,
    SConvKvStore,
    AttnSwa,
    AttnGlobal,
    AttnStage2,
    WoProj,
    SConvAttn,
    ResidualAttn,
    PassGateMlp,
    RouterTop8,
    MoeBuildPlan,
    MoeC2aNvfp4,
    MoeC2aLast4,
    MoeC2bNvfp4,
    MoeC2bLast4,
    MoeCold,
    MoeMedium,
    MoeHotNvfp4,
    MoeHotLast4,
    MoeSerialCombine,
    SConvMlp,
    ResidualMlp,
    FinalNorm,
    LmHead,
    Count
};

[[nodiscard]] const char* profile_stage_name(ProfileStage stage) noexcept;

struct TargetStageProfile {
    std::array<double, static_cast<size_t>(ProfileStage::Count)> stage_gpu_ms{};
    std::array<uint32_t, static_cast<size_t>(ProfileStage::Count)> stage_dispatches{};
    double total_stage_sum_ms = 0.0;
    double encoder_gpu_ms = 0.0;
    double commit_gpu_ms = 0.0;
    double cpu_stage_meta_ms = 0.0;
    double cpu_encode_ms = 0.0;
    double cpu_submit_wait_ms = 0.0;
    double cpu_logits_copy_ms = 0.0;
    double wall_step_ms = 0.0;
    uint32_t dispatches = 0;
    uint32_t barriers = 0;
    uint32_t steps_accumulated = 0;

    void accumulate(const TargetStageProfile& other) noexcept {
        for (size_t i = 0; i < stage_gpu_ms.size(); ++i) {
            stage_gpu_ms[i] += other.stage_gpu_ms[i];
            stage_dispatches[i] += other.stage_dispatches[i];
        }
        total_stage_sum_ms += other.total_stage_sum_ms;
        encoder_gpu_ms += other.encoder_gpu_ms;
        commit_gpu_ms += other.commit_gpu_ms;
        cpu_stage_meta_ms += other.cpu_stage_meta_ms;
        cpu_encode_ms += other.cpu_encode_ms;
        cpu_submit_wait_ms += other.cpu_submit_wait_ms;
        cpu_logits_copy_ms += other.cpu_logits_copy_ms;
        wall_step_ms += other.wall_step_ms;
        dispatches += other.dispatches;
        barriers += other.barriers;
        steps_accumulated += other.steps_accumulated;
    }
};

struct TargetBatchInput {
    std::span<const TokenId> token_ids;           // Flattened tokens across batch (M = size)
    std::span<const uint32_t> token_positions;    // Absolute KV position for each token [M]
    std::span<const uint32_t> token_seq_indices;  // Index into sequences[] for each token [M]
    std::span<const SequenceSlotState> sequences; // Active sequences in batch (B = size)
    std::span<const uint32_t> logit_token_indices;// Indices in [0..M) requiring LM Head FP32 logits

    uint32_t num_passes = ModelConfig::default_loop_passes; // N in [1..10]; DSpark requires N == 3
    bool capture_dspark_taps = true;              // Automatically forced false when num_passes != 3
    bool use_cascade_attention = false;           // Multi-agent shared-prefix Cascade NA Attention
    bool prefer_arena3_int8_mirror = true;        // Used iff Arena 3 loaded AND M >= 64

    // Optional prebuilt KvPageMeta GPU VA (from KVCacheManager; if 0, built from sequences[0])
    GPUAddress va_kv_meta = 0;

    // Optional ANE ViT multimodal splice (zero-copy IOSurface -> Metal GPUAddress)
    GPUAddress va_vision_embeddings = 0;
    std::span<const uint32_t> vision_token_positions; // Indices in token_ids where token == 200054

    GoldenDumpData* golden_dump = nullptr;        // Optional Tier 1 golden dump / varloop hook
    TargetStageProfile* stage_profile = nullptr;  // Opt-in per-stage GPU profiler (nullptr = zero overhead)
};

struct TargetExecutionTelemetry {
    double encoder_gpu_ms = 0.0;        // MTL4CounterHeap Relaxed start->end duration
    double commit_gpu_ms = 0.0;         // MTL4CommitFeedback duration
    uint32_t num_visits_executed = 0;
    uint32_t dispatches_encoded = 0;
    uint32_t barriers_encoded = 0;
    uint32_t batch_tokens = 0;
    uint32_t active_sequences = 0;
    MoeRegime moe_regime = MoeRegime::Decode2PassCoalesced;
    bool dspark_taps_captured = false;
    bool sconv_trace_captured = false;
    bool used_cascade_attention = false;
    bool used_arena3_int8_mirror = false;
    size_t scratchpad_bytes_used = 0;
    uint64_t estimated_dram_bytes = 0;
    double achieved_dram_gbs = 0.0;
    double dram_roofline_pct = 0.0;     // % of 614 GB/s
    double compute_roofline_pct = 0.0;  // % of 70 TFLOPS (FP16) / 120 TOPS (INT8)
    float varloop_last_pass_cosine = 1.0f; // Consecutive core-pass cosine (for rho_osc < 0 guard)
};

struct TargetStepResult {
    // Row-major [logit_token_indices.size(), ModelConfig::real_vocab_end] (FP32, >= 200058 -inf)
    std::vector<float> logits;
    uint32_t logit_rows = 0;
    uint32_t logit_vocab_stride = ModelConfig::padded_vocab_size;
    GPUAddress va_logits_gpu = 0;
    GPUAddress va_dspark_taps = 0;      // Valid iff telemetry.dspark_taps_captured == true
    uint64_t completion_event_value = 0;
    TargetExecutionTelemetry telemetry;
};

// Pure-CPU deterministic execution plan (also used by unit tests without live GPU)
struct TargetDispatchPlan {
    uint32_t num_passes = 3;
    uint32_t num_visits = 48;
    uint32_t total_tokens = 0;
    uint32_t logit_rows = 0;
    uint32_t dispatches_total = 0;
    uint32_t barriers_total = 0;
    MoeRegime moe_regime = MoeRegime::Decode2PassCoalesced;
    bool capture_dspark_taps = false;
    bool use_cascade_attention = false;
    bool use_arena3_int8_mirror = false;
    uint64_t estimated_dram_bytes = 0;
    std::vector<VisitScheduleEntry> visits;
};

struct TargetGraphConfig {
    PrecisionProfile profile = PrecisionProfile::TurboSafe;
    KVFormat kv_format = KVFormat::T1_FP8K_INT8V;
    uint32_t max_chunk_tokens = 1024;
    uint32_t max_logit_rows = 64;
    uint32_t max_loop_passes = ModelConfig::default_loop_passes; // Set 10 for varloop research
    uint32_t mtp_tap_index_mode = 1; // Default 1 (verified #50/#53): post-{V4,V22,V40} + post-norm(48)
    bool has_arena3_int8_mirror = false;
    GPUAddress va_global_descriptor = 0;
    GPUAddress va_layer_descriptors = 0; // Array of LayerDescriptor[num_layer_descriptors] (512 B each)
    uint32_t num_layer_descriptors = ModelConfig::n_visits; // 48 default, or 6+12*N+6 for varloop
};

class TargetGraph {
public:
    TargetGraph() noexcept = default;
    ~TargetGraph() = default;
    TargetGraph(TargetGraph&&) noexcept = default;
    TargetGraph& operator=(TargetGraph&&) noexcept = default;
    TargetGraph(const TargetGraph&) = delete;
    TargetGraph& operator=(const TargetGraph&) = delete;

    // Allocates static untracked scratchpad (<= 350 MiB), triple-buffered command ring,
    // and encoder-boundary CounterHeap on the provided Metal4Device.
    [[nodiscard]] static Result<TargetGraph> create(
        Metal4Device& device,
        CommandQueue& queue,
        const PipelineRegistry& registry,
        const TargetGraphConfig& cfg,
        ResidencySet* residency_set = nullptr);

    // Pure-CPU execution planner (validates N in [1..10], scratchpad ceiling, DSpark N==3 lock,
    // Arena 3 M>=64 gating, dispatch & barrier counts). Callable even without a live GPU!
    [[nodiscard]] static Result<TargetDispatchPlan> plan_step(
        const TargetGraphConfig& cfg,
        const TargetBatchInput& input);

    // Encodes all logical visits (48 for N=3, 6+12N+6 for varloop) inside ONE MTL4CommandBuffer
    // + ONE MTL4ComputeCommandEncoder with explicit intra-encoder barrier() on every RAW and
    // indirect-dispatch boundary, submits on the triple-buffered ring, and optionally signals
    // handoff_event for downstream DSpark / CPU overlap.
    [[nodiscard]] Result<TargetStepResult> execute_step(
        const TargetBatchInput& input,
        SharedEvent* handoff_event = nullptr,
        uint64_t handoff_signal_value = 0);

    [[nodiscard]] const TargetGraphConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const ScratchpadLayout& scratchpad() const noexcept { return scratch_layout_; }
    // Switch active LayerDescriptor array (e.g., from N=3 [48] to Ink5Loader::resolve_varloop_descriptors(N))
    void set_layer_descriptors(GPUAddress va_layer_descriptors, uint32_t count) noexcept {
        cfg_.va_layer_descriptors = va_layer_descriptors;
        cfg_.num_layer_descriptors = count;
    }
    // Attach or detach an optional runtime GGUF LoRA adapter (nullptr = 0% overhead)
    void set_lora(const LoraAdapter* lora) noexcept;
    [[nodiscard]] const LoraAdapter* lora() const noexcept { return lora_; }
    [[nodiscard]] GPUAddress dspark_tap_buffer_va() const noexcept;
    [[nodiscard]] GPUAddress logits_buffer_va() const noexcept;
    [[nodiscard]] const SharedEvent& ring_fence_event() const noexcept { return ring_.fence_event(); }

    // Zero-replay UMA SConv(k=4) rollback: reconstructs all 48 * 6656 * 3 BF16 shift states for
    // `accepted_run_len` accepted tokens from `pre_verify_snapshot` + the UMA pre-SConv trace.
    [[nodiscard]] bool reconstruct_sconv_state(
        uint8_t* dst_sconv_state,
        const uint8_t* pre_verify_snapshot,
        uint32_t step_num_tokens,
        uint32_t seq_tok_offset,
        uint32_t accepted_run_len) const noexcept;

    // Helper: compute cosine similarity between two FP32 vectors (for varloop rho_osc guard)
    [[nodiscard]] static float compute_cosine_similarity(
        std::span<const float> a,
        std::span<const float> b) noexcept;

private:
    TargetGraphConfig cfg_;
    ScratchpadLayout scratch_layout_;
    Metal4Device* device_ = nullptr;
    CommandQueue* queue_ = nullptr;
    const PipelineRegistry* registry_ = nullptr;
    ResidencySet* residency_set_ = nullptr;
    const LoraAdapter* lora_ = nullptr;
    TripleBufferedCommandRing ring_;
    MetalBuffer scratchpad_buf_;
    MetalBuffer descriptor_override_buf_; // Optional dynamic visit descriptors for N != 3
    CounterHeap counter_heap_;
    CounterHeap profile_counter_heap_;    // Lazily allocated ONLY when input.stage_profile != nullptr
    uint32_t counter_cursor_ = 0;
};

} // namespace octoling
