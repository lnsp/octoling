#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace octoling {

using GPUAddress = uint64_t;
using TokenId = int32_t;
using VisitId = uint32_t;
using LayerId = uint32_t;

// -----------------------------------------------------------------------------
// Apple Silicon / M5 Max Memory & Cache Geometry
// -----------------------------------------------------------------------------
inline constexpr size_t kPageSize = 16384;       // 16 KiB Apple Silicon VM page
inline constexpr size_t kCachelineSize = 128;    // 128 B SLC cacheline
inline constexpr size_t kMaxTGEMBytes = 32768;   // 32 KiB GPU threadgroup memory / core
inline constexpr uint32_t kM5MaxGpuCores = 40;   // Unbinned 128 GB M5 Max GPU core count

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

[[nodiscard]] constexpr bool is_aligned(size_t value, size_t alignment) noexcept {
    return (value & (alignment - 1)) == 0;
}

// -----------------------------------------------------------------------------
// Error / Result Handling (C++23 std::expected)
// -----------------------------------------------------------------------------
enum class ErrorCode : uint32_t {
    Ok = 0,
    InvalidArgument,
    NotFound,
    IoError,
    AlignmentError,
    OutOfMemory,
    DeviceUnavailable,
    CompileError,
    PipelineError,
    RuntimeError,
    Timeout,
    Unsupported,
};

struct Error {
    ErrorCode code = ErrorCode::RuntimeError;
    std::string message;
};

template <typename T>
using Result = std::expected<T, Error>;

using Status = std::expected<void, Error>;

[[nodiscard]] inline std::unexpected<Error> make_error(ErrorCode code, std::string msg) {
    return std::unexpected<Error>(Error{code, std::move(msg)});
}

// -----------------------------------------------------------------------------
// Core Numerics, Storage, Hardware & Metal 4 Enums (Zero ObjC Leakage)
// -----------------------------------------------------------------------------
enum class DType : uint8_t {
    BF16 = 0,
    FP16,
    FP32,
    INT8,
    UINT8,
    INT32,
    FP8_E4M3,
    FP8_E5M2,
    FP8_UE8M0,
    NVFP4_E2M1,
    INT4,
};

[[nodiscard]] constexpr uint32_t dtype_bits(DType dt) noexcept {
    switch (dt) {
        case DType::NVFP4_E2M1:
        case DType::INT4:
            return 4;
        case DType::INT8:
        case DType::UINT8:
        case DType::FP8_E4M3:
        case DType::FP8_E5M2:
        case DType::FP8_UE8M0:
            return 8;
        case DType::BF16:
        case DType::FP16:
            return 16;
        case DType::FP32:
        case DType::INT32:
            return 32;
    }
    return 0;
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::BF16:       return "BF16";
        case DType::FP16:       return "FP16";
        case DType::FP32:       return "FP32";
        case DType::INT8:       return "INT8";
        case DType::UINT8:      return "UINT8";
        case DType::INT32:      return "INT32";
        case DType::FP8_E4M3:   return "FP8_E4M3";
        case DType::FP8_E5M2:   return "FP8_E5M2";
        case DType::FP8_UE8M0:  return "FP8_UE8M0";
        case DType::NVFP4_E2M1: return "NVFP4_E2M1";
        case DType::INT4:       return "INT4";
    }
    return "UNKNOWN";
}

enum class PrecisionProfile : uint8_t {
    Exact = 0,      // Official NVFP4 L0-L19 + MXFP8 L20-L23 + BF16 Attn & LM Head
    TurboSafe = 1,  // Official NVFP4 L0-L19 + INT8-g64 Coda/Attn/LM Head, BF16/FP32 control plane
};

enum class KVFormat : uint8_t {
    T1_FP8K_INT8V = 0, // Default: 16 KiB-exact K-FP8 E4M3 + V-INT8 + FP16 scale slab (16.25 KiB/tok)
    BF16 = 1,          // Reference lossless BF16 (32.0 KiB/tok)
};

enum class ThermalState : uint8_t {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3,
};

enum class HostMachineClass : uint8_t {
    Unknown = 0,
    MacBookPro16 = 1,
    MacStudio = 2,
    MacBookPro14 = 3,
};

enum class MathMode : uint8_t {
    Safe = 0,
    Relaxed = 1,
    Fast = 2,
};

enum class LanguageVersion : uint8_t {
    MSL_4_0 = 0,
    MSL_4_1 = 1,
};

enum class TimestampGranularity : uint8_t {
    Relaxed = 0, // Encoder-boundary timestamps (zero pass-splitting penalty)
    Precise = 1, // Fine-grained timestamps (microbenchmarking / profiling)
};

enum class BufferStorageMode : uint8_t {
    Shared = 0,  // CPU + GPU coherent unified memory
    Private = 1, // GPU-only private memory (heaps / scratchpad / KV slabs)
};

enum class VisibilityOptions : uint32_t {
    None = 0,
    Device = 1u << 0,
    ResourceAlias = 1u << 1,
};

[[nodiscard]] constexpr VisibilityOptions operator|(VisibilityOptions a, VisibilityOptions b) noexcept {
    return static_cast<VisibilityOptions>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

enum class PipelineStage : uint64_t {
    Dispatch = 1ull << 0,
    Blit = 1ull << 1,
    AccelerationStructure = 1ull << 2,
    MachineLearning = 1ull << 3,
};

[[nodiscard]] constexpr PipelineStage operator|(PipelineStage a, PipelineStage b) noexcept {
    return static_cast<PipelineStage>(static_cast<uint64_t>(a) | static_cast<uint64_t>(b));
}

struct Size3D {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;

    constexpr bool operator==(const Size3D&) const noexcept = default;
};

// -----------------------------------------------------------------------------
// Ground-Truth Inkling 2 Mini Configuration (verified against docs/model_ground_truth.md)
// -----------------------------------------------------------------------------
struct ModelConfig {
    // Backbone geometry
    static constexpr uint32_t d_model = 2304;
    static constexpr uint32_t n_layers = 24;
    static constexpr uint32_t core_start = 6;
    static constexpr uint32_t core_end = 18;           // [6, 18) = 12 physical core layers
    static constexpr uint32_t default_loop_passes = 3; // N == 3 locked for DSpark
    static constexpr uint32_t n_visits = 48;           // 6 prelude + 3*12 core + 6 coda

    // Hybrid 5:1 Attention geometry (NO RoPE in main LLM)
    static constexpr uint32_t n_heads = 24;
    static constexpr uint32_t n_kv_heads = 8;
    static constexpr uint32_t gqa_group_size = n_heads / n_kv_heads; // 3
    static constexpr uint32_t head_dim = 128;
    static constexpr uint32_t q_dim = n_heads * head_dim;            // 3072
    static constexpr uint32_t kv_dim = n_kv_heads * head_dim;        // 1024
    static constexpr uint32_t d_rel = 16;
    static constexpr uint32_t rel_extent = 1024;
    static constexpr uint32_t swa_window = 1024;
    static constexpr uint32_t n_global_layers = 4;     // Physical L5, L11, L17, L23
    static constexpr uint32_t n_global_visits = 8;     // L5(1) + L11(3) + L17(3) + L23(1)
    static constexpr uint32_t n_swa_visits = 40;       // 48 - 8

    // Residual, SConv & Cross-Pass Controller geometry
    static constexpr uint32_t n_layers_per_attn_res_block = 6;
    static constexpr uint32_t sconv_kernel_size = 4;
    static constexpr uint32_t sconv_per_layer = 4;     // attn_sconv, mlp_sconv, k_sconv, v_sconv
    static constexpr uint32_t sconv_channels_per_visit = d_model + d_model + kv_dim + kv_dim; // 6656
    static constexpr uint32_t pass_gate_rank = 64;
    static constexpr uint32_t pass_gate_in_dim = 2 * d_model; // 4608

    // Sparse MoE geometry
    static constexpr uint32_t n_experts = 128;
    static constexpr uint32_t top_k = 8;
    static constexpr uint32_t n_shared_experts = 0;
    static constexpr uint32_t d_ff = 1152;
    static constexpr uint32_t nvfp4_layer_end = 20;    // L0..L19 NVFP4 experts
    static constexpr uint32_t mxfp8_layer_start = 20;  // L20..L23 MXFP8 experts
    static constexpr uint32_t nvfp4_block_size = 16;
    static constexpr float nvfp4_outer_scale_denom = 2688.0f; // 448 * 6
    static constexpr uint32_t mxfp8_block_size = 32;          // Per-row [1, 32] UE8M0

    // Vocabulary & Special Tokens (CRITICAL: 0..199997 BPE, 199998..200057 special, 200058..201023 unmapped pad!)
    static constexpr uint32_t real_bpe_vocab_size = 199998;
    static constexpr uint32_t special_vocab_start = 199998;
    static constexpr uint32_t special_vocab_count = 60;
    static constexpr uint32_t real_vocab_end = 200058;     // unpadded_vocab_size; mask >= 200058 to -inf!
    static constexpr uint32_t vocab_size = 201024;         // checkpoint embed/unembed rows
    static constexpr uint32_t vocab_padding_count = vocab_size - real_vocab_end; // 966 non-zero padded rows
    static constexpr uint32_t padded_vocab_size = 201088;  // 128-aligned kernel pad for LM head

    // Key Special Token IDs
    static constexpr TokenId pad_token_id = 199999;        // <|endoftext|>
    static constexpr TokenId eos_token_id = 200006;        // <|content_model_end_sampling|>
    static constexpr TokenId end_message_token_id = 200010;// <|end_message|>
    static constexpr TokenId image_token_id = 200054;      // <|unused_200054|>

    // Context & Mandatory Numerics
    static constexpr uint32_t max_seq_len = 1048576;       // 1M tokens
    static constexpr float rms_norm_eps = 1e-6f;
    static constexpr float final_logit_softcapping = 30.0f;
    static constexpr float mlp_gate_softcap = 4.0f;
    static constexpr float mlp_up_softcap = 25.0f;
    static constexpr float route_scale = 8.0f;
    static constexpr float qk_l2_clip_threshold = 22.627416997969522f; // 16 * sqrt(2)
    static constexpr float rel_l2_clip_threshold = 8.0f;
    static constexpr uint32_t log_scaling_n_floor = 8192;
    static constexpr float log_scaling_alpha = 0.1f;

    [[nodiscard]] static constexpr uint32_t total_visits(uint32_t num_passes = default_loop_passes) noexcept {
        return core_start + (core_end - core_start) * num_passes + (n_layers - core_end);
    }

    [[nodiscard]] static constexpr bool is_global_layer(LayerId physical_layer) noexcept {
        return physical_layer == 5 || physical_layer == 11 || physical_layer == 17 || physical_layer == 23;
    }

    [[nodiscard]] static constexpr bool is_core_layer(LayerId physical_layer) noexcept {
        return physical_layer >= core_start && physical_layer < core_end;
    }

    [[nodiscard]] static constexpr LayerId visit_to_physical_layer(
        VisitId visit, uint32_t num_passes = default_loop_passes) noexcept
    {
        if (visit < core_start) {
            return visit;
        }
        const uint32_t core_len = core_end - core_start;
        const uint32_t core_total = core_len * num_passes;
        if (visit < core_start + core_total) {
            return core_start + ((visit - core_start) % core_len);
        }
        return core_end + (visit - core_start - core_total);
    }

    // Returns pass index: 0 for Prelude / Core Pass 1 / Coda; 1 for Core Pass 2; 2 for Core Pass 3; etc.
    [[nodiscard]] static constexpr uint32_t visit_to_pass_index(
        VisitId visit, uint32_t num_passes = default_loop_passes) noexcept
    {
        if (visit < core_start) return 0;
        const uint32_t core_len = core_end - core_start;
        const uint32_t core_total = core_len * num_passes;
        if (visit < core_start + core_total) {
            return (visit - core_start) / core_len;
        }
        return 0;
    }

    // Global layers use 3 distinct Q/K/V inputs in ALL passes; looped core layers also split in passes >= 1.
    [[nodiscard]] static constexpr bool visit_uses_3_input_qkv(
        VisitId visit, uint32_t num_passes = default_loop_passes) noexcept
    {
        const LayerId phys = visit_to_physical_layer(visit, num_passes);
        return is_global_layer(phys) || visit_to_pass_index(visit, num_passes) > 0;
    }
};

// DSpark / MTP Draft Model Geometry (mtp.safetensors: DFlare + Markov RNN)
struct MtpConfig {
    static constexpr uint32_t d_model = 2304;
    static constexpr uint32_t n_layers = 3;
    static constexpr uint32_t n_heads = 24;
    static constexpr uint32_t n_kv_heads = 8;
    static constexpr uint32_t head_dim = 128;
    static constexpr uint32_t d_ff = 9216;
    static constexpr float rms_norm_eps = 1e-6f;
    static constexpr float rope_theta = 1000000.0f;
    static constexpr uint32_t swa_window = 1024;
    static constexpr uint32_t block_size = 8;
    static constexpr uint32_t markov_rank = 256;
    static constexpr uint32_t top32k_vocab = 32768;
    static constexpr std::array<uint32_t, 2> local_layer_ids = {0, 2};
    // Verified SGLang pre-visit tap indices: entering V5 (post-V4), entering V23 (post-V22),
    // entering V41 (post-V40), and 48 = post-final-norm (inkling_final_norm_tap, NOT raw V47).
    static constexpr std::array<uint32_t, 4> target_layer_ids = {5, 23, 41, 48};
    static constexpr std::array<uint32_t, 3> in_visit_tap_post_ids = {4, 22, 40};
    static constexpr uint32_t post_final_norm_tap_slot = 3;
};

// 23-Layer Vision Tower Geometry (Arena 2 / ANE ViT)
struct VisionConfig {
    static constexpr uint32_t hidden_size = 1024;
    static constexpr uint32_t n_layers = 23;
    static constexpr uint32_t n_heads = 16;
    static constexpr uint32_t native_patch_size = 20;
    static constexpr uint32_t adapter_merge_size = 2;
    static constexpr uint32_t projection_hidden_dim = 4096;
    static constexpr uint32_t text_hidden_size = 2304;
    static constexpr uint32_t posemb_grid_size = 32;
    static constexpr float layer_norm_eps = 1e-5f;
};

} // namespace octoling
