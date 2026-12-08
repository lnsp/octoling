#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "octoling/ink5_gpu_defs.h"
#include "octoling/types.hpp"

namespace octoling {

// Re-export C/MSL ABI GPU descriptor structs into namespace octoling
using ::DSparkLayerDescriptor;
using ::Ink5GlobalDescriptor;
using ::Ink5VisitArgs;
using ::KvPageMeta;
using ::LayerDescriptor;
using ::MoePlanHeader;

// =============================================================================
// .ink5 Container Profile, Arena, Sub-Region & Tensor Flags
// =============================================================================
enum Ink5ProfileFlags : uint64_t {
    INK5_FLAG_PROFILE_EXACT          = 1ULL << 0,
    INK5_FLAG_PROFILE_TURBO_SAFE     = 1ULL << 1,
    INK5_FLAG_HAS_ARENA3_INT8_MIRROR = 1ULL << 2,
    INK5_FLAG_HAS_DSPARK_MTP         = 1ULL << 3,
    INK5_FLAG_DSPARK_W4_BODY         = 1ULL << 4,
    INK5_FLAG_DSPARK_TOP32K_HEAD     = 1ULL << 5,
    INK5_FLAG_HAS_VISION             = 1ULL << 6,
    INK5_FLAG_LM_HEAD_PADDED_201088  = 1ULL << 7,
    INK5_FLAG_PRELUDE_FIRST_LAYOUT   = 1ULL << 8,
};

enum Ink5ArenaId : uint32_t {
    INK5_ARENA_0_CONTROL_DENSE = 0,
    INK5_ARENA_1_MOE_EXPERTS   = 1,
    INK5_ARENA_2_VISION        = 2,
    INK5_ARENA_3_INT8_MIRROR   = 3,
    INK5_MAX_ARENAS            = 8,
};

enum Ink5ArenaFlags : uint32_t {
    INK5_ARENA_FLAG_PRESENT       = 1u << 0,
    INK5_ARENA_FLAG_MLOCK         = 1u << 1,
    INK5_ARENA_FLAG_RESIDENCY_SET = 1u << 2,
    INK5_ARENA_FLAG_PRELUDE_FIRST = 1u << 3,
};

enum Ink5SubRegionId : uint32_t {
    INK5_SUB_0A_PROTECTED_FP32   = 0x0Au,
    INK5_SUB_0B_EMBEDDINGS_NORMS = 0x0Bu,
    INK5_SUB_0C_PRELUDE_L0_L5    = 0x0Cu,
    INK5_SUB_0D_CORE_L6_L17      = 0x0Du,
    INK5_SUB_0E_CODA_L18_L23     = 0x0Eu,
    INK5_SUB_0F_LM_HEAD_201088   = 0x0Fu,
    INK5_SUB_0G_DSPARK_MTP       = 0x10u,
    INK5_SUB_1A_PRELUDE_NVFP4    = 0x1Au,
    INK5_SUB_1B_CORE_NVFP4       = 0x1Bu,
    INK5_SUB_1C_CODA_NVFP4       = 0x1Cu,
    INK5_SUB_1D_CODA_8BIT        = 0x1Du,
    INK5_SUB_2A_VISION_TOWER     = 0x2Au,
    INK5_SUB_3A_PRELUDE_MIRROR   = 0x3Au,
    INK5_SUB_3B_CORE_MIRROR      = 0x3Bu,
    INK5_SUB_3C_CODA_MIRROR      = 0x3Cu,
};

enum Ink5SubRegionFlags : uint64_t {
    INK5_SUBFLAG_PRELUDE_BOOT_CRITICAL = 1ULL << 0,
    INK5_SUBFLAG_LOCKED_CONTROL_PLANE  = 1ULL << 1,
};

enum Ink5TensorFlags : uint32_t {
    INK5_TFLAG_LOCKED_CONTROL      = 1u << 0,
    INK5_TFLAG_INTERLEAVED_GATE_UP = 1u << 1,
    INK5_TFLAG_PADDED_ROWS         = 1u << 2,
    INK5_TFLAG_DERIVED             = 1u << 3,
};

// =============================================================================
// On-Disk Binary Header & Manifest Structures (Zero Implicit Padding)
// =============================================================================
inline constexpr size_t kInk5HeaderPageBytes = INK5_PAGE_BYTES;      // 16,384 B
inline constexpr size_t kInk5ManifestPages   = 12;                   // 192 KiB
inline constexpr size_t kInk5ManifestBytes   = kInk5ManifestPages * INK5_PAGE_BYTES; // 196,608 B
inline constexpr size_t kInk5ManifestMaxRecs = kInk5ManifestBytes / 128; // 1,536 records

struct alignas(8) Ink5ModelConfig {
    // Text LLM dimensions (64 B)
    uint32_t hidden_size;
    uint32_t num_physical_layers;
    uint32_t num_logical_visits;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t num_passes;
    uint32_t gate_rank;
    uint32_t vocab_size;
    uint32_t unpadded_vocab_size;
    uint32_t padded_lm_head_vocab;
    uint32_t num_attention_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t sliding_window_size;

    // SConv / AttnRes / MoE / Special Token IDs (64 B)
    uint32_t sconv_kernel_size;
    uint32_t n_layers_per_attn_res_blk;
    uint32_t n_routed_experts;
    uint32_t num_experts_per_tok;
    uint32_t intermediate_size;
    uint32_t nvfp4_layer_end;
    uint32_t local_layer_mask;
    uint32_t global_layer_mask;
    uint32_t model_max_length;
    uint32_t log_scaling_n_floor;
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    uint32_t image_token_id;
    uint32_t special_token_start;
    uint32_t special_token_count;
    uint32_t model_flags;

    // Float hyperparameters (48 B)
    float    rms_norm_eps;
    float    qk_l2_clip_threshold;
    float    rel_l2_clip_threshold;
    float    log_scaling_alpha;
    float    final_logit_softcapping;
    float    mlp_gate_softcap;
    float    mlp_up_softcap;
    float    route_scale;
    float    nvfp4_outer_scale_denom;
    float    mtp_rope_theta;
    float    vision_layer_norm_eps;
    float    _reserved_f32;

    // MTP / DSpark config (48 B)
    uint32_t mtp_num_layers;
    uint32_t mtp_intermediate_size;
    uint32_t mtp_block_size;
    uint32_t mtp_markov_rank;
    uint32_t mtp_local_layer_mask;
    uint32_t mtp_sliding_window_size;
    uint32_t mtp_target_layer_ids[4];
    uint32_t mtp_tap_index_mode;
    uint32_t mtp_top_k_head_vocab;

    // Vision Tower config (32 B)
    uint32_t vision_num_layers;
    uint32_t vision_hidden_size;
    uint32_t vision_num_heads;
    uint32_t vision_native_patch_size;
    uint32_t vision_adapter_merge_size;
    uint32_t vision_proj_hidden_dim;
    uint32_t vision_posemb_grid_size;
    uint32_t vision_temporal_patch_size;

    [[nodiscard]] static Ink5ModelConfig default_inkling2_mini() noexcept;
};
static_assert(sizeof(Ink5ModelConfig) == 256);

struct alignas(8) Ink5ArenaEntry {
    uint32_t arena_id;
    uint32_t flags;
    uint64_t file_offset;
    uint64_t byte_length;
    uint64_t payload_bytes;
    uint64_t prelude_prefix_bytes;
    uint64_t crc64;
    uint32_t record_start_idx;
    uint32_t record_count;
    uint64_t reserved;
};
static_assert(sizeof(Ink5ArenaEntry) == 64);

struct alignas(8) Ink5SubRegionEntry {
    uint32_t arena_id;
    uint32_t subregion_id;
    uint64_t arena_offset;
    uint64_t byte_length;
    uint64_t flags;
};
static_assert(sizeof(Ink5SubRegionEntry) == 32);

struct alignas(8) Ink5FileHeader {
    char               magic[4];
    uint32_t           format_version;
    uint32_t           header_bytes;
    uint32_t           page_size;
    uint64_t           profile_flags;
    uint64_t           total_file_bytes;
    uint64_t           manifest_file_offset;
    uint64_t           manifest_byte_length;
    uint32_t           manifest_record_count;
    uint32_t           manifest_record_stride;
    uint64_t           header_crc64;
    uint64_t           manifest_crc64;
    uint8_t            checkpoint_commit_ascii[40];
    uint8_t            config_sha256[32];
    uint32_t           num_arenas;
    uint32_t           num_subregions;
    Ink5ModelConfig    config;
    Ink5ArenaEntry     arenas[INK5_MAX_ARENAS];
    Ink5SubRegionEntry subregions[16];
    uint8_t            reserved[2664];
};
static_assert(sizeof(Ink5FileHeader) == 4096);

struct alignas(8) Ink5TensorRecord {
    char     name[80];
    uint32_t arena_id;
    uint32_t dtype_format;
    uint64_t arena_offset;
    uint64_t byte_size;
    uint32_t shape[4];
    uint32_t quant_group_size;
    uint32_t flags;
};
static_assert(sizeof(Ink5TensorRecord) == 128);

// =============================================================================
// Integrity & Numeric Conversion Utilities
// =============================================================================
[[nodiscard]] uint64_t crc64_xz(const void* data, size_t len, uint64_t seed = 0) noexcept;
[[nodiscard]] std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept;

[[nodiscard]] float    bf16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] uint16_t f32_to_bf16(float val) noexcept;
[[nodiscard]] float    f16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] uint16_t f32_to_f16(float val) noexcept;
[[nodiscard]] float    fp8_e4m3fn_to_f32(uint8_t bits) noexcept;
[[nodiscard]] float    ue8m0_to_f32(uint8_t bits) noexcept;
[[nodiscard]] float    fp4_e2m1_to_f32(uint8_t nibble) noexcept;

// =============================================================================
// Packet Packing & Unpacking Primitives (128 B Cacheline-Exact)
// =============================================================================

// NVFP4 32x64 packets (1,152 B = 9 CL): 1,024 B U8 packed nibbles + 128 B E4M3 [1,16] scales.
// Raw HF w13 rows are even/odd interleaved [gate_0, up_0, gate_1, up_1, ...]:
//   w13[2*r] = Gate row r, w13[2*r+1] = Up row r (r in 0..n_half-1).
// Output packs interleaved [Gate_pkt(n_blk, k_blk), Up_pkt(n_blk, k_blk)] pairs.
Status pack_nvfp4_32x64_w13(
    const uint8_t* w_packed, const uint8_t* scales_e4m3,
    uint32_t n_half, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept;

Status unpack_nvfp4_32x64_w13(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_half, uint32_t k_dim, uint8_t* w_packed_out, uint8_t* scales_e4m3_out) noexcept;

Status pack_nvfp4_32x64_w2(
    const uint8_t* w_packed, const uint8_t* scales_e4m3,
    uint32_t n_dim, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept;

Status unpack_nvfp4_32x64_w2(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_dim, uint32_t k_dim, uint8_t* w_packed_out, uint8_t* scales_e4m3_out) noexcept;

// MXFP8 64x64 packets (4,224 B = 33 CL): 4,096 B FP8 E4M3 + 128 B UE8M0 [1,32] per-row scales.
// Raw HF w13 rows are even/odd interleaved [gate_0, up_0, ...]; outputs [Gate_pkt, Up_pkt] pairs.
Status pack_mxfp8_64x64_w13(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t n_half, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept;

Status unpack_mxfp8_64x64_w13(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_half, uint32_t k_dim, uint8_t* w_fp8_out, uint8_t* scales_ue8m0_out) noexcept;

Status pack_mxfp8_64x64_w2(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t n_dim, uint32_t k_dim, uint8_t* dst, size_t dst_bytes) noexcept;

Status unpack_mxfp8_64x64_w2(
    const uint8_t* src, size_t src_bytes,
    uint32_t n_dim, uint32_t k_dim, uint8_t* w_fp8_out, uint8_t* scales_ue8m0_out) noexcept;

// INT8-g64 64x64 packets (4,224 B = 33 CL): 4,096 B symmetric int8 + 128 B FP16 per-row-per-g64 scales.
// If interleaved_gate_up is true, input rows [2*n_half] are even=Gate / odd=Up and output packs [Gate_pkt, Up_pkt].
Status quantize_pack_int8_g64_from_f32(
    const float* src_f32, uint32_t rows, uint32_t cols, bool interleaved_gate_up,
    uint8_t* dst, size_t dst_bytes) noexcept;

Status quantize_pack_int8_g64_from_bf16(
    const uint16_t* src_bf16, uint32_t rows, uint32_t cols, uint32_t valid_rows,
    bool interleaved_gate_up, uint8_t* dst, size_t dst_bytes) noexcept;

Status quantize_pack_int8_g64_from_mxfp8(
    const uint8_t* w_fp8, const uint8_t* scales_ue8m0,
    uint32_t rows, uint32_t cols, bool interleaved_gate_up,
    uint8_t* dst, size_t dst_bytes) noexcept;

// Dequantizes INT8-g64 packets to F32 [rows, cols].
// When interleaved_gate_up is true, outputs [Gate(0..rows/2-1); Up(rows/2..rows-1)].
Status dequantize_int8_g64_to_f32(
    const uint8_t* src, size_t src_bytes, uint32_t rows, uint32_t cols,
    bool interleaved_gate_up, float* dst_f32) noexcept;

// W4-g64 64x64 packets (2,176 B = 17 CL): 2,048 B signed INT4 [-7..+7] (two nibbles/byte, low=even) + 128 B FP16 scales.
Status quantize_pack_w4_g64_from_bf16(
    const uint16_t* src_bf16, uint32_t rows, uint32_t cols,
    uint8_t* dst, size_t dst_bytes) noexcept;

Status dequantize_w4_g64_to_f32(
    const uint8_t* src, size_t src_bytes, uint32_t rows, uint32_t cols,
    float* dst_f32) noexcept;

// Arena 3 Calibrated Row-Wide INT8 Mirror (L0..L19 NVFP4 -> [rows, cols] int8 + [rows] f32 row scale).
// When split_even_odd_gate_up is true (w13), splits raw HF even=Gate / odd=Up into
// contiguous [Gate(0..rows/2-1); Up(rows/2..rows-1)].
Status quantize_pack_arena3_row_wide_from_nvfp4(
    const uint8_t* w_packed, const uint8_t* scales_e4m3, float outer_scale,
    uint32_t rows, uint32_t cols, bool split_even_odd_gate_up,
    uint8_t* dst, size_t dst_bytes) noexcept;

Status dequantize_arena3_row_wide_to_f32(
    const uint8_t* src, size_t src_bytes, uint32_t rows, uint32_t cols,
    float* dst_f32) noexcept;

// =============================================================================
// Offline HF Safetensors -> .ink5 Packer API
// =============================================================================
struct Ink5PackOptions {
    std::string      model_dir;                     // Directory containing config.json, model-*.safetensors, mtp.safetensors
    std::string      output_path;                   // Destination .ink5 path (ignored when dry_run == true)
    PrecisionProfile profile              = PrecisionProfile::Exact;
    bool             prefill_int8_mirror  = false;  // Emit Optional Arena 3
    bool             dspark_w4            = true;   // In turbo-safe: W4-g64 DSpark body + Top-32k head
    bool             compute_arena_crcs   = false;  // Compute full Arena CRC-64s (header+manifest CRC always computed)
    bool             dry_run              = false;  // Parse + plan + verify all offsets without writing output file
    bool             verify_after_write   = false;  // Run Ink5Loader verification after writing
    uint32_t         num_threads          = 0;      // 0 = auto (std::thread::hardware_concurrency)
    uint32_t         mtp_tap_index_mode   = 1;      // 1 (default, verified #50) = {V4,V22,V40}+post-norm(48); 0 = {V5,V23,V41}+post-norm(48)
};

struct Ink5PackStats {
    Ink5FileHeader header{};
    std::vector<Ink5TensorRecord> records;
    uint64_t       prelude_boot_bytes = 0;
    double         elapsed_seconds    = 0.0;
};

[[nodiscard]] Result<Ink5PackStats> pack_hf_to_ink5(const Ink5PackOptions& opts);

} // namespace octoling
