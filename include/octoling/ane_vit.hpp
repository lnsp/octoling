#pragma once

#include "octoling/metal4_hal.hpp"
#include "octoling/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace octoling {

// =============================================================================
// Pillar 4: 16-Core ANE 4-Bucket 23-Layer Vision Tower (Zero ObjC Leakage)
// Ground-Truth Reconciled against docs/model_ground_truth.md (422 BF16 tensors):
//   - native_patch_size = 20 -> patch_dim = 3 * 20 * 20 = 1,200
//   - hidden_size = 1024, 23 ViT layers, 16 heads (head_dim = 64), mlp_ratio = 4.0
//   - ln_pre + LayerScale (ls_1.gamma, ls_2.gamma) + 2x2 spatial merger (4096)
//   - bias-free projector: proj_in [4096, 4096] -> proj_out [2304, 4096]
//   - 4 static-shape CoreML ANE buckets: {256, 1024, 2048, 4096} patches
//   - Zero-copy CVPixelBuffer (IOSurface) -> MetalBuffer bridge for concurrent
//     ANE ViT + GPU text-prefix prefill overlap, plus Arena-2 CPU fallback.
// =============================================================================

inline constexpr uint32_t kVitPatchSize       = VisionConfig::native_patch_size;   // 20
inline constexpr uint32_t kVitPatchDim        = 3u * kVitPatchSize * kVitPatchSize; // 1,200
inline constexpr uint32_t kVitHiddenDim       = VisionConfig::hidden_size;         // 1,024
inline constexpr uint32_t kVitNumLayers       = VisionConfig::n_layers;            // 23
inline constexpr uint32_t kVitNumHeads        = VisionConfig::n_heads;             // 16
inline constexpr uint32_t kVitHeadDim         = kVitHiddenDim / kVitNumHeads;      // 64
inline constexpr uint32_t kVitMlpDim          = 4096u;                             // mlp_ratio=4.0
inline constexpr uint32_t kVitPosEmbGrid      = VisionConfig::posemb_grid_size;    // 32 (32x32=1024)
inline constexpr uint32_t kVitMergeSize       = VisionConfig::adapter_merge_size;  // 2 (2x2 merge)
inline constexpr uint32_t kVitProjHiddenDim   = VisionConfig::projection_hidden_dim; // 4,096
inline constexpr uint32_t kVitOutDim          = VisionConfig::text_hidden_size;    // 2,304
inline constexpr float    kVitLayerNormEps    = VisionConfig::layer_norm_eps;      // 1e-5f
inline constexpr uint32_t kVitNumCheckptTensors = 422u;

enum class VitBucket : uint32_t {
    P256  = 256u,
    P1024 = 1024u,
    P2048 = 2048u,
    P4096 = 4096u,
};

inline constexpr std::array<VitBucket, 4> kAllVitBuckets = {
    VitBucket::P256,
    VitBucket::P1024,
    VitBucket::P2048,
    VitBucket::P4096,
};

[[nodiscard]] constexpr VitBucket select_vit_bucket(uint32_t num_patches) noexcept {
    if (num_patches <= 256u)  return VitBucket::P256;
    if (num_patches <= 1024u) return VitBucket::P1024;
    if (num_patches <= 2048u) return VitBucket::P2048;
    return VitBucket::P4096;
}

[[nodiscard]] constexpr size_t vit_bucket_index(VitBucket bucket) noexcept {
    switch (bucket) {
        case VitBucket::P256:  return 0u;
        case VitBucket::P1024: return 1u;
        case VitBucket::P2048: return 2u;
        case VitBucket::P4096: return 3u;
    }
    return 3u;
}

[[nodiscard]] constexpr uint32_t vit_bucket_merged_tokens(VitBucket bucket) noexcept {
    return static_cast<uint32_t>(bucket) / (kVitMergeSize * kVitMergeSize);
}

// -----------------------------------------------------------------------------
// Image Input & Patchification (Pure C++23, Aspect-Ratio Preserving, 2x2 Ordered)
// -----------------------------------------------------------------------------
struct ImageInput {
    uint32_t             width    = 0;
    uint32_t             height   = 0;
    uint32_t             channels = 3; // 3 (RGB8) or 4 (RGBA8, alpha ignored)
    std::vector<uint8_t> pixels;       // Row-major [height][width][channels], uint8 [0..255]
};

struct PatchifiedImage {
    uint32_t              orig_width          = 0;
    uint32_t              orig_height         = 0;
    uint32_t              resized_width       = 0; // Multiple of 40 (= 2 * native_patch_size)
    uint32_t              resized_height      = 0; // Multiple of 40
    uint32_t              grid_h              = 0; // Even, >= 2
    uint32_t              grid_w              = 0; // Even, >= 2
    uint32_t              valid_patches       = 0; // grid_h * grid_w <= 4096
    uint32_t              valid_merged_tokens = 0; // valid_patches / 4
    VitBucket             bucket              = VitBucket::P256;

    // Patches arranged in 2x2 spatial-merge blocks so CoreML merger is a static reshape [1, P/4, 4096].
    // Pixel normalization matches processor_config.json: (px / 255.0 - 0.5) / 0.5 = px / 127.5 - 1.0.
    std::vector<uint16_t> patches_fp16;   // [bucket * 1200]
    std::vector<uint16_t> pos_embed_fp16; // [bucket * 1024] (2D bilinearly interpolated from 32x32 table)
    std::vector<uint16_t> attn_mask_fp16; // [bucket + 1] (0.0 for CLS+valid, -65504.0 for padded slots)
};

// Resizes (if needed to align to 40px and stay <= 4096 patches), normalizes, extracts 20x20 RGB patches
// in 2x2 merge-group order, selects the static ANE bucket, and computes 2D-interpolated pos_embed.
// pos_embed_table_fp32 may be empty (produces zero pos_embed) or [32 * 32 * 1024] FP32.
[[nodiscard]] Result<PatchifiedImage> patchify_image(
    const ImageInput& image,
    std::span<const float> pos_embed_table_fp32 = {});

// -----------------------------------------------------------------------------
// Optional Zero-Copy IOSurface <-> Metal Buffer Surface Handle
// Wraps an IOSurface-backed CVPixelBufferRef (kCVPixelFormatType_OneComponent16Half).
// -----------------------------------------------------------------------------
class ZeroCopyIOSurfaceBuffer {
public:
    struct Impl;

    ZeroCopyIOSurfaceBuffer() noexcept;
    explicit ZeroCopyIOSurfaceBuffer(std::unique_ptr<Impl> impl) noexcept;
    ~ZeroCopyIOSurfaceBuffer();
    ZeroCopyIOSurfaceBuffer(ZeroCopyIOSurfaceBuffer&&) noexcept;
    ZeroCopyIOSurfaceBuffer& operator=(ZeroCopyIOSurfaceBuffer&&) noexcept;
    ZeroCopyIOSurfaceBuffer(const ZeroCopyIOSurfaceBuffer&) = delete;
    ZeroCopyIOSurfaceBuffer& operator=(const ZeroCopyIOSurfaceBuffer&) = delete;

    // Allocates an IOSurface-backed CVPixelBuffer of [rows, cols] FP16 elements.
    // If device != nullptr && device->valid(), bridges the IOSurface base address to Metal
    // via newBufferWithBytesNoCopy: with zero memory copy.
    [[nodiscard]] static Result<ZeroCopyIOSurfaceBuffer> create_fp16(
        uint32_t rows,
        uint32_t cols,
        Metal4Device* device = nullptr,
        std::string_view label = {});

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] uint32_t rows() const noexcept;
    [[nodiscard]] uint32_t cols() const noexcept;
    [[nodiscard]] size_t   bytes_per_row() const noexcept;
    [[nodiscard]] size_t   alloc_bytes() const noexcept;
    [[nodiscard]] bool     is_iosurface_backed() const noexcept;
    [[nodiscard]] bool     has_metal_bridge() const noexcept;
    [[nodiscard]] bool     used_zero_copy_metal_bridge() const noexcept;
    [[nodiscard]] const MetalBuffer& metal_buffer() const noexcept;
    [[nodiscard]] GPUAddress gpu_address() const noexcept { return metal_buffer().gpu_address(); }

    // Safe scoped CPU read/write access (locks/unlocks IOSurface around the copy; never call while ANE runs).
    [[nodiscard]] Status write_fp16_rows(std::span<const uint16_t> src_packed_rows);
    [[nodiscard]] Result<std::vector<uint16_t>> read_fp16_rows(uint32_t num_rows) const;

    [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }
    [[nodiscard]] Impl*       impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Optional Arena-2 BF16 Weight View (for CPU/GPU Fallback Before CoreML Export)
// -----------------------------------------------------------------------------
struct Arena2VitLayerWeights {
    const uint16_t* ln_1_weight = nullptr; // [1024] BF16
    const uint16_t* ln_1_bias   = nullptr; // [1024] BF16
    const uint16_t* q_weight    = nullptr; // [1024, 1024] BF16
    const uint16_t* q_bias      = nullptr; // [1024] BF16
    const uint16_t* k_weight    = nullptr; // [1024, 1024] BF16
    const uint16_t* k_bias      = nullptr; // [1024] BF16
    const uint16_t* v_weight    = nullptr; // [1024, 1024] BF16
    const uint16_t* v_bias      = nullptr; // [1024] BF16
    const uint16_t* out_weight  = nullptr; // [1024, 1024] BF16
    const uint16_t* out_bias    = nullptr; // [1024] BF16
    const uint16_t* ls_1_gamma  = nullptr; // [1024] BF16
    const uint16_t* ln_2_weight = nullptr; // [1024] BF16
    const uint16_t* ln_2_bias   = nullptr; // [1024] BF16
    const uint16_t* c_fc_weight = nullptr; // [4096, 1024] BF16
    const uint16_t* c_fc_bias   = nullptr; // [4096] BF16
    const uint16_t* c_proj_weight = nullptr; // [1024, 4096] BF16
    const uint16_t* c_proj_bias = nullptr; // [1024] BF16
    const uint16_t* ls_2_gamma  = nullptr; // [1024] BF16
};

struct Arena2WeightsView {
    const uint16_t* class_embedding        = nullptr; // [1024] BF16
    const uint16_t* cls_position_embedding = nullptr; // [1024] BF16
    const uint16_t* patch_embedding_weight = nullptr; // [1024, 1200] BF16
    const uint16_t* position_embedding     = nullptr; // [1024, 1024] BF16 (32x32 grid)
    const uint16_t* ln_pre_weight          = nullptr; // [1024] BF16
    const uint16_t* ln_pre_bias            = nullptr; // [1024] BF16
    uint32_t        num_layers             = kVitNumLayers;
    const Arena2VitLayerWeights* layers    = nullptr; // [num_layers]
    const uint16_t* proj_in_weight         = nullptr; // [4096, 4096] BF16
    const uint16_t* proj_out_weight        = nullptr; // [2304, 4096] BF16

    [[nodiscard]] bool valid() const noexcept {
        return class_embedding && cls_position_embedding && patch_embedding_weight &&
               ln_pre_weight && ln_pre_bias && layers && num_layers > 0 &&
               proj_in_weight && proj_out_weight;
    }
};

// -----------------------------------------------------------------------------
// ANE Vision Tower Runtime (CoreML MLComputeUnitsCPUAndNeuralEngine + Fallbacks)
// -----------------------------------------------------------------------------
enum class VitBackend : uint8_t {
    AneCoreML          = 0, // Compiled .mlmodelc running on 16-Core ANE
    Arena2CpuFallback  = 1, // Direct BF16/FP32 Arena-2 ViT execution when .mlmodelc unavailable
    MockFallback       = 2, // Deterministic lightweight fallback (unit tests / no weights loaded)
};

struct AneHardwareInfo {
    bool                 ane_available        = false;
    int32_t              ane_core_count       = 0;
    std::array<bool, 4>  bucket_models_loaded = {false, false, false, false};
};

struct AneVitConfig {
    // Directory containing inkling2_vit_p{256,1024,2048,4096}.mlmodelc (or .mlpackage)
    // plus optional position_embedding.f16 ([32, 32, 1024] FP16).
    std::filesystem::path model_dir;
    bool                  require_ane                 = false;
    bool                  allow_mock_fallback         = true;
    bool                  enable_iosurface_zero_copy  = true;
    // Output dtype presented by VitOutput::gpu_address().
    // DType::BF16 (default) matches inkling_embed_lookup_norm (`device const bfloat* vision_embeds`),
    // while DType::FP16 exposes the raw CoreML ANE IOSurface zero-copy FP16 buffer directly.
    DType                 gpu_output_dtype            = DType::BF16;
};

struct VitOutput {
    VitBucket               bucket                   = VitBucket::P256;
    uint32_t                valid_merged_tokens      = 0;
    uint32_t                bucket_merged_tokens     = 0;
    uint32_t                hidden_dim               = kVitOutDim;
    DType                   gpu_output_dtype         = DType::BF16;
    VitBackend              backend                  = VitBackend::MockFallback;
    bool                    used_zero_copy_iosurface = false;
    double                  latency_ms               = 0.0;

    // Native FP16 IOSurface-backed output (zero-copy ANE -> MetalBuffer when packed & page-aligned)
    ZeroCopyIOSurfaceBuffer surface_output;

    // Optional BF16 MetalBuffer matching inkling_embed_lookup_norm (`device const bfloat*`)
    MetalBuffer             bf16_gpu_buffer;

    // Host FP16 embeddings [valid_merged_tokens * 2304] (always accessible on CPU)
    std::vector<uint16_t>   host_embeds_fp16;
    // Host BF16 embeddings [valid_merged_tokens * 2304] (populated when gpu_output_dtype == BF16)
    std::vector<uint16_t>   host_embeds_bf16;

    [[nodiscard]] GPUAddress gpu_address_fp16() const noexcept { return surface_output.gpu_address(); }
    [[nodiscard]] GPUAddress gpu_address_bf16() const noexcept { return bf16_gpu_buffer.gpu_address(); }
    [[nodiscard]] GPUAddress gpu_address() const noexcept {
        if (gpu_output_dtype == DType::BF16 && bf16_gpu_buffer.valid()) {
            return bf16_gpu_buffer.gpu_address();
        }
        return surface_output.gpu_address();
    }
    [[nodiscard]] bool       has_gpu_buffer() const noexcept {
        return bf16_gpu_buffer.valid() || surface_output.has_metal_bridge();
    }
};

class AneVit {
public:
    struct Impl;

    ~AneVit();
    AneVit(AneVit&&) noexcept;
    AneVit& operator=(AneVit&&) noexcept;
    AneVit(const AneVit&) = delete;
    AneVit& operator=(const AneVit&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<AneVit>> create(
        const AneVitConfig& cfg,
        Metal4Device* device = nullptr,
        const Arena2WeightsView* arena2_fallback = nullptr);

    [[nodiscard]] static AneHardwareInfo query_ane_hardware();

    [[nodiscard]] AneHardwareInfo hardware_info() const noexcept;
    [[nodiscard]] bool            has_compiled_bucket(VitBucket bucket) const noexcept;
    [[nodiscard]] bool            has_position_embedding_table() const noexcept;

    // Synchronous image encoding (patchify -> ANE / Arena-2 fallback -> zero-copy IOSurface output)
    [[nodiscard]] Result<VitOutput> encode_image_sync(const ImageInput& image);
    [[nodiscard]] Result<VitOutput> encode_patchified_sync(const PatchifiedImage& patchified);

    // Asynchronous encoding overlapping 16-Core ANE execution with GPU text-prefix prefill.
    // Safe if AneVit is moved or destroyed while async work is in flight (Impl is shared_ptr-owned).
    // Optionally signals a Metal SharedEvent on completion so GPU prefill can wait cleanly.
    [[nodiscard]] std::future<Result<VitOutput>> encode_image_async(
        const ImageInput& image,
        SharedEvent* signal_event = nullptr,
        uint64_t signal_value = 0);

    [[nodiscard]] std::future<Result<VitOutput>> encode_patchified_async(
        PatchifiedImage patchified,
        SharedEvent* signal_event = nullptr,
        uint64_t signal_value = 0);

private:
    explicit AneVit(std::shared_ptr<Impl> impl) noexcept;
    std::shared_ptr<Impl> impl_;
};

} // namespace octoling
