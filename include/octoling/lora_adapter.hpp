#pragma once

#include "octoling/ink5_gpu_defs.h"
#include "octoling/metal4_hal.hpp"
#include "octoling/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace octoling {

struct LoraInspectResult {
    std::filesystem::path path;
    uint32_t gguf_version = 0;
    uint64_t total_tensors = 0;
    uint64_t loaded_tensors = 0;
    uint64_t ignored_tensors = 0;
    std::string adapter_name;
    std::string architecture;
    bool has_lora_alpha = false;
    float lora_alpha = 0.0f;

    bool has_embed = false;
    uint32_t embed_rank = 0;
    std::array<uint32_t, INK5_N_PHYSICAL_LAYERS> wo_ranks{};
    std::array<uint32_t, INK5_N_PHYSICAL_LAYERS> moe_down_ranks{};
    uint32_t wo_layers = 0;
    uint32_t moe_down_layers = 0;
    uint32_t total_sites = 0;
    uint32_t max_rank = 0;
    uint32_t max_moe_rank = 0;
    size_t fp32_weights_bytes = 0;
    uint64_t nan_inf_count = 0;
};

class LoraAdapter {
public:
    LoraAdapter() noexcept = default;
    ~LoraAdapter() = default;
    LoraAdapter(LoraAdapter&&) noexcept = default;
    LoraAdapter& operator=(LoraAdapter&&) noexcept = default;
    LoraAdapter(const LoraAdapter&) = delete;
    LoraAdapter& operator=(const LoraAdapter&) = delete;

    // Pure-CPU GGUF v2/v3 parser & validator (safe in sandboxed unit tests without live GPU).
    [[nodiscard]] static Result<LoraInspectResult> inspect(
        const std::filesystem::path& gguf_path,
        bool validate_finite = true);

    // Loads GGUF v2/v3 LoRA weights into Metal 4.1 Shared buffers (128 B aligned slices).
    // Allocates weights_buf_, desc_buf_, and z_buf_ OUTSIDE the 350 MiB base scratchpad.
    [[nodiscard]] static Result<LoraAdapter> load(
        Metal4Device& device,
        const std::filesystem::path& gguf_path,
        float user_scale = 1.0f,
        uint32_t max_chunk_tokens = 2048u);

    [[nodiscard]] bool valid() const noexcept { return desc_buf_.valid(); }
    [[nodiscard]] bool has_embed() const noexcept { return desc_.emb_rank > 0u && desc_.va_emb_a != 0 && desc_.va_emb_b != 0; }
    [[nodiscard]] bool has_wo(uint32_t phys) const noexcept {
        return phys < INK5_N_PHYSICAL_LAYERS &&
               desc_.layers[phys].wo_rank > 0u &&
               desc_.layers[phys].va_wo_a != 0 &&
               desc_.layers[phys].va_wo_b != 0;
    }
    [[nodiscard]] bool has_moe_down(uint32_t phys) const noexcept {
        return phys < INK5_N_PHYSICAL_LAYERS &&
               desc_.layers[phys].moe_down_rank > 0u &&
               desc_.layers[phys].va_moe_down_a != 0 &&
               desc_.layers[phys].va_moe_down_b != 0;
    }

    [[nodiscard]] const MetalBuffer& weights_buffer() const noexcept { return weights_buf_; }
    [[nodiscard]] const MetalBuffer& desc_buffer() const noexcept { return desc_buf_; }
    [[nodiscard]] const MetalBuffer& z_buffer() const noexcept { return z_buf_; }
    [[nodiscard]] GPUAddress desc_va() const noexcept { return desc_buf_.valid() ? desc_buf_.gpu_address() : 0; }
    [[nodiscard]] GPUAddress z_va() const noexcept { return z_buf_.valid() ? z_buf_.gpu_address() : 0; }

    [[nodiscard]] float user_scale() const noexcept { return user_scale_; }
    [[nodiscard]] float lora_alpha() const noexcept { return info_.lora_alpha; }
    [[nodiscard]] bool has_lora_alpha() const noexcept { return info_.has_lora_alpha; }
    [[nodiscard]] const LoraInspectResult& info() const noexcept { return info_; }
    [[nodiscard]] const Ink5LoraDescriptor& descriptor() const noexcept { return desc_; }

    // Updates effective scales in desc_buf_ live (UMA Shared memory, zero reload).
    void set_scale(float user_scale) noexcept;

    [[nodiscard]] std::string summary() const;

    // Effective scale helper: user_scale * (has_alpha ? alpha / rank : 1.0f).
    [[nodiscard]] static float compute_effective_scale(
        float user_scale,
        bool has_alpha,
        float alpha,
        uint32_t rank) noexcept;

private:
    LoraInspectResult info_;
    Ink5LoraDescriptor desc_{};
    float user_scale_ = 1.0f;
    uint32_t max_chunk_tokens_ = 0;
    MetalBuffer weights_buf_;
    MetalBuffer desc_buf_;
    MetalBuffer z_buf_;
};

} // namespace octoling
