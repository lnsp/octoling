#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "octoling/ink5_format.hpp"

namespace octoling {

struct Ink5LoadOptions {
    bool     mlock_arena0               = true;        // Graceful fallback if RLIMIT_MEMLOCK is insufficient
    bool     advisory_prelude_first     = true;        // madvise(MADV_WILLNEED) on Prelude prefix (0A+0B+0C & 1A)
    bool     verify_crc                 = true;        // Validate Page 0 header_crc64 and manifest_crc64
    bool     verify_arena_crcs          = false;       // Validate stored Arena CRC-64s if non-zero
    std::string expected_config_dir;                   // Optional HF dir to verify config_sha256
};

struct Ink5ArenaView {
    uint32_t       arena_id             = 0;
    const uint8_t* host_ptr             = nullptr;     // Strictly 16 KiB-aligned inside mmap
    uint64_t       file_offset          = 0;           // Strictly 16 KiB-aligned
    uint64_t       byte_length          = 0;           // Strictly 16 KiB-aligned
    uint64_t       payload_bytes        = 0;
    uint64_t       prelude_prefix_bytes = 0;
    uint32_t       flags                = 0;
    bool           present              = false;
    bool           mlocked              = false;
};

struct Ink5ResolvedDescriptors {
    std::array<LayerDescriptor, INK5_N_LOGICAL_VISITS> layers{};
    Ink5GlobalDescriptor global{};
};

// Move-only zero-copy mmap loader for .ink5 weight containers.
// Pure C++23 with zero ObjC dependencies; callers wrap arena(i).host_ptr via
// Metal4Device::wrap_external_memory_nocopy() and pass GPU base addresses to
// resolve_gpu_descriptors().
class Ink5Loader {
public:
    Ink5Loader() = default;
    ~Ink5Loader();

    Ink5Loader(const Ink5Loader&) = delete;
    Ink5Loader& operator=(const Ink5Loader&) = delete;
    Ink5Loader(Ink5Loader&& other) noexcept;
    Ink5Loader& operator=(Ink5Loader&& other) noexcept;

    [[nodiscard]] static Result<Ink5Loader> open(
        const std::string& path, const Ink5LoadOptions& opts = {});

    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept { return mapped_base_ != nullptr; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }
    [[nodiscard]] const Ink5FileHeader& header() const noexcept { return header_; }
    [[nodiscard]] const Ink5ModelConfig& config() const noexcept { return header_.config; }
    [[nodiscard]] PrecisionProfile profile() const noexcept {
        return (header_.profile_flags & INK5_FLAG_PROFILE_TURBO_SAFE)
            ? PrecisionProfile::TurboSafe
            : PrecisionProfile::Exact;
    }

    [[nodiscard]] bool has_arena(uint32_t arena_id) const noexcept {
        return arena_id < INK5_MAX_ARENAS && arenas_[arena_id].present;
    }
    [[nodiscard]] const Ink5ArenaView& arena(uint32_t arena_id) const noexcept {
        return arenas_[arena_id];
    }
    [[nodiscard]] const std::vector<Ink5TensorRecord>& records() const noexcept {
        return records_;
    }

    [[nodiscard]] const Ink5TensorRecord* find_record(std::string_view name) const noexcept;
    [[nodiscard]] const uint8_t* tensor_host_ptr(const Ink5TensorRecord& rec) const noexcept;

    // Advisory OS page-in hints for lazy Prelude-first boot (<0.65 s) vs full preload
    [[nodiscard]] Status advise_prelude_willneed() const noexcept;
    [[nodiscard]] Status advise_full_willneed() const noexcept;

    // Full CRC-64 verification of all Arenas that carry a non-zero stored CRC
    [[nodiscard]] Status verify_arena_crcs() const noexcept;

    // Verify config_sha256 against config.json || hf_quant_config.json in model_dir
    [[nodiscard]] Status verify_config_sha256(const std::string& model_dir) const;

    // Resolve all 48 LayerDescriptors + Ink5GlobalDescriptor from Arena GPU base addresses.
    // For CPU/unit tests, callers may pass host pointer addresses cast to GPUAddress.
    [[nodiscard]] Result<Ink5ResolvedDescriptors> resolve_gpu_descriptors(
        const std::array<GPUAddress, 4>& arena_gpu_bases,
        GPUAddress layer_desc_table_va = 0,
        uint32_t mtp_tap_index_mode_override = 0xFFFFFFFFu) const;

    // Resolve variable-depth LayerDescriptor vector for isolated varloop (N in [1..10]).
    // DSpark tap slots are strictly disabled (-1) whenever num_passes != 3.
    [[nodiscard]] Result<std::vector<LayerDescriptor>> resolve_varloop_descriptors(
        uint32_t num_passes,
        const std::array<GPUAddress, 4>& arena_gpu_bases) const;

private:
    std::string path_;
    int         fd_           = -1;
    uint8_t*    mapped_base_  = nullptr;
    size_t      mapped_bytes_ = 0;

    Ink5FileHeader header_{};
    std::array<Ink5ArenaView, INK5_MAX_ARENAS> arenas_{};
    std::vector<Ink5TensorRecord> records_;
    std::unordered_map<std::string_view, size_t> record_index_;
};

} // namespace octoling
