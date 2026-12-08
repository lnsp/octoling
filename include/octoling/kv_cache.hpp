#pragma once

#include "octoling/ink5_gpu_defs.h"
#include "octoling/metal4_hal.hpp"
#include "octoling/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace octoling {

// =============================================================================
// Pillar 4: Full 1M T1 / BF16 Paged KV Cache, Pinned SWA & 192x SConv State
// Zero 4-bit KV (T2/T3 deleted). Strictly T1 (Scaled K-FP8 E4M3 + V-INT8)
// and BF16 reference formats, exact 16 KiB-multiple layouts matching KvPageMeta.
// =============================================================================

inline constexpr uint32_t kKVPageTokens             = INK5_KV_PAGE_TOKENS;        // 64
inline constexpr uint32_t kMaxContextTokens         = ModelConfig::max_seq_len;   // 1,048,576 (1M)
inline constexpr uint32_t kMaxPagesPerSeq1M         = kMaxContextTokens / kKVPageTokens; // 16,384
inline constexpr uint32_t kNumGlobalStreams         = ModelConfig::n_global_visits; // 8 (L5, L11x3, L17x3, L23)
inline constexpr uint32_t kNumSwaStreams            = ModelConfig::n_swa_visits;  // 40
inline constexpr uint32_t kSwaWindowTokens          = ModelConfig::swa_window;    // 1,024
inline constexpr uint32_t kSwaTailPages             = kSwaWindowTokens / kKVPageTokens; // 16
inline constexpr uint32_t kNumKVHeads               = ModelConfig::n_kv_heads;    // 8
inline constexpr uint32_t kHeadDim                  = ModelConfig::head_dim;      // 128

// Complete 48 x 4 = 192 per-visit BF16 SConv(k=4) state caches (1,872 KiB / seq)
inline constexpr uint32_t kSConvHistoryLen          = INK5_SCONV_HIST;            // 3 (k - 1)
inline constexpr uint32_t kNumSConvPerVisit         = INK5_SCONV_PER_LAYER;       // 4 (attn, mlp, k, v)
inline constexpr uint32_t kNumSConvStatesPerSeq     = ModelConfig::n_visits * kNumSConvPerVisit; // 192
inline constexpr size_t   kSConvAttnVisitBytes      = size_t(kSConvHistoryLen) * ModelConfig::d_model * 2u; // 13,824 B
inline constexpr size_t   kSConvMlpVisitBytes       = size_t(kSConvHistoryLen) * ModelConfig::d_model * 2u; // 13,824 B
inline constexpr size_t   kSConvKVisitBytes         = size_t(kSConvHistoryLen) * ModelConfig::kv_dim * 2u;  //  6,144 B
inline constexpr size_t   kSConvVVisitBytes         = size_t(kSConvHistoryLen) * ModelConfig::kv_dim * 2u;  //  6,144 B
inline constexpr size_t   kSConvBytesPerVisit       =
    kSConvAttnVisitBytes + kSConvMlpVisitBytes + kSConvKVisitBytes + kSConvVVisitBytes; // 39,936 B (39 KiB)
inline constexpr size_t   kSConvBytesPerSeq         =
    size_t(ModelConfig::n_visits) * kSConvBytesPerVisit; // 1,916,928 B = 1,872 KiB = 117 * 16 KiB

static_assert(kSConvBytesPerSeq == INK5_SCONV_SEQ_STATE_BYTES);
static_assert(kSConvBytesPerSeq % kPageSize == 0);

// AttnRes prior-pass residual block slots per sequence (2 blocks x 2304 FP32)
inline constexpr uint32_t kAttnResPriorPassBlocks   = 2u;
inline constexpr size_t   kAttnResPriorPassBytes    =
    size_t(kAttnResPriorPassBlocks) * ModelConfig::d_model * sizeof(float); // 18,432 B
inline constexpr size_t   kAttnResPriorPassStride   = align_up(kAttnResPriorPassBytes, kPageSize); // 32,768 B (2 pages)

// Zero-spike prefill scratchpad hard cap (350 MiB = 22,400 x 16 KiB)
inline constexpr size_t   kMaxPrefillScratchpadBytes = 350ULL * 1024ULL * 1024ULL;
static_assert(kMaxPrefillScratchpadBytes % kPageSize == 0);

// -----------------------------------------------------------------------------
// Exact Per-Page, Per-Block (8 Global Streams) & Per-Sequence KV Byte Formulas
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr bool is_valid_kv_format(KVFormat fmt) noexcept {
    return fmt == KVFormat::T1_FP8K_INT8V || fmt == KVFormat::BF16;
}

// Single Global stream, single 64-token K or V payload page (exact 16 KiB multiple)
[[nodiscard]] constexpr size_t kv_global_k_page_bytes(KVFormat fmt) noexcept {
    return (fmt == KVFormat::T1_FP8K_INT8V) ? size_t(INK5_KV_T1_PAGE_BYTES) : size_t(INK5_KV_BF16_PAGE_BYTES);
}

[[nodiscard]] constexpr size_t kv_global_v_page_bytes(KVFormat fmt) noexcept {
    return (fmt == KVFormat::T1_FP8K_INT8V) ? size_t(INK5_KV_T1_PAGE_BYTES) : size_t(INK5_KV_BF16_PAGE_BYTES);
}

// Single Global stream, single 64-token FP16 K or V scale page (1,024 B in T1, 0 in BF16)
[[nodiscard]] constexpr size_t kv_global_scale_page_bytes(KVFormat fmt) noexcept {
    return (fmt == KVFormat::T1_FP8K_INT8V) ? size_t(INK5_KV_T1_SCALE_PAGE_BYTES) : 0u;
}

// Across all 8 Global streams for one 64-token logical block
[[nodiscard]] constexpr size_t kv_global_k_block_bytes(KVFormat fmt) noexcept {
    return size_t(kNumGlobalStreams) * kv_global_k_page_bytes(fmt); // 512 KiB (T1) or 1 MiB (BF16)
}

[[nodiscard]] constexpr size_t kv_global_v_block_bytes(KVFormat fmt) noexcept {
    return size_t(kNumGlobalStreams) * kv_global_v_page_bytes(fmt); // 512 KiB (T1) or 1 MiB (BF16)
}

[[nodiscard]] constexpr size_t kv_global_scale_block_bytes(KVFormat fmt) noexcept {
    return size_t(kNumGlobalStreams) * kv_global_scale_page_bytes(fmt); // 8 KiB per plane (16 KiB K+V) in T1
}

[[nodiscard]] constexpr size_t kv_global_total_block_bytes(KVFormat fmt) noexcept {
    return kv_global_k_block_bytes(fmt) + kv_global_v_block_bytes(fmt) +
           2u * kv_global_scale_block_bytes(fmt); // 1,064,960 B (T1) or 2,097,152 B (BF16)
}

[[nodiscard]] constexpr size_t kv_bytes_per_token(KVFormat fmt) noexcept {
    return kv_global_total_block_bytes(fmt) / kKVPageTokens; // 16,640 B (16.25 KiB) T1; 32,768 B (32 KiB) BF16
}

[[nodiscard]] constexpr size_t kv_1m_context_bytes(KVFormat fmt) noexcept {
    return size_t(kMaxPagesPerSeq1M) * kv_global_total_block_bytes(fmt); // 16.25 GiB (T1) or 32.0 GiB (BF16)
}

// Per-sequence pinned 40x 1,024-token SWA ring sizes (exact 16 KiB multiples)
[[nodiscard]] constexpr size_t kv_swa_plane_bytes_per_seq(KVFormat fmt) noexcept {
    const size_t elem_bytes = (fmt == KVFormat::T1_FP8K_INT8V) ? 1u : 2u;
    return size_t(kNumSwaStreams) * size_t(kSwaWindowTokens) * size_t(kNumKVHeads) * size_t(kHeadDim) * elem_bytes;
    // 40 MiB (T1) or 80 MiB (BF16) per K or V plane
}

[[nodiscard]] constexpr size_t kv_swa_scale_plane_bytes_per_seq(KVFormat fmt) noexcept {
    return (fmt == KVFormat::T1_FP8K_INT8V)
               ? (size_t(kNumSwaStreams) * size_t(kSwaWindowTokens) * size_t(kNumKVHeads) * sizeof(uint16_t))
               : 0u; // 640 KiB per K or V plane in T1; 0 in BF16
}

[[nodiscard]] constexpr size_t kv_pinned_state_bytes_per_seq(KVFormat fmt) noexcept {
    return 2u * kv_swa_plane_bytes_per_seq(fmt) +
           2u * kv_swa_scale_plane_bytes_per_seq(fmt) +
           kSConvBytesPerSeq +
           kAttnResPriorPassStride;
}

static_assert(kv_global_k_page_bytes(KVFormat::T1_FP8K_INT8V) == 65536u);
static_assert(kv_global_v_page_bytes(KVFormat::T1_FP8K_INT8V) == 65536u);
static_assert(kv_global_total_block_bytes(KVFormat::T1_FP8K_INT8V) == 1064960u);
static_assert(kv_bytes_per_token(KVFormat::T1_FP8K_INT8V) == 16640u); // 16.25 KiB/tok
static_assert(kv_bytes_per_token(KVFormat::BF16) == 32768u);         // 32.00 KiB/tok
static_assert(kv_swa_plane_bytes_per_seq(KVFormat::T1_FP8K_INT8V) == 40ULL * 1024ULL * 1024ULL);
static_assert(kv_swa_plane_bytes_per_seq(KVFormat::BF16) == 80ULL * 1024ULL * 1024ULL);
static_assert(kv_swa_scale_plane_bytes_per_seq(KVFormat::T1_FP8K_INT8V) == 640ULL * 1024ULL);

// -----------------------------------------------------------------------------
// T1 Scaled K-FP8 E4M3 + V-INT8 & Half/BF16 Reference Conversion Primitives
// Guarantees zero E4M3 > 448 -> NaN saturation bugs.
// -----------------------------------------------------------------------------
inline constexpr float kFP8E4M3MaxFinite = 448.0f;

[[nodiscard]] uint16_t fp32_to_fp16(float x) noexcept;
[[nodiscard]] float    fp16_to_fp32(uint16_t h) noexcept;
[[nodiscard]] uint16_t fp32_to_bf16(float x) noexcept;
[[nodiscard]] float    bf16_to_fp32(uint16_t b) noexcept;

// Encodes float to IEEE/OCP FP8 E4M3FN with strict clamping to [-448.0, +448.0] (never NaN 0x7F/0xFF).
[[nodiscard]] uint8_t  fp32_to_e4m3_clamped(float x) noexcept;
[[nodiscard]] float    e4m3_to_fp32(uint8_t v) noexcept;

// Per-head (128-dim) T1 quantize/dequantize helpers.
// Scale is rounded UP in FP16 so max(|k_i| / scale) <= 448.0 strictly (zero NaN risk!).
[[nodiscard]] uint16_t quantize_k_head_t1(std::span<const float, kHeadDim> k_in,
                                          std::span<uint8_t, kHeadDim> k_out) noexcept;
void dequantize_k_head_t1(std::span<const uint8_t, kHeadDim> k_in,
                          uint16_t scale_fp16,
                          std::span<float, kHeadDim> k_out) noexcept;

[[nodiscard]] uint16_t quantize_v_head_t1(std::span<const float, kHeadDim> v_in,
                                          std::span<int8_t, kHeadDim> v_out) noexcept;
void dequantize_v_head_t1(std::span<const int8_t, kHeadDim> v_in,
                          uint16_t scale_fp16,
                          std::span<float, kHeadDim> v_out) noexcept;

// -----------------------------------------------------------------------------
// Dual-Mode Storage Slab (Metal 4 Untracked MTLHeap/MTLBuffer or 16 KiB Host Mock)
// -----------------------------------------------------------------------------
class KVStorageBuffer {
public:
    KVStorageBuffer() noexcept = default;
    ~KVStorageBuffer();
    KVStorageBuffer(KVStorageBuffer&& other) noexcept;
    KVStorageBuffer& operator=(KVStorageBuffer&& other) noexcept;
    KVStorageBuffer(const KVStorageBuffer&) = delete;
    KVStorageBuffer& operator=(const KVStorageBuffer&) = delete;

    // Allocates from a MetalHeap if provided, else directly from Metal4Device,
    // else allocates 16 KiB-aligned host mock memory with a deterministic synthetic GPU VA.
    [[nodiscard]] static Result<KVStorageBuffer> allocate(
        size_t bytes,
        Metal4Device* device,
        MetalHeap* heap,
        ResidencySet* residency_set,
        BufferStorageMode storage_mode,
        std::string_view label,
        GPUAddress mock_va_base = 0);

    [[nodiscard]] bool valid() const noexcept { return byte_size_ > 0; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] GPUAddress gpu_address() const noexcept { return gpu_va_; }
    [[nodiscard]] void* host_ptr() const noexcept { return host_ptr_; }
    [[nodiscard]] size_t byte_size() const noexcept { return byte_size_; }
    [[nodiscard]] bool is_metal_backed() const noexcept { return metal_buf_.valid(); }
    [[nodiscard]] const MetalBuffer& metal_buffer() const noexcept { return metal_buf_; }

private:
    MetalBuffer metal_buf_;
    void*       host_ptr_    = nullptr;
    bool        owns_host_   = false;
    size_t      byte_size_   = 0;
    GPUAddress  gpu_va_      = 0;
};

// -----------------------------------------------------------------------------
// Zero-Spike Prefill Scratchpad Budget & Static Allocator (<= 350 MiB Hard Cap)
// -----------------------------------------------------------------------------
struct PrefillScratchpadBudget {
    uint32_t chunk_size             = 0;
    uint32_t batch_size             = 0;
    size_t   residuals_bytes        = 0;
    size_t   qkv_rel_sink_bytes     = 0;
    size_t   moe_workspace_bytes    = 0;
    size_t   splitk_partial_bytes   = 0;
    size_t   attn_logits_bytes      = 0;
    size_t   total_bytes            = 0;
    size_t   hard_cap_bytes         = kMaxPrefillScratchpadBytes;

    [[nodiscard]] bool within_budget() const noexcept { return total_bytes <= hard_cap_bytes; }
};

// Computes static prefill scratchpad requirements — strictly O(chunk_size, batch_size),
// independent of context length S up to 1M (zero [C, S] bias materialization).
[[nodiscard]] PrefillScratchpadBudget compute_prefill_scratchpad_budget(
    uint32_t chunk_size,
    uint32_t batch_size,
    KVFormat fmt = KVFormat::T1_FP8K_INT8V) noexcept;

struct ScratchSlice {
    GPUAddress gpu_va   = 0;
    void*      host_ptr = nullptr;
    size_t     offset   = 0;
    size_t     bytes    = 0;
};

class PrefillScratchpad {
public:
    PrefillScratchpad() noexcept = default;

    [[nodiscard]] static Result<PrefillScratchpad> create(
        size_t capacity_bytes,
        Metal4Device* device = nullptr,
        ResidencySet* residency_set = nullptr,
        BufferStorageMode storage_mode = BufferStorageMode::Shared);

    [[nodiscard]] Result<ScratchSlice> allocate_slice(size_t bytes, size_t alignment = kCachelineSize);
    void reset() noexcept { cursor_ = 0; }

    [[nodiscard]] size_t capacity_bytes() const noexcept { return buffer_.byte_size(); }
    [[nodiscard]] size_t used_bytes() const noexcept { return cursor_; }
    [[nodiscard]] size_t peak_bytes() const noexcept { return peak_; }
    [[nodiscard]] size_t remaining_bytes() const noexcept {
        return (cursor_ <= buffer_.byte_size()) ? (buffer_.byte_size() - cursor_) : 0;
    }
    [[nodiscard]] GPUAddress base_va() const noexcept { return buffer_.gpu_address(); }
    [[nodiscard]] bool is_metal_backed() const noexcept { return buffer_.is_metal_backed(); }

private:
    MetalHeap       heap_;
    KVStorageBuffer buffer_;
    size_t          cursor_ = 0;
    size_t          peak_   = 0;
};

// -----------------------------------------------------------------------------
// KVCacheManager Configuration, Sequence Slots & 1M Paged Pool
// -----------------------------------------------------------------------------
struct KVCacheConfig {
    KVFormat          format                    = KVFormat::T1_FP8K_INT8V;
    uint32_t          max_seqs                  = 16;                // 16+ pinned agents (zero SWA eviction)
    uint32_t          max_pages_per_seq         = kMaxPagesPerSeq1M; // 16,384 -> 1,048,576 tokens
    uint32_t          total_global_blocks       = 0;                 // If 0, derived from global_pool_budget_bytes
    size_t            global_pool_budget_bytes  = 48ULL * 1024ULL * 1024ULL * 1024ULL; // 48 GiB default
    size_t            prefill_scratchpad_bytes  = kMaxPrefillScratchpadBytes;          // Hard-capped <= 350 MiB
    BufferStorageMode storage_mode              = BufferStorageMode::Shared;
    bool              use_metal_heap            = true;
};

struct SequenceSlotInfo {
    uint32_t             slot_id          = 0;
    uint64_t             seq_id           = 0;
    bool                 active           = false;
    uint32_t             seq_len          = 0;
    uint32_t             radix_prefix_len = 0;
    uint32_t             swa_write_pos    = 0;
    std::vector<int32_t> block_ids; // Logical page idx -> physical block ID (streams 0..7 = block*8 + s)
};

struct KVCacheMemoryReport {
    KVFormat format                   = KVFormat::T1_FP8K_INT8V;
    uint32_t total_global_blocks      = 0;
    uint32_t used_global_blocks       = 0;
    uint32_t free_global_blocks       = 0;
    uint32_t max_seqs                 = 0;
    uint32_t active_seqs              = 0;
    size_t   global_k_pool_bytes      = 0;
    size_t   global_v_pool_bytes      = 0;
    size_t   global_k_scale_bytes     = 0;
    size_t   global_v_scale_bytes     = 0;
    size_t   page_tables_bytes        = 0;
    size_t   swa_rings_total_bytes    = 0;
    size_t   swa_scales_total_bytes   = 0;
    size_t   sconv_total_bytes        = 0;
    size_t   attnres_total_bytes      = 0;
    size_t   scratchpad_bytes         = 0;
    size_t   total_allocated_bytes    = 0;
};

class KVCacheManager {
public:
    ~KVCacheManager() = default;
    KVCacheManager(const KVCacheManager&) = delete;
    KVCacheManager& operator=(const KVCacheManager&) = delete;

    // Creates the unified Global KV pool + pinned SWA/192-SConv/AttnRes pools + <= 350 MiB scratchpad.
    // Pass device == nullptr for sandboxed / CPU-mock mode with 16 KiB-aligned host buffers.
    [[nodiscard]] static Result<std::unique_ptr<KVCacheManager>> create(
        const KVCacheConfig& cfg,
        Metal4Device* device = nullptr,
        ResidencySet* residency_set = nullptr);

    [[nodiscard]] const KVCacheConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] KVFormat format() const noexcept { return cfg_.format; }
    [[nodiscard]] bool is_metal_backed() const noexcept { return global_k_pool_.is_metal_backed(); }

    // --- Sequence Slot Management (Pinned SWA + 192x SConv + AttnRes, Zero Eviction) ---
    [[nodiscard]] Result<uint32_t> acquire_sequence(uint64_t seq_id);
    [[nodiscard]] Status           release_sequence(uint32_t seq_slot);
    [[nodiscard]] Result<SequenceSlotInfo> sequence_info(uint32_t seq_slot) const;

    // Ensures logical pages exist for target_seq_len tokens (allocates fresh blocks, updates GPU page tables).
    [[nodiscard]] Status ensure_capacity_for_tokens(uint32_t seq_slot, uint32_t target_seq_len);

    // Zero-copy Radix prefix attach: retains physical blocks, populates page_table[slot][0..7][0..N-1].
    [[nodiscard]] Status attach_shared_prefix_blocks(uint32_t seq_slot,
                                                     std::span<const int32_t> block_ids,
                                                     uint32_t prefix_tokens);

    // Copy-on-Write for a partially filled or mutated shared logical page when refcount > 1.
    [[nodiscard]] Result<int32_t> cow_block_if_shared(uint32_t seq_slot, uint32_t logical_page_idx);

    // Advances sequence token length (updates swa_write_pos and GPU va_seq_lens).
    [[nodiscard]] Status advance_seq_len(uint32_t seq_slot, uint32_t new_tokens);
    [[nodiscard]] Status set_seq_len(uint32_t seq_slot, uint32_t seq_len, uint32_t radix_prefix_len);

    // --- Physical Global KV Block Pool (8 Global Streams per 64-Token Block) ---
    // Physical page ID for Global stream s in [0..7] is: block_id * 8 + s.
    [[nodiscard]] static constexpr int32_t block_to_stream_page(int32_t block_id, uint32_t stream) noexcept {
        return block_id * static_cast<int32_t>(kNumGlobalStreams) + static_cast<int32_t>(stream);
    }

    [[nodiscard]] Result<int32_t> allocate_block();
    [[nodiscard]] Status          retain_block(int32_t block_id);
    [[nodiscard]] Status          release_block(int32_t block_id);
    [[nodiscard]] uint32_t        block_refcount(int32_t block_id) const noexcept;
    [[nodiscard]] uint32_t        total_blocks() const noexcept { return total_blocks_; }
    [[nodiscard]] uint32_t        free_blocks() const noexcept;
    [[nodiscard]] uint32_t        used_blocks() const noexcept;

    // --- GPU Descriptor & Direct Slab Accessors (Aligned with KvPageMeta in ink5_gpu_defs.h) ---
    [[nodiscard]] KvPageMeta  kv_page_meta() const noexcept { return kv_meta_; }
    [[nodiscard]] GPUAddress  kv_meta_va() const noexcept { return kv_meta_buf_.gpu_address(); }
    [[nodiscard]] GPUAddress  attnres_prior_blocks_va(uint32_t seq_slot) const noexcept;

    // Byte offsets inside global_k_buffer() / global_v_buffer() / scale buffers for a block
    [[nodiscard]] size_t global_k_block_offset(int32_t block_id) const noexcept {
        return static_cast<size_t>(block_id) * kv_global_k_block_bytes(cfg_.format);
    }
    [[nodiscard]] size_t global_v_block_offset(int32_t block_id) const noexcept {
        return static_cast<size_t>(block_id) * kv_global_v_block_bytes(cfg_.format);
    }
    [[nodiscard]] size_t global_scale_block_offset(int32_t block_id) const noexcept {
        return static_cast<size_t>(block_id) * kv_global_scale_block_bytes(cfg_.format);
    }

    // Host pointers (non-null in Shared / Mock modes)
    [[nodiscard]] uint8_t* global_k_block_ptr(int32_t block_id) noexcept;
    [[nodiscard]] uint8_t* global_v_block_ptr(int32_t block_id) noexcept;
    [[nodiscard]] uint8_t* global_k_scale_block_ptr(int32_t block_id) noexcept;
    [[nodiscard]] uint8_t* global_v_scale_block_ptr(int32_t block_id) noexcept;

    [[nodiscard]] const uint8_t* global_k_block_ptr(int32_t block_id) const noexcept;
    [[nodiscard]] const uint8_t* global_v_block_ptr(int32_t block_id) const noexcept;
    [[nodiscard]] const uint8_t* global_k_scale_block_ptr(int32_t block_id) const noexcept;
    [[nodiscard]] const uint8_t* global_v_scale_block_ptr(int32_t block_id) const noexcept;

    // Per-sequence pinned state host pointers
    [[nodiscard]] uint8_t* swa_k_ring_ptr(uint32_t seq_slot) noexcept;
    [[nodiscard]] uint8_t* swa_v_ring_ptr(uint32_t seq_slot) noexcept;
    [[nodiscard]] uint8_t* swa_k_scale_ptr(uint32_t seq_slot) noexcept;
    [[nodiscard]] uint8_t* swa_v_scale_ptr(uint32_t seq_slot) noexcept;
    [[nodiscard]] uint8_t* sconv_state_ptr(uint32_t seq_slot) noexcept;
    [[nodiscard]] float*   attnres_state_ptr(uint32_t seq_slot) noexcept;
    [[nodiscard]] int32_t* page_table_ptr(uint32_t seq_slot, uint32_t global_stream) noexcept;

    [[nodiscard]] const uint8_t* swa_k_ring_ptr(uint32_t seq_slot) const noexcept;
    [[nodiscard]] const uint8_t* swa_v_ring_ptr(uint32_t seq_slot) const noexcept;
    [[nodiscard]] const uint8_t* swa_k_scale_ptr(uint32_t seq_slot) const noexcept;
    [[nodiscard]] const uint8_t* swa_v_scale_ptr(uint32_t seq_slot) const noexcept;
    [[nodiscard]] const uint8_t* sconv_state_ptr(uint32_t seq_slot) const noexcept;
    [[nodiscard]] const float*   attnres_state_ptr(uint32_t seq_slot) const noexcept;
    [[nodiscard]] const int32_t* page_table_ptr(uint32_t seq_slot, uint32_t global_stream) const noexcept;

    // Underlying Metal-capable buffers (for MTLIOCommandQueue direct GPU DMA)
    [[nodiscard]] const KVStorageBuffer& global_k_buffer() const noexcept { return global_k_pool_; }
    [[nodiscard]] const KVStorageBuffer& global_v_buffer() const noexcept { return global_v_pool_; }
    [[nodiscard]] const KVStorageBuffer& global_k_scale_buffer() const noexcept { return global_k_scales_; }
    [[nodiscard]] const KVStorageBuffer& global_v_scale_buffer() const noexcept { return global_v_scales_; }

    [[nodiscard]] PrefillScratchpad&       prefill_scratchpad() noexcept { return scratchpad_; }
    [[nodiscard]] const PrefillScratchpad& prefill_scratchpad() const noexcept { return scratchpad_; }

    [[nodiscard]] KVCacheMemoryReport memory_report() const noexcept;

private:
    explicit KVCacheManager(const KVCacheConfig& cfg) noexcept : cfg_(cfg) {}

    void write_page_table_entry_locked(uint32_t seq_slot, uint32_t logical_page, int32_t block_id) noexcept;
    void sync_seq_meta_locked(uint32_t seq_slot) noexcept;
    Result<int32_t> allocate_block_locked();
    void release_block_locked(int32_t block_id) noexcept;

    KVCacheConfig cfg_;
    uint32_t      total_blocks_ = 0;

    // Optional owned ResidencySet if caller did not supply an external permanent set
    ResidencySet  owned_residency_set_;
    MetalHeap     global_kv_heap_;
    MetalHeap     pinned_state_heap_;

    // Global KV pool slabs (16 KiB-aligned)
    KVStorageBuffer global_k_pool_;
    KVStorageBuffer global_v_pool_;
    KVStorageBuffer global_k_scales_;
    KVStorageBuffer global_v_scales_;
    KVStorageBuffer page_tables_;

    // Pinned per-agent SWA rings (40 x 1024), 192x SConv(k=4) states, AttnRes slots
    KVStorageBuffer swa_k_rings_;
    KVStorageBuffer swa_v_rings_;
    KVStorageBuffer swa_k_scales_;
    KVStorageBuffer swa_v_scales_;
    KVStorageBuffer sconv_states_;
    KVStorageBuffer attnres_states_;
    KVStorageBuffer seq_lens_buf_;
    KVStorageBuffer radix_prefix_lens_buf_;
    KVStorageBuffer kv_meta_buf_;

    PrefillScratchpad scratchpad_;
    KvPageMeta        kv_meta_{};

    mutable std::mutex         mu_;
    std::vector<uint32_t>      block_refcounts_;
    std::vector<int32_t>       free_block_stack_;
    std::vector<SequenceSlotInfo> seq_slots_;
};

} // namespace octoling
