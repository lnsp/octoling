#pragma once

#include "octoling/kv_cache.hpp"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace octoling {

// =============================================================================
// Pillar 4: 30-55 GB Hot Unified-RAM Content-Addressed Radix Prefix Pool
//           + CoW SWA/192-SConv/AttnRes Anchor Snapshots
//           + Async Cold-Reboot NVMe Persistence (F_NOCACHE + MetalIOQueue)
// =============================================================================

struct BlockHash {
    std::array<uint8_t, 32> bytes{};

    [[nodiscard]] constexpr bool operator==(const BlockHash&) const noexcept = default;
    [[nodiscard]] bool is_zero() const noexcept;
    [[nodiscard]] std::string to_hex() const;
};

struct BlockHashHasher {
    [[nodiscard]] size_t operator()(const BlockHash& h) const noexcept;
};

// Chain SHA-256 over (domain || parent_hash || kv_format || precision_profile || model_fingerprint || tokens[64]).
[[nodiscard]] BlockHash compute_block_hash(
    const BlockHash& parent_hash,
    std::span<const TokenId, kKVPageTokens> tokens,
    KVFormat kv_format,
    PrecisionProfile precision_profile,
    uint64_t model_fingerprint = 0) noexcept;

// Computes CRC-64/XZ over arbitrary byte span (used to validate NVMe reboot snapshot integrity).
[[nodiscard]] uint64_t compute_crc64_xz(std::span<const uint8_t> data, uint64_t init = 0) noexcept;

// -----------------------------------------------------------------------------
// CoW Prefix Boundary Anchor Snapshot
// Captures the 16-page (1,024-token) SWA tail across all 40 SWA streams,
// ALL 192 per-visit BF16 SConv(k=4) states (1,872 KiB), and 2x 2304 FP32 AttnRes
// prior-pass slots so warm multi-turn 100K hits incur zero SWA recompute.
// -----------------------------------------------------------------------------
struct AnchorSnapshot {
    BlockHash node_hash{};
    uint32_t  seq_len       = 0;
    uint32_t  swa_write_pos = 0;
    KVFormat  kv_format     = KVFormat::T1_FP8K_INT8V;

    std::vector<uint8_t> swa_k_payload; // 40 MiB (T1) or 80 MiB (BF16)
    std::vector<uint8_t> swa_v_payload; // 40 MiB (T1) or 80 MiB (BF16)
    std::vector<uint8_t> swa_k_scales;  // 640 KiB (T1) or empty (BF16)
    std::vector<uint8_t> swa_v_scales;  // 640 KiB (T1) or empty (BF16)
    std::vector<uint8_t> sconv_states;  // Exact 1,916,928 B (1,872 KiB = 192 states)
    std::array<float, kAttnResPriorPassBlocks * ModelConfig::d_model> attnres_prior_blocks{};

    [[nodiscard]] size_t byte_size() const noexcept {
        return swa_k_payload.size() + swa_v_payload.size() +
               swa_k_scales.size() + swa_v_scales.size() +
               sconv_states.size() + attnres_prior_blocks.size() * sizeof(float);
    }
};

// -----------------------------------------------------------------------------
// Radix Prefix Match Result
// -----------------------------------------------------------------------------
struct RadixMatchResult {
    uint32_t                             matched_blocks = 0;
    uint32_t                             matched_tokens = 0;
    std::vector<int32_t>                 physical_block_ids;
    std::vector<BlockHash>               matched_hashes;
    uint32_t                             anchor_blocks = 0;
    uint32_t                             anchor_tokens = 0;
    std::shared_ptr<const AnchorSnapshot> anchor;

    [[nodiscard]] bool has_hit() const noexcept { return matched_blocks > 0; }
    [[nodiscard]] bool has_exact_anchor() const noexcept {
        return anchor != nullptr && anchor_blocks == matched_blocks;
    }
};

struct RadixPoolConfig {
    // 30-55 GB configurable unified RAM budget (default 48 GiB ~ 3.0M cached T1 tokens)
    size_t           max_ram_bytes      = 48ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t           max_anchor_bytes   = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    PrecisionProfile precision_profile  = PrecisionProfile::TurboSafe;
    uint64_t         model_fingerprint  = 0;
};

struct RadixPoolStats {
    size_t   num_nodes         = 0;
    size_t   num_anchors       = 0;
    size_t   cached_tokens     = 0;
    size_t   pinned_nodes      = 0;
    size_t   kv_ram_bytes      = 0;
    size_t   anchor_ram_bytes  = 0;
    size_t   total_ram_bytes   = 0;
    uint64_t lookup_hits       = 0;
    uint64_t lookup_misses     = 0;
    uint64_t evictions         = 0;
};

// Snapshot serialization view of a single radix node (used by NvmeSnapshotStore)
struct RadixNodeSnapshotView {
    BlockHash                             hash{};
    BlockHash                             parent_hash{};
    std::array<TokenId, kKVPageTokens>    tokens{};
    int32_t                               physical_block_id = -1;
    uint32_t                              depth_blocks      = 0;
    uint64_t                              last_access_tick  = 0;
    std::shared_ptr<const AnchorSnapshot> anchor;
};

// RAII handle holding retained Global KV block references across async/sync NVMe snapshot writes,
// preventing concurrent LRU eviction from reclaiming or reusing blocks mid-pwrite.
class PinnedRadixSnapshot {
public:
    PinnedRadixSnapshot() noexcept = default;
    PinnedRadixSnapshot(KVCacheManager* kv, std::vector<RadixNodeSnapshotView> views) noexcept
        : kv_(kv), views_(std::move(views)) {}
    ~PinnedRadixSnapshot();
    PinnedRadixSnapshot(PinnedRadixSnapshot&& other) noexcept;
    PinnedRadixSnapshot& operator=(PinnedRadixSnapshot&& other) noexcept;
    PinnedRadixSnapshot(const PinnedRadixSnapshot&) = delete;
    PinnedRadixSnapshot& operator=(const PinnedRadixSnapshot&) = delete;

    [[nodiscard]] const std::vector<RadixNodeSnapshotView>& views() const noexcept { return views_; }

private:
    void release_all() noexcept;

    KVCacheManager*                    kv_ = nullptr;
    std::vector<RadixNodeSnapshotView> views_;
};

// -----------------------------------------------------------------------------
// Content-Addressed 64-Token Block Radix Tree Pool (Thread-Safe, Refcounted LRU)
// -----------------------------------------------------------------------------
class RadixPrefixPool {
public:
    RadixPrefixPool(KVCacheManager& kv_cache, const RadixPoolConfig& cfg);
    ~RadixPrefixPool();

    RadixPrefixPool(const RadixPrefixPool&) = delete;
    RadixPrefixPool& operator=(const RadixPrefixPool&) = delete;

    [[nodiscard]] const RadixPoolConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] KVCacheManager&        kv_cache() noexcept { return kv_cache_; }
    [[nodiscard]] const KVCacheManager&  kv_cache() const noexcept { return kv_cache_; }

    // Finds the longest cached 64-token prefix match. If pin_matched_nodes == true,
    // increments active_pin_count on all matched nodes so LRU eviction cannot reclaim them
    // while in use (caller releases with unpin_prefix()).
    [[nodiscard]] RadixMatchResult match_prefix(std::span<const TokenId> tokens,
                                                bool pin_matched_nodes = false);

    [[nodiscard]] Status pin_prefix(std::span<const BlockHash> hashes);
    [[nodiscard]] Status unpin_prefix(std::span<const BlockHash> hashes);

    // Zero-copy attaches matched Global KV pages to seq_slot and restores AnchorSnapshot
    // (16-page SWA tail + 192x SConv + AttnRes prior blocks) when present.
    // Returns the exact number of restored tokens:
    //   - If require_anchor == true (default) and match.anchor == nullptr, returns InvalidArgument
    //     to guarantee hybrid SWA + 192x SConv state consistency (zero stale/zeroed SWA/SConv!).
    //   - If match.anchor is present at anchor_blocks <= matched_blocks, restores strictly
    //     anchor_tokens and returns anchor_tokens so callers never skip unattached tail blocks.
    //   - If require_anchor == false and match.anchor == nullptr, attaches Global KV blocks,
    //     zeros SWA/SConv/AttnRes cleanly, and returns matched_tokens.
    [[nodiscard]] Result<uint32_t> restore_to_sequence(
        uint32_t seq_slot,
        const RadixMatchResult& match,
        bool require_anchor = true);

    // Inserts all full 64-token blocks currently owned by seq_slot into the radix tree.
    // Retains shared Global KV blocks and captures a CoW AnchorSnapshot at the final full block
    // ONLY when capture_anchor == true AND seq_slot's live seq_len == num_blocks * 64 (exact
    // 64-token boundary, preventing out-of-phase SWA/SConv anchor corruption).
    [[nodiscard]] Result<BlockHash> insert_prefix_from_sequence(
        uint32_t seq_slot,
        std::span<const TokenId> tokens,
        bool capture_anchor = true);

    // Directly inserts a pre-populated physical block (e.g. from NVMe snapshot restore).
    // Transfers one block reference to the radix tree on success (caller retains/allocates beforehand).
    [[nodiscard]] Status insert_restored_node(
        const BlockHash& hash,
        const BlockHash& parent_hash,
        std::span<const TokenId, kKVPageTokens> tokens,
        int32_t physical_block_id,
        uint32_t depth_blocks,
        uint64_t last_access_tick,
        std::shared_ptr<const AnchorSnapshot> anchor = nullptr);

    // Explicitly evicts LRU unpinned leaf nodes to reclaim pages or meet a RAM target.
    size_t evict_lru_blocks(size_t target_blocks_to_free);
    size_t evict_to_budget(size_t target_ram_bytes);
    void   clear();

    [[nodiscard]] RadixPoolStats stats() const;

    // Captures a topological (parent-before-child) snapshot of all cached nodes.
    // Use export_pinned_snapshot() for concurrent NVMe persistence (retains block refs atomically).
    [[nodiscard]] std::vector<RadixNodeSnapshotView> export_snapshot_views() const;
    [[nodiscard]] PinnedRadixSnapshot export_pinned_snapshot() const;

private:
    struct RadixNode {
        BlockHash                             hash{};
        BlockHash                             parent_hash{};
        std::array<TokenId, kKVPageTokens>    tokens{};
        int32_t                               physical_block_id = -1;
        uint32_t                              depth_blocks      = 0;
        uint32_t                              active_pin_count  = 0;
        uint64_t                              last_access_tick  = 0;
        std::shared_ptr<const AnchorSnapshot> anchor;
        std::vector<BlockHash>                children;
    };

    size_t evict_one_lru_leaf_locked() noexcept;
    void   evict_anchors_to_budget_locked() noexcept;
    void   enforce_ram_budget_locked() noexcept;
    std::shared_ptr<AnchorSnapshot> capture_anchor_from_sequence_locked(
        uint32_t seq_slot,
        const BlockHash& node_hash,
        uint32_t anchor_seq_len) const;

    KVCacheManager& kv_cache_;
    RadixPoolConfig cfg_;

    mutable std::mutex                                    mu_;
    std::unordered_map<BlockHash, RadixNode, BlockHashHasher> nodes_;
    uint64_t                                              access_clock_     = 0;
    size_t                                                kv_ram_bytes_     = 0;
    size_t                                                anchor_ram_bytes_ = 0;
    size_t                                                num_anchors_      = 0;
    uint64_t                                              lookup_hits_      = 0;
    uint64_t                                              lookup_misses_    = 0;
    uint64_t                                              evictions_        = 0;
};

// -----------------------------------------------------------------------------
// Async Cold-Reboot NVMe Persistence (F_NOCACHE CPU Metadata + MetalIOQueue Bulk DMA)
// -----------------------------------------------------------------------------
struct NvmeSnapshotStats {
    size_t   nodes_processed     = 0;
    size_t   anchors_processed   = 0;
    uint64_t metadata_bytes      = 0;
    uint64_t kv_slab_bytes       = 0;
    uint64_t anchor_bytes        = 0;
    double   elapsed_ms          = 0.0;
    bool     used_metal_io_queue = false;
};

class NvmeSnapshotStore {
public:
    explicit NvmeSnapshotStore(std::filesystem::path snapshot_dir);
    ~NvmeSnapshotStore();

    NvmeSnapshotStore(const NvmeSnapshotStore&) = delete;
    NvmeSnapshotStore& operator=(const NvmeSnapshotStore&) = delete;

    [[nodiscard]] const std::filesystem::path& directory() const noexcept { return snapshot_dir_; }
    [[nodiscard]] bool has_valid_snapshot() const noexcept;

    // Saves radix metadata via CPU pwrite(F_NOCACHE) + bulk 16 KiB-aligned KV slabs + anchors atomically.
    [[nodiscard]] Result<NvmeSnapshotStats> save_sync(RadixPrefixPool& pool);
    [[nodiscard]] std::future<Result<NvmeSnapshotStats>> save_async(RadixPrefixPool& pool);

    // Reloads radix metadata via CPU pread(F_NOCACHE), verifies CRC-64, and reloads bulk KV slabs
    // directly into GPU MetalBuffers via MetalIOQueue (MTLIOCommandQueue + MTLIOFileHandle) when
    // device & io_queue are active, or falls back cleanly to pread(F_NOCACHE) in mock/CPU mode.
    [[nodiscard]] Result<NvmeSnapshotStats> load_sync(
        RadixPrefixPool& pool,
        Metal4Device* device = nullptr,
        MetalIOQueue* io_queue = nullptr);

    [[nodiscard]] std::future<Result<NvmeSnapshotStats>> load_async(
        RadixPrefixPool& pool,
        Metal4Device* device = nullptr,
        MetalIOQueue* io_queue = nullptr);

private:
    void start_worker_if_needed();
    void worker_loop();

    std::filesystem::path snapshot_dir_;

    // Single zero-spin background worker thread (parked on condition_variable when idle)
    std::mutex                        worker_mu_;
    std::condition_variable           worker_cv_;
    std::deque<std::function<void()>> tasks_;
    std::thread                       worker_;
    bool                              worker_started_ = false;
    bool                              stopping_       = false;
};

} // namespace octoling
