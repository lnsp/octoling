#include "octoling/radix_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>

namespace octoling {

namespace {

// =============================================================================
// Self-Contained FIPS 180-4 SHA-256 (Zero External Dependencies, Deterministic)
// =============================================================================
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        size_t offset = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (offset + 64u <= len) {
            compress(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_, data + offset, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf_);

        std::array<uint8_t, 32> digest{};
        for (int i = 0; i < 8; ++i) {
            digest[size_t(i) * 4u + 0u] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            digest[size_t(i) * 4u + 1u] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            digest[size_t(i) * 4u + 2u] = static_cast<uint8_t>((h_[i] >>  8) & 0xFFu);
            digest[size_t(i) * 4u + 3u] = static_cast<uint8_t>((h_[i] >>  0) & 0xFFu);
        }
        return digest;
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) <<  8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]) <<  0);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;

            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }

        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8]{};
    uint64_t total_bits_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

// Precomputed CRC-64/XZ table (ECMA-182 reflected polynomial 0xC96C5795D7870F42)
constexpr std::array<uint64_t, 256> make_crc64_table() noexcept {
    std::array<uint64_t, 256> tbl{};
    for (uint64_t i = 0; i < 256; ++i) {
        uint64_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            c = (c & 1u) ? ((c >> 1) ^ 0xC96C5795D7870F42ULL) : (c >> 1);
        }
        tbl[static_cast<size_t>(i)] = c;
    }
    return tbl;
}

inline constexpr auto kCrc64Table = make_crc64_table();

} // namespace

// =============================================================================
// BlockHash & Checksum Utilities
// =============================================================================

bool BlockHash::is_zero() const noexcept {
    for (uint8_t b : bytes) {
        if (b != 0) return false;
    }
    return true;
}

std::string BlockHash::to_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(bytes[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[bytes[i] & 0xFu];
    }
    return out;
}

size_t BlockHashHasher::operator()(const BlockHash& h) const noexcept {
    uint64_t w0 = 0, w1 = 0;
    std::memcpy(&w0, h.bytes.data(), sizeof(uint64_t));
    std::memcpy(&w1, h.bytes.data() + 8, sizeof(uint64_t));
    return static_cast<size_t>(w0 ^ (w1 * 0x9e3779b97f4a7c15ULL));
}

BlockHash compute_block_hash(
    const BlockHash& parent_hash,
    std::span<const TokenId, kKVPageTokens> tokens,
    KVFormat kv_format,
    PrecisionProfile precision_profile,
    uint64_t model_fingerprint) noexcept
{
    static constexpr uint8_t kDomain[17] = {
        'F','A','S','T','L','O','O','P','_','R','A','D','I','X','_','V','1'
    };

    Sha256 sha;
    sha.update(kDomain, sizeof(kDomain));
    sha.update(parent_hash.bytes.data(), parent_hash.bytes.size());

    uint8_t meta[10];
    meta[0] = static_cast<uint8_t>(kv_format);
    meta[1] = static_cast<uint8_t>(precision_profile);
    for (int i = 0; i < 8; ++i) {
        meta[2 + i] = static_cast<uint8_t>((model_fingerprint >> (i * 8)) & 0xFFu);
    }
    sha.update(meta, sizeof(meta));

    uint8_t tok_bytes[kKVPageTokens * sizeof(TokenId)];
    for (size_t i = 0; i < kKVPageTokens; ++i) {
        const uint32_t t = static_cast<uint32_t>(tokens[i]);
        tok_bytes[i * 4 + 0] = static_cast<uint8_t>((t >>  0) & 0xFFu);
        tok_bytes[i * 4 + 1] = static_cast<uint8_t>((t >>  8) & 0xFFu);
        tok_bytes[i * 4 + 2] = static_cast<uint8_t>((t >> 16) & 0xFFu);
        tok_bytes[i * 4 + 3] = static_cast<uint8_t>((t >> 24) & 0xFFu);
    }
    sha.update(tok_bytes, sizeof(tok_bytes));

    BlockHash out;
    out.bytes = sha.finalize();
    return out;
}

uint64_t compute_crc64_xz(std::span<const uint8_t> data, uint64_t init) noexcept {
    uint64_t crc = init ^ 0xFFFFFFFFFFFFFFFFULL;
    for (uint8_t b : data) {
        crc = kCrc64Table[(crc ^ b) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFFFFFFFFFULL;
}

// =============================================================================
// PinnedRadixSnapshot (RAII Block-Refcount Guard Across Async NVMe Persistence)
// =============================================================================

PinnedRadixSnapshot::~PinnedRadixSnapshot() {
    release_all();
}

PinnedRadixSnapshot::PinnedRadixSnapshot(PinnedRadixSnapshot&& other) noexcept
    : kv_(other.kv_), views_(std::move(other.views_))
{
    other.kv_ = nullptr;
}

PinnedRadixSnapshot& PinnedRadixSnapshot::operator=(PinnedRadixSnapshot&& other) noexcept {
    if (this != &other) {
        release_all();
        kv_ = other.kv_;
        views_ = std::move(other.views_);
        other.kv_ = nullptr;
    }
    return *this;
}

void PinnedRadixSnapshot::release_all() noexcept {
    if (kv_ != nullptr) {
        for (const auto& v : views_) {
            if (v.physical_block_id >= 0) {
                (void)kv_->release_block(v.physical_block_id);
            }
        }
        kv_ = nullptr;
    }
    views_.clear();
}

// =============================================================================
// RadixPrefixPool
// =============================================================================

RadixPrefixPool::RadixPrefixPool(KVCacheManager& kv_cache, const RadixPoolConfig& cfg)
    : kv_cache_(kv_cache), cfg_(cfg)
{}

RadixPrefixPool::~RadixPrefixPool() {
    clear();
}

void RadixPrefixPool::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& [h, node] : nodes_) {
        if (node.physical_block_id >= 0) {
            (void)kv_cache_.release_block(node.physical_block_id);
        }
    }
    nodes_.clear();
    kv_ram_bytes_ = 0;
    anchor_ram_bytes_ = 0;
    num_anchors_ = 0;
}

RadixMatchResult RadixPrefixPool::match_prefix(
    std::span<const TokenId> tokens,
    bool pin_matched_nodes)
{
    std::lock_guard<std::mutex> lock(mu_);
    RadixMatchResult res;
    const size_t num_full_blocks = tokens.size() / kKVPageTokens;
    if (num_full_blocks == 0) {
        ++lookup_misses_;
        return res;
    }

    BlockHash parent{};
    const KVFormat fmt = kv_cache_.format();
    for (size_t b = 0; b < num_full_blocks; ++b) {
        std::span<const TokenId, kKVPageTokens> blk_toks(tokens.data() + b * kKVPageTokens, kKVPageTokens);
        const BlockHash h = compute_block_hash(parent, blk_toks, fmt, cfg_.precision_profile, cfg_.model_fingerprint);
        auto it = nodes_.find(h);
        if (it == nodes_.end()) {
            break;
        }
        RadixNode& node = it->second;
        node.last_access_tick = ++access_clock_;
        if (pin_matched_nodes) {
            ++node.active_pin_count;
        }
        res.physical_block_ids.push_back(node.physical_block_id);
        res.matched_hashes.push_back(h);
        res.matched_blocks = static_cast<uint32_t>(b + 1u);
        res.matched_tokens = res.matched_blocks * kKVPageTokens;
        if (node.anchor != nullptr) {
            res.anchor = node.anchor;
            res.anchor_blocks = res.matched_blocks;
            res.anchor_tokens = res.matched_tokens;
        }
        parent = h;
    }

    if (res.matched_blocks > 0) {
        ++lookup_hits_;
    } else {
        ++lookup_misses_;
    }
    return res;
}

Status RadixPrefixPool::pin_prefix(std::span<const BlockHash> hashes) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& h : hashes) {
        if (nodes_.find(h) == nodes_.end()) {
            return make_error(ErrorCode::NotFound, "Radix node not found during pin_prefix");
        }
    }
    for (const auto& h : hashes) {
        RadixNode& node = nodes_.at(h);
        ++node.active_pin_count;
        node.last_access_tick = ++access_clock_;
    }
    return {};
}

Status RadixPrefixPool::unpin_prefix(std::span<const BlockHash> hashes) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& h : hashes) {
        auto it = nodes_.find(h);
        if (it == nodes_.end()) {
            return make_error(ErrorCode::NotFound, "Radix node not found during unpin_prefix");
        }
        if (it->second.active_pin_count > 0) {
            --it->second.active_pin_count;
        }
    }
    return {};
}

Result<uint32_t> RadixPrefixPool::restore_to_sequence(
    uint32_t seq_slot,
    const RadixMatchResult& match,
    bool require_anchor)
{
    if (!match.has_hit()) {
        return 0u;
    }

    if (require_anchor && match.anchor == nullptr) {
        return make_error(ErrorCode::InvalidArgument,
                          "RadixPrefixPool::restore_to_sequence requires an AnchorSnapshot for "
                          "consistent hybrid SWA + 192x SConv state (recompute prefix or pass require_anchor=false)");
    }

    // If an AnchorSnapshot exists, restore strictly up to the anchored boundary so SWA + 192x SConv + AttnRes
    // are 100% consistent with Global KV (zero SWA recompute and zero unattached tail mismatch).
    const uint32_t restore_blocks = (match.anchor != nullptr) ? match.anchor_blocks : match.matched_blocks;
    if (restore_blocks == 0u || restore_blocks > match.physical_block_ids.size()) {
        return make_error(ErrorCode::InvalidArgument, "Invalid RadixMatchResult block counts");
    }
    const uint32_t restore_tokens = restore_blocks * kKVPageTokens;
    std::span<const int32_t> blocks_slice(match.physical_block_ids.data(), restore_blocks);

    auto attach_st = kv_cache_.attach_shared_prefix_blocks(seq_slot, blocks_slice, restore_tokens);
    if (!attach_st) {
        return std::unexpected(attach_st.error());
    }

    const KVFormat fmt = kv_cache_.format();
    const size_t swa_plane_bytes = kv_swa_plane_bytes_per_seq(fmt);
    const size_t swa_scale_bytes = kv_swa_scale_plane_bytes_per_seq(fmt);

    if (match.anchor != nullptr) {
        const AnchorSnapshot& anc = *match.anchor;
        if (anc.kv_format != fmt) {
            return make_error(ErrorCode::InvalidArgument, "AnchorSnapshot KVFormat mismatch");
        }
        if (anc.seq_len != restore_tokens) {
            return make_error(ErrorCode::InvalidArgument, "AnchorSnapshot seq_len does not match anchor_tokens");
        }

        if (auto* dst = kv_cache_.swa_k_ring_ptr(seq_slot); dst != nullptr && anc.swa_k_payload.size() == swa_plane_bytes) {
            std::memcpy(dst, anc.swa_k_payload.data(), swa_plane_bytes);
        }
        if (auto* dst = kv_cache_.swa_v_ring_ptr(seq_slot); dst != nullptr && anc.swa_v_payload.size() == swa_plane_bytes) {
            std::memcpy(dst, anc.swa_v_payload.data(), swa_plane_bytes);
        }
        if (swa_scale_bytes > 0) {
            if (auto* dst = kv_cache_.swa_k_scale_ptr(seq_slot); dst != nullptr && anc.swa_k_scales.size() == swa_scale_bytes) {
                std::memcpy(dst, anc.swa_k_scales.data(), swa_scale_bytes);
            }
            if (auto* dst = kv_cache_.swa_v_scale_ptr(seq_slot); dst != nullptr && anc.swa_v_scales.size() == swa_scale_bytes) {
                std::memcpy(dst, anc.swa_v_scales.data(), swa_scale_bytes);
            }
        }
        if (auto* dst = kv_cache_.sconv_state_ptr(seq_slot); dst != nullptr && anc.sconv_states.size() == kSConvBytesPerSeq) {
            std::memcpy(dst, anc.sconv_states.data(), kSConvBytesPerSeq);
        }
        if (auto* dst = kv_cache_.attnres_state_ptr(seq_slot); dst != nullptr) {
            std::memcpy(dst, anc.attnres_prior_blocks.data(), kAttnResPriorPassBytes);
        }
    } else {
        // Explicit anchorless Global-KV-only attach (require_anchor == false):
        // cleanly zero SWA, 192x SConv, and AttnRes so no stale state leaks from prior sequences.
        if (auto* dst = kv_cache_.swa_k_ring_ptr(seq_slot); dst != nullptr) {
            std::memset(dst, 0, swa_plane_bytes);
        }
        if (auto* dst = kv_cache_.swa_v_ring_ptr(seq_slot); dst != nullptr) {
            std::memset(dst, 0, swa_plane_bytes);
        }
        if (swa_scale_bytes > 0) {
            if (auto* dst = kv_cache_.swa_k_scale_ptr(seq_slot); dst != nullptr) {
                std::memset(dst, 0, swa_scale_bytes);
            }
            if (auto* dst = kv_cache_.swa_v_scale_ptr(seq_slot); dst != nullptr) {
                std::memset(dst, 0, swa_scale_bytes);
            }
        }
        if (auto* dst = kv_cache_.sconv_state_ptr(seq_slot); dst != nullptr) {
            std::memset(dst, 0, kSConvBytesPerSeq);
        }
        if (auto* dst = kv_cache_.attnres_state_ptr(seq_slot); dst != nullptr) {
            std::memset(dst, 0, kAttnResPriorPassBytes);
        }
    }
    return restore_tokens;
}

std::shared_ptr<AnchorSnapshot> RadixPrefixPool::capture_anchor_from_sequence_locked(
    uint32_t seq_slot,
    const BlockHash& node_hash,
    uint32_t anchor_seq_len) const
{
    auto anc = std::make_shared<AnchorSnapshot>();
    anc->node_hash = node_hash;
    anc->seq_len = anchor_seq_len;
    anc->swa_write_pos = anchor_seq_len % kSwaWindowTokens;
    anc->kv_format = kv_cache_.format();

    const size_t swa_plane_bytes = kv_swa_plane_bytes_per_seq(anc->kv_format);
    const size_t swa_scale_bytes = kv_swa_scale_plane_bytes_per_seq(anc->kv_format);

    anc->swa_k_payload.resize(swa_plane_bytes);
    anc->swa_v_payload.resize(swa_plane_bytes);
    if (const auto* src = kv_cache_.swa_k_ring_ptr(seq_slot); src != nullptr) {
        std::memcpy(anc->swa_k_payload.data(), src, swa_plane_bytes);
    }
    if (const auto* src = kv_cache_.swa_v_ring_ptr(seq_slot); src != nullptr) {
        std::memcpy(anc->swa_v_payload.data(), src, swa_plane_bytes);
    }

    if (swa_scale_bytes > 0) {
        anc->swa_k_scales.resize(swa_scale_bytes);
        anc->swa_v_scales.resize(swa_scale_bytes);
        if (const auto* src = kv_cache_.swa_k_scale_ptr(seq_slot); src != nullptr) {
            std::memcpy(anc->swa_k_scales.data(), src, swa_scale_bytes);
        }
        if (const auto* src = kv_cache_.swa_v_scale_ptr(seq_slot); src != nullptr) {
            std::memcpy(anc->swa_v_scales.data(), src, swa_scale_bytes);
        }
    }

    anc->sconv_states.resize(kSConvBytesPerSeq);
    if (const auto* src = kv_cache_.sconv_state_ptr(seq_slot); src != nullptr) {
        std::memcpy(anc->sconv_states.data(), src, kSConvBytesPerSeq);
    }

    if (const auto* src = kv_cache_.attnres_state_ptr(seq_slot); src != nullptr) {
        std::memcpy(anc->attnres_prior_blocks.data(), src, kAttnResPriorPassBytes);
    }

    return anc;
}

Result<BlockHash> RadixPrefixPool::insert_prefix_from_sequence(
    uint32_t seq_slot,
    std::span<const TokenId> tokens,
    bool capture_anchor)
{
    auto seq_res = kv_cache_.sequence_info(seq_slot);
    if (!seq_res) {
        return std::unexpected(seq_res.error());
    }
    const SequenceSlotInfo& info = *seq_res;
    const size_t full_blocks_from_tokens = tokens.size() / kKVPageTokens;
    const size_t full_blocks_from_seq = std::min(size_t(info.seq_len) / kKVPageTokens, info.block_ids.size());
    const size_t num_blocks = std::min(full_blocks_from_tokens, full_blocks_from_seq);

    if (num_blocks == 0) {
        return make_error(ErrorCode::InvalidArgument,
                          "Need at least one full 64-token block to insert into RadixPrefixPool");
    }

    std::lock_guard<std::mutex> lock(mu_);
    const KVFormat fmt = kv_cache_.format();
    const size_t blk_bytes = kv_global_total_block_bytes(fmt);

    BlockHash parent{};
    BlockHash leaf_hash{};
    std::vector<BlockHash> inserted_path;
    inserted_path.reserve(num_blocks);

    for (size_t b = 0; b < num_blocks; ++b) {
        std::span<const TokenId, kKVPageTokens> blk_toks(tokens.data() + b * kKVPageTokens, kKVPageTokens);
        const BlockHash h = compute_block_hash(parent, blk_toks, fmt, cfg_.precision_profile, cfg_.model_fingerprint);
        auto it = nodes_.find(h);
        if (it != nodes_.end()) {
            it->second.last_access_tick = ++access_clock_;
            // Temporarily protect ancestor chain during insertion so eviction doesn't remove our parent
            ++it->second.active_pin_count;
            inserted_path.push_back(h);
        } else {
            // Retain Global KV physical page in unified RAM
            const int32_t phys_bid = info.block_ids[b];
            auto ret = kv_cache_.retain_block(phys_bid);
            if (!ret) {
                for (const auto& ph : inserted_path) {
                    --nodes_.at(ph).active_pin_count;
                }
                return std::unexpected(ret.error());
            }

            RadixNode node;
            node.hash = h;
            node.parent_hash = parent;
            std::copy(blk_toks.begin(), blk_toks.end(), node.tokens.begin());
            node.physical_block_id = phys_bid;
            node.depth_blocks = static_cast<uint32_t>(b + 1u);
            node.active_pin_count = 1u; // Temporary guard until insertion completes
            node.last_access_tick = ++access_clock_;

            if (!parent.is_zero()) {
                auto pit = nodes_.find(parent);
                if (pit != nodes_.end()) {
                    pit->second.children.push_back(h);
                }
            }
            nodes_.emplace(h, std::move(node));
            kv_ram_bytes_ += blk_bytes;
            inserted_path.push_back(h);
        }
        parent = h;
        leaf_hash = h;
    }

    // Capture CoW AnchorSnapshot ONLY when live seq_len is at the exact 64-token block boundary
    // (info.seq_len == num_blocks * kKVPageTokens), guaranteeing SWA tail + 192x SConv(k=4) + AttnRes
    // match the exact boundary token position and never capture an out-of-phase tail.
    const uint32_t boundary_tokens = static_cast<uint32_t>(num_blocks * kKVPageTokens);
    if (capture_anchor && info.seq_len == boundary_tokens) {
        RadixNode& leaf = nodes_.at(leaf_hash);
        auto anc = capture_anchor_from_sequence_locked(seq_slot, leaf_hash, boundary_tokens);
        if (leaf.anchor != nullptr) {
            anchor_ram_bytes_ -= leaf.anchor->byte_size();
            --num_anchors_;
        }
        anchor_ram_bytes_ += anc->byte_size();
        ++num_anchors_;
        leaf.anchor = std::move(anc);
    }

    // Enforce budgets while keeping the newly inserted path pinned against immediate self-eviction
    evict_anchors_to_budget_locked();
    enforce_ram_budget_locked();

    // Release temporary insertion pins
    for (const auto& ph : inserted_path) {
        auto it = nodes_.find(ph);
        if (it != nodes_.end() && it->second.active_pin_count > 0) {
            --it->second.active_pin_count;
        }
    }

    return leaf_hash;
}

Status RadixPrefixPool::insert_restored_node(
    const BlockHash& hash,
    const BlockHash& parent_hash,
    std::span<const TokenId, kKVPageTokens> tokens,
    int32_t physical_block_id,
    uint32_t depth_blocks,
    uint64_t last_access_tick,
    std::shared_ptr<const AnchorSnapshot> anchor)
{
    std::lock_guard<std::mutex> lock(mu_);
    if (nodes_.find(hash) != nodes_.end()) {
        // Already cached; caller transferred ownership of physical_block_id so release duplicate
        (void)kv_cache_.release_block(physical_block_id);
        return {};
    }
    if (!parent_hash.is_zero() && nodes_.find(parent_hash) == nodes_.end()) {
        return make_error(ErrorCode::InvalidArgument, "Parent radix node missing during snapshot restore");
    }

    RadixNode node;
    node.hash = hash;
    node.parent_hash = parent_hash;
    std::copy(tokens.begin(), tokens.end(), node.tokens.begin());
    node.physical_block_id = physical_block_id;
    node.depth_blocks = depth_blocks;
    node.active_pin_count = 0;
    node.last_access_tick = last_access_tick;
    if (last_access_tick > access_clock_) {
        access_clock_ = last_access_tick;
    }

    if (anchor != nullptr) {
        anchor_ram_bytes_ += anchor->byte_size();
        ++num_anchors_;
        node.anchor = std::move(anchor);
    }
    if (!parent_hash.is_zero()) {
        nodes_.at(parent_hash).children.push_back(hash);
    }

    nodes_.emplace(hash, std::move(node));
    kv_ram_bytes_ += kv_global_total_block_bytes(kv_cache_.format());
    return {};
}

size_t RadixPrefixPool::evict_one_lru_leaf_locked() noexcept {
    BlockHash victim{};
    bool found = false;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();

    for (const auto& [h, node] : nodes_) {
        if (node.children.empty() && node.active_pin_count == 0u) {
            if (node.last_access_tick < best_tick) {
                best_tick = node.last_access_tick;
                victim = h;
                found = true;
            }
        }
    }
    if (!found) {
        return 0;
    }

    auto it = nodes_.find(victim);
    const BlockHash parent = it->second.parent_hash;
    const int32_t phys_bid = it->second.physical_block_id;

    if (it->second.anchor != nullptr) {
        anchor_ram_bytes_ -= it->second.anchor->byte_size();
        --num_anchors_;
    }

    if (!parent.is_zero()) {
        auto pit = nodes_.find(parent);
        if (pit != nodes_.end()) {
            auto& ch = pit->second.children;
            ch.erase(std::remove(ch.begin(), ch.end(), victim), ch.end());
        }
    }

    nodes_.erase(it);
    const size_t blk_bytes = kv_global_total_block_bytes(kv_cache_.format());
    kv_ram_bytes_ = (kv_ram_bytes_ >= blk_bytes) ? (kv_ram_bytes_ - blk_bytes) : 0;
    (void)kv_cache_.release_block(phys_bid);
    ++evictions_;
    return 1;
}

void RadixPrefixPool::evict_anchors_to_budget_locked() noexcept {
    while (anchor_ram_bytes_ > cfg_.max_anchor_bytes) {
        BlockHash victim{};
        bool found = false;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (const auto& [h, node] : nodes_) {
            if (node.anchor != nullptr && node.active_pin_count == 0u) {
                if (node.last_access_tick < best_tick) {
                    best_tick = node.last_access_tick;
                    victim = h;
                    found = true;
                }
            }
        }
        if (!found) break;
        RadixNode& node = nodes_.at(victim);
        anchor_ram_bytes_ -= node.anchor->byte_size();
        --num_anchors_;
        node.anchor.reset();
    }
}

void RadixPrefixPool::enforce_ram_budget_locked() noexcept {
    // First drop excess cold anchors if total RAM exceeds max_ram_bytes
    while (kv_ram_bytes_ + anchor_ram_bytes_ > cfg_.max_ram_bytes) {
        // Prefer evicting cold LRU leaf nodes (frees both KV block and any attached anchor)
        if (evict_one_lru_leaf_locked() == 0) {
            break;
        }
    }
}

size_t RadixPrefixPool::evict_lru_blocks(size_t target_blocks_to_free) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t freed = 0;
    while (freed < target_blocks_to_free) {
        if (evict_one_lru_leaf_locked() == 0) {
            break;
        }
        ++freed;
    }
    return freed;
}

size_t RadixPrefixPool::evict_to_budget(size_t target_ram_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t freed = 0;
    while (kv_ram_bytes_ + anchor_ram_bytes_ > target_ram_bytes) {
        if (evict_one_lru_leaf_locked() == 0) {
            break;
        }
        ++freed;
    }
    return freed;
}

RadixPoolStats RadixPrefixPool::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    RadixPoolStats s;
    s.num_nodes = nodes_.size();
    s.num_anchors = num_anchors_;
    s.cached_tokens = nodes_.size() * kKVPageTokens;
    for (const auto& [h, node] : nodes_) {
        if (node.active_pin_count > 0) ++s.pinned_nodes;
    }
    s.kv_ram_bytes = kv_ram_bytes_;
    s.anchor_ram_bytes = anchor_ram_bytes_;
    s.total_ram_bytes = kv_ram_bytes_ + anchor_ram_bytes_;
    s.lookup_hits = lookup_hits_;
    s.lookup_misses = lookup_misses_;
    s.evictions = evictions_;
    return s;
}

std::vector<RadixNodeSnapshotView> RadixPrefixPool::export_snapshot_views() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<RadixNodeSnapshotView> out;
    out.reserve(nodes_.size());

    // BFS topological order from roots so parent always precedes child on disk
    std::queue<BlockHash> q;
    for (const auto& [h, node] : nodes_) {
        if (node.parent_hash.is_zero()) {
            q.push(h);
        }
    }
    while (!q.empty()) {
        const BlockHash h = q.front();
        q.pop();
        auto it = nodes_.find(h);
        if (it == nodes_.end()) continue;
        const RadixNode& n = it->second;
        RadixNodeSnapshotView v;
        v.hash = n.hash;
        v.parent_hash = n.parent_hash;
        v.tokens = n.tokens;
        v.physical_block_id = n.physical_block_id;
        v.depth_blocks = n.depth_blocks;
        v.last_access_tick = n.last_access_tick;
        v.anchor = n.anchor;
        out.push_back(std::move(v));
        for (const auto& ch : n.children) {
            q.push(ch);
        }
    }
    return out;
}

PinnedRadixSnapshot RadixPrefixPool::export_pinned_snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<RadixNodeSnapshotView> out;
    out.reserve(nodes_.size());

    std::queue<BlockHash> q;
    for (const auto& [h, node] : nodes_) {
        if (node.parent_hash.is_zero()) {
            q.push(h);
        }
    }
    while (!q.empty()) {
        const BlockHash h = q.front();
        q.pop();
        auto it = nodes_.find(h);
        if (it == nodes_.end()) continue;
        const RadixNode& n = it->second;
        if (n.physical_block_id >= 0) {
            if (!kv_cache_.retain_block(n.physical_block_id)) {
                continue;
            }
        }
        RadixNodeSnapshotView v;
        v.hash = n.hash;
        v.parent_hash = n.parent_hash;
        v.tokens = n.tokens;
        v.physical_block_id = n.physical_block_id;
        v.depth_blocks = n.depth_blocks;
        v.last_access_tick = n.last_access_tick;
        v.anchor = n.anchor;
        out.push_back(std::move(v));
        for (const auto& ch : n.children) {
            q.push(ch);
        }
    }
    return PinnedRadixSnapshot(&kv_cache_, std::move(out));
}

} // namespace octoling
