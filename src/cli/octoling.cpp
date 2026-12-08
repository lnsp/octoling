#include "octoling/metal4_hal.hpp"
#include "octoling/scheduler.hpp"
#include "octoling/server.hpp"
#include "octoling/thermal_cruise.hpp"
#include "octoling/tokenizer.hpp"
#include "octoling/types.hpp"

#if defined(OCTOLING_HAS_INK5)
#include "octoling/ink5_loader.hpp"
#endif

#if defined(OCTOLING_HAS_KV_RADIX)
#include "octoling/kv_cache.hpp"
#include "octoling/radix_pool.hpp"
#endif

#if defined(OCTOLING_HAS_ANE)
#include "octoling/ane_vit.hpp"
#endif

#if defined(OCTOLING_HAS_ENGINE)
#include "octoling/dspark_loop.hpp"
#include "octoling/lora_adapter.hpp"
#include "octoling/target_graph.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

std::atomic<bool> g_shutdown_requested{false};

void signal_handler(int /*signum*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

template <typename UInt>
bool parse_uint(std::string_view sv, UInt& out, std::string_view flag_name) {
    if (sv.empty()) {
        std::cerr << "Error: empty numeric value for " << flag_name << "\n";
        return false;
    }
    UInt val = 0;
    const char* begin = sv.data();
    const char* end = sv.data() + sv.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) {
        std::cerr << "Error: invalid numeric value '" << sv << "' for " << flag_name << "\n";
        return false;
    }
    out = val;
    return true;
}

bool parse_float(std::string_view sv, float& out, std::string_view flag_name) {
    if (sv.empty()) {
        std::cerr << "Error: missing value for " << flag_name << "\n";
        return false;
    }
    std::string tmp(sv);
    char* end = nullptr;
    const float val = std::strtof(tmp.c_str(), &end);
    if (end == tmp.c_str() || *end != '\0' || !std::isfinite(val)) {
        std::cerr << "Error: invalid floating-point value '" << sv << "' for " << flag_name << "\n";
        return false;
    }
    out = val;
    return true;
}

struct DaemonOptions {
    std::filesystem::path model_path;
    std::filesystem::path lora_path;
    float lora_scale = 1.0f;
    std::filesystem::path tokenizer_dir = "model";
    octoling::PrecisionProfile profile = octoling::PrecisionProfile::TurboSafe;
    bool prefill_int8_mirror = false;
    octoling::KVFormat kv_format = octoling::KVFormat::T1_FP8K_INT8V;
    uint64_t radix_gb = 48;
    std::filesystem::path nvme_cache_dir;
    std::filesystem::path ane_vit_dir;
    bool enable_dspark = true;
    bool varloop_research = false;
    uint32_t varloop_passes = octoling::ModelConfig::default_loop_passes;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::filesystem::path shader_cache_dir;
    std::filesystem::path shader_dir = "shaders";
    uint32_t max_batch_size = 16;
    bool mock_engine = false;
    bool show_help = false;
};

void print_usage(const char* argv0) {
    std::cout
        << "octoling — Inkling 2 Mini Metal 4.1 Local Inference Server (128 GB Apple M5 Max)\n\n"
        << "Usage: " << argv0 << " [options]\n\n"
        << "Options:\n"
        << "  --model <path.ink5>         Path to packed .ink5 weight container\n"
        << "  --lora <path.gguf>          Optional runtime GGUF LoRA adapter (token_embd, attn_output, ffn_down_exps)\n"
        << "  --lora-scale <float>        LoRA strength multiplier (default: 1.0)\n"
        << "  --tokenizer-dir <dir>       Directory with tiktoken/tokenizer.model & tokenizer_config.json (default: model)\n"
        << "  --profile exact|turbo-safe  Precision profile (default: turbo-safe)\n"
        << "  --prefill-int8-mirror       Enable Arena 3 calibrated row-wide INT8 prefill mirror (M >= 64)\n"
        << "  --kv-format t1|bf16         Global KV cache format: t1 (FP8-K+INT8-V) or bf16 (default: t1)\n"
        << "  --radix-gb <N>              Hot unified-RAM Radix Prefix Pool budget in GiB (default: 48)\n"
        << "  --nvme-cache <dir>          Cold-reboot NVMe Radix snapshot directory (flushed on SIGINT)\n"
        << "  --ane-vit-dir <dir>         Directory of 4-bucket CoreML .mlmodelc ViT bundles for 16-Core ANE\n"
        << "  --dspark / --no-dspark      Enable or disable DSpark speculative drafting (N == 3 only; default: on)\n"
        << "  --varloop-research          Enable isolated TML-d24-varloop-research profile (forces DSpark OFF)\n"
        << "  --varloop-passes <1..10>    Default turn-boundary loop passes N (default: 3)\n"
        << "  --host <addr>               HTTP bind address (default: 127.0.0.1)\n"
        << "  --port <port>               HTTP bind port (default: 8080)\n"
        << "  --shader-dir <dir>          MSL 4.1 shader root directory (default: shaders)\n"
        << "  --shader-cache <dir>        MTL4Archive compiled pipeline binary disk cache directory\n"
        << "  --max-batch <N>             Maximum concurrent pinned agent slots (default: 16)\n"
        << "  --mock-engine               Run CPU mock execution engine (smoke/protocol testing without GPU)\n"
        << "  -h, --help                  Show this help message\n";
}

bool parse_args(int argc, char** argv, DaemonOptions& opts) {
    auto require_val = [&](int& i, std::string_view flag) -> std::optional<std::string_view> {
        if (i + 1 >= argc) {
            std::cerr << "Error: missing value for " << flag << "\n";
            return std::nullopt;
        }
        return std::string_view(argv[++i]);
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return true;
        } else if (arg == "--model") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.model_path = *v;
        } else if (arg == "--lora") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.lora_path = *v;
        } else if (arg == "--lora-scale") {
            auto v = require_val(i, arg);
            if (!v || !parse_float(*v, opts.lora_scale, arg)) return false;
        } else if (arg == "--tokenizer-dir") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.tokenizer_dir = *v;
        } else if (arg == "--profile") {
            auto v = require_val(i, arg);
            if (!v) return false;
            if (*v == "exact") {
                opts.profile = octoling::PrecisionProfile::Exact;
            } else if (*v == "turbo-safe") {
                opts.profile = octoling::PrecisionProfile::TurboSafe;
            } else {
                std::cerr << "Error: invalid --profile '" << *v << "' (expected exact|turbo-safe)\n";
                return false;
            }
        } else if (arg == "--prefill-int8-mirror") {
            opts.prefill_int8_mirror = true;
        } else if (arg == "--kv-format") {
            auto v = require_val(i, arg);
            if (!v) return false;
            if (*v == "t1") {
                opts.kv_format = octoling::KVFormat::T1_FP8K_INT8V;
            } else if (*v == "bf16") {
                opts.kv_format = octoling::KVFormat::BF16;
            } else {
                std::cerr << "Error: invalid --kv-format '" << *v << "' (expected t1|bf16)\n";
                return false;
            }
        } else if (arg == "--radix-gb") {
            auto v = require_val(i, arg);
            if (!v || !parse_uint(*v, opts.radix_gb, arg)) return false;
        } else if (arg == "--nvme-cache") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.nvme_cache_dir = *v;
        } else if (arg == "--ane-vit-dir") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.ane_vit_dir = *v;
        } else if (arg == "--dspark") {
            opts.enable_dspark = true;
        } else if (arg == "--no-dspark") {
            opts.enable_dspark = false;
        } else if (arg == "--varloop-research") {
            opts.varloop_research = true;
            opts.enable_dspark = false;
        } else if (arg == "--varloop-passes") {
            auto v = require_val(i, arg);
            uint32_t n = 0;
            if (!v || !parse_uint(*v, n, arg)) return false;
            if (n < 1 || n > 10) {
                std::cerr << "Error: --varloop-passes must be in [1..10]\n";
                return false;
            }
            opts.varloop_passes = n;
        } else if (arg == "--host") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.host = std::string(*v);
        } else if (arg == "--port") {
            auto v = require_val(i, arg);
            if (!v || !parse_uint(*v, opts.port, arg)) return false;
        } else if (arg == "--shader-dir") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.shader_dir = *v;
        } else if (arg == "--shader-cache") {
            auto v = require_val(i, arg);
            if (!v) return false;
            opts.shader_cache_dir = *v;
        } else if (arg == "--max-batch") {
            auto v = require_val(i, arg);
            if (!v || !parse_uint(*v, opts.max_batch_size, arg) || opts.max_batch_size == 0) {
                std::cerr << "Error: --max-batch must be >= 1\n";
                return false;
            }
        } else if (arg == "--mock-engine") {
            opts.mock_engine = true;
        } else {
            std::cerr << "Error: unknown argument '" << arg << "'\n";
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Fallback CPU Dry-Run Engine (for --mock-engine protocol testing without GPU)
// -----------------------------------------------------------------------------
class DryRunExecutionEngine final : public octoling::ExecutionEngine {
public:
    explicit DryRunExecutionEngine(octoling::PrecisionProfile profile, bool dspark)
        : profile_(profile), dspark_(dspark) {}

    octoling::Result<octoling::EngineBatchResult> execute_step(
        const octoling::EngineBatchRequest& batch) override
    {
        octoling::EngineBatchResult res;
        res.gpu_duration_ms = 11.0;
        res.wall_duration_ms = 11.0;

        for (const auto& p : batch.prefills) {
            res.total_prefill_tokens += static_cast<uint32_t>(p.tokens.size());
            octoling::EngineSequenceOutput out;
            out.sequence_id = p.sequence_id;
            out.finished_prefill_chunk = true;
            out.effective_varloop_passes = p.varloop_passes;
            if (p.is_final_chunk) {
                out.emitted_tokens.push_back(42);
            }
            res.prefill_outputs.push_back(std::move(out));
        }

        for (const auto& d : batch.decodes) {
            octoling::EngineSequenceOutput out;
            out.sequence_id = d.sequence_id;
            out.effective_varloop_passes = d.varloop_passes;
            const octoling::TokenId tok =
                static_cast<octoling::TokenId>((d.kv_pos % 100) + 100);
            out.emitted_tokens.push_back(tok);
            res.total_decode_tokens += 1;
            res.decode_outputs.push_back(std::move(out));
        }
        return res;
    }

    octoling::PrecisionProfile precision_profile() const noexcept override { return profile_; }
    bool supports_dspark() const noexcept override { return dspark_; }

private:
    octoling::PrecisionProfile profile_;
    bool dspark_;
};

#if defined(OCTOLING_HAS_KV_RADIX)
// -----------------------------------------------------------------------------
// Shared sequence_id -> KVCacheManager kv_slot Registry (prevents slot-ID drift)
// -----------------------------------------------------------------------------
class KvSlotRegistry {
public:
    explicit KvSlotRegistry(std::shared_ptr<octoling::KVCacheManager> kv)
        : kv_(std::move(kv)) {}

    octoling::Result<uint32_t> acquire_or_get(uint64_t sequence_id) {
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = seq_to_slot_.find(sequence_id); it != seq_to_slot_.end()) {
            return it->second;
        }
        if (!kv_) {
            return octoling::make_error(octoling::ErrorCode::RuntimeError, "kv cache null");
        }
        auto res = kv_->acquire_sequence(sequence_id);
        if (!res.has_value()) {
            return std::unexpected(res.error());
        }
        seq_to_slot_[sequence_id] = *res;
        return *res;
    }

    std::optional<uint32_t> lookup(uint64_t sequence_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (auto it = seq_to_slot_.find(sequence_id); it != seq_to_slot_.end()) {
            return it->second;
        }
        return std::nullopt;
    }

    void release(uint64_t sequence_id) {
        std::optional<uint32_t> kv_slot;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (auto it = seq_to_slot_.find(sequence_id); it != seq_to_slot_.end()) {
                kv_slot = it->second;
                seq_to_slot_.erase(it);
            }
        }
        if (kv_slot.has_value() && kv_) {
            (void)kv_->release_sequence(*kv_slot);
        }
    }

private:
    std::shared_ptr<octoling::KVCacheManager> kv_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, uint32_t> seq_to_slot_;
};

// -----------------------------------------------------------------------------
// Production RadixPrefixPool + NvmeSnapshotStore Adapter
// -----------------------------------------------------------------------------
class ProductionPrefixCache final : public octoling::PrefixCacheInterface {
public:
    ProductionPrefixCache(
        std::shared_ptr<octoling::RadixPrefixPool> pool,
        std::shared_ptr<octoling::NvmeSnapshotStore> nvme_store,
        std::shared_ptr<KvSlotRegistry> kv_slots,
        octoling::Metal4Device* device,
        octoling::MetalIOQueue* io_queue)
        : pool_(std::move(pool)),
          nvme_store_(std::move(nvme_store)),
          kv_slots_(std::move(kv_slots)),
          device_(device),
          io_queue_(io_queue)
    {}

    octoling::RadixLookupResult lookup_and_pin(
        uint64_t sequence_id,
        uint32_t /*scheduler_slot_id*/,
        std::span<const octoling::TokenId> prompt_tokens,
        octoling::PrecisionProfile /*profile*/) override
    {
        octoling::RadixLookupResult out;
        if (!pool_ || !kv_slots_) return out;

        const auto kv_slot_opt = kv_slots_->lookup(sequence_id);
        if (!kv_slot_opt.has_value()) return out;

        const auto t0 = std::chrono::steady_clock::now();
        auto match = pool_->match_prefix(prompt_tokens, /*pin_matched_nodes=*/true);
        if (match.has_hit()) {
            auto st = pool_->restore_to_sequence(*kv_slot_opt, match);
            if (st.has_value() && *st > 0) {
                const uint32_t restored_tokens = *st;
                out.matched_node_id = restored_tokens / octoling::kKVPageTokens;
                out.matched_tokens = restored_tokens;
                out.restored_from_anchor = (match.anchor != nullptr);
                out.hit_warm_ram = true;
                std::lock_guard<std::mutex> lock(mu_);
                pinned_hashes_[sequence_id] = std::move(match.matched_hashes);
                hit_tokens_ += out.matched_tokens;
                if (out.restored_from_anchor) ++anchor_hits_;
            } else {
                (void)pool_->unpin_prefix(match.matched_hashes);
            }
        }
        if (prompt_tokens.size() > out.matched_tokens) {
            miss_tokens_ += (prompt_tokens.size() - out.matched_tokens);
        }
        out.lookup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    void insert_and_snapshot(
        uint64_t sequence_id,
        uint32_t /*scheduler_slot_id*/,
        std::span<const octoling::TokenId> tokens,
        octoling::PrecisionProfile /*profile*/) override
    {
        if (!pool_ || !kv_slots_) return;
        const auto kv_slot_opt = kv_slots_->lookup(sequence_id);
        if (!kv_slot_opt.has_value()) return;
        auto res = pool_->insert_prefix_from_sequence(*kv_slot_opt, tokens, /*capture_anchor=*/true);
        if (res.has_value()) {
            std::lock_guard<std::mutex> lock(mu_);
            ++anchor_saves_;
        }
    }

    void release_sequence(uint64_t sequence_id, uint32_t /*scheduler_slot_id*/) override {
        if (!pool_) return;
        std::vector<octoling::BlockHash> hashes;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = pinned_hashes_.find(sequence_id);
            if (it != pinned_hashes_.end()) {
                hashes = std::move(it->second);
                pinned_hashes_.erase(it);
            }
        }
        if (!hashes.empty()) {
            (void)pool_->unpin_prefix(hashes);
        }
    }

    void schedule_async_nvme_snapshot() override {
        if (nvme_store_ && pool_) {
            (void)nvme_store_->save_async(*pool_);
            ++nvme_async_flushes_;
        }
    }

    octoling::Status flush_nvme_snapshots_sync() override {
        if (!nvme_store_ || !pool_) return {};
        auto r = nvme_store_->save_sync(*pool_);
        if (!r.has_value()) {
            return std::unexpected(r.error());
        }
        std::cout << "[octoling] Flushed NVMe reboot snapshot: "
                  << r->nodes_processed << " radix nodes, "
                  << r->anchors_processed << " anchors ("
                  << (r->kv_slab_bytes / (1024 * 1024)) << " MiB) in "
                  << r->elapsed_ms << " ms\n";
        return {};
    }

    octoling::RadixCacheStats stats() const override {
        octoling::RadixCacheStats s;
        if (pool_) {
            const auto ps = pool_->stats();
            s.used_bytes = ps.total_ram_bytes;
            s.capacity_bytes = pool_->config().max_ram_bytes;
        }
        std::lock_guard<std::mutex> lock(mu_);
        s.hit_tokens = hit_tokens_;
        s.miss_tokens = miss_tokens_;
        s.anchor_snapshot_hits = anchor_hits_;
        s.anchor_snapshot_saves = anchor_saves_;
        s.nvme_async_flushes = nvme_async_flushes_.load(std::memory_order_relaxed);
        return s;
    }

    octoling::Status reload_from_nvme_if_present() {
        if (!nvme_store_ || !pool_ || !nvme_store_->has_valid_snapshot()) {
            return {};
        }
        auto r = nvme_store_->load_sync(*pool_, device_, io_queue_);
        if (!r.has_value()) {
            return std::unexpected(r.error());
        }
        std::cout << "[octoling] Reloaded cold-reboot NVMe Radix snapshot: "
                  << r->nodes_processed << " nodes, "
                  << r->anchors_processed << " anchors in "
                  << r->elapsed_ms << " ms (MetalIO="
                  << (r->used_metal_io_queue ? "yes" : "cpu-fallback") << ")\n";
        return {};
    }

private:
    std::shared_ptr<octoling::RadixPrefixPool> pool_;
    std::shared_ptr<octoling::NvmeSnapshotStore> nvme_store_;
    std::shared_ptr<KvSlotRegistry> kv_slots_;
    octoling::Metal4Device* device_ = nullptr;
    octoling::MetalIOQueue* io_queue_ = nullptr;

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::vector<octoling::BlockHash>> pinned_hashes_;
    uint64_t hit_tokens_ = 0;
    uint64_t miss_tokens_ = 0;
    uint64_t anchor_hits_ = 0;
    uint64_t anchor_saves_ = 0;
    std::atomic<uint64_t> nvme_async_flushes_{0};
};
#endif

#if defined(OCTOLING_HAS_ANE)
// -----------------------------------------------------------------------------
// RFC 4648 Base64 + Binary PPM (P6) Image Decoder for ProductionVisionEncoder
// -----------------------------------------------------------------------------
std::optional<std::vector<uint8_t>> decode_base64_bytes(std::string_view input) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(52 + c - '0');
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    std::vector<uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : input) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        if (ch == '=') break;
        const int8_t val = kDec[ch];
        if (val < 0) return std::nullopt;
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

octoling::Result<octoling::ImageInput> decode_image_payload(const octoling::ImagePayload& payload) {
    if (payload.source_type != octoling::ImagePayload::SourceType::Base64) {
        return octoling::make_error(
            octoling::ErrorCode::Unsupported,
            "Remote image URL fetching is disabled in local-only daemon; send base64 image payload");
    }
    auto bytes_opt = decode_base64_bytes(payload.data);
    if (!bytes_opt.has_value() || bytes_opt->empty()) {
        return octoling::make_error(
            octoling::ErrorCode::InvalidArgument, "Invalid base64 image payload");
    }
    const auto& bytes = *bytes_opt;

    // Native binary PPM (P6) decoder: "P6\n<width> <height>\n255\n<RGB bytes>"
    if (bytes.size() > 11 && bytes[0] == 'P' && bytes[1] == '6') {
        size_t pos = 2;
        auto skip_ws_and_comments = [&]() {
            while (pos < bytes.size()) {
                if (bytes[pos] == '#') {
                    while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
                } else if (bytes[pos] == ' ' || bytes[pos] == '\t' || bytes[pos] == '\n' || bytes[pos] == '\r') {
                    ++pos;
                } else {
                    break;
                }
            }
        };
        auto read_u32 = [&]() -> std::optional<uint32_t> {
            skip_ws_and_comments();
            const size_t start = pos;
            while (pos < bytes.size() && bytes[pos] >= '0' && bytes[pos] <= '9') ++pos;
            if (pos == start) return std::nullopt;
            uint32_t v = 0;
            const auto [ptr, ec] = std::from_chars(
                reinterpret_cast<const char*>(bytes.data() + start),
                reinterpret_cast<const char*>(bytes.data() + pos), v);
            if (ec != std::errc{}) return std::nullopt;
            return v;
        };
        auto w = read_u32();
        auto h = read_u32();
        auto maxv = read_u32();
        if (!w || !h || !maxv || *maxv != 255 || pos >= bytes.size()) {
            return octoling::make_error(octoling::ErrorCode::InvalidArgument, "Malformed PPM P6 header");
        }
        ++pos; // Single whitespace delimiter after maxval
        const size_t need = static_cast<size_t>(*w) * static_cast<size_t>(*h) * 3u;
        if (bytes.size() - pos < need) {
            return octoling::make_error(octoling::ErrorCode::InvalidArgument, "Truncated PPM P6 pixel payload");
        }
        octoling::ImageInput img;
        img.width = *w;
        img.height = *h;
        img.channels = 3;
        img.pixels.assign(bytes.begin() + static_cast<ptrdiff_t>(pos),
                          bytes.begin() + static_cast<ptrdiff_t>(pos + need));
        return img;
    }

    return octoling::make_error(
        octoling::ErrorCode::Unsupported,
        "Compressed image decoding for media_type='" + payload.media_type +
            "' is not supported by pure-C++ daemon (use PPM P6 base64 or decoded RGB input)");
}

// -----------------------------------------------------------------------------
// RAII Keepalive + ResidencySet Guard for Dynamic ANE ViT GPU Output Buffers
// -----------------------------------------------------------------------------
struct VitOutputKeepalive {
    octoling::VitOutput output;
    octoling::ResidencySet* residency_set = nullptr;
    std::shared_ptr<std::mutex> residency_mu;
    bool registered_bf16 = false;
    bool registered_surface = false;

    VitOutputKeepalive(
        octoling::VitOutput out,
        octoling::ResidencySet* rs,
        std::shared_ptr<std::mutex> rs_mu)
        : output(std::move(out)), residency_set(rs), residency_mu(std::move(rs_mu))
    {
        if (residency_set && residency_set->valid()) {
            std::unique_lock<std::mutex> lock;
            if (residency_mu) lock = std::unique_lock<std::mutex>(*residency_mu);
            if (output.gpu_output_dtype == octoling::DType::BF16 && output.bf16_gpu_buffer.valid()) {
                residency_set->add_buffer(output.bf16_gpu_buffer);
                residency_set->commit();
                registered_bf16 = true;
            } else if (output.surface_output.has_metal_bridge()) {
                residency_set->add_buffer(output.surface_output.metal_buffer());
                residency_set->commit();
                registered_surface = true;
            }
        }
    }

    ~VitOutputKeepalive() {
        if (residency_set && residency_set->valid() && (registered_bf16 || registered_surface)) {
            std::unique_lock<std::mutex> lock;
            if (residency_mu) lock = std::unique_lock<std::mutex>(*residency_mu);
            if (registered_bf16 && output.bf16_gpu_buffer.valid()) {
                residency_set->remove_buffer(output.bf16_gpu_buffer);
            }
            if (registered_surface && output.surface_output.has_metal_bridge()) {
                residency_set->remove_buffer(output.surface_output.metal_buffer());
            }
            residency_set->commit();
        }
    }

    VitOutputKeepalive(const VitOutputKeepalive&) = delete;
    VitOutputKeepalive& operator=(const VitOutputKeepalive&) = delete;
};

// -----------------------------------------------------------------------------
// Production 16-Core ANE ViT Adapter
// -----------------------------------------------------------------------------
class ProductionVisionEncoder final : public octoling::VisionEncoderInterface {
public:
    ProductionVisionEncoder(
        std::shared_ptr<octoling::AneVit> ane_vit,
        octoling::ResidencySet* residency_set = nullptr,
        std::shared_ptr<std::mutex> residency_mu = nullptr)
        : ane_vit_(std::move(ane_vit)),
          residency_set_(residency_set),
          residency_mu_(std::move(residency_mu)) {}

    std::future<octoling::Result<octoling::VisionEncodeResult>> encode_async(
        uint64_t /*sequence_id*/,
        std::vector<octoling::ImagePayload> images) override
    {
        return std::async(
            std::launch::async,
            [vit = ane_vit_, rs = residency_set_, rs_mu = residency_mu_, imgs = std::move(images)]()
                -> octoling::Result<octoling::VisionEncodeResult> {
                octoling::set_current_thread_qos(octoling::ThreadQoS::PerfCoreInitiated);
                if (!vit) {
                    return octoling::make_error(
                        octoling::ErrorCode::DeviceUnavailable, "ANE ViT not initialized");
                }
                if (imgs.empty()) {
                    return octoling::make_error(
                        octoling::ErrorCode::InvalidArgument, "No image payload provided");
                }
                auto img_res = decode_image_payload(imgs[0]);
                if (!img_res.has_value()) {
                    return std::unexpected(img_res.error());
                }
                auto out = vit->encode_image_sync(*img_res);
                if (!out.has_value()) {
                    return std::unexpected(out.error());
                }
                auto keepalive = std::make_shared<VitOutputKeepalive>(
                    std::move(*out), rs, rs_mu);
                octoling::VisionEncodeResult res;
                res.gpu_embeddings_va = keepalive->output.gpu_address();
                res.num_visual_tokens = keepalive->output.valid_merged_tokens;
                res.hidden_size = keepalive->output.hidden_dim;
                res.bucket_patches = static_cast<uint32_t>(keepalive->output.bucket);
                res.ane_duration_ms = keepalive->output.latency_ms;
                res.gpu_resource_keepalive = std::move(keepalive);
                return res;
            });
    }

private:
    std::shared_ptr<octoling::AneVit> ane_vit_;
    octoling::ResidencySet* residency_set_ = nullptr;
    std::shared_ptr<std::mutex> residency_mu_;
};
#endif

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
// -----------------------------------------------------------------------------
// Load Top32kTable Directly From Packed .ink5 Tensor ("mtp.derived.top32k_remap_lut")
// Guarantees 1-to-1 ordering parity with packed mtp.derived.top32k_head_w4 rows!
// -----------------------------------------------------------------------------
std::optional<octoling::Top32kTable> load_top32k_table_from_ink5(const octoling::Ink5Loader& loader) {
    const auto* rec = loader.find_record("mtp.derived.top32k_remap_lut");
    if (!rec) return std::nullopt;
    const uint8_t* ptr = loader.tensor_host_ptr(*rec);
    constexpr size_t kExpectedBytes =
        static_cast<size_t>(octoling::Top32kTable::kSize) * sizeof(uint32_t);
    if (!ptr || rec->byte_size < kExpectedBytes) return std::nullopt;

    octoling::Top32kTable tbl;
    std::memcpy(tbl.compact_to_full.data(), ptr, kExpectedBytes);
    tbl.full_to_compact.assign(octoling::ModelConfig::real_vocab_end, -1);
    tbl.bitmap.assign(octoling::Top32kTable::kBitmaskWords, 0ULL);
    for (uint32_t c = 0; c < octoling::Top32kTable::kSize; ++c) {
        const uint32_t fid = tbl.compact_to_full[c];
        if (fid < octoling::ModelConfig::real_vocab_end) {
            tbl.full_to_compact[fid] = static_cast<int32_t>(c);
            tbl.bitmap[fid >> 6] |= (1ULL << (fid & 63u));
        }
    }
    return tbl;
}

// -----------------------------------------------------------------------------
// Production Metal 4.1 ExecutionEngine (TargetGraph + DSparkDraftLoop + Varloop)
// -----------------------------------------------------------------------------
class Metal4ExecutionEngine final : public octoling::ExecutionEngine {
public:
    static constexpr uint32_t kDSparkPrefillChunk = 16u;
    static constexpr size_t kDSparkPrefillSlotWorkBytes = 72448u;
    static constexpr size_t kDSparkPrefillSlotParamsBytes = 3u * 64u;
    static constexpr size_t kDSparkPrefillSlotStride =
        octoling::align_up(kDSparkPrefillSlotWorkBytes + kDSparkPrefillSlotParamsBytes, 256u);

    static octoling::Result<std::shared_ptr<Metal4ExecutionEngine>> create(
        const DaemonOptions& opts,
        octoling::Metal4Device& device,
        octoling::ResidencySet& residency_set,
        std::shared_ptr<octoling::KVCacheManager> kv_cache,
        std::shared_ptr<KvSlotRegistry> kv_slots)
    {
        auto eng = std::make_shared<Metal4ExecutionEngine>();
        eng->profile_ = opts.profile;
        eng->kv_cache_ = std::move(kv_cache);
        eng->kv_slots_ = std::move(kv_slots);
        eng->has_arena3_ = opts.prefill_int8_mirror;
        eng->max_loop_passes_ = opts.varloop_research ? 10u : octoling::ModelConfig::default_loop_passes;
        eng->max_logit_rows_ = std::max<uint32_t>(64u, opts.max_batch_size * 8u);

        octoling::Ink5LoadOptions load_opts;
        load_opts.mlock_arena0 = true;
        load_opts.advisory_prelude_first = true;
        load_opts.verify_crc = true;
        auto loader_res = octoling::Ink5Loader::open(opts.model_path.string(), load_opts);
        if (!loader_res.has_value()) {
            return std::unexpected(loader_res.error());
        }
        eng->loader_ = std::move(*loader_res);
        eng->profile_ = eng->loader_.profile();

        eng->arena_vas_ = {0, 0, 0, 0};
        for (uint32_t a = 0; a < 4; ++a) {
            if (!eng->loader_.has_arena(a)) continue;
            const auto& view = eng->loader_.arena(a);
            auto buf_res = device.wrap_external_memory_nocopy(
                const_cast<uint8_t*>(view.host_ptr),
                static_cast<size_t>(view.byte_length),
                {},
                /*untracked=*/true,
                "ink5_arena_" + std::to_string(a));
            if (!buf_res.has_value()) {
                return std::unexpected(buf_res.error());
            }
            eng->arena_vas_[a] = buf_res->gpu_address();
            residency_set.add_buffer(*buf_res);
            eng->arena_buffers_[a] = std::move(*buf_res);
        }

        // Allocate descriptor buffer large enough for varloop up to max_loop_passes_ (48 or 132 visits)
        const uint32_t max_visits = octoling::ModelConfig::total_visits(eng->max_loop_passes_);
        const size_t layers_bytes = octoling::align_up(
            sizeof(LayerDescriptor) * max_visits, octoling::kPageSize);
        const size_t global_bytes = octoling::kPageSize;
        auto layers_buf = device.alloc_buffer(
            layers_bytes, octoling::BufferStorageMode::Shared, true, "layer_descriptors");
        if (!layers_buf.has_value()) return std::unexpected(layers_buf.error());
        auto global_buf = device.alloc_buffer(
            global_bytes, octoling::BufferStorageMode::Shared, true, "global_descriptor");
        if (!global_buf.has_value()) return std::unexpected(global_buf.error());

        auto desc_res = eng->loader_.resolve_gpu_descriptors(
            eng->arena_vas_, layers_buf->gpu_address());
        if (!desc_res.has_value()) {
            return std::unexpected(desc_res.error());
        }
        std::memcpy(layers_buf->contents(), desc_res->layers.data(), sizeof(desc_res->layers));
        std::memcpy(global_buf->contents(), &desc_res->global, sizeof(desc_res->global));
        eng->active_desc_passes_ = octoling::ModelConfig::default_loop_passes;

        residency_set.add_buffer(*layers_buf);
        residency_set.add_buffer(*global_buf);
        eng->layer_desc_buf_ = std::move(*layers_buf);
        eng->global_desc_buf_ = std::move(*global_buf);

        auto q_res = device.create_command_queue("octoling_target_queue");
        if (!q_res.has_value()) return std::unexpected(q_res.error());
        eng->target_queue_ = std::move(*q_res);

        auto ev_res = device.create_shared_event("octoling_target_done");
        if (!ev_res.has_value()) return std::unexpected(ev_res.error());
        eng->target_done_event_ = std::move(*ev_res);

        octoling::PipelineRegistryConfig reg_cfg;
        reg_cfg.shader_root = opts.shader_dir;
        reg_cfg.archive_cache_dir = opts.shader_cache_dir;
        reg_cfg.profile = eng->profile_;
        reg_cfg.enable_arena3_int8_mirror = opts.prefill_int8_mirror && eng->loader_.has_arena(3);
        reg_cfg.enable_dspark = opts.enable_dspark && !opts.varloop_research;
        reg_cfg.allow_partial_shaders = false;

        auto reg_res = octoling::PipelineRegistry::compile_from_directory(device, reg_cfg);
        if (!reg_res.has_value()) return std::unexpected(reg_res.error());
        eng->registry_ = std::move(*reg_res);

        octoling::TargetGraphConfig tg_cfg;
        tg_cfg.profile = eng->profile_;
        tg_cfg.kv_format = opts.kv_format;
        tg_cfg.max_chunk_tokens = 1024;
        tg_cfg.max_logit_rows = eng->max_logit_rows_;
        tg_cfg.max_loop_passes = eng->max_loop_passes_;
        tg_cfg.mtp_tap_index_mode = eng->loader_.config().mtp_tap_index_mode;
        tg_cfg.has_arena3_int8_mirror = reg_cfg.enable_arena3_int8_mirror;
        tg_cfg.va_global_descriptor = eng->global_desc_buf_.gpu_address();
        tg_cfg.va_layer_descriptors = eng->layer_desc_buf_.gpu_address();
        tg_cfg.num_layer_descriptors = octoling::ModelConfig::n_visits;

        auto tg_res = octoling::TargetGraph::create(
            device, eng->target_queue_, eng->registry_, tg_cfg, &residency_set);
        if (!tg_res.has_value()) return std::unexpected(tg_res.error());
        eng->target_graph_ = std::move(*tg_res);

        if (!opts.lora_path.empty()) {
            auto lora_res = octoling::LoraAdapter::load(
                device, opts.lora_path, opts.lora_scale, tg_cfg.max_chunk_tokens);
            if (!lora_res.has_value()) return std::unexpected(lora_res.error());
            eng->lora_adapter_ = std::move(*lora_res);
            eng->target_graph_.set_lora(&*eng->lora_adapter_);
            std::cout << "[octoling] Loaded " << eng->lora_adapter_->summary() << "\n";
        }

        if (opts.enable_dspark && !opts.varloop_research) {
            // Load exact packed Top-32k remap LUT directly from .ink5 so compact_id -> vocab_id
            // matches packed mtp.derived.top32k_head_w4 rows identically.
            eng->top32k_table_ = load_top32k_table_from_ink5(eng->loader_);

            octoling::DSparkLoopConfig ds_cfg;
            ds_cfg.profile = eng->profile_;
            ds_cfg.use_top32k_head =
                (eng->profile_ == octoling::PrecisionProfile::TurboSafe) &&
                eng->top32k_table_.has_value();
            ds_cfg.allow_full_201k_bypass = true;
            ds_cfg.max_batch_seqs = opts.max_batch_size;
            ds_cfg.va_global_descriptor = eng->global_desc_buf_.gpu_address();
            ds_cfg.top32k_table = eng->top32k_table_ ? &*eng->top32k_table_ : nullptr;
            auto ds_res = octoling::DSparkDraftLoop::create(
                device, eng->registry_, ds_cfg, &residency_set);
            if (ds_res.has_value()) {
                // Exact DSparkDraftLoop contiguous per-sequence slab geometry (dspark_loop.cpp:568-580):
                //   KV  : 3 layers * 2 (K+V) * 1024 SWA * kv_dim * sizeof(uint16_t) = 12 MiB / seq
                //   RNN : markov_rank (256) * sizeof(float) = 1,024 B / seq
                constexpr size_t kDSparkKvSeqBytes =
                    3ULL * 2ULL * 1024ULL * octoling::ModelConfig::kv_dim * sizeof(uint16_t);
                constexpr size_t kDSparkRnnSeqBytes =
                    octoling::MtpConfig::markov_rank * sizeof(float);
                const size_t total_kv_bytes = octoling::align_up(
                    kDSparkKvSeqBytes * opts.max_batch_size, octoling::kPageSize);
                const size_t total_rnn_bytes = octoling::align_up(
                    kDSparkRnnSeqBytes * opts.max_batch_size, octoling::kPageSize);
                auto dkv = device.alloc_buffer(
                    total_kv_bytes, octoling::BufferStorageMode::Shared, true, "dspark_kv");
                auto drnn = device.alloc_buffer(
                    total_rnn_bytes, octoling::BufferStorageMode::Shared, true, "dspark_rnn");
                auto dpbuf = device.alloc_buffer(
                    octoling::align_up(2ULL * kDSparkPrefillSlotStride * kDSparkPrefillChunk, octoling::kPageSize),
                    octoling::BufferStorageMode::Shared, true, "dspark_prefill_work");
                auto dpring = device.create_command_ring(2, 8, "dspark_prefill_ring");
                if (dkv.has_value() && drnn.has_value() && dpbuf.has_value() && dpring.has_value()) {
                    residency_set.add_buffer(*dkv);
                    residency_set.add_buffer(*drnn);
                    residency_set.add_buffer(*dpbuf);
                    eng->dspark_kv_buf_ = std::move(*dkv);
                    eng->dspark_rnn_buf_ = std::move(*drnn);
                    eng->dspark_prefill_buf_ = std::move(*dpbuf);
                    eng->dspark_prefill_ring_ = std::move(*dpring);
                    eng->dspark_kv_slot_stride_ = kDSparkKvSeqBytes;
                    eng->dspark_rnn_slot_stride_ = kDSparkRnnSeqBytes;
                    eng->dspark_kv_slab_owner_.assign(opts.max_batch_size, 0);
                    eng->dspark_loop_ = std::move(*ds_res);
                    eng->dspark_ready_ = true;
                }
            }
        }

        residency_set.commit();
        residency_set.request_residency();
        eng->target_queue_.add_residency_set(residency_set);
        return eng;
    }

    const octoling::Top32kTable* top32k_table() const noexcept {
        return top32k_table_ ? &*top32k_table_ : nullptr;
    }

    void on_slot_allocated(uint32_t /*scheduler_slot_id*/, uint64_t sequence_id) override {
        if (kv_slots_) {
            (void)kv_slots_->acquire_or_get(sequence_id);
        }
    }

    void on_slot_released(uint32_t /*scheduler_slot_id*/, uint64_t sequence_id) override {
        if (kv_slots_) {
            kv_slots_->release(sequence_id);
        }
    }

    octoling::Result<octoling::EngineBatchResult> execute_step(
        const octoling::EngineBatchRequest& batch) override
    {
        // Re-resolve variable-depth LayerDescriptors when varloop N changes
        const uint32_t req_passes = octoling::VarloopPolicy::clamp_passes(batch.batch_varloop_passes);
        if (req_passes > max_loop_passes_) {
            return octoling::make_error(
                octoling::ErrorCode::InvalidArgument,
                "Requested varloop_passes=" + std::to_string(req_passes) +
                    " exceeds configured engine max_loop_passes=" + std::to_string(max_loop_passes_) +
                    " (start octoling with --varloop-research)");
        }
        if (req_passes != active_desc_passes_) {
            auto vdesc = loader_.resolve_varloop_descriptors(req_passes, arena_vas_);
            if (!vdesc.has_value()) {
                return std::unexpected(vdesc.error());
            }
            std::memcpy(
                layer_desc_buf_.contents(),
                vdesc->data(),
                vdesc->size() * sizeof(LayerDescriptor));
            target_graph_.set_layer_descriptors(
                layer_desc_buf_.gpu_address(),
                static_cast<uint32_t>(vdesc->size()));
            active_desc_passes_ = req_passes;
        }

        // Optional separate DSpark draft loop (strictly N == 3, pure decode or mixed batch)
        bool run_dspark_verify =
            dspark_ready_ &&
            !batch.varloop_research_mode &&
            req_passes == octoling::ModelConfig::default_loop_passes &&
            last_tap_va_ != 0 &&
            !batch.decodes.empty() &&
            std::any_of(batch.decodes.begin(), batch.decodes.end(),
                        [](const octoling::EngineDecodeItem& d) { return d.use_dspark; });

        std::vector<octoling::DSparkSequenceDraft> draft_results(batch.decodes.size());
        std::vector<std::vector<octoling::GrammarMaskResult>> draft_step_masks(batch.decodes.size());
        double draft_gpu_ms = 0.0;
        if (run_dspark_verify) {
            std::vector<octoling::DSparkSequenceInput> dinputs;
            std::vector<size_t> decode_indices;
            for (size_t i = 0; i < batch.decodes.size(); ++i) {
                const auto& d = batch.decodes[i];
                if (!d.use_dspark || d.max_draft_tokens == 0) continue;
                const auto kv_slot_opt = kv_slots_->lookup(d.sequence_id);
                if (!kv_slot_opt.has_value()) continue;

                const size_t contig_idx = dinputs.size();
                octoling::DSparkSequenceInput di;
                di.seq_id = *kv_slot_opt;
                di.last_accepted_token = d.input_token;
                di.seq_pos = d.kv_pos;
                di.context_len = d.kv_pos;
                di.max_gamma = d.max_draft_tokens;
                di.grammar_constrained = d.grammar_constrained;
                di.sampling.temperature = d.temperature;
                di.sampling.top_p = d.top_p;
                di.sampling.top_k = (d.top_k > 0) ? static_cast<uint32_t>(d.top_k) : 0u;
                di.sampling.seed = d.rng_seed;
                // Contiguous 12 MiB/seq KV & 1 KiB/seq RNN slab indexing across dinputs[0..B-1]
                di.va_dspark_kv =
                    dspark_kv_buf_.gpu_address() + static_cast<uint64_t>(contig_idx) * dspark_kv_slot_stride_;
                di.va_markov_rnn_state =
                    dspark_rnn_buf_.gpu_address() + static_cast<uint64_t>(contig_idx) * dspark_rnn_slot_stride_;
                dinputs.push_back(di);
                decode_indices.push_back(i);
            }

            if (!dinputs.empty()) {
                // Verify that all DSpark sequences' last-accepted target taps occupy a contiguous
                // [tap_offset, tap_offset + dinputs.size()) slice inside [4, last_tap_token_stride_, 2304].
                bool tap_slice_valid = (last_tap_token_stride_ >= dinputs.size());
                uint32_t tap_offset = 0;
                for (size_t j = 0; j < decode_indices.size() && tap_slice_valid; ++j) {
                    const uint64_t sid = batch.decodes[decode_indices[j]].sequence_id;
                    auto it = last_tap_seq_token_idx_.find(sid);
                    if (it == last_tap_seq_token_idx_.end()) {
                        tap_slice_valid = false;
                        break;
                    }
                    if (j == 0) {
                        tap_offset = it->second;
                    } else if (it->second != tap_offset + static_cast<uint32_t>(j)) {
                        tap_slice_valid = false;
                    }
                }
                if (tap_slice_valid &&
                    static_cast<uint64_t>(tap_offset) + dinputs.size() > last_tap_token_stride_) {
                    tap_slice_valid = false;
                }

                if (tap_slice_valid) {
                    octoling::DSparkGrammarCallback gcb;
                    if (batch.grammar_step_fn) {
                        gcb = [&](uint32_t local_idx, uint32_t k, octoling::TokenId last_tok) {
                            const size_t dec_idx = decode_indices[local_idx];
                            const uint64_t sid = batch.decodes[dec_idx].sequence_id;
                            auto mask = batch.grammar_step_fn(sid, k, last_tok);
                            if (draft_step_masks[dec_idx].size() <= k) {
                                draft_step_masks[dec_idx].resize(k + 1);
                            }
                            draft_step_masks[dec_idx][k] = mask;
                            return mask;
                        };
                    }
                    auto dr = dspark_loop_.draft_batch(
                        req_passes,
                        last_tap_va_,
                        &target_done_event_,
                        last_target_event_val_,
                        dinputs,
                        gcb,
                        last_tap_token_stride_,
                        tap_offset);
                    if (dr.has_value()) {
                        draft_gpu_ms = dr->telemetry.total_draft_gpu_ms;
                        for (size_t j = 0; j < decode_indices.size() && j < dr->drafts.size(); ++j) {
                            const size_t dec_idx = decode_indices[j];
                            draft_results[dec_idx] = std::move(dr->drafts[j]);
                            // Query bonus-row mask K (advances speculative_grammar_pushed to exact K,
                            // keeping Scheduler rollback arithmetic aligned & constraining bonus row K!)
                            const auto& d = batch.decodes[dec_idx];
                            const uint32_t k_draft = static_cast<uint32_t>(draft_results[dec_idx].draft_tokens.size());
                            if (k_draft > 0 && d.grammar_constrained && batch.grammar_step_fn) {
                                auto bonus_mask = batch.grammar_step_fn(
                                    d.sequence_id, k_draft, draft_results[dec_idx].draft_tokens.back());
                                if (draft_step_masks[dec_idx].size() <= k_draft) {
                                    draft_step_masks[dec_idx].resize(k_draft + 1);
                                }
                                draft_step_masks[dec_idx][k_draft] = std::move(bonus_mask);
                            }
                        }
                    } else {
                        run_dspark_verify = false;
                    }
                } else {
                    run_dspark_verify = false;
                }
            } else {
                run_dspark_verify = false;
            }
        }

        std::vector<octoling::TokenId> token_ids;
        std::vector<uint32_t> token_positions;
        std::vector<uint32_t> token_seq_indices;
        std::vector<octoling::SequenceSlotState> sequences;
        std::vector<uint32_t> logit_indices;
        std::vector<uint32_t> vision_positions;
        octoling::GPUAddress va_vision = 0;

        bool shared_prefix_cascade = (batch.decodes.size() > 1);
        const auto kv_meta = kv_cache_ ? kv_cache_->kv_page_meta() : KvPageMeta{};

        auto build_slot_state = [&](uint32_t kv_slot, uint32_t seq_len, uint32_t new_toks, uint32_t radix_len) {
            octoling::SequenceSlotState st;
            st.seq_id = kv_slot;
            st.kv_seq_len = seq_len;
            st.num_new_tokens = new_toks;
            st.shared_prefix_len = radix_len;
            if (kv_cache_) {
                st.va_swa_k = kv_meta.va_swa_k_rings;
                st.va_swa_v = kv_meta.va_swa_v_rings;
                st.va_swa_scales = kv_meta.va_swa_k_scales;
                st.va_swa_v_scales = kv_meta.va_swa_v_scales;
                st.va_global_page_table = kv_meta.va_page_tables;
                st.va_global_kv_pool = kv_meta.va_global_k_pool;
                st.va_global_v_pool = kv_meta.va_global_v_pool;
                st.va_global_scale_pool = kv_meta.va_global_k_scales;
                st.va_global_v_scale_pool = kv_meta.va_global_v_scales;
                st.va_sconv_states = kv_meta.va_sconv_states;
                st.va_attn_res_state = kv_cache_->attnres_prior_blocks_va(kv_slot);
            }
            return st;
        };

        std::vector<uint32_t> prefill_kv_slots;
        std::vector<size_t> prefill_logit_row;
        std::vector<uint32_t> prefill_last_tok_idx;
        std::vector<uint32_t> prefill_tap_base_idx;
        std::vector<uint32_t> prefill_tap_count;
        const bool capture_dspark =
            dspark_ready_ && !batch.varloop_research_mode && (req_passes == 3);
        // Reserve logit rows for decodes first so prefill tap-3 capture never exceeds max_logit_rows_
        size_t reserved_decode_rows = 0;
        for (size_t i = 0; i < batch.decodes.size(); ++i) {
            reserved_decode_rows += 1u + draft_results[i].draft_tokens.size();
        }
        for (const auto& p : batch.prefills) {
            auto kv_slot_res = kv_slots_->acquire_or_get(p.sequence_id);
            if (!kv_slot_res.has_value()) return std::unexpected(kv_slot_res.error());
            const uint32_t kv_slot = *kv_slot_res;
            prefill_kv_slots.push_back(kv_slot);

            const uint32_t seq_idx = static_cast<uint32_t>(sequences.size());
            const uint32_t chunk_len = static_cast<uint32_t>(p.tokens.size());
            if (kv_cache_) {
                (void)kv_cache_->ensure_capacity_for_tokens(kv_slot, p.kv_start_pos + chunk_len);
            }
            sequences.push_back(build_slot_state(kv_slot, p.kv_start_pos, chunk_len, p.radix_prefix_len));
            const uint32_t base_offset = static_cast<uint32_t>(token_ids.size());
            for (uint32_t i = 0; i < chunk_len; ++i) {
                token_ids.push_back(p.tokens[i]);
                token_positions.push_back(p.kv_start_pos + i);
                token_seq_indices.push_back(seq_idx);
            }
            if (p.has_image_embeddings && p.vision_embeddings) {
                va_vision = p.vision_embeddings->gpu_embeddings_va;
                for (uint32_t off : p.image_token_chunk_offsets) {
                    vision_positions.push_back(base_offset + off);
                }
            }
            if (p.is_final_chunk && chunk_len > 0) {
                const bool want_ctx_taps =
                    capture_dspark && (batch.prefills.size() == 1) && batch.decodes.empty();
                const size_t avail_rows = (max_logit_rows_ > logit_indices.size() + reserved_decode_rows)
                    ? (max_logit_rows_ - logit_indices.size() - reserved_decode_rows)
                    : 1u;
                const uint32_t tap_n = want_ctx_taps
                    ? static_cast<uint32_t>(std::min<size_t>(chunk_len, std::max<size_t>(1u, avail_rows)))
                    : 1u;
                const uint32_t tap_start = base_offset + chunk_len - tap_n;
                for (uint32_t t = 0; t < tap_n; ++t) {
                    logit_indices.push_back(tap_start + t);
                }
                prefill_logit_row.push_back(logit_indices.size() - 1u);
                prefill_last_tok_idx.push_back(base_offset + chunk_len - 1u);
                prefill_tap_base_idx.push_back(tap_start);
                prefill_tap_count.push_back(tap_n);
            } else {
                prefill_logit_row.push_back(SIZE_MAX);
                prefill_last_tok_idx.push_back(UINT32_MAX);
                prefill_tap_base_idx.push_back(0);
                prefill_tap_count.push_back(0);
            }
        }

        std::vector<uint32_t> decode_kv_slots;
        std::vector<size_t> decode_logit_row_start;
        std::vector<size_t> decode_verify_count;
        std::vector<uint32_t> decode_first_tok_idx;
        std::vector<std::vector<uint8_t>> decode_sconv_snapshots(batch.decodes.size());
        for (size_t i = 0; i < batch.decodes.size(); ++i) {
            const auto& d = batch.decodes[i];
            auto kv_slot_res = kv_slots_->acquire_or_get(d.sequence_id);
            if (!kv_slot_res.has_value()) return std::unexpected(kv_slot_res.error());
            const uint32_t kv_slot = *kv_slot_res;
            decode_kv_slots.push_back(kv_slot);

            const auto& draft = draft_results[i];
            const uint32_t verify_len = 1u + static_cast<uint32_t>(draft.draft_tokens.size());
            if (kv_cache_) {
                (void)kv_cache_->ensure_capacity_for_tokens(kv_slot, d.kv_pos + verify_len);
                // Snapshot 192x SConv(k=4) state BEFORE speculative verify so any rejection
                // can roll back & replay cleanly with zero SConv drift!
                if (!draft.draft_tokens.empty()) {
                    if (const uint8_t* sp = kv_cache_->sconv_state_ptr(kv_slot)) {
                        decode_sconv_snapshots[i].resize(octoling::kSConvBytesPerSeq);
                        std::memcpy(decode_sconv_snapshots[i].data(), sp, octoling::kSConvBytesPerSeq);
                    }
                }
            }
            if (d.radix_prefix_len == 0) shared_prefix_cascade = false;

            const uint32_t seq_idx = static_cast<uint32_t>(sequences.size());
            sequences.push_back(build_slot_state(kv_slot, d.kv_pos, verify_len, d.radix_prefix_len));
            decode_logit_row_start.push_back(logit_indices.size());
            decode_verify_count.push_back(verify_len);

            const uint32_t first_idx = static_cast<uint32_t>(token_ids.size());
            decode_first_tok_idx.push_back(first_idx);
            token_ids.push_back(d.input_token);
            token_positions.push_back(d.kv_pos);
            token_seq_indices.push_back(seq_idx);
            logit_indices.push_back(first_idx);

            for (size_t k = 0; k < draft.draft_tokens.size(); ++k) {
                const uint32_t idx = static_cast<uint32_t>(token_ids.size());
                token_ids.push_back(draft.draft_tokens[k]);
                token_positions.push_back(d.kv_pos + 1u + static_cast<uint32_t>(k));
                token_seq_indices.push_back(seq_idx);
                logit_indices.push_back(idx);
            }
        }

        octoling::GoldenDumpData pass_capture;
        octoling::TargetBatchInput tg_in;
        tg_in.token_ids = token_ids;
        tg_in.token_positions = token_positions;
        tg_in.token_seq_indices = token_seq_indices;
        tg_in.sequences = sequences;
        tg_in.logit_token_indices = logit_indices;
        tg_in.num_passes = req_passes;
        tg_in.capture_dspark_taps = capture_dspark;
        tg_in.use_cascade_attention = shared_prefix_cascade;
        tg_in.prefer_arena3_int8_mirror = has_arena3_;
        tg_in.va_kv_meta = kv_cache_ ? kv_cache_->kv_meta_va() : 0;
        tg_in.va_vision_embeddings = va_vision;
        tg_in.vision_token_positions = vision_positions;
        if (batch.capture_pass_hiddens) {
            pass_capture.capture_pass_end_states = true;
            tg_in.golden_dump = &pass_capture;
        }

        if (!run_dspark_verify && dspark_ready_) {
            (void)dspark_prefill_ring_.wait_all(5000);
        }
        const uint64_t next_ev_val = ++last_target_event_val_;
        auto step_res = target_graph_.execute_step(tg_in, &target_done_event_, next_ev_val);
        if (!step_res.has_value()) {
            return std::unexpected(step_res.error());
        }
        if (step_res->telemetry.dspark_taps_captured) {
            last_tap_va_ = step_res->va_dspark_taps;
            last_tap_token_stride_ = static_cast<uint32_t>(token_ids.size());
            last_tap_seq_token_idx_.clear();
        } else {
            last_tap_va_ = 0;
            last_tap_token_stride_ = 0;
            last_tap_seq_token_idx_.clear();
        }

        octoling::EngineBatchResult out;
        const double target_gpu_ms = (step_res->telemetry.encoder_gpu_ms > 0.0)
            ? step_res->telemetry.encoder_gpu_ms
            : step_res->telemetry.commit_gpu_ms;
        out.gpu_duration_ms = target_gpu_ms + draft_gpu_ms;
        out.wall_duration_ms = out.gpu_duration_ms;

        auto sample_row = [&](size_t row, float temp, float top_p, int32_t top_k, uint64_t seed,
                              const octoling::GrammarMaskResult* mask) -> octoling::TokenId {
            const size_t stride = step_res->logit_vocab_stride;
            if (row >= step_res->logit_rows || (row + 1) * stride > step_res->logits.size()) {
                return octoling::ModelConfig::eos_token_id;
            }
            std::vector<float> row_logits(
                step_res->logits.begin() + static_cast<ptrdiff_t>(row * stride),
                step_res->logits.begin() + static_cast<ptrdiff_t>(row * stride + octoling::ModelConfig::real_vocab_end));
            if (mask && !mask->bitmask.empty()) {
                octoling::apply_full_vocab_mask(row_logits, mask->bitmask);
            }
            if (temp <= 1e-5f) {
                return octoling::SpeculativeRejectionSampler::argmax_valid(row_logits);
            }
            octoling::SamplingParams sp;
            sp.temperature = temp;
            sp.top_p = top_p;
            sp.top_k = (top_k > 0) ? static_cast<uint32_t>(top_k) : 0u;
            sp.seed = seed;
            std::vector<float> probs;
            octoling::SpeculativeRejectionSampler::logits_to_probs(row_logits, sp, probs);
            uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ull;
            return octoling::SpeculativeRejectionSampler::sample_from_probs(probs, rng);
        };

        for (size_t i = 0; i < batch.prefills.size(); ++i) {
            const auto& p = batch.prefills[i];
            if (kv_cache_) {
                (void)kv_cache_->advance_seq_len(prefill_kv_slots[i], static_cast<uint32_t>(p.tokens.size()));
            }
            out.total_prefill_tokens += static_cast<uint32_t>(p.tokens.size());
            octoling::EngineSequenceOutput so;
            so.sequence_id = p.sequence_id;
            so.finished_prefill_chunk = true;
            so.effective_varloop_passes = p.varloop_passes;
            if (prefill_logit_row[i] != SIZE_MAX) {
                // Apply step-0 Super Core #1 grammar mask on the first emitted token!
                so.emitted_tokens.push_back(sample_row(
                    prefill_logit_row[i],
                    p.temperature,
                    p.top_p,
                    p.top_k,
                    p.rng_seed,
                    p.grammar_mask.get()));
                if (step_res->telemetry.dspark_taps_captured && prefill_last_tok_idx[i] != UINT32_MAX) {
                    last_tap_seq_token_idx_[p.sequence_id] = prefill_last_tok_idx[i];
                    if (prefill_tap_count[i] > 0 && dspark_ready_ && !dspark_kv_slab_owner_.empty()) {
                        ensure_dspark_slab_owner(0, p.sequence_id);
                        const uint32_t start_pos =
                            p.kv_start_pos + static_cast<uint32_t>(p.tokens.size()) - prefill_tap_count[i];
                        (void)prefill_dspark_ctx_kv(
                            step_res->va_dspark_taps,
                            static_cast<uint32_t>(token_ids.size()),
                            prefill_tap_base_idx[i],
                            dspark_kv_buf_.gpu_address(),
                            start_pos,
                            prefill_tap_count[i]);
                    }
                }
            }
            out.prefill_outputs.push_back(std::move(so));
        }

        std::vector<uint32_t> replay_accepted_count(batch.decodes.size(), UINT32_MAX);
        for (size_t i = 0; i < batch.decodes.size(); ++i) {
            const auto& d = batch.decodes[i];
            const auto& draft = draft_results[i];
            const uint32_t kv_slot = decode_kv_slots[i];

            octoling::EngineSequenceOutput so;
            so.sequence_id = d.sequence_id;
            so.effective_varloop_passes = d.varloop_passes;
            if (batch.capture_pass_hiddens) {
                so.pass_hiddens = pass_capture.core_pass_end_states;
            }

            if (!draft.draft_tokens.empty()) {
                const size_t stride = step_res->logit_vocab_stride;
                const size_t row0 = decode_logit_row_start[i];
                const size_t rows_n = decode_verify_count[i];
                std::vector<float> verify_logits_buf(
                    step_res->logits.data() + row0 * stride,
                    step_res->logits.data() + (row0 + rows_n) * stride);

                // Apply Super Core #1 grammar masks to EVERY target verification row 0..K
                // so neither rejected draft resamples nor bonus row K can violate grammar!
                if (d.grammar_constrained) {
                    for (size_t r = 0; r < rows_n; ++r) {
                        const octoling::GrammarMaskResult* row_mask = nullptr;
                        if (r < draft_step_masks[i].size() && !draft_step_masks[i][r].bitmask.empty()) {
                            row_mask = &draft_step_masks[i][r];
                        } else if (r == 0 && d.grammar_mask && !d.grammar_mask->bitmask.empty()) {
                            row_mask = d.grammar_mask.get();
                        }
                        if (row_mask) {
                            octoling::apply_full_vocab_mask(
                                std::span<float>(
                                    verify_logits_buf.data() + r * stride,
                                    octoling::ModelConfig::real_vocab_end),
                                row_mask->bitmask);
                        }
                    }
                }

                std::span<const float> verify_logits(verify_logits_buf.data(), verify_logits_buf.size());

                octoling::VerifyOutcome vo;
                if (d.temperature <= 1e-5f || draft.draft_probs.size() != draft.draft_tokens.size()) {
                    vo = octoling::SpeculativeRejectionSampler::verify_greedy(
                        draft.draft_tokens, verify_logits, static_cast<uint32_t>(stride));
                } else {
                    octoling::SamplingParams sp;
                    sp.temperature = d.temperature;
                    sp.top_p = d.top_p;
                    sp.top_k = (d.top_k > 0) ? static_cast<uint32_t>(d.top_k) : 0u;
                    sp.seed = d.rng_seed;
                    uint64_t rng = d.rng_seed ^ d.kv_pos;
                    vo = octoling::SpeculativeRejectionSampler::verify_stochastic(
                        draft.draft_tokens, draft.draft_probs, verify_logits,
                        static_cast<uint32_t>(stride), sp, rng);
                }

                so.drafted_tokens = draft.draft_tokens;
                so.drafted_count = static_cast<uint32_t>(draft.draft_tokens.size());
                so.accepted_draft_count = vo.num_draft_accepted;
                so.emitted_tokens = std::move(vo.emitted_tokens);

                dspark_loop_.stopping_law().observe_cycle(
                    so.drafted_count,
                    so.accepted_draft_count,
                    draft_gpu_ms,
                    target_gpu_ms,
                    static_cast<uint32_t>(batch.decodes.size()),
                    d.kv_pos);

                if (so.accepted_draft_count < so.drafted_count) {
                    replay_accepted_count[i] = so.accepted_draft_count;
                } else if (step_res->telemetry.dspark_taps_captured && so.accepted_draft_count > 0 &&
                           i < dspark_kv_slab_owner_.size()) {
                    ensure_dspark_slab_owner(i, d.sequence_id);
                    const octoling::GPUAddress dkv_va =
                        dspark_kv_buf_.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride_;
                    const bool async_ctx_kv = (batch.decodes.size() == 1 && batch.prefills.empty());
                    (void)prefill_dspark_ctx_kv(
                        step_res->va_dspark_taps,
                        static_cast<uint32_t>(token_ids.size()),
                        decode_first_tok_idx[i],
                        dkv_va,
                        d.kv_pos,
                        so.accepted_draft_count,
                        async_ctx_kv ? &target_done_event_ : nullptr,
                        async_ctx_kv ? &last_target_event_val_ : nullptr);
                }
            } else {
                const auto tok = sample_row(
                    decode_logit_row_start[i],
                    d.temperature,
                    d.top_p,
                    d.top_k,
                    d.rng_seed,
                    d.grammar_mask.get());
                so.emitted_tokens.push_back(tok);
            }

            if (kv_cache_) {
                (void)kv_cache_->set_seq_len(
                    kv_slot,
                    d.kv_pos + static_cast<uint32_t>(so.emitted_tokens.size()),
                    d.radix_prefix_len);
            }
            if (step_res->telemetry.dspark_taps_captured) {
                last_tap_seq_token_idx_[d.sequence_id] =
                    decode_first_tok_idx[i] + so.accepted_draft_count;
            }
            out.total_decode_tokens += static_cast<uint32_t>(so.emitted_tokens.size());
            out.decode_outputs.push_back(std::move(so));
        }

        // Phase B: SConv(k=4) rollback of accepted tokens for any sequence with partial/zero
        // draft acceptance (zero-replay UMA trace reconstruction when captured, else GPU replay).
        bool any_replayed = false;
        for (size_t i = 0; i < batch.decodes.size(); ++i) {
            if (replay_accepted_count[i] == UINT32_MAX) continue;
            const auto& d = batch.decodes[i];
            const auto& draft = draft_results[i];
            const uint32_t kv_slot = decode_kv_slots[i];
            const uint32_t acc = replay_accepted_count[i];
            const uint32_t rlen = 1u + acc;

            if (step_res->telemetry.sconv_trace_captured && kv_cache_ && !decode_sconv_snapshots[i].empty()) {
                if (uint8_t* sp = kv_cache_->sconv_state_ptr(kv_slot)) {
                    if (target_graph_.reconstruct_sconv_state(
                            sp,
                            decode_sconv_snapshots[i].data(),
                            static_cast<uint32_t>(token_ids.size()),
                            decode_first_tok_idx[i],
                            rlen)) {
                        if (step_res->telemetry.dspark_taps_captured && acc > 0 && i < dspark_kv_slab_owner_.size()) {
                            ensure_dspark_slab_owner(i, d.sequence_id);
                            const octoling::GPUAddress dkv_va =
                                dspark_kv_buf_.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride_;
                            const bool async_ctx_kv = (batch.decodes.size() == 1 && batch.prefills.empty());
                            (void)prefill_dspark_ctx_kv(
                                step_res->va_dspark_taps,
                                static_cast<uint32_t>(token_ids.size()),
                                decode_first_tok_idx[i],
                                dkv_va,
                                d.kv_pos,
                                acc,
                                async_ctx_kv ? &target_done_event_ : nullptr,
                                async_ctx_kv ? &last_target_event_val_ : nullptr);
                        }
                        continue;
                    }
                }
            }

            any_replayed = true;
            if (kv_cache_) {
                if (!decode_sconv_snapshots[i].empty()) {
                    if (uint8_t* sp = kv_cache_->sconv_state_ptr(kv_slot)) {
                        std::memcpy(sp, decode_sconv_snapshots[i].data(), octoling::kSConvBytesPerSeq);
                    }
                }
                (void)kv_cache_->set_seq_len(kv_slot, d.kv_pos, d.radix_prefix_len);
            }

            std::vector<octoling::TokenId> rtoks;
            std::vector<uint32_t> rpos(rlen), rseq(rlen, 0), rlog(rlen);
            rtoks.reserve(rlen);
            rtoks.push_back(d.input_token);
            for (uint32_t k = 0; k < acc; ++k) {
                rtoks.push_back(draft.draft_tokens[k]);
            }
            std::iota(rpos.begin(), rpos.end(), d.kv_pos);
            std::iota(rlog.begin(), rlog.end(), 0u);
            std::array<octoling::SequenceSlotState, 1> rseqs = {
                build_slot_state(kv_slot, d.kv_pos, rlen, d.radix_prefix_len)};

            octoling::TargetBatchInput rin;
            rin.token_ids = rtoks;
            rin.token_positions = rpos;
            rin.token_seq_indices = rseq;
            rin.sequences = rseqs;
            rin.logit_token_indices = rlog;
            rin.num_passes = req_passes;
            rin.capture_dspark_taps = capture_dspark;
            rin.prefer_arena3_int8_mirror = has_arena3_;
            rin.va_kv_meta = kv_cache_ ? kv_cache_->kv_meta_va() : 0;

            const uint64_t rev = ++last_target_event_val_;
            auto rres = target_graph_.execute_step(rin, &target_done_event_, rev);
            if (!rres.has_value()) {
                return std::unexpected(rres.error());
            }
            const double replay_ms = (rres->telemetry.encoder_gpu_ms > 0.0)
                ? rres->telemetry.encoder_gpu_ms
                : rres->telemetry.commit_gpu_ms;
            out.gpu_duration_ms += replay_ms;
            out.wall_duration_ms += replay_ms;
            if (kv_cache_) {
                (void)kv_cache_->set_seq_len(kv_slot, d.kv_pos + rlen, d.radix_prefix_len);
            }
            if (rres->telemetry.dspark_taps_captured) {
                if (acc > 0 && i < dspark_kv_slab_owner_.size()) {
                    ensure_dspark_slab_owner(i, d.sequence_id);
                    const octoling::GPUAddress dkv_va =
                        dspark_kv_buf_.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride_;
                    (void)prefill_dspark_ctx_kv(
                        rres->va_dspark_taps, rlen, 0u, dkv_va, d.kv_pos, acc);
                }
                if (batch.decodes.size() == 1 && batch.prefills.empty()) {
                    last_tap_va_ = rres->va_dspark_taps;
                    last_tap_token_stride_ = rlen;
                    last_tap_seq_token_idx_.clear();
                    last_tap_seq_token_idx_[d.sequence_id] = acc;
                }
            }
        }
        if (any_replayed && !(batch.decodes.size() == 1 && batch.prefills.empty())) {
            last_tap_va_ = 0;
            last_tap_token_stride_ = 0;
            last_tap_seq_token_idx_.clear();
        }

        return out;
    }

    octoling::PrecisionProfile precision_profile() const noexcept override { return profile_; }
    bool supports_dspark() const noexcept override { return dspark_ready_; }

private:
    void ensure_dspark_slab_owner(size_t slab_idx, uint64_t seq_id) {
        if (slab_idx >= dspark_kv_slab_owner_.size()) return;
        if (dspark_kv_slab_owner_[slab_idx] != seq_id) {
            if (void* p = dspark_kv_buf_.contents()) {
                std::memset(
                    static_cast<uint8_t*>(p) + slab_idx * dspark_kv_slot_stride_,
                    0,
                    dspark_kv_slot_stride_);
            }
            if (void* p = dspark_rnn_buf_.contents()) {
                std::memset(
                    static_cast<uint8_t*>(p) + slab_idx * dspark_rnn_slot_stride_,
                    0,
                    dspark_rnn_slot_stride_);
            }
            dspark_kv_slab_owner_[slab_idx] = seq_id;
        }
    }

    octoling::Status prefill_dspark_ctx_kv(
        octoling::GPUAddress va_target_taps,
        uint32_t tap_stride,
        uint32_t tap_base_offset,
        octoling::GPUAddress dspark_kv_slot_va,
        uint32_t start_pos,
        uint32_t count,
        octoling::SharedEvent* async_signal_ev = nullptr,
        uint64_t* io_ev_val = nullptr)
    {
        if (!dspark_ready_ || count == 0 || va_target_taps == 0 || dspark_kv_slot_va == 0) {
            return {};
        }
        const auto* pso_fuse = registry_.find(octoling::KernelId::DSparkTapFuse);
        const auto* pso_qkv = registry_.find(octoling::KernelId::DSparkQkvCtx);
        if (!pso_fuse || !pso_qkv) {
            return {};
        }

        struct alignas(16) DSparkLayerParamsLocal {
            uint32_t batch_size;
            uint32_t step_k;
            uint32_t layer_idx;
            uint32_t logits_stride;
            uint32_t need_full_201k;
            uint32_t reserved[3];
            uint64_t va_kv_base;
            uint64_t va_rnn_state;
            uint64_t reserved_va[2];
        };
        struct alignas(16) DSparkSeqMetaBlockLocal {
            uint32_t seq_pos[16];
            uint32_t ctx_len[16];
            int32_t  cur_tok[16];
            uint32_t has_grammar_mask[16];
        };
        static_assert(sizeof(DSparkLayerParamsLocal) == 64);
        static_assert(sizeof(DSparkSeqMetaBlockLocal) == 256);

        if (count > 1024u) {
            const uint32_t skip = count - 1024u;
            tap_base_offset += skip;
            start_pos += skip;
            count = 1024u;
        }

        auto* base_cpu = static_cast<uint8_t*>(dspark_prefill_buf_.contents());
        const octoling::GPUAddress base_va = dspark_prefill_buf_.gpu_address();

        for (uint32_t done = 0; done < count; done += kDSparkPrefillChunk) {
            const uint32_t n = std::min<uint32_t>(kDSparkPrefillChunk, count - done);
            auto slot_res = dspark_prefill_ring_.acquire_and_begin(5000);
            if (!slot_res.has_value()) return std::unexpected(slot_res.error());
            auto* slot = *slot_res;

            const size_t ring_off =
                (slot->index & 1u) * (static_cast<size_t>(kDSparkPrefillChunk) * kDSparkPrefillSlotStride);
            uint8_t* ring_cpu = base_cpu + ring_off;
            const octoling::GPUAddress ring_va = base_va + ring_off;

            auto enc_res = slot->command_buffer.compute_encoder();
            if (!enc_res.has_value()) return std::unexpected(enc_res.error());
            auto& enc = *enc_res;

            enc.set_argument_table(slot->argument_table);
            slot->argument_table.set_address(global_desc_buf_.gpu_address(), 0);
            slot->argument_table.set_address(va_target_taps, 1);

            enc.set_pipeline(*pso_fuse);
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t pos = start_pos + done + t;
                const uint32_t tap_off = tap_base_offset + done + t;
                const size_t slot_byte_off = static_cast<size_t>(t) * kDSparkPrefillSlotStride;
                uint8_t* slot_cpu = ring_cpu + slot_byte_off;
                const octoling::GPUAddress va_work = ring_va + slot_byte_off;
                const octoling::GPUAddress va_params0 = va_work + kDSparkPrefillSlotWorkBytes;

                DSparkSeqMetaBlockLocal meta{};
                meta.seq_pos[0] = pos + 1u;
                meta.ctx_len[0] = pos + 1u;
                meta.cur_tok[0] = 0;
                meta.has_grammar_mask[0] = 0u;
                std::memcpy(slot_cpu, &meta, sizeof(meta));

                auto* params_arr = reinterpret_cast<DSparkLayerParamsLocal*>(
                    slot_cpu + kDSparkPrefillSlotWorkBytes);
                for (uint32_t layer = 0; layer < octoling::MtpConfig::n_layers; ++layer) {
                    params_arr[layer] = DSparkLayerParamsLocal{
                        .batch_size = 1u,
                        .step_k = 0u,
                        .layer_idx = layer,
                        .logits_stride = 0u,
                        .need_full_201k = 0u,
                        .reserved = {1u, tap_stride, tap_off},
                        .va_kv_base = dspark_kv_slot_va,
                        .va_rnn_state = 0u,
                        .reserved_va = {0u, 0u},
                    };
                }

                slot->argument_table.set_address(va_work, 2);
                slot->argument_table.set_address(va_work, 3);
                slot->argument_table.set_address(va_work, 4);
                slot->argument_table.set_address(va_params0, 5);
                enc.dispatch_threadgroups({1, 1, 1}, {256, 1, 1});
            }

            enc.barrier(octoling::VisibilityOptions::Device);

            enc.set_pipeline(*pso_qkv);
            for (uint32_t t = 0; t < n; ++t) {
                const size_t slot_byte_off = static_cast<size_t>(t) * kDSparkPrefillSlotStride;
                const octoling::GPUAddress va_work = ring_va + slot_byte_off;
                const octoling::GPUAddress va_params0 = va_work + kDSparkPrefillSlotWorkBytes;
                slot->argument_table.set_address(va_work, 2);
                slot->argument_table.set_address(va_work, 3);
                slot->argument_table.set_address(va_work, 4);
                for (uint32_t layer = 0; layer < octoling::MtpConfig::n_layers; ++layer) {
                    slot->argument_table.set_address(va_params0 + layer * sizeof(DSparkLayerParamsLocal), 5);
                    enc.dispatch_threadgroups({16, 1, 1}, {128, 1, 1});
                }
            }

            enc.end_encoding();
            const uint64_t sig = dspark_prefill_ring_.end_and_submit(target_queue_, *slot);
            if (async_signal_ev != nullptr && io_ev_val != nullptr && count <= kDSparkPrefillChunk) {
                const uint64_t next_ev = ++(*io_ev_val);
                target_queue_.signal_event(*async_signal_ev, next_ev);
            } else if (!dspark_prefill_ring_.fence_event().wait_until_signaled(sig, 5000)) {
                return octoling::make_error(
                    octoling::ErrorCode::Timeout, "DSpark context KV prefill timed out");
            }
        }
        return {};
    }

    octoling::PrecisionProfile profile_ = octoling::PrecisionProfile::TurboSafe;
    bool has_arena3_ = false;
    bool dspark_ready_ = false;
    uint32_t max_loop_passes_ = octoling::ModelConfig::default_loop_passes;
    uint32_t active_desc_passes_ = octoling::ModelConfig::default_loop_passes;
    uint32_t max_logit_rows_ = 128;
    octoling::Ink5Loader loader_;
    std::array<octoling::GPUAddress, 4> arena_vas_ = {0, 0, 0, 0};
    std::array<octoling::MetalBuffer, 4> arena_buffers_;
    octoling::MetalBuffer layer_desc_buf_;
    octoling::MetalBuffer global_desc_buf_;
    octoling::MetalBuffer dspark_kv_buf_;
    octoling::MetalBuffer dspark_rnn_buf_;
    octoling::MetalBuffer dspark_prefill_buf_;
    octoling::TripleBufferedCommandRing dspark_prefill_ring_;
    size_t dspark_kv_slot_stride_ = 0;
    size_t dspark_rnn_slot_stride_ = 0;
    std::vector<uint64_t> dspark_kv_slab_owner_;
    std::optional<octoling::Top32kTable> top32k_table_;
    octoling::CommandQueue target_queue_;
    octoling::SharedEvent target_done_event_;
    uint64_t last_target_event_val_ = 0;
    octoling::GPUAddress last_tap_va_ = 0;
    uint32_t last_tap_token_stride_ = 0;
    std::unordered_map<uint64_t, uint32_t> last_tap_seq_token_idx_;
    octoling::PipelineRegistry registry_;
    octoling::TargetGraph target_graph_;
    std::optional<octoling::LoraAdapter> lora_adapter_;
    octoling::DSparkDraftLoop dspark_loop_;
    std::shared_ptr<octoling::KVCacheManager> kv_cache_;
    std::shared_ptr<KvSlotRegistry> kv_slots_;
};
#endif

} // namespace

int main(int argc, char** argv) {
    DaemonOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return 1;
    }
    if (opts.show_help) {
        print_usage(argv[0]);
        return 0;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    const auto host_info = octoling::query_host_hardware_info();
    const auto therm_profile = octoling::ThermalProfile::for_machine(host_info.machine_class);

    std::cout << "[octoling] Starting Inkling 2 Mini Metal 4.1 Server\n"
              << "  Host       : " << host_info.hw_model << " (" << therm_profile.profile_name
              << ", retention target >= " << (therm_profile.target_retention * 100.0) << "%)\n"
              << "  Profile    : " << (opts.profile == octoling::PrecisionProfile::Exact ? "exact" : "turbo-safe")
              << (opts.prefill_int8_mirror ? " + Arena3 INT8 Prefill Mirror" : "") << "\n"
              << (opts.lora_path.empty() ? "" : ("  LoRA       : " + opts.lora_path.string() + " (scale=" + std::to_string(opts.lora_scale) + ")\n"))
              << "  KV Format  : " << (opts.kv_format == octoling::KVFormat::T1_FP8K_INT8V ? "t1 (FP8-K + INT8-V)" : "bf16") << "\n"
              << "  Radix Pool : " << opts.radix_gb << " GiB unified RAM"
              << (opts.nvme_cache_dir.empty() ? "" : (" (NVMe snapshot: " + opts.nvme_cache_dir.string() + ")")) << "\n"
              << "  DSpark     : " << ((opts.enable_dspark && !opts.varloop_research) ? "ON (N==3 locked)" : "OFF") << "\n"
              << "  Varloop    : " << (opts.varloop_research ? ("TML-d24-varloop-research (N=" + std::to_string(opts.varloop_passes) + ", DSpark=OFF, LazyBackfill=OFF)") : "standard (N=3)") << "\n"
              << "  Max Batch  : " << opts.max_batch_size << " pinned agents\n"
              << "  Listen     : http://" << opts.host << ":" << opts.port << "\n";

#if !defined(OCTOLING_HAS_FRONTEND)
    std::cerr << "[octoling] Error: built without octoling_frontend target (HTTP/tokenizer unavailable).\n";
    return 1;
#else
    std::shared_ptr<const octoling::Tokenizer> tokenizer;
    std::shared_ptr<const octoling::VocabGrammarIndex> grammar_index;
    std::optional<octoling::Top32kTable> top32k_table;

    if (std::filesystem::exists(opts.tokenizer_dir / "tiktoken" / "tokenizer.model")) {
        auto tok_res = octoling::Tokenizer::load(opts.tokenizer_dir);
        if (!tok_res.has_value()) {
            std::cerr << "[octoling] Failed to load tokenizer from " << opts.tokenizer_dir
                      << ": " << tok_res.error().message << "\n";
            return 1;
        }
        tokenizer = std::make_shared<octoling::Tokenizer>(std::move(*tok_res));
        top32k_table = tokenizer->build_top32k_table();

        auto gidx_res = octoling::VocabGrammarIndex::build(*tokenizer);
        if (gidx_res.has_value()) {
            grammar_index = std::move(*gidx_res);
        }
        std::cout << "[octoling] Loaded Tokenizer (vocab=" << tokenizer->vocab_size()
                  << ", Top-32k LUT=" << (octoling::Top32kTable::lut_bytes() / 1024) << " KiB)\n";
    } else if (!opts.mock_engine) {
        std::cerr << "[octoling] Warning: tokenizer not found in " << opts.tokenizer_dir
                  << " (pass --tokenizer-dir <model/>)\n";
    }

    std::shared_ptr<octoling::ExecutionEngine> engine;
    std::shared_ptr<octoling::PrefixCacheInterface> prefix_cache;
    std::shared_ptr<octoling::VisionEncoderInterface> vision_encoder;

    octoling::Metal4Device device;
    octoling::ResidencySet residency_set;
    auto residency_mu = std::make_shared<std::mutex>();
    octoling::MetalIOQueue io_queue;
    octoling::SharedEvent grammar_sync_event;
    [[maybe_unused]] bool has_gpu_device = false;

    if (!opts.mock_engine) {
        auto dev_res = octoling::Metal4Device::create_default();
        if (dev_res.has_value()) {
            device = std::move(*dev_res);
            has_gpu_device = true;
            if (auto rs = device.create_residency_set(128, "octoling_permanent_residency"); rs.has_value()) {
                residency_set = std::move(*rs);
            }
            if (auto ioq = device.create_io_queue(); ioq.has_value()) {
                io_queue = std::move(*ioq);
            }
            if (auto ev = device.create_shared_event("octoling_grammar_sync"); ev.has_value()) {
                grammar_sync_event = std::move(*ev);
            }
            std::cout << "[octoling] Metal 4 Device: " << device.info().name
                      << " (" << device.info().architecture_name
                      << ", working_set=" << (device.info().recommended_max_working_set_bytes >> 30)
                      << " GiB)\n";
        } else {
            std::cerr << "[octoling] Metal 4 GPU unavailable (" << dev_res.error().message
                      << "); use --mock-engine for CPU dry-run.\n";
            return 1;
        }
    }

#if defined(OCTOLING_HAS_KV_RADIX)
    std::shared_ptr<octoling::KVCacheManager> kv_cache;
    std::shared_ptr<KvSlotRegistry> kv_slots;
    if (!opts.mock_engine) {
        octoling::KVCacheConfig kv_cfg;
        kv_cfg.format = opts.kv_format;
        kv_cfg.max_seqs = opts.max_batch_size;
        kv_cfg.global_pool_budget_bytes = opts.radix_gb * 1024ULL * 1024ULL * 1024ULL;
        auto kv_res = octoling::KVCacheManager::create(
            kv_cfg, has_gpu_device ? &device : nullptr, has_gpu_device ? &residency_set : nullptr);
        if (!kv_res.has_value()) {
            std::cerr << "[octoling] KVCacheManager init failed: " << kv_res.error().message << "\n";
            return 1;
        }
        kv_cache = std::move(*kv_res);
        kv_slots = std::make_shared<KvSlotRegistry>(kv_cache);

        octoling::RadixPoolConfig rcfg;
        rcfg.max_ram_bytes = opts.radix_gb * 1024ULL * 1024ULL * 1024ULL;
        rcfg.precision_profile = opts.profile;
        auto radix_pool = std::make_shared<octoling::RadixPrefixPool>(*kv_cache, rcfg);

        std::shared_ptr<octoling::NvmeSnapshotStore> nvme_store;
        if (!opts.nvme_cache_dir.empty()) {
            nvme_store = std::make_shared<octoling::NvmeSnapshotStore>(opts.nvme_cache_dir);
        }
        auto prod_cache = std::make_shared<ProductionPrefixCache>(
            radix_pool,
            nvme_store,
            kv_slots,
            has_gpu_device ? &device : nullptr,
            io_queue.valid() ? &io_queue : nullptr);
        (void)prod_cache->reload_from_nvme_if_present();
        prefix_cache = prod_cache;
    }
#endif

#if defined(OCTOLING_HAS_ANE)
    if (!opts.ane_vit_dir.empty() || !opts.mock_engine) {
        octoling::AneVitConfig ane_cfg;
        ane_cfg.model_dir = opts.ane_vit_dir;
        ane_cfg.require_ane = false;
        ane_cfg.allow_mock_fallback = true;
        auto vit_res = octoling::AneVit::create(ane_cfg, has_gpu_device ? &device : nullptr);
        if (vit_res.has_value()) {
            vision_encoder = std::make_shared<ProductionVisionEncoder>(
                std::move(*vit_res),
                has_gpu_device ? &residency_set : nullptr,
                residency_mu);
        }
    }
#endif

    const octoling::Top32kTable* active_top32k = top32k_table ? &*top32k_table : nullptr;

    if (opts.mock_engine) {
        engine = std::make_shared<DryRunExecutionEngine>(opts.profile, opts.enable_dspark && !opts.varloop_research);
    } else {
#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
        if (opts.model_path.empty()) {
            std::cerr << "[octoling] Error: --model <path.ink5> is required unless --mock-engine is set.\n";
            return 1;
        }
        auto eng_res = Metal4ExecutionEngine::create(
            opts, device, residency_set, kv_cache, kv_slots);
        if (!eng_res.has_value()) {
            std::cerr << "[octoling] Engine init failed: " << eng_res.error().message << "\n";
            return 1;
        }
        if ((*eng_res)->top32k_table() != nullptr) {
            active_top32k = (*eng_res)->top32k_table();
        }
        engine = std::move(*eng_res);
#else
        std::cerr << "[octoling] Warning: full Metal engine targets not linked; falling back to dry-run engine.\n";
        engine = std::make_shared<DryRunExecutionEngine>(opts.profile, opts.enable_dspark && !opts.varloop_research);
#endif
    }

    octoling::SchedulerConfig sched_cfg;
    sched_cfg.max_batch_size = opts.max_batch_size;
    sched_cfg.enable_dspark = opts.enable_dspark && !opts.varloop_research;
    sched_cfg.varloop.research_profile_enabled = opts.varloop_research;
    sched_cfg.varloop.default_passes = opts.varloop_passes;
    sched_cfg.enable_async_nvme_persistence = !opts.nvme_cache_dir.empty();

    auto thermal_cruise = std::make_shared<octoling::ThermalCruise>(sched_cfg.thermal);
    auto scheduler = std::make_shared<octoling::Scheduler>(
        sched_cfg,
        engine,
        prefix_cache,
        vision_encoder,
        thermal_cruise,
        active_top32k,
        grammar_sync_event.valid() ? &grammar_sync_event : nullptr);
    scheduler->start();

    auto backend = std::make_shared<octoling::SchedulerBackend>(scheduler, tokenizer);
    auto router = std::make_shared<octoling::HttpRouter>(backend, tokenizer, grammar_index);

    octoling::ServerConfig srv_cfg;
    srv_cfg.host = opts.host;
    srv_cfg.port = opts.port;
    srv_cfg.io_threads = 1;
    // Allow all max_batch_size concurrent HTTP/SSE agents to block zero-spin in generate()
    // plus headroom for /health and /metrics probes without throttling batching concurrency.
    srv_cfg.worker_threads = std::max<uint32_t>(opts.max_batch_size + 2u, 4u);

    octoling::HttpServer server(srv_cfg, router);
    if (auto st = server.start(); !st.has_value()) {
        std::cerr << "[octoling] Failed to start HTTP server: " << st.error().message << "\n";
        scheduler->stop(/*flush_nvme_snapshots=*/true);
        return 1;
    }

    std::cout << "[octoling] Listening on http://" << opts.host << ":" << server.bound_port()
              << " (Ctrl+C to flush NVMe snapshots and exit)\n";

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::cout << "\n[octoling] Shutdown requested — stopping HTTP server and flushing NVMe Radix snapshots...\n";
    server.stop();
    const auto final_stats = scheduler->stats();
    scheduler->stop(/*flush_nvme_snapshots=*/true);

    std::cout << "[octoling] Clean shutdown complete: requests=" << final_stats.total_requests_completed
              << ", completion_tokens=" << final_stats.total_completion_tokens
              << ", swa_evictions=" << final_stats.swa_eviction_count
              << ", host_cpu=" << final_stats.thermal.cpu.host_cpu_percent << "%\n";
    return 0;
#endif
}
