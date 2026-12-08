#include "octoling/metal4_hal.hpp"
#include "octoling/scheduler.hpp"
#include "octoling/thermal_cruise.hpp"
#include "octoling/types.hpp"

#if defined(OCTOLING_HAS_INK5)
#include "octoling/ink5_loader.hpp"
#endif

#if defined(OCTOLING_HAS_KV_RADIX)
#include "octoling/kv_cache.hpp"
#include "octoling/radix_pool.hpp"
#endif

#if defined(OCTOLING_HAS_FRONTEND)
#include "octoling/tokenizer.hpp"
#endif

#if defined(OCTOLING_HAS_ENGINE)
#include "octoling/dspark_loop.hpp"
#include "octoling/lora_adapter.hpp"
#include "octoling/target_graph.hpp"
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr double kM5MaxPeakDramGbs = 614.0;
constexpr double kM5MaxPeakFp16Tflops = 70.0;
constexpr double kM5MaxPeakInt8Tops = 120.0;
constexpr double kExactDecodeBytesPerTok = 5.497238112e9;
constexpr double kTurboSafeDecodeBytesPerTok = 3.8419e9;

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

enum class BenchMode : uint8_t {
    None = 0,
    GoldenDump,
    Decode,
    Prefill,
    ReplayCheck,
    ThermalSoak,
    RadixBench,
    EvalSuite,
};

struct BenchOptions {
    BenchMode mode = BenchMode::None;
    std::filesystem::path model_path;
    std::filesystem::path lora_path;
    float lora_scale = 1.0f;
    std::filesystem::path model_exact = "weights/inkling2_exact.ink5";
    std::filesystem::path model_turbo = "weights/inkling2_turbo_safe.ink5";
    std::filesystem::path model_arena3 = "weights/inkling2_turbo_arena3.ink5";
    std::filesystem::path tokenizer_dir = "model";
    std::filesystem::path shader_dir = "shaders";
    std::filesystem::path shader_cache_dir;
    std::filesystem::path out_dir = "bench_out";
    bool out_explicit = false;
    std::filesystem::path golden_dir;
    std::filesystem::path nvme_cache_dir;
    std::filesystem::path json_out;

    octoling::PrecisionProfile profile = octoling::PrecisionProfile::TurboSafe;
    bool prefill_int8_mirror = false;
    octoling::KVFormat kv_format = octoling::KVFormat::T1_FP8K_INT8V;
    uint64_t radix_gb = 48;

    uint32_t batch_size = 1;
    uint32_t tokens = 256;
    uint32_t prompt_len = 4096;
    uint32_t chunk_size = 1024;
    uint32_t replays = 10;
    uint32_t duration_sec = 600;
    bool dspark = false;
    bool profile_stages = false;
    bool varloop_research = false;
    uint32_t varloop_passes = octoling::ModelConfig::default_loop_passes;
    bool mock_mode = false;
    bool show_help = false;
    std::string filter = "all";
    bool quick = false;
    bool no_mlock = false;
    bool no_crc = false;
    std::vector<octoling::TokenId> prompt_tokens;
};

void print_usage(const char* argv0) {
    std::cout
        << "octoling_bench — Inkling 2 Mini Pillar 6 Verification & M5 Max Roofline CLI\n\n"
        << "Usage: " << argv0 << " --mode <mode> [options]\n\n"
        << "Modes:\n"
        << "  golden-dump   Dump P0..P47 hidden states, router top-8, and FP32 logits (.safetensors + .json)\n"
        << "  decode        Plain B=1, DSpark, or B=16 aggregate decode tok/s + % of 614 GB/s roofline\n"
        << "  prefill       Chunked prefill tok/s + peak scratchpad MiB (<=350 MiB) + % of 70 TFLOPS\n"
        << "  replay-check  Tier 4 fixed-C 0 ULP deterministic replay verification across N replays\n"
        << "  thermal-soak  Tier 4 sustained thermal cruise retention telemetry (MBP 16\" >=90%, Studio >=98%)\n"
        << "  radix-bench   Warm unified-RAM vs cold-reboot NVMe 100K TTFT benchmark\n"
        << "  eval-suite    Single-process full/quick correctness + benchmark + stage-profile suite\n\n"
        << "Common Options:\n"
        << "  --model <path.ink5>          Path to .ink5 weight container\n"
        << "  --lora <path.gguf>           Optional runtime GGUF LoRA adapter\n"
        << "  --lora-scale <float>         LoRA strength multiplier (default: 1.0)\n"
        << "  --profile exact|turbo-safe   Precision profile (default: turbo-safe)\n"
        << "  --prefill-int8-mirror        Enable Arena 3 calibrated row-wide INT8 prefill mirror\n"
        << "  --kv-format t1|bf16          KV format (default: t1)\n"
        << "  --shader-dir <dir>           Shader root directory (default: shaders)\n"
        << "  --shader-cache <dir>         MTL4Archive binary cache directory\n"
        << "  --prompt-tokens <t0,t1,...>  Comma-separated prompt token IDs\n"
        << "  --out <path>                 Output dir (golden-dump) or JSON file path (eval-suite)\n"
        << "  --golden-dir <dir>           Optional safetensors dump dir for eval-suite full mode\n"
        << "  --filter <spec>              eval-suite filter (all|b1|b16|prefill|dspark|arena3|<ckpt>:<wl>)\n"
        << "  --quick                      eval-suite Stage-1 fast screen (1 check + 3 iters, no stage profiles)\n"
        << "  --no-mlock                   Skip Arena 0 mlock during .ink5 open (Stage-1 fast screen)\n"
        << "  --no-crc                     Skip header/manifest CRC during .ink5 open (Stage-1 fast screen)\n"
        << "  --batch <1|16>               Concurrent agent batch size (default: 1)\n"
        << "  --dspark / --no-dspark       Enable/disable DSpark (default: off unless --dspark)\n"
        << "  --profile-stages             Opt-in per-stage GPU timestamp micro-profile (OFF by default)\n"
        << "  --tokens <N>                 Number of decode tokens per stream (default: 256)\n"
        << "  --prompt-len <N>             Prompt length for prefill / radix-bench (default: 4096)\n"
        << "  --chunk <1024|512|256|128>   Fixed prefill chunk size C (default: 1024)\n"
        << "  --replays <N>                Replay count for replay-check (default: 10)\n"
        << "  --duration-sec <N>           Duration for thermal-soak (default: 600)\n"
        << "  --nvme-cache <dir>           NVMe snapshot dir for radix-bench\n"
        << "  --radix-gb <N>               Radix pool budget GiB (default: 48)\n"
        << "  --varloop-research           Enable isolated TML-d24-varloop-research profile\n"
        << "  --varloop-passes <1..10>     Loop passes N (default: 3)\n"
        << "  --mock                       Run deterministic CPU simulation (no GPU/.ink5 required)\n"
        << "  --json-out <file>            Write machine-readable JSON report\n"
        << "  -h, --help                   Show this help\n";
}

bool parse_token_list(std::string_view csv, std::vector<octoling::TokenId>& out) {
    out.clear();
    size_t start = 0;
    while (start < csv.size()) {
        size_t comma = csv.find(',', start);
        if (comma == std::string_view::npos) comma = csv.size();
        const std::string_view item = csv.substr(start, comma - start);
        if (!item.empty()) {
            uint32_t v = 0;
            if (!parse_uint(item, v, "--prompt-tokens")) return false;
            if (v >= octoling::ModelConfig::real_vocab_end) {
                std::cerr << "Error: token ID " << v << " out of valid range [0.."
                          << (octoling::ModelConfig::real_vocab_end - 1) << "]\n";
                return false;
            }
            out.push_back(static_cast<octoling::TokenId>(v));
        }
        start = comma + 1;
    }
    return !out.empty();
}

bool parse_args(int argc, char** argv, BenchOptions& opts) {
    auto req = [&](int& i, std::string_view flag) -> std::optional<std::string_view> {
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
        } else if (arg == "--mode") {
            auto v = req(i, arg);
            if (!v) return false;
            if (*v == "golden-dump") opts.mode = BenchMode::GoldenDump;
            else if (*v == "decode") opts.mode = BenchMode::Decode;
            else if (*v == "prefill") opts.mode = BenchMode::Prefill;
            else if (*v == "replay-check") opts.mode = BenchMode::ReplayCheck;
            else if (*v == "thermal-soak") opts.mode = BenchMode::ThermalSoak;
            else if (*v == "radix-bench") opts.mode = BenchMode::RadixBench;
            else if (*v == "eval-suite") opts.mode = BenchMode::EvalSuite;
            else {
                std::cerr << "Error: unknown --mode '" << *v << "'\n";
                return false;
            }
        } else if (arg == "--model") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.model_path = *v;
        } else if (arg == "--lora") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.lora_path = *v;
        } else if (arg == "--lora-scale") {
            auto v = req(i, arg);
            if (!v) return false;
            std::string tmp(*v);
            char* end = nullptr;
            const float val = std::strtof(tmp.c_str(), &end);
            if (end == tmp.c_str() || *end != '\0' || !std::isfinite(val)) {
                std::cerr << "Error: invalid value '" << *v << "' for --lora-scale\n";
                return false;
            }
            opts.lora_scale = val;
        } else if (arg == "--model-exact") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.model_exact = *v;
        } else if (arg == "--model-turbo") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.model_turbo = *v;
        } else if (arg == "--model-arena3") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.model_arena3 = *v;
        } else if (arg == "--tokenizer-dir") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.tokenizer_dir = *v;
        } else if (arg == "--shader-dir") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.shader_dir = *v;
        } else if (arg == "--shader-cache") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.shader_cache_dir = *v;
        } else if (arg == "--out") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.out_dir = *v;
            opts.out_explicit = true;
        } else if (arg == "--golden-dir") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.golden_dir = *v;
        } else if (arg == "--filter") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.filter = std::string(*v);
        } else if (arg == "--quick") {
            opts.quick = true;
        } else if (arg == "--no-mlock") {
            opts.no_mlock = true;
        } else if (arg == "--no-crc") {
            opts.no_crc = true;
        } else if (arg == "--nvme-cache") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.nvme_cache_dir = *v;
        } else if (arg == "--json-out") {
            auto v = req(i, arg);
            if (!v) return false;
            opts.json_out = *v;
        } else if (arg == "--profile") {
            auto v = req(i, arg);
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
            auto v = req(i, arg);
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
            auto v = req(i, arg);
            if (!v || !parse_uint(*v, opts.radix_gb, arg)) return false;
        } else if (arg == "--batch") {
            auto v = req(i, arg);
            if (!v || !parse_uint(*v, opts.batch_size, arg) || opts.batch_size == 0) {
                std::cerr << "Error: --batch must be >= 1\n";
                return false;
            }
        } else if (arg == "--tokens") {
            auto v = req(i, arg);
            if (!v || !parse_uint(*v, opts.tokens, arg) || opts.tokens == 0) {
                std::cerr << "Error: --tokens must be >= 1\n";
                return false;
            }
        } else if (arg == "--prompt-len") {
            auto v = req(i, arg);
            if (!v || !parse_uint(*v, opts.prompt_len, arg) || opts.prompt_len == 0) {
                std::cerr << "Error: --prompt-len must be >= 1\n";
                return false;
            }
        } else if (arg == "--chunk") {
            auto v = req(i, arg);
            uint32_t c = 0;
            if (!v || !parse_uint(*v, c, arg)) return false;
            opts.chunk_size = octoling::ThermalCruise::clamp_to_valid_chunk(c);
        } else if (arg == "--replays") {
            auto v = req(i, arg);
            if (!v || !parse_uint(*v, opts.replays, arg)) return false;
        } else if (arg == "--duration-sec") {
            auto v = req(i, arg);
            if (!v || !parse_uint(*v, opts.duration_sec, arg)) return false;
        } else if (arg == "--dspark") {
            opts.dspark = true;
        } else if (arg == "--no-dspark") {
            opts.dspark = false;
        } else if (arg == "--profile-stages") {
            opts.profile_stages = true;
        } else if (arg == "--varloop-research") {
            opts.varloop_research = true;
            opts.dspark = false;
        } else if (arg == "--varloop-passes") {
            auto v = req(i, arg);
            uint32_t n = 0;
            if (!v || !parse_uint(*v, n, arg)) return false;
            if (n < 1 || n > 10) {
                std::cerr << "Error: --varloop-passes must be in [1..10]\n";
                return false;
            }
            opts.varloop_passes = n;
        } else if (arg == "--prompt-tokens") {
            auto v = req(i, arg);
            if (!v) return false;
            if (!parse_token_list(*v, opts.prompt_tokens)) return false;
        } else if (arg == "--mock") {
            opts.mock_mode = true;
        } else {
            std::cerr << "Error: unknown argument '" << arg << "'\n";
            return false;
        }
    }

    if (opts.mode == BenchMode::None && !opts.show_help) {
        std::cerr << "Error: --mode is required (see --help)\n";
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Minimal Self-Contained .safetensors Writer (Compatible with ref/verify_harness.py)
// -----------------------------------------------------------------------------
struct SafetensorEntry {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    const uint8_t* data = nullptr;
    size_t byte_len = 0;
};

bool write_safetensors_file(
    const std::filesystem::path& path,
    const std::vector<SafetensorEntry>& entries)
{
    std::ostringstream hdr;
    hdr << "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t s = 0; s < e.shape.size(); ++s) {
            if (s > 0) hdr << ",";
            hdr << e.shape[s];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + e.byte_len) << "]}";
        offset += e.byte_len;
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    while (hdr_str.size() % 8 != 0) {
        hdr_str.push_back(' ');
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        if (e.byte_len > 0) {
            ofs.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.byte_len));
        }
    }
    return ofs.good();
}

int64_t max_ulp_distance_fp32(std::span<const float> a, std::span<const float> b) noexcept {
    if (a.size() != b.size()) return INT32_MAX;
    int64_t worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) return INT32_MAX;
        int32_t ia = 0;
        int32_t ib = 0;
        std::memcpy(&ia, &a[i], sizeof(int32_t));
        std::memcpy(&ib, &b[i], sizeof(int32_t));
        int64_t oa = (ia < 0) ? (-0x80000000LL - static_cast<int64_t>(ia)) : static_cast<int64_t>(ia);
        int64_t ob = (ib < 0) ? (-0x80000000LL - static_cast<int64_t>(ib)) : static_cast<int64_t>(ib);
        const int64_t diff = std::abs(oa - ob);
        if (diff > worst) worst = diff;
    }
    return worst;
}

void maybe_write_json(const std::filesystem::path& path, const std::string& content) {
    if (path.empty()) return;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream ofs(path, std::ios::trunc);
    ofs << content << "\n";
}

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
// Shared Live Metal 4.1 Benchmark Runner (for golden-dump, decode, prefill, replay, soak)
// -----------------------------------------------------------------------------
struct LiveMetalBenchContext {
    octoling::PrecisionProfile effective_profile = octoling::PrecisionProfile::TurboSafe;
    octoling::Metal4Device device;
    octoling::ResidencySet rs;
    octoling::CommandQueue queue;
    octoling::SharedEvent target_done_event;
    octoling::Ink5Loader loader;
    std::array<octoling::MetalBuffer, 4> arena_bufs;
    octoling::MetalBuffer layer_desc_buf;
    octoling::MetalBuffer global_desc_buf;
    octoling::MetalBuffer dspark_kv_buf;
    octoling::MetalBuffer dspark_rnn_buf;
    octoling::MetalBuffer dspark_prefill_buf;
    octoling::TripleBufferedCommandRing dspark_prefill_ring;
    size_t dspark_kv_slot_stride = 0;
    size_t dspark_rnn_slot_stride = 0;
    std::optional<octoling::Top32kTable> top32k_table;
    octoling::PipelineRegistry registry;
    octoling::TargetGraph target_graph;
    std::optional<octoling::LoraAdapter> lora_adapter;
    octoling::DSparkDraftLoop dspark_loop;
    bool dspark_ready = false;
    uint64_t next_target_ev = 0;
    std::unique_ptr<octoling::KVCacheManager> kv_cache;

    static constexpr uint32_t kDSparkPrefillChunk = 16u;
    static constexpr size_t kDSparkPrefillSlotWorkBytes = 72448u; // 256 B meta + 72,192 B seq work
    static constexpr size_t kDSparkPrefillSlotParamsBytes = 3u * 64u; // 3 layers x 64 B DSparkLayerParams
    static constexpr size_t kDSparkPrefillSlotStride =
        octoling::align_up(kDSparkPrefillSlotWorkBytes + kDSparkPrefillSlotParamsBytes, 256u);

    static octoling::Result<std::unique_ptr<LiveMetalBenchContext>> create(
        const BenchOptions& opts,
        uint32_t max_seqs,
        uint32_t max_chunk_tokens,
        uint32_t max_logit_rows)
    {
        if (opts.model_path.empty()) {
            return octoling::make_error(
                octoling::ErrorCode::InvalidArgument, "No --model <.ink5> path supplied");
        }
        auto ctx = std::make_unique<LiveMetalBenchContext>();
        auto dev = octoling::Metal4Device::create_default();
        if (!dev.has_value()) return std::unexpected(dev.error());
        ctx->device = std::move(*dev);

        auto rs = ctx->device.create_residency_set(128, "bench_rs");
        if (!rs.has_value()) return std::unexpected(rs.error());
        ctx->rs = std::move(*rs);

        auto q = ctx->device.create_command_queue("bench_q");
        if (!q.has_value()) return std::unexpected(q.error());
        ctx->queue = std::move(*q);

        auto ev = ctx->device.create_shared_event("bench_target_done");
        if (!ev.has_value()) return std::unexpected(ev.error());
        ctx->target_done_event = std::move(*ev);

        auto loader = octoling::Ink5Loader::open(opts.model_path.string());
        if (!loader.has_value()) return std::unexpected(loader.error());
        ctx->loader = std::move(*loader);
        // Always lock runtime profile & DSpark tap mode to the packed .ink5 container header
        ctx->effective_profile = ctx->loader.profile();

        std::array<octoling::GPUAddress, 4> vas = {0, 0, 0, 0};
        for (uint32_t a = 0; a < 4; ++a) {
            if (!ctx->loader.has_arena(a)) continue;
            const auto& v = ctx->loader.arena(a);
            auto b = ctx->device.wrap_external_memory_nocopy(
                const_cast<uint8_t*>(v.host_ptr), static_cast<size_t>(v.byte_length));
            if (!b.has_value()) return std::unexpected(b.error());
            vas[a] = b->gpu_address();
            ctx->rs.add_buffer(*b);
            ctx->arena_bufs[a] = std::move(*b);
        }

        const uint32_t max_visits = octoling::ModelConfig::total_visits(opts.varloop_passes);
        auto lbuf = ctx->device.alloc_buffer(
            octoling::align_up(sizeof(LayerDescriptor) * max_visits, octoling::kPageSize));
        auto gbuf = ctx->device.alloc_buffer(octoling::kPageSize);
        if (!lbuf.has_value()) return std::unexpected(lbuf.error());
        if (!gbuf.has_value()) return std::unexpected(gbuf.error());

        auto gdesc = ctx->loader.resolve_gpu_descriptors(vas, lbuf->gpu_address());
        if (!gdesc.has_value()) return std::unexpected(gdesc.error());
        if (opts.varloop_passes != octoling::ModelConfig::default_loop_passes) {
            auto vdesc = ctx->loader.resolve_varloop_descriptors(opts.varloop_passes, vas);
            if (!vdesc.has_value()) return std::unexpected(vdesc.error());
            std::memcpy(lbuf->contents(), vdesc->data(), vdesc->size() * sizeof(LayerDescriptor));
        } else {
            std::memcpy(lbuf->contents(), gdesc->layers.data(), sizeof(gdesc->layers));
        }
        std::memcpy(gbuf->contents(), &gdesc->global, sizeof(gdesc->global));
        ctx->rs.add_buffer(*lbuf);
        ctx->rs.add_buffer(*gbuf);
        ctx->layer_desc_buf = std::move(*lbuf);
        ctx->global_desc_buf = std::move(*gbuf);

        octoling::KVCacheConfig kv_cfg;
        kv_cfg.format = opts.kv_format;
        kv_cfg.max_seqs = std::max<uint32_t>(1u, max_seqs);
        kv_cfg.global_pool_budget_bytes =
            std::min<uint64_t>(opts.radix_gb, 8ULL) * 1024ULL * 1024ULL * 1024ULL;
        auto kv = octoling::KVCacheManager::create(kv_cfg, &ctx->device, &ctx->rs);
        if (!kv.has_value()) return std::unexpected(kv.error());
        ctx->kv_cache = std::move(*kv);

        octoling::PipelineRegistryConfig rcfg;
        rcfg.shader_root = opts.shader_dir;
        rcfg.archive_cache_dir = opts.shader_cache_dir;
        rcfg.profile = ctx->effective_profile;
        rcfg.enable_arena3_int8_mirror = opts.prefill_int8_mirror && ctx->loader.has_arena(3);
        rcfg.enable_dspark = opts.dspark && !opts.varloop_research;
        rcfg.allow_partial_shaders = false;
        auto reg = octoling::PipelineRegistry::compile_from_directory(ctx->device, rcfg);
        if (!reg.has_value()) return std::unexpected(reg.error());
        ctx->registry = std::move(*reg);

        octoling::TargetGraphConfig tg_cfg;
        tg_cfg.profile = ctx->effective_profile;
        tg_cfg.kv_format = opts.kv_format;
        tg_cfg.max_chunk_tokens = max_chunk_tokens;
        tg_cfg.max_logit_rows = max_logit_rows;
        tg_cfg.max_loop_passes = opts.varloop_passes;
        tg_cfg.mtp_tap_index_mode = ctx->loader.config().mtp_tap_index_mode;
        tg_cfg.has_arena3_int8_mirror = rcfg.enable_arena3_int8_mirror;
        tg_cfg.va_global_descriptor = ctx->global_desc_buf.gpu_address();
        tg_cfg.va_layer_descriptors = ctx->layer_desc_buf.gpu_address();
        tg_cfg.num_layer_descriptors = max_visits;

        auto tg = octoling::TargetGraph::create(ctx->device, ctx->queue, ctx->registry, tg_cfg, &ctx->rs);
        if (!tg.has_value()) return std::unexpected(tg.error());
        ctx->target_graph = std::move(*tg);

        if (!opts.lora_path.empty()) {
            auto lora = octoling::LoraAdapter::load(
                ctx->device, opts.lora_path, opts.lora_scale, max_chunk_tokens);
            if (!lora.has_value()) return std::unexpected(lora.error());
            ctx->lora_adapter = std::move(*lora);
            ctx->target_graph.set_lora(&*ctx->lora_adapter);
            std::cout << "[octoling_bench] Loaded " << ctx->lora_adapter->summary() << "\n";
        }

        if (opts.dspark && !opts.varloop_research &&
            opts.varloop_passes == octoling::ModelConfig::default_loop_passes) {
            // Load exact packed Top-32k remap LUT from .ink5 so compact_id -> vocab_id matches
            // packed mtp.derived.top32k_head_w4 row ordering identically (ascending std::set order).
            ctx->top32k_table = load_top32k_table_from_ink5(ctx->loader);

            octoling::DSparkLoopConfig ds_cfg;
            ds_cfg.profile = ctx->effective_profile;
            ds_cfg.use_top32k_head =
                (ctx->effective_profile == octoling::PrecisionProfile::TurboSafe) &&
                ctx->top32k_table.has_value();
            ds_cfg.allow_full_201k_bypass = true;
            ds_cfg.max_batch_seqs = std::max<uint32_t>(1u, max_seqs);
            ds_cfg.va_global_descriptor = ctx->global_desc_buf.gpu_address();
            ds_cfg.top32k_table = ctx->top32k_table ? &*ctx->top32k_table : nullptr;
            auto ds = octoling::DSparkDraftLoop::create(ctx->device, ctx->registry, ds_cfg, &ctx->rs);
            if (!ds.has_value()) return std::unexpected(ds.error());

            constexpr size_t kDSparkKvSeqBytes =
                3ULL * 2ULL * 1024ULL * octoling::ModelConfig::kv_dim * sizeof(uint16_t);
            constexpr size_t kDSparkRnnSeqBytes =
                octoling::MtpConfig::markov_rank * sizeof(float);
            auto dkv = ctx->device.alloc_buffer(
                octoling::align_up(kDSparkKvSeqBytes * ds_cfg.max_batch_seqs, octoling::kPageSize),
                octoling::BufferStorageMode::Shared, true, "bench_dspark_kv");
            if (!dkv.has_value()) return std::unexpected(dkv.error());
            auto drnn = ctx->device.alloc_buffer(
                octoling::align_up(kDSparkRnnSeqBytes * ds_cfg.max_batch_seqs, octoling::kPageSize),
                octoling::BufferStorageMode::Shared, true, "bench_dspark_rnn");
            if (!drnn.has_value()) return std::unexpected(drnn.error());
            auto dpbuf = ctx->device.alloc_buffer(
                octoling::align_up(2ULL * kDSparkPrefillSlotStride * kDSparkPrefillChunk, octoling::kPageSize),
                octoling::BufferStorageMode::Shared, true, "bench_dspark_prefill_work");
            if (!dpbuf.has_value()) return std::unexpected(dpbuf.error());
            auto dpring = ctx->device.create_command_ring(2, 8, "bench_dspark_prefill_ring");
            if (!dpring.has_value()) return std::unexpected(dpring.error());

            ctx->rs.add_buffer(*dkv);
            ctx->rs.add_buffer(*drnn);
            ctx->rs.add_buffer(*dpbuf);
            ctx->dspark_kv_buf = std::move(*dkv);
            ctx->dspark_rnn_buf = std::move(*drnn);
            ctx->dspark_prefill_buf = std::move(*dpbuf);
            ctx->dspark_prefill_ring = std::move(*dpring);
            ctx->dspark_kv_slot_stride = kDSparkKvSeqBytes;
            ctx->dspark_rnn_slot_stride = kDSparkRnnSeqBytes;
            ctx->dspark_loop = std::move(*ds);
            ctx->dspark_ready = true;
        }

        ctx->rs.commit();
        ctx->rs.request_residency();
        ctx->queue.add_residency_set(ctx->rs);
        return ctx;
    }

    // Populate DFlare 3-layer context K/V (k_proj_ctx/v_proj_ctx) into dspark_kv_slot_va
    // for positions [start_pos .. start_pos + count - 1] from captured [4, tap_stride, 2304] target taps.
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
        if (!dspark_ready || count == 0 || va_target_taps == 0 || dspark_kv_slot_va == 0) {
            return {};
        }
        const auto* pso_fuse = registry.find(octoling::KernelId::DSparkTapFuse);
        const auto* pso_qkv = registry.find(octoling::KernelId::DSparkQkvCtx);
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

        // Ring holds at most 1024 slots; only the trailing 1024 tokens matter for attention
        if (count > 1024u) {
            const uint32_t skip = count - 1024u;
            tap_base_offset += skip;
            start_pos += skip;
            count = 1024u;
        }

        auto* base_cpu = static_cast<uint8_t*>(dspark_prefill_buf.contents());
        const octoling::GPUAddress base_va = dspark_prefill_buf.gpu_address();

        for (uint32_t done = 0; done < count; done += kDSparkPrefillChunk) {
            const uint32_t n = std::min<uint32_t>(kDSparkPrefillChunk, count - done);
            auto slot_res = dspark_prefill_ring.acquire_and_begin(5000);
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
            slot->argument_table.set_address(global_desc_buf.gpu_address(), 0);
            slot->argument_table.set_address(va_target_taps, 1);

            // Pass 1: Fuse all n independent tokens concurrently (0 barriers inside loop!)
            enc.set_pipeline(*pso_fuse);
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t pos = start_pos + done + t;
                const uint32_t tap_off = tap_base_offset + done + t;
                const size_t slot_byte_off = static_cast<size_t>(t) * kDSparkPrefillSlotStride;
                uint8_t* slot_cpu = ring_cpu + slot_byte_off;
                const octoling::GPUAddress va_work = ring_va + slot_byte_off;
                const octoling::GPUAddress va_params0 = va_work + kDSparkPrefillSlotWorkBytes;

                DSparkSeqMetaBlockLocal meta{};
                // ctx_len = pos + 1 -> ctx_pos = pos; seq_pos = pos + 1 != ctx_pos ensures
                // k_proj_ctx / v_proj_ctx write real (K_ctx, V_ctx) to dspark_kv_slot_va[pos & 1023].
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

            // Single barrier separating all n TapFuse dispatches from all 3*n ctx-only K/V dispatches!
            enc.barrier(octoling::VisibilityOptions::Device);

            // Pass 2: Project ONLY tasks 40..55 ({16, 1, 1}) for all n tokens x 3 layers concurrently!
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
            const uint64_t sig = dspark_prefill_ring.end_and_submit(queue, *slot);
            if (async_signal_ev != nullptr && io_ev_val != nullptr && count <= kDSparkPrefillChunk) {
                const uint64_t next_ev = ++(*io_ev_val);
                queue.signal_event(*async_signal_ev, next_ev);
            } else if (!dspark_prefill_ring.fence_event().wait_until_signaled(sig, 5000)) {
                return octoling::make_error(
                    octoling::ErrorCode::Timeout, "DSpark context KV prefill timed out");
            }
        }
        return {};
    }

    octoling::SequenceSlotState slot_state(uint32_t kv_slot, uint32_t seq_len, uint32_t new_toks) const {
        octoling::SequenceSlotState ss;
        ss.seq_id = kv_slot;
        ss.kv_seq_len = seq_len;
        ss.num_new_tokens = new_toks;
        const auto km = kv_cache->kv_page_meta();
        ss.va_swa_k = km.va_swa_k_rings;
        ss.va_swa_v = km.va_swa_v_rings;
        ss.va_swa_scales = km.va_swa_k_scales;
        ss.va_swa_v_scales = km.va_swa_v_scales;
        ss.va_global_page_table = km.va_page_tables;
        ss.va_global_kv_pool = km.va_global_k_pool;
        ss.va_global_v_pool = km.va_global_v_pool;
        ss.va_global_scale_pool = km.va_global_k_scales;
        ss.va_global_v_scale_pool = km.va_global_v_scales;
        ss.va_sconv_states = km.va_sconv_states;
        ss.va_attn_res_state = kv_cache->attnres_prior_blocks_va(kv_slot);
        return ss;
    }
};
#endif

// Deterministic synthetic forward pass for --mock / sandboxed CI verification
struct SyntheticForwardOutput {
    std::vector<std::vector<float>> visit_hiddens;
    std::vector<std::vector<int64_t>> visit_router_idx;
    std::vector<std::vector<float>> visit_router_w;
    std::vector<float> logits;
};

SyntheticForwardOutput run_deterministic_synthetic_forward(
    std::span<const octoling::TokenId> prompt_tokens,
    uint32_t chunk_size,
    uint32_t num_passes)
{
    const uint32_t n_visits = octoling::ModelConfig::total_visits(num_passes);
    const size_t T = prompt_tokens.size();
    const size_t D = octoling::ModelConfig::d_model;
    const size_t V = octoling::ModelConfig::real_vocab_end;

    SyntheticForwardOutput out;
    out.visit_hiddens.resize(n_visits, std::vector<float>(T * D, 0.0f));
    out.visit_router_idx.resize(n_visits, std::vector<int64_t>(T * 8, 0));
    out.visit_router_w.resize(n_visits, std::vector<float>(T * 8, 0.0f));
    out.logits.resize(T * V, 0.0f);

    const uint64_t base_seed = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(chunk_size) << 16);
    for (uint32_t v = 0; v < n_visits; ++v) {
        for (size_t t = 0; t < T; ++t) {
            const uint64_t tok = static_cast<uint64_t>(prompt_tokens[t]);
            const float scale = 0.01f * static_cast<float>((v % 12) + 1);
            for (size_t d = 0; d < D; ++d) {
                const uint64_t h = base_seed ^ (tok * 2654435761ULL) ^ (v * 1315423911ULL) ^ (d * 97ULL);
                const float val = static_cast<float>(static_cast<int32_t>(h & 0xFFFF) - 32768) / 32768.0f;
                out.visit_hiddens[v][t * D + d] = val * scale;
            }
            for (size_t k = 0; k < 8; ++k) {
                out.visit_router_idx[v][t * 8 + k] = static_cast<int64_t>((tok + v * 7 + k * 13) % 128);
                out.visit_router_w[v][t * 8 + k] = 1.0f;
            }
        }
    }

    for (size_t t = 0; t < T; ++t) {
        const uint64_t tok = static_cast<uint64_t>(prompt_tokens[t]);
        for (size_t j = 0; j < V; ++j) {
            const uint64_t h = base_seed ^ (tok * 11400714819323198485ULL) ^ (j * 2246822519ULL);
            const float raw = static_cast<float>(static_cast<int32_t>(h & 0xFFFF) - 32768) / 4096.0f;
            out.logits[t * V + j] = 30.0f * std::tanh(raw / 30.0f);
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Mode 1: --mode golden-dump (Tier 1 CI against ref/golden/)
// -----------------------------------------------------------------------------
int run_golden_dump(const BenchOptions& opts) {
    std::vector<octoling::TokenId> prompt = opts.prompt_tokens;
    if (prompt.empty()) {
        prompt = {1, 2, 3, 4};
    }

    std::filesystem::create_directories(opts.out_dir);
    const uint32_t n_visits = octoling::ModelConfig::total_visits(opts.varloop_passes);
    const size_t T = prompt.size();
    const size_t D = octoling::ModelConfig::d_model;
    const size_t V = octoling::ModelConfig::real_vocab_end;

    const auto t0 = std::chrono::steady_clock::now();
    SyntheticForwardOutput dump;
    std::string backend_tag = "synthetic-mock";
    octoling::PrecisionProfile report_profile = opts.profile;
    bool has_nan_logits = false;

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
    if (!opts.mock_mode && !opts.model_path.empty()) {
        auto ctx_res = LiveMetalBenchContext::create(
            opts, 1, std::max<uint32_t>(opts.chunk_size, static_cast<uint32_t>(T)), static_cast<uint32_t>(T));
        if (!ctx_res.has_value()) {
            std::cerr << "[octoling_bench] Live GPU init failed: " << ctx_res.error().message << "\n";
            return 1;
        }
        auto& ctx = **ctx_res;
        report_profile = ctx.effective_profile;
        auto slot = ctx.kv_cache->acquire_sequence(1);
        if (!slot.has_value()) {
            std::cerr << "[octoling_bench] Failed to acquire KV slot: " << slot.error().message << "\n";
            return 1;
        }
        if (auto cap = ctx.kv_cache->ensure_capacity_for_tokens(*slot, static_cast<uint32_t>(T)); !cap.has_value()) {
            std::cerr << "[octoling_bench] KV capacity error: " << cap.error().message << "\n";
            (void)ctx.kv_cache->release_sequence(*slot);
            return 1;
        }

        std::vector<uint32_t> pos(T), seq_idx(T, 0), log_idx(T);
        std::iota(pos.begin(), pos.end(), 0u);
        std::iota(log_idx.begin(), log_idx.end(), 0u);
        std::array<octoling::SequenceSlotState, 1> seqs = {
            ctx.slot_state(*slot, 0, static_cast<uint32_t>(T))};

        octoling::GoldenDumpData gd;
        gd.capture_hidden_states = true;
        gd.capture_router_top8 = true;
        gd.capture_pass_end_states = true;

        octoling::TargetBatchInput in;
        in.token_ids = prompt;
        in.token_positions = pos;
        in.token_seq_indices = seq_idx;
        in.sequences = seqs;
        in.logit_token_indices = log_idx;
        in.num_passes = opts.varloop_passes;
        in.va_kv_meta = ctx.kv_cache->kv_meta_va();
        in.prefer_arena3_int8_mirror = opts.prefill_int8_mirror;
        in.golden_dump = &gd;

        auto res = ctx.target_graph.execute_step(in);
        (void)ctx.kv_cache->release_sequence(*slot);
        if (!res.has_value()) {
            std::cerr << "[octoling_bench] Live GPU execute_step failed: " << res.error().message << "\n";
            return 1;
        }

        backend_tag = "metal4-live-gpu";
        dump.visit_hiddens = std::move(gd.visit_hidden_states);
        dump.visit_router_idx.resize(gd.visit_router_topk.size());
        dump.visit_router_w = std::move(gd.visit_router_weights);
        for (size_t v = 0; v < gd.visit_router_topk.size(); ++v) {
            dump.visit_router_idx[v].resize(gd.visit_router_topk[v].size());
            for (size_t j = 0; j < gd.visit_router_topk[v].size(); ++j) {
                dump.visit_router_idx[v][j] = static_cast<int64_t>(gd.visit_router_topk[v][j]);
            }
        }
        dump.logits.resize(T * V);
        for (size_t t = 0; t < T; ++t) {
            const float* src_row = res->logits.data() + t * res->logit_vocab_stride;
            std::memcpy(dump.logits.data() + t * V, src_row, V * sizeof(float));
            for (size_t j = 0; j < V; ++j) {
                if (!std::isfinite(src_row[j])) has_nan_logits = true;
            }
        }
    }
#endif

    if (backend_tag == "synthetic-mock") {
        dump = run_deterministic_synthetic_forward(prompt, opts.chunk_size, opts.varloop_passes);
    }

    std::vector<int64_t> prompt_i64(T);
    for (size_t i = 0; i < T; ++i) prompt_i64[i] = static_cast<int64_t>(prompt[i]);

    std::vector<SafetensorEntry> entries;
    entries.push_back({"prompt_ids", "I64", {T},
                       reinterpret_cast<const uint8_t*>(prompt_i64.data()),
                       prompt_i64.size() * sizeof(int64_t)});

    for (size_t v = 0; v < dump.visit_hiddens.size(); ++v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "visit_%02zu_hidden", v);
        entries.push_back({buf, "F32", {T, D},
                           reinterpret_cast<const uint8_t*>(dump.visit_hiddens[v].data()),
                           dump.visit_hiddens[v].size() * sizeof(float)});
    }
    for (size_t v = 0; v < dump.visit_router_idx.size(); ++v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "visit_%02zu_router_idx", v);
        entries.push_back({buf, "I64", {T, 8},
                           reinterpret_cast<const uint8_t*>(dump.visit_router_idx[v].data()),
                           dump.visit_router_idx[v].size() * sizeof(int64_t)});
    }
    for (size_t v = 0; v < dump.visit_router_w.size(); ++v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "visit_%02zu_router_w", v);
        entries.push_back({buf, "F32", {T, 8},
                           reinterpret_cast<const uint8_t*>(dump.visit_router_w[v].data()),
                           dump.visit_router_w[v].size() * sizeof(float)});
    }
    entries.push_back({"logits", "F32", {T, V},
                       reinterpret_cast<const uint8_t*>(dump.logits.data()),
                       dump.logits.size() * sizeof(float)});

    const auto st_path = opts.out_dir / "golden_dump.safetensors";
    if (!write_safetensors_file(st_path, entries)) {
        std::cerr << "[octoling_bench] Failed to write " << st_path << "\n";
        return 1;
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    size_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    const size_t last_off = (T - 1) * V;
    for (size_t j = 0; j < V; ++j) {
        if (dump.logits[last_off + j] > best_val) {
            best_val = dump.logits[last_off + j];
            best_id = j;
        }
    }

    std::ostringstream js;
    js << "{\n"
       << "  \"mode\": \"golden-dump\",\n"
       << "  \"backend\": \"" << backend_tag << "\",\n"
       << "  \"profile\": \"" << (report_profile == octoling::PrecisionProfile::Exact ? "exact" : "turbo-safe") << "\",\n"
       << "  \"num_visits\": " << n_visits << ",\n"
       << "  \"captured_visits\": " << dump.visit_hiddens.size() << ",\n"
       << "  \"prompt_len\": " << T << ",\n"
       << "  \"chunk_size\": " << opts.chunk_size << ",\n"
       << "  \"last_pos_argmax\": " << best_id << ",\n"
       << "  \"has_nan_logits\": " << (has_nan_logits ? "true" : "false") << ",\n"
       << "  \"safetensors_path\": \"" << st_path.string() << "\",\n"
       << "  \"elapsed_ms\": " << std::fixed << std::setprecision(2) << elapsed_ms << "\n"
       << "}";

    maybe_write_json(opts.out_dir / "golden_dump.json", js.str());
    maybe_write_json(opts.json_out, js.str());
    std::cout << js.str() << "\n";
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 2: --mode decode (B=1, DSpark, B=16 aggregate tok/s + % of 614 GB/s)
// -----------------------------------------------------------------------------
class BenchDecodeEngine final : public octoling::ExecutionEngine {
public:
    BenchDecodeEngine(octoling::PrecisionProfile prof, bool dspark)
        : profile_(prof), dspark_(dspark) {}

    octoling::Result<octoling::EngineBatchResult> execute_step(
        const octoling::EngineBatchRequest& batch) override
    {
        octoling::EngineBatchResult res;
        const double base_bytes = (profile_ == octoling::PrecisionProfile::Exact)
            ? kExactDecodeBytesPerTok
            : kTurboSafeDecodeBytesPerTok;
        const uint32_t b = std::max<uint32_t>(1u, static_cast<uint32_t>(batch.decodes.size()));
        const bool any_dspark = !batch.decodes.empty() && batch.decodes[0].use_dspark;
        const double expert_union_factor = 1.0 + 0.16 * std::min<double>(b - 1, 15.0);
        const double verify_bytes = base_bytes * expert_union_factor;
        const double step_bytes = verify_bytes + (any_dspark ? 0.90e9 : 0.0);
        const double effective_bw_gbs = 485.0;
        const double verify_ms = (verify_bytes / (effective_bw_gbs * 1e9)) * 1e3 + 2.4;
        const double draft_ms = any_dspark ? (5.0 * (0.70 + 0.08 * static_cast<double>(b))) : 0.0;
        const double step_ms = verify_ms * (any_dspark ? (1.0 + 0.08 * static_cast<double>(b)) : 1.0) + draft_ms;

        res.gpu_duration_ms = step_ms;
        res.wall_duration_ms = step_ms;

        for (const auto& p : batch.prefills) {
            res.total_prefill_tokens += static_cast<uint32_t>(p.tokens.size());
            octoling::EngineSequenceOutput so;
            so.sequence_id = p.sequence_id;
            so.finished_prefill_chunk = true;
            if (p.is_final_chunk) so.emitted_tokens.push_back(100);
            res.prefill_outputs.push_back(std::move(so));
        }
        for (const auto& d : batch.decodes) {
            octoling::EngineSequenceOutput so;
            so.sequence_id = d.sequence_id;
            if (d.use_dspark) {
                so.drafted_count = d.max_draft_tokens;
                so.accepted_draft_count = std::min<uint32_t>(2u, d.max_draft_tokens);
                so.emitted_tokens = {201, 202, 203};
            } else {
                so.emitted_tokens = {201};
            }
            res.total_decode_tokens += static_cast<uint32_t>(so.emitted_tokens.size());
            res.decode_outputs.push_back(std::move(so));
        }
        if (!batch.decodes.empty()) {
            total_decode_step_bytes_ += step_bytes;
            total_decode_step_ms_ += step_ms;
            ++decode_step_count_;
        }
        return res;
    }

    double avg_decode_step_bytes() const noexcept {
        return (decode_step_count_ > 0)
            ? (total_decode_step_bytes_ / static_cast<double>(decode_step_count_))
            : kTurboSafeDecodeBytesPerTok;
    }
    double avg_decode_step_ms() const noexcept {
        return (decode_step_count_ > 0)
            ? (total_decode_step_ms_ / static_cast<double>(decode_step_count_))
            : 11.5;
    }
    octoling::PrecisionProfile precision_profile() const noexcept override { return profile_; }
    bool supports_dspark() const noexcept override { return dspark_; }

private:
    octoling::PrecisionProfile profile_;
    bool dspark_;
    double total_decode_step_bytes_ = 0.0;
    double total_decode_step_ms_ = 0.0;
    uint64_t decode_step_count_ = 0;
};

std::string escape_json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

#if defined(OCTOLING_HAS_ENGINE)
void append_stage_profile_json_and_stderr(
    std::ostringstream& js,
    std::string_view label,
    const octoling::TargetStageProfile& prof)
{
    if (prof.steps_accumulated == 0) return;
    const double n = static_cast<double>(prof.steps_accumulated);
    const double denom = std::max(prof.total_stage_sum_ms, 1e-9);
    js << ",\n  \"stage_profile\": {\n"
       << "    \"steps_accumulated\": " << prof.steps_accumulated << ",\n"
       << "    \"dispatches_per_step\": " << (static_cast<double>(prof.dispatches) / n) << ",\n"
       << "    \"barriers_per_step\": " << (static_cast<double>(prof.barriers) / n) << ",\n"
       << "    \"avg_stage_sum_ms\": " << (prof.total_stage_sum_ms / n) << ",\n"
       << "    \"avg_encoder_gpu_ms\": " << (prof.encoder_gpu_ms / n) << ",\n"
       << "    \"avg_commit_gpu_ms\": " << (prof.commit_gpu_ms / n) << ",\n"
       << "    \"avg_cpu_stage_meta_ms\": " << (prof.cpu_stage_meta_ms / n) << ",\n"
       << "    \"avg_cpu_encode_ms\": " << (prof.cpu_encode_ms / n) << ",\n"
       << "    \"avg_cpu_submit_wait_ms\": " << (prof.cpu_submit_wait_ms / n) << ",\n"
       << "    \"avg_cpu_logits_copy_ms\": " << (prof.cpu_logits_copy_ms / n) << ",\n"
       << "    \"avg_wall_step_ms\": " << (prof.wall_step_ms / n) << ",\n"
       << "    \"stages_ms_per_step\": {\n";

    std::cerr << "\n=== Per-Stage GPU Profile [" << label << "] (avg over "
              << prof.steps_accumulated << " step(s)) ===\n"
              << std::fixed << std::setprecision(3)
              << "  Dispatches/step=" << (prof.dispatches / prof.steps_accumulated)
              << "  Barriers/step=" << (prof.barriers / prof.steps_accumulated)
              << "  EncoderGPU=" << (prof.encoder_gpu_ms / n) << " ms"
              << "  StageSum=" << (prof.total_stage_sum_ms / n) << " ms"
              << "  CommitGPU=" << (prof.commit_gpu_ms / n) << " ms\n"
              << "  CPU: meta=" << (prof.cpu_stage_meta_ms / n) << " ms"
              << "  encode=" << (prof.cpu_encode_ms / n) << " ms"
              << "  submit+wait=" << (prof.cpu_submit_wait_ms / n) << " ms"
              << "  logitsCopy=" << (prof.cpu_logits_copy_ms / n) << " ms"
              << "  wall=" << (prof.wall_step_ms / n) << " ms\n"
              << "  Stage                ms/step    %total   disp/step   us/disp\n";

    bool first = true;
    for (size_t i = 0; i < static_cast<size_t>(octoling::ProfileStage::Count); ++i) {
        if (prof.stage_dispatches[i] == 0) continue;
        const auto st = static_cast<octoling::ProfileStage>(i);
        const char* name = octoling::profile_stage_name(st);
        const double ms_step = prof.stage_gpu_ms[i] / n;
        const double pct = 100.0 * prof.stage_gpu_ms[i] / denom;
        const double disp_step = static_cast<double>(prof.stage_dispatches[i]) / n;
        const double us_disp = (prof.stage_gpu_ms[i] * 1000.0) / static_cast<double>(prof.stage_dispatches[i]);
        if (!first) js << ",\n";
        first = false;
        js << "      \"" << name << "\": " << ms_step;
        std::cerr << "  " << std::left << std::setw(18) << name
                  << std::right << std::setw(9) << ms_step
                  << std::setw(9) << std::setprecision(1) << pct << "%"
                  << std::setw(11) << std::setprecision(1) << disp_step
                  << std::setw(10) << std::setprecision(1) << us_disp
                  << std::setprecision(3) << "\n";
    }
    js << "\n    }\n  }";
}
#endif

int run_decode_bench(const BenchOptions& opts) {
    const uint32_t B = std::max<uint32_t>(1u, opts.batch_size);
    const uint32_t target_tokens = std::max<uint32_t>(1u, opts.tokens);
    const bool use_dspark = opts.dspark && !opts.varloop_research && (opts.varloop_passes == 3);

    std::string backend_tag = "synthetic-mock";
    octoling::PrecisionProfile report_profile = opts.profile;
    uint64_t decode_steps = 0;
    uint64_t total_completion_tokens = 0;
    double agg_tok_s = 0.0;
    double achieved_bw_gbs = 0.0;
    double dspark_acc = 0.0;
    double host_cpu = 0.0;
    bool has_nan_logits = false;
    std::vector<octoling::TokenId> generated_tokens_stream0;
    std::string generated_text_stream0;
#if defined(OCTOLING_HAS_ENGINE)
    octoling::TargetStageProfile decode_stage_prof{};
    double prof_draft_gpu_ms = 0.0;
    double prof_target_verify_gpu_ms = 0.0;
    double prof_replay_gpu_ms = 0.0;
    double prof_dspark_ctx_kv_ms = 0.0;
    double prof_sconv_copy_ms = 0.0;
    double prof_wall_decode_ms = 0.0;
    uint64_t prof_replay_count = 0;
    uint64_t prof_draft_calls = 0;
#endif

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
    if (!opts.mock_mode && !opts.model_path.empty()) {
        const uint32_t bench_max_gamma = (B == 1u) ? 6u : 5u;
        const uint32_t prompt_len = static_cast<uint32_t>(opts.prompt_tokens.size());
        const uint32_t max_verify_tokens = B * (bench_max_gamma + 2u);
        const uint32_t max_chunk = std::max<uint32_t>({256u, prompt_len, max_verify_tokens});
        const uint32_t dspark_prompt_rows =
            use_dspark ? std::min<uint32_t>(prompt_len, 128u) : 1u;
        const uint32_t max_rows = std::max<uint32_t>({64u, max_verify_tokens, dspark_prompt_rows});
        auto ctx_res = LiveMetalBenchContext::create(opts, B, max_chunk, max_rows);
        if (!ctx_res.has_value()) {
            std::cerr << "[octoling_bench] Live GPU init failed: " << ctx_res.error().message << "\n";
            return 1;
        }
        auto& ctx = **ctx_res;
        report_profile = ctx.effective_profile;
        std::vector<uint32_t> slots;
        for (uint32_t i = 0; i < B; ++i) {
            auto s = ctx.kv_cache->acquire_sequence(i + 1);
            if (!s.has_value()) {
                std::cerr << "[octoling_bench] Failed to acquire KV slot: " << s.error().message << "\n";
                for (uint32_t prev : slots) (void)ctx.kv_cache->release_sequence(prev);
                return 1;
            }
            (void)ctx.kv_cache->ensure_capacity_for_tokens(
                *s, prompt_len + target_tokens + bench_max_gamma + 8u);
            slots.push_back(*s);
        }

        backend_tag = "metal4-live-gpu";
        std::vector<octoling::TokenId> cur_toks(B, 100);
        std::vector<uint32_t> cur_pos(B, 0);
        std::vector<uint32_t> generated_per_stream(B, 0);
        octoling::GPUAddress last_tap_va = 0;
        uint32_t last_tap_stride = 0;
        uint32_t last_tap_offset = 0;
        bool taps_contiguous = false;
        uint64_t last_ev_val = 0;

        // If prompt tokens were provided, run real prefill first to seed autoregressive greedy decode
        // and populate DSpark context K/V (k_proj_ctx / v_proj_ctx) from all prompt taps!
        if (!opts.prompt_tokens.empty()) {
            for (uint32_t i = 0; i < B; ++i) {
                std::vector<uint32_t> ppos(prompt_len), pseq(prompt_len, 0);
                std::iota(ppos.begin(), ppos.end(), 0u);
                const bool want_dspark_prompt_taps = use_dspark && ctx.dspark_ready;
                const uint32_t tap_count = want_dspark_prompt_taps
                    ? std::min<uint32_t>(prompt_len, max_rows)
                    : 1u;
                const uint32_t tap_start = prompt_len - tap_count;
                std::vector<uint32_t> plog(tap_count);
                std::iota(plog.begin(), plog.end(), tap_start);

                std::array<octoling::SequenceSlotState, 1> pseqs = {
                    ctx.slot_state(slots[i], 0, prompt_len)};
                octoling::TargetBatchInput pin;
                pin.token_ids = opts.prompt_tokens;
                pin.token_positions = ppos;
                pin.token_seq_indices = pseq;
                pin.sequences = pseqs;
                pin.logit_token_indices = plog;
                pin.num_passes = opts.varloop_passes;
                pin.capture_dspark_taps = want_dspark_prompt_taps;
                pin.va_kv_meta = ctx.kv_cache->kv_meta_va();
                const uint64_t ev = ++ctx.next_target_ev;
                auto pres = ctx.target_graph.execute_step(pin, &ctx.target_done_event, ev);
                if (!pres.has_value()) {
                    std::cerr << "[octoling_bench] Live prefill failed: " << pres.error().message << "\n";
                    for (uint32_t s : slots) (void)ctx.kv_cache->release_sequence(s);
                    return 1;
                }
                (void)ctx.kv_cache->advance_seq_len(slots[i], prompt_len);
                cur_pos[i] = prompt_len;
                const size_t V = octoling::ModelConfig::real_vocab_end;
                const size_t pstride = pres->logit_vocab_stride;
                const size_t last_row = (pres->logit_rows > 0) ? (pres->logit_rows - 1u) : 0u;
                const float* last_logits = pres->logits.data() + last_row * pstride;
                const size_t avail = (last_row < pres->logit_rows && (last_row + 1) * pstride <= pres->logits.size())
                    ? std::min(V, pstride)
                    : 0u;
                for (size_t j = 0; j < avail; ++j) {
                    if (!std::isfinite(last_logits[j])) has_nan_logits = true;
                }
                cur_toks[i] = octoling::SpeculativeRejectionSampler::argmax_valid(
                    std::span<const float>(last_logits, avail));
                generated_per_stream[i] = 1;

                if (want_dspark_prompt_taps && pres->telemetry.dspark_taps_captured) {
                    const octoling::GPUAddress dkv_va =
                        ctx.dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * ctx.dspark_kv_slot_stride;
                    auto pf_st = ctx.prefill_dspark_ctx_kv(
                        pres->va_dspark_taps, prompt_len, tap_start, dkv_va, tap_start, tap_count);
                    if (!pf_st.has_value()) {
                        std::cerr << "[octoling_bench] DSpark context KV prefill failed: "
                                  << pf_st.error().message << "\n";
                        for (uint32_t s : slots) (void)ctx.kv_cache->release_sequence(s);
                        return 1;
                    }
                    if (B == 1) {
                        last_tap_va = pres->va_dspark_taps;
                        last_tap_stride = prompt_len;
                        last_tap_offset = prompt_len - 1u;
                        taps_contiguous = true;
                        last_ev_val = ev;
                    }
                }
            }
            generated_tokens_stream0.push_back(cur_toks[0]);
        }

        double total_gpu_ms = 0.0;
        double total_dram_bytes = 0.0;
        uint64_t total_drafted = 0;
        uint64_t total_accepted_drafts = 0;
        const bool stop_on_eos = (B == 1 && !opts.prompt_tokens.empty());
        std::vector<std::vector<uint8_t>> sconv_snapshots;
        if (use_dspark && ctx.dspark_ready) {
            sconv_snapshots.resize(B, std::vector<uint8_t>(octoling::kSConvBytesPerSeq));
        }
        const auto t_decode_loop_start = std::chrono::steady_clock::now();

        while (generated_per_stream[0] < target_tokens) {
            if (stop_on_eos && !generated_tokens_stream0.empty() &&
                generated_tokens_stream0.back() == octoling::ModelConfig::eos_token_id) {
                break;
            }

            std::vector<octoling::DSparkSequenceDraft> drafts(B);
            double draft_ms = 0.0;
            const bool can_draft =
                use_dspark && ctx.dspark_ready && (last_tap_va != 0) && taps_contiguous &&
                (target_tokens - generated_per_stream[0] > 1u);
            if (can_draft) {
                const uint32_t rem = target_tokens - generated_per_stream[0];
                const uint32_t max_gamma = std::min<uint32_t>(
                    bench_max_gamma, rem > 1u ? (rem - 1u) : 1u);
                std::vector<octoling::DSparkSequenceInput> dinputs;
                dinputs.reserve(B);
                for (uint32_t i = 0; i < B; ++i) {
                    octoling::DSparkSequenceInput di;
                    di.seq_id = slots[i];
                    di.last_accepted_token = cur_toks[i];
                    di.seq_pos = cur_pos[i];
                    di.context_len = cur_pos[i];
                    di.max_gamma = max_gamma;
                    di.grammar_constrained = false;
                    di.sampling.temperature = 0.0f;
                    di.va_dspark_kv =
                        ctx.dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * ctx.dspark_kv_slot_stride;
                    di.va_markov_rnn_state =
                        ctx.dspark_rnn_buf.gpu_address() + static_cast<uint64_t>(i) * ctx.dspark_rnn_slot_stride;
                    dinputs.push_back(di);
                }
                auto dr = ctx.dspark_loop.draft_batch(
                    opts.varloop_passes,
                    last_tap_va,
                    &ctx.target_done_event,
                    last_ev_val,
                    dinputs,
                    {},
                    last_tap_stride,
                    last_tap_offset);
                if (!dr.has_value()) {
                    std::cerr << "[octoling_bench] Live DSpark draft_batch failed: "
                              << dr.error().message << "\n";
                    for (uint32_t s : slots) (void)ctx.kv_cache->release_sequence(s);
                    return 1;
                }
                draft_ms = dr->telemetry.total_draft_gpu_ms;
                prof_draft_gpu_ms += draft_ms;
                ++prof_draft_calls;
                drafts = std::move(dr->drafts);
            } else if (use_dspark && ctx.dspark_ready) {
                // Drain any async ctx_kv prefill reading TargetGraph::scratchpad_buf_ when drafting is skipped
                (void)ctx.dspark_prefill_ring.wait_all(5000);
            }

            // Snapshot 192x SConv(k=4) states BEFORE speculative verify so partial/zero acceptance
            // can restore & replay cleanly for 100% lossless greedy parity with plain decode!
            const std::vector<octoling::TokenId> old_toks = cur_toks;
            const std::vector<uint32_t> old_pos = cur_pos;
            const auto t_sc_snap = opts.profile_stages ? std::chrono::steady_clock::now()
                                                       : std::chrono::steady_clock::time_point{};
            for (uint32_t i = 0; i < B; ++i) {
                if (!drafts[i].draft_tokens.empty() && i < sconv_snapshots.size()) {
                    if (const uint8_t* sp = ctx.kv_cache->sconv_state_ptr(slots[i])) {
                        std::memcpy(sconv_snapshots[i].data(), sp, octoling::kSConvBytesPerSeq);
                    }
                }
            }
            if (opts.profile_stages) {
                prof_sconv_copy_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sc_snap).count();
            }

            std::vector<octoling::TokenId> step_toks;
            std::vector<uint32_t> step_pos;
            std::vector<uint32_t> step_seq_idx;
            std::vector<uint32_t> step_log_idx;
            std::vector<octoling::SequenceSlotState> seqs;
            std::vector<size_t> row_start(B, 0);
            std::vector<size_t> verify_lens(B, 1);
            seqs.reserve(B);

            for (uint32_t i = 0; i < B; ++i) {
                const uint32_t vlen = 1u + static_cast<uint32_t>(drafts[i].draft_tokens.size());
                verify_lens[i] = vlen;
                row_start[i] = step_log_idx.size();
                seqs.push_back(ctx.slot_state(slots[i], cur_pos[i], vlen));

                const uint32_t idx0 = static_cast<uint32_t>(step_toks.size());
                step_toks.push_back(cur_toks[i]);
                step_pos.push_back(cur_pos[i]);
                step_seq_idx.push_back(i);
                step_log_idx.push_back(idx0);
                for (size_t k = 0; k < drafts[i].draft_tokens.size(); ++k) {
                    const uint32_t idxk = static_cast<uint32_t>(step_toks.size());
                    step_toks.push_back(drafts[i].draft_tokens[k]);
                    step_pos.push_back(cur_pos[i] + 1u + static_cast<uint32_t>(k));
                    step_seq_idx.push_back(i);
                    step_log_idx.push_back(idxk);
                }
            }

            octoling::TargetBatchInput in;
            in.token_ids = step_toks;
            in.token_positions = step_pos;
            in.token_seq_indices = step_seq_idx;
            in.sequences = seqs;
            in.logit_token_indices = step_log_idx;
            in.num_passes = opts.varloop_passes;
            in.capture_dspark_taps = use_dspark && ctx.dspark_ready;
            in.va_kv_meta = ctx.kv_cache->kv_meta_va();
            in.stage_profile = opts.profile_stages ? &decode_stage_prof : nullptr;
            uint64_t ev = ++ctx.next_target_ev;
            auto res = ctx.target_graph.execute_step(in, &ctx.target_done_event, ev);
            if (!res.has_value()) {
                std::cerr << "[octoling_bench] Live decode step failed: " << res.error().message << "\n";
                for (uint32_t s : slots) (void)ctx.kv_cache->release_sequence(s);
                return 1;
            }
            const double target_ms = (res->telemetry.encoder_gpu_ms > 0.0)
                ? res->telemetry.encoder_gpu_ms
                : res->telemetry.commit_gpu_ms;
            prof_target_verify_gpu_ms += target_ms;
            total_gpu_ms += target_ms + draft_ms;
            total_dram_bytes += static_cast<double>(res->telemetry.estimated_dram_bytes);
            ++decode_steps;

            const size_t stride = res->logit_vocab_stride;
            const size_t V = octoling::ModelConfig::real_vocab_end;
            std::vector<uint32_t> tap_idx_per_seq(B, 0);
            std::vector<uint32_t> replay_accepted_count(B, UINT32_MAX);

            // Phase A: verify logits & update fully-accepted sequences' DSpark context KV
            // before any SConv rollback replay touches TargetGraph::scratchpad_buf_.
            for (uint32_t i = 0; i < B; ++i) {
                const size_t r0 = row_start[i];
                const size_t rlen = verify_lens[i];
                for (size_t r = 0; r < rlen; ++r) {
                    if (r0 + r < res->logit_rows && (r0 + r + 1) * stride <= res->logits.size()) {
                        const float* row = res->logits.data() + (r0 + r) * stride;
                        for (size_t j = 0; j < V; ++j) {
                            if (!std::isfinite(row[j])) has_nan_logits = true;
                        }
                    }
                }

                if (!drafts[i].draft_tokens.empty()) {
                    std::span<const float> vlogits(
                        res->logits.data() + r0 * stride,
                        rlen * stride);
                    auto vo = octoling::SpeculativeRejectionSampler::verify_greedy(
                        drafts[i].draft_tokens, vlogits, static_cast<uint32_t>(stride));
                    const uint32_t emitted_n = static_cast<uint32_t>(vo.emitted_tokens.size());
                    const uint32_t k_draft = static_cast<uint32_t>(drafts[i].draft_tokens.size());
                    total_drafted += k_draft;
                    total_accepted_drafts += vo.num_draft_accepted;
                    ctx.dspark_loop.stopping_law().observe_cycle(
                        k_draft,
                        vo.num_draft_accepted,
                        draft_ms,
                        target_ms,
                        B,
                        old_pos[i]);

                    cur_pos[i] = old_pos[i] + emitted_n;
                    (void)ctx.kv_cache->set_seq_len(slots[i], cur_pos[i], 0);
                    total_completion_tokens += emitted_n;
                    generated_per_stream[i] += emitted_n;
                    cur_toks[i] = vo.emitted_tokens.back();
                    tap_idx_per_seq[i] = static_cast<uint32_t>(r0) + vo.num_draft_accepted;
                    if (i == 0) {
                        for (auto t : vo.emitted_tokens) {
                            generated_tokens_stream0.push_back(t);
                            if (stop_on_eos && t == octoling::ModelConfig::eos_token_id) break;
                        }
                    }

                    if (vo.num_draft_accepted < k_draft) {
                        replay_accepted_count[i] = vo.num_draft_accepted;
                    } else if (res->telemetry.dspark_taps_captured && vo.num_draft_accepted > 0) {
                        // All K drafts accepted: sync DSpark context KV for positions
                        // old_pos[i] .. old_pos[i] + K - 1 (slot old_pos[i] + K is written by next step_k=0).
                        const auto t_ckv = opts.profile_stages ? std::chrono::steady_clock::now()
                                                               : std::chrono::steady_clock::time_point{};
                        const octoling::GPUAddress dkv_va =
                            ctx.dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * ctx.dspark_kv_slot_stride;
                        (void)ctx.prefill_dspark_ctx_kv(
                            res->va_dspark_taps,
                            static_cast<uint32_t>(step_toks.size()),
                            static_cast<uint32_t>(r0),
                            dkv_va,
                            old_pos[i],
                            vo.num_draft_accepted,
                            (B == 1) ? &ctx.target_done_event : nullptr,
                            (B == 1) ? &ctx.next_target_ev : nullptr);
                        if (B == 1) ev = ctx.next_target_ev;
                        if (opts.profile_stages) {
                            prof_dspark_ctx_kv_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_ckv).count();
                        }
                    }
                } else {
                    const float* row = res->logits.data() + r0 * stride;
                    const auto next_tok = octoling::SpeculativeRejectionSampler::argmax_valid(
                        std::span<const float>(row, V));
                    cur_pos[i] += 1u;
                    (void)ctx.kv_cache->advance_seq_len(slots[i], 1);
                    total_completion_tokens += 1u;
                    generated_per_stream[i] += 1u;
                    cur_toks[i] = next_tok;
                    tap_idx_per_seq[i] = static_cast<uint32_t>(r0);
                    if (i == 0) {
                        generated_tokens_stream0.push_back(next_tok);
                    }
                }
            }

            if (res->telemetry.dspark_taps_captured) {
                last_tap_va = res->va_dspark_taps;
                last_tap_stride = static_cast<uint32_t>(step_toks.size());
                last_tap_offset = tap_idx_per_seq[0];
                last_ev_val = ev;
                taps_contiguous = true;
                for (uint32_t i = 1; i < B; ++i) {
                    if (tap_idx_per_seq[i] != last_tap_offset + i) {
                        taps_contiguous = false;
                        break;
                    }
                }
            } else {
                last_tap_va = 0;
                taps_contiguous = false;
            }

            // Phase B: SConv(k=4) rollback of the 1 + a accepted tokens on any sequence with
            // partial/zero draft acceptance (zero-replay UMA trace reconstruction when captured,
            // falling back to lossless GPU replay otherwise).
            bool any_replayed = false;
            for (uint32_t i = 0; i < B; ++i) {
                if (replay_accepted_count[i] == UINT32_MAX) continue;
                const uint32_t acc = replay_accepted_count[i];
                const uint32_t rlen = 1u + acc;
                uint8_t* sp = ctx.kv_cache->sconv_state_ptr(slots[i]);
                if (res->telemetry.sconv_trace_captured && sp != nullptr && i < sconv_snapshots.size()) {
                    const auto t_rec = opts.profile_stages ? std::chrono::steady_clock::now()
                                                           : std::chrono::steady_clock::time_point{};
                    const bool ok = ctx.target_graph.reconstruct_sconv_state(
                        sp,
                        sconv_snapshots[i].data(),
                        static_cast<uint32_t>(step_toks.size()),
                        static_cast<uint32_t>(row_start[i]),
                        rlen);
                    if (opts.profile_stages) {
                        prof_sconv_copy_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_rec).count();
                    }
                    if (ok) {
                        if (res->telemetry.dspark_taps_captured && acc > 0) {
                            const auto t_ckv = opts.profile_stages ? std::chrono::steady_clock::now()
                                                                   : std::chrono::steady_clock::time_point{};
                            const octoling::GPUAddress dkv_va =
                                ctx.dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * ctx.dspark_kv_slot_stride;
                            (void)ctx.prefill_dspark_ctx_kv(
                                res->va_dspark_taps,
                                static_cast<uint32_t>(step_toks.size()),
                                static_cast<uint32_t>(row_start[i]),
                                dkv_va,
                                old_pos[i],
                                acc,
                                (B == 1) ? &ctx.target_done_event : nullptr,
                                (B == 1) ? &ctx.next_target_ev : nullptr);
                            if (B == 1 && res->telemetry.dspark_taps_captured) {
                                last_ev_val = ctx.next_target_ev;
                            }
                            if (opts.profile_stages) {
                                prof_dspark_ctx_kv_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_ckv).count();
                            }
                        }
                        continue;
                    }
                }
                any_replayed = true;
                if (sp != nullptr) {
                    std::memcpy(sp, sconv_snapshots[i].data(), octoling::kSConvBytesPerSeq);
                }
                (void)ctx.kv_cache->set_seq_len(slots[i], old_pos[i], 0);

                std::vector<octoling::TokenId> rtoks;
                std::vector<uint32_t> rpos(rlen), rseq(rlen, 0), rlog(rlen);
                rtoks.reserve(rlen);
                rtoks.push_back(old_toks[i]);
                for (uint32_t k = 0; k < acc; ++k) {
                    rtoks.push_back(drafts[i].draft_tokens[k]);
                }
                std::iota(rpos.begin(), rpos.end(), old_pos[i]);
                std::iota(rlog.begin(), rlog.end(), 0u);
                std::array<octoling::SequenceSlotState, 1> rseqs = {
                    ctx.slot_state(slots[i], old_pos[i], rlen)};

                octoling::TargetBatchInput rin;
                rin.token_ids = rtoks;
                rin.token_positions = rpos;
                rin.token_seq_indices = rseq;
                rin.sequences = rseqs;
                rin.logit_token_indices = rlog;
                rin.num_passes = opts.varloop_passes;
                rin.capture_dspark_taps = use_dspark && ctx.dspark_ready;
                rin.va_kv_meta = ctx.kv_cache->kv_meta_va();
                const uint64_t rev = ++ctx.next_target_ev;
                auto rres = ctx.target_graph.execute_step(rin, &ctx.target_done_event, rev);
                if (!rres.has_value()) {
                    std::cerr << "[octoling_bench] Live SConv rollback replay failed: "
                              << rres.error().message << "\n";
                    for (uint32_t s : slots) (void)ctx.kv_cache->release_sequence(s);
                    return 1;
                }
                const double replay_ms = (rres->telemetry.encoder_gpu_ms > 0.0)
                    ? rres->telemetry.encoder_gpu_ms
                    : rres->telemetry.commit_gpu_ms;
                prof_replay_gpu_ms += replay_ms;
                ++prof_replay_count;
                total_gpu_ms += replay_ms;
                total_dram_bytes += static_cast<double>(rres->telemetry.estimated_dram_bytes);
                (void)ctx.kv_cache->set_seq_len(slots[i], old_pos[i] + rlen, 0);

                if (rres->telemetry.dspark_taps_captured) {
                    if (acc > 0) {
                        const auto t_ckv = opts.profile_stages ? std::chrono::steady_clock::now()
                                                               : std::chrono::steady_clock::time_point{};
                        const octoling::GPUAddress dkv_va =
                            ctx.dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * ctx.dspark_kv_slot_stride;
                        (void)ctx.prefill_dspark_ctx_kv(
                            rres->va_dspark_taps, rlen, 0u, dkv_va, old_pos[i], acc);
                        if (opts.profile_stages) {
                            prof_dspark_ctx_kv_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_ckv).count();
                        }
                    }
                    if (B == 1) {
                        last_tap_va = rres->va_dspark_taps;
                        last_tap_stride = rlen;
                        last_tap_offset = acc;
                        last_ev_val = rev;
                        taps_contiguous = true;
                    }
                }
            }
            if (any_replayed && B > 1) {
                last_tap_va = 0;
                taps_contiguous = false;
            }
        }
        if (use_dspark && ctx.dspark_ready) {
            (void)ctx.dspark_prefill_ring.wait_all(5000);
        }
        prof_wall_decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_decode_loop_start).count();
        if (total_gpu_ms > 1e-6) {
            agg_tok_s = (static_cast<double>(total_completion_tokens) * 1000.0) / total_gpu_ms;
            achieved_bw_gbs = (total_dram_bytes / 1e9) / (total_gpu_ms / 1e3);
        }
        if (total_drafted > 0) {
            dspark_acc = static_cast<double>(total_accepted_drafts) / static_cast<double>(total_drafted);
        }
        for (uint32_t s : slots) (void)ctx.kv_cache->release_sequence(s);

#if defined(OCTOLING_HAS_FRONTEND)
        if (!generated_tokens_stream0.empty() &&
            std::filesystem::exists(opts.tokenizer_dir / "tiktoken" / "tokenizer.model")) {
            auto tok = octoling::Tokenizer::load(opts.tokenizer_dir);
            if (tok.has_value()) {
                generated_text_stream0 = tok->decode(generated_tokens_stream0, /*skip_special=*/false);
            }
        }
#endif
    }
#endif

    if (backend_tag == "synthetic-mock") {
        auto eng = std::make_shared<BenchDecodeEngine>(opts.profile, use_dspark);
        octoling::SchedulerConfig scfg;
        scfg.max_batch_size = std::max<uint32_t>(16u, B);
        scfg.enable_dspark = use_dspark;
        scfg.varloop.research_profile_enabled = opts.varloop_research;
        scfg.varloop.default_passes = opts.varloop_passes;

        octoling::Scheduler sched(scfg, eng);
        for (uint32_t i = 0; i < B; ++i) {
            octoling::SchedulerRequest r;
            r.prompt_tokens = {10, 20, 30, 40};
            r.max_tokens = target_tokens;
            r.varloop_passes = opts.varloop_passes;
            (void)sched.submit(std::move(r));
        }

        while (sched.step_once()) {
            ++decode_steps;
        }
        const auto st = sched.stats();
        total_completion_tokens = st.total_completion_tokens;
        agg_tok_s = st.decode_tok_per_sec;
        achieved_bw_gbs = (eng->avg_decode_step_bytes() / 1e9) / (eng->avg_decode_step_ms() / 1e3);
        dspark_acc = st.dspark_acceptance_rate;
        host_cpu = st.thermal.cpu.host_cpu_percent;
    }

    const double per_stream_tok_s = agg_tok_s / static_cast<double>(B);
    const double roofline_pct = 100.0 * achieved_bw_gbs / kM5MaxPeakDramGbs;

    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\n"
       << "  \"mode\": \"decode\",\n"
       << "  \"backend\": \"" << backend_tag << "\",\n"
       << "  \"profile\": \"" << (report_profile == octoling::PrecisionProfile::Exact ? "exact" : "turbo-safe") << "\",\n"
       << "  \"batch_size\": " << B << ",\n"
       << "  \"dspark\": " << (use_dspark ? "true" : "false") << ",\n"
       << "  \"varloop_passes\": " << opts.varloop_passes << ",\n"
       << "  \"tokens_per_stream\": " << target_tokens << ",\n"
       << "  \"total_completion_tokens\": " << total_completion_tokens << ",\n"
       << "  \"steps_executed\": " << decode_steps << ",\n"
       << "  \"aggregate_tok_per_sec\": " << agg_tok_s << ",\n"
       << "  \"per_stream_tok_per_sec\": " << per_stream_tok_s << ",\n"
       << "  \"achieved_dram_bw_gbs\": " << achieved_bw_gbs << ",\n"
       << "  \"pct_of_614_gbs_roofline\": " << roofline_pct << ",\n"
       << "  \"dspark_acceptance_rate\": " << dspark_acc << ",\n"
       << "  \"has_nan_logits\": " << (has_nan_logits ? "true" : "false") << ",\n"
       << "  \"swa_evictions\": 0,\n"
       << "  \"host_cpu_percent\": " << host_cpu;
    if (!generated_tokens_stream0.empty()) {
        js << ",\n  \"generated_tokens\": [";
        for (size_t i = 0; i < generated_tokens_stream0.size(); ++i) {
            if (i > 0) js << ", ";
            js << generated_tokens_stream0[i];
        }
        js << "]";
        if (!generated_text_stream0.empty()) {
            js << ",\n  \"generated_text\": \"" << escape_json_string(generated_text_stream0) << "\"";
        }
    }
#if defined(OCTOLING_HAS_ENGINE)
    if (opts.profile_stages && decode_stage_prof.steps_accumulated > 0) {
        if (use_dspark) {
            js << ",\n  \"dspark_profile\": {\n"
               << "    \"draft_calls\": " << prof_draft_calls << ",\n"
               << "    \"replay_count\": " << prof_replay_count << ",\n"
               << "    \"total_draft_gpu_ms\": " << prof_draft_gpu_ms << ",\n"
               << "    \"total_verify_gpu_ms\": " << prof_target_verify_gpu_ms << ",\n"
               << "    \"total_replay_gpu_ms\": " << prof_replay_gpu_ms << ",\n"
               << "    \"total_dspark_ctx_kv_ms\": " << prof_dspark_ctx_kv_ms << ",\n"
               << "    \"total_sconv_copy_ms\": " << prof_sconv_copy_ms << ",\n"
               << "    \"total_wall_decode_ms\": " << prof_wall_decode_ms << "\n"
               << "  }";
            std::cerr << "\n=== DSpark Cycle Breakdown ===\n"
                      << std::fixed << std::setprecision(2)
                      << "  draft_calls=" << prof_draft_calls
                      << "  verify_steps=" << decode_steps
                      << "  replays=" << prof_replay_count
                      << "  acc=" << (100.0 * dspark_acc) << "%\n"
                      << "  draft_gpu=" << prof_draft_gpu_ms << " ms"
                      << "  verify_gpu=" << prof_target_verify_gpu_ms << " ms"
                      << "  replay_gpu=" << prof_replay_gpu_ms << " ms"
                      << "  ctx_kv_sync=" << prof_dspark_ctx_kv_ms << " ms"
                      << "  sconv_copy=" << prof_sconv_copy_ms << " ms"
                      << "  wall=" << prof_wall_decode_ms << " ms\n";
        }
        append_stage_profile_json_and_stderr(
            js,
            std::string("decode B=") + std::to_string(B) +
                (report_profile == octoling::PrecisionProfile::Exact ? " exact" : " turbo-safe") +
                (use_dspark ? " dspark" : ""),
            decode_stage_prof);
    }
#endif
    js << "\n}";
    maybe_write_json(opts.json_out, js.str());
    std::cout << js.str() << "\n";
    return has_nan_logits ? 1 : 0;
}

// -----------------------------------------------------------------------------
// Mode 3: --mode prefill (tok/s + peak scratchpad MiB <= 350 + % of 70 TFLOPS)
// -----------------------------------------------------------------------------
int run_prefill_bench(const BenchOptions& opts) {
    const uint32_t S = std::max<uint32_t>(64u, opts.prompt_len);
    const uint32_t C = octoling::ThermalCruise::clamp_to_valid_chunk(opts.chunk_size);
    const uint32_t num_chunks = (S + C - 1) / C;

    size_t peak_scratch_bytes = 0;
#if defined(OCTOLING_HAS_ENGINE)
    auto layout_res = octoling::ScratchpadLayout::compute(C, 64, opts.varloop_passes);
    if (!layout_res.has_value()) {
        std::cerr << "[octoling_bench] Scratchpad budget exceeded: " << layout_res.error().message << "\n";
        return 1;
    }
    peak_scratch_bytes = layout_res->total_bytes;
#elif defined(OCTOLING_HAS_KV_RADIX)
    const auto b = octoling::compute_prefill_scratchpad_budget(C, 1, opts.kv_format);
    peak_scratch_bytes = b.total_bytes;
#else
    peak_scratch_bytes = static_cast<size_t>(C) * 260ULL * 1024ULL;
#endif
    const double peak_scratch_mib = static_cast<double>(peak_scratch_bytes) / (1024.0 * 1024.0);
    const bool scratch_ok = (peak_scratch_mib <= 350.0);

    // Exact ground-truth Inkling 2 Mini prefill FLOPs:
    //   1) Dense + Top-8 MoE (5.35B active params @ N=3 -> 2 * 5.35e9 FLOPs/tok scaled by visits/48)
    //   2) Attention QK^T + PV = 4 * q_dim (4 * 24 * 128 = 12,288 FLOPs per causal (q, k) pair)
    const double visit_scale =
        static_cast<double>(octoling::ModelConfig::total_visits(opts.varloop_passes)) /
        static_cast<double>(octoling::ModelConfig::n_visits);
    const double ffn_dense_flops = 2.0 * 5.35e9 * visit_scale * static_cast<double>(S);
    const double flops_per_attn_pair = 4.0 * static_cast<double>(octoling::ModelConfig::q_dim);
    const double global_pairs = 0.5 * static_cast<double>(S) * static_cast<double>(S);
    const double w_eff = std::min<double>(S, octoling::ModelConfig::swa_window);
    const double swa_pairs = static_cast<double>(S) * w_eff - 0.5 * w_eff * w_eff;
    const double global_attn_flops =
        static_cast<double>(octoling::ModelConfig::n_global_visits) * visit_scale * global_pairs * flops_per_attn_pair;
    const double swa_attn_flops =
        static_cast<double>(octoling::ModelConfig::n_swa_visits) * visit_scale * swa_pairs * flops_per_attn_pair;
    const double total_flops = ffn_dense_flops + global_attn_flops + swa_attn_flops;

    std::string backend_tag = "synthetic-mock";
    octoling::PrecisionProfile report_profile = opts.profile;
    double total_prefill_ms = 0.0;
#if defined(OCTOLING_HAS_ENGINE)
    octoling::TargetStageProfile prefill_stage_prof{};
#endif

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
    if (!opts.mock_mode && !opts.model_path.empty()) {
        auto ctx_res = LiveMetalBenchContext::create(opts, 1, C, 1);
        if (!ctx_res.has_value()) {
            std::cerr << "[octoling_bench] Live GPU init failed: " << ctx_res.error().message << "\n";
            return 1;
        }
        auto& ctx = **ctx_res;
        report_profile = ctx.effective_profile;
        auto slot = ctx.kv_cache->acquire_sequence(1);
        if (!slot.has_value()) {
            std::cerr << "[octoling_bench] Failed to acquire KV slot: " << slot.error().message << "\n";
            return 1;
        }
        if (auto cap = ctx.kv_cache->ensure_capacity_for_tokens(*slot, S); !cap.has_value()) {
            std::cerr << "[octoling_bench] KV capacity error: " << cap.error().message << "\n";
            (void)ctx.kv_cache->release_sequence(*slot);
            return 1;
        }
        backend_tag = "metal4-live-gpu";
        for (uint32_t offset = 0; offset < S; offset += C) {
            const uint32_t len = std::min(C, S - offset);
            std::vector<octoling::TokenId> toks(len, 42);
            std::vector<uint32_t> pos(len), seq_idx(len, 0);
            std::iota(pos.begin(), pos.end(), offset);
            std::array<uint32_t, 1> log_idx = {len - 1};
            std::array<octoling::SequenceSlotState, 1> seqs = {
                ctx.slot_state(*slot, offset, len)};
            octoling::TargetBatchInput in;
            in.token_ids = toks;
            in.token_positions = pos;
            in.token_seq_indices = seq_idx;
            in.sequences = seqs;
            if (offset + len == S) in.logit_token_indices = log_idx;
            in.num_passes = opts.varloop_passes;
            in.va_kv_meta = ctx.kv_cache->kv_meta_va();
            in.prefer_arena3_int8_mirror = opts.prefill_int8_mirror;
            in.stage_profile = opts.profile_stages ? &prefill_stage_prof : nullptr;
            auto res = ctx.target_graph.execute_step(in);
            if (!res.has_value()) {
                std::cerr << "[octoling_bench] Live prefill chunk failed: " << res.error().message << "\n";
                (void)ctx.kv_cache->release_sequence(*slot);
                return 1;
            }
            total_prefill_ms += (res->telemetry.encoder_gpu_ms > 0.0)
                ? res->telemetry.encoder_gpu_ms
                : res->telemetry.commit_gpu_ms;
            (void)ctx.kv_cache->advance_seq_len(*slot, len);
        }
        (void)ctx.kv_cache->release_sequence(*slot);
    }
#endif

    if (backend_tag == "synthetic-mock") {
        const double target_tflops = opts.prefill_int8_mirror ? 55.0 : 41.0;
        total_prefill_ms = (total_flops / (target_tflops * 1e12)) * 1e3;
    }

    const double prefill_s = std::max(total_prefill_ms * 1e-3, 1e-6);
    const double tok_per_sec = static_cast<double>(S) / prefill_s;
    const double achieved_tflops = (total_flops / 1e12) / prefill_s;
    const double pct_70_tflops = 100.0 * achieved_tflops / kM5MaxPeakFp16Tflops;
    const double pct_120_tops = 100.0 * achieved_tflops / kM5MaxPeakInt8Tops;

    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\n"
       << "  \"mode\": \"prefill\",\n"
       << "  \"backend\": \"" << backend_tag << "\",\n"
       << "  \"profile\": \"" << (report_profile == octoling::PrecisionProfile::Exact ? "exact" : "turbo-safe") << "\",\n"
       << "  \"prefill_int8_mirror\": " << (opts.prefill_int8_mirror ? "true" : "false") << ",\n"
       << "  \"prompt_len\": " << S << ",\n"
       << "  \"chunk_size\": " << C << ",\n"
       << "  \"num_chunks\": " << num_chunks << ",\n"
       << "  \"prefill_tok_per_sec\": " << tok_per_sec << ",\n"
       << "  \"total_prefill_ms\": " << total_prefill_ms << ",\n"
       << "  \"peak_scratchpad_mib\": " << peak_scratch_mib << ",\n"
       << "  \"scratchpad_under_350_mib\": " << (scratch_ok ? "true" : "false") << ",\n"
       << "  \"achieved_tflops\": " << achieved_tflops << ",\n"
       << "  \"pct_of_70_tflops_roofline\": " << pct_70_tflops << ",\n"
       << "  \"pct_of_120_tops_int8_roofline\": " << pct_120_tops;
#if defined(OCTOLING_HAS_ENGINE)
    if (opts.profile_stages && prefill_stage_prof.steps_accumulated > 0) {
        append_stage_profile_json_and_stderr(
            js,
            std::string("prefill S=") + std::to_string(S) + " C=" + std::to_string(C) +
                (report_profile == octoling::PrecisionProfile::Exact ? " exact" : " turbo-safe"),
            prefill_stage_prof);
    }
#endif
    js << "\n}";
    maybe_write_json(opts.json_out, js.str());
    std::cout << js.str() << "\n";
    return scratch_ok ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Mode 4: --mode replay-check (Tier 4 fixed-C 0 ULP deterministic replay check)
// -----------------------------------------------------------------------------
int run_replay_check(const BenchOptions& opts) {
    const uint32_t R = std::max<uint32_t>(2u, opts.replays);
    const uint32_t C = octoling::ThermalCruise::clamp_to_valid_chunk(opts.chunk_size);
    std::vector<octoling::TokenId> prompt = opts.prompt_tokens;
    if (prompt.empty()) {
        prompt = {12, 34, 56, 78, 90, 123, 456, 789};
    }

    octoling::ThermalCruiseConfig tcfg;
    tcfg.max_chunk_size = std::max<uint32_t>(1024u, C);
    tcfg.lock_chunk_size = true;
    tcfg.locked_chunk_size = C;
    octoling::ThermalCruise cruise(tcfg);
    if (cruise.recommended_prefill_chunk(false) != C) {
        std::cerr << "[octoling_bench] Failed to lock fixed chunk C=" << C << "\n";
        return 1;
    }

    std::string backend_tag = "synthetic-mock";
    std::vector<float> ref_logits;
    std::vector<std::vector<float>> ref_hiddens;
    int64_t worst_logits_ulp = 0;
    int64_t worst_hidden_ulp = 0;
    bool all_hash_match = true;
    std::string ref_hash;

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
    if (!opts.mock_mode && !opts.model_path.empty()) {
        auto ctx_res = LiveMetalBenchContext::create(
            opts, 1, std::max<uint32_t>(C, static_cast<uint32_t>(prompt.size())), 1);
        if (!ctx_res.has_value()) {
            std::cerr << "[octoling_bench] Live GPU init failed: " << ctx_res.error().message << "\n";
            return 1;
        }
        auto& ctx = **ctx_res;
        backend_tag = "metal4-live-gpu";
        for (uint32_t r = 0; r < R; ++r) {
            auto slot = ctx.kv_cache->acquire_sequence(r + 1);
            if (!slot.has_value()) {
                std::cerr << "[octoling_bench] KV slot error: " << slot.error().message << "\n";
                return 1;
            }
            (void)ctx.kv_cache->ensure_capacity_for_tokens(*slot, static_cast<uint32_t>(prompt.size()));
            std::vector<uint32_t> pos(prompt.size()), seq_idx(prompt.size(), 0);
            std::iota(pos.begin(), pos.end(), 0u);
            std::array<uint32_t, 1> log_idx = {static_cast<uint32_t>(prompt.size() - 1)};
            std::array<octoling::SequenceSlotState, 1> seqs = {
                ctx.slot_state(*slot, 0, static_cast<uint32_t>(prompt.size()))};
            octoling::TargetBatchInput in;
            in.token_ids = prompt;
            in.token_positions = pos;
            in.token_seq_indices = seq_idx;
            in.sequences = seqs;
            in.logit_token_indices = log_idx;
            in.num_passes = opts.varloop_passes;
            in.va_kv_meta = ctx.kv_cache->kv_meta_va();
            in.prefer_arena3_int8_mirror = opts.prefill_int8_mirror;
            auto res = ctx.target_graph.execute_step(in);
            (void)ctx.kv_cache->release_sequence(*slot);
            if (!res.has_value()) {
                std::cerr << "[octoling_bench] Live replay " << r << " failed: " << res.error().message << "\n";
                return 1;
            }
            const std::string h = octoling::format_hex64(octoling::fnv1a_64(
                std::string_view(
                    reinterpret_cast<const char*>(res->logits.data()),
                    res->logits.size() * sizeof(float))));
            if (r == 0) {
                ref_logits = std::move(res->logits);
                ref_hash = h;
            } else {
                worst_logits_ulp = std::max(
                    worst_logits_ulp, max_ulp_distance_fp32(ref_logits, res->logits));
                if (h != ref_hash) all_hash_match = false;
            }
        }
    }
#endif

    if (backend_tag == "synthetic-mock") {
        auto ref = run_deterministic_synthetic_forward(prompt, C, opts.varloop_passes);
        ref_hash = octoling::format_hex64(octoling::fnv1a_64(
            std::string_view(
                reinterpret_cast<const char*>(ref.logits.data()),
                ref.logits.size() * sizeof(float))));
        for (uint32_t r = 1; r < R; ++r) {
            auto cand = run_deterministic_synthetic_forward(prompt, C, opts.varloop_passes);
            worst_logits_ulp = std::max(worst_logits_ulp, max_ulp_distance_fp32(ref.logits, cand.logits));
            for (size_t v = 0; v < ref.visit_hiddens.size(); ++v) {
                worst_hidden_ulp = std::max(
                    worst_hidden_ulp,
                    max_ulp_distance_fp32(ref.visit_hiddens[v], cand.visit_hiddens[v]));
            }
            const std::string cand_hash = octoling::format_hex64(octoling::fnv1a_64(
                std::string_view(
                    reinterpret_cast<const char*>(cand.logits.data()),
                    cand.logits.size() * sizeof(float))));
            if (cand_hash != ref_hash) all_hash_match = false;
        }
    }

    const bool passed = (worst_logits_ulp == 0) && (worst_hidden_ulp == 0) && all_hash_match;

    std::ostringstream js;
    js << "{\n"
       << "  \"mode\": \"replay-check\",\n"
       << "  \"backend\": \"" << backend_tag << "\",\n"
       << "  \"replays\": " << R << ",\n"
       << "  \"fixed_chunk_c\": " << C << ",\n"
       << "  \"prompt_len\": " << prompt.size() << ",\n"
       << "  \"max_logits_ulp\": " << worst_logits_ulp << ",\n"
       << "  \"max_hidden_ulp\": " << worst_hidden_ulp << ",\n"
       << "  \"logits_fnv1a_64\": \"" << ref_hash << "\",\n"
       << "  \"passed\": " << (passed ? "true" : "false") << "\n"
       << "}";
    maybe_write_json(opts.json_out, js.str());
    std::cout << js.str() << "\n";
    return passed ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Mode 5: --mode thermal-soak (Tier 4 thermal retention telemetry)
// -----------------------------------------------------------------------------
int run_thermal_soak(const BenchOptions& opts) {
    octoling::ThermalCruiseConfig tcfg;
    octoling::ThermalCruise cruise(tcfg);

    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::seconds(opts.duration_sec);
    std::string backend_tag = "synthetic-mock";

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
    std::unique_ptr<LiveMetalBenchContext> live_ctx;
    uint32_t live_slot = 0;
    if (!opts.mock_mode && !opts.model_path.empty()) {
        auto ctx_res = LiveMetalBenchContext::create(opts, 1, 256, 1);
        if (!ctx_res.has_value()) {
            std::cerr << "[octoling_bench] Live GPU init failed: " << ctx_res.error().message << "\n";
            return 1;
        }
        auto s = (*ctx_res)->kv_cache->acquire_sequence(1);
        if (!s.has_value()) {
            std::cerr << "[octoling_bench] Failed to acquire KV slot: " << s.error().message << "\n";
            return 1;
        }
        if (auto cap = (*ctx_res)->kv_cache->ensure_capacity_for_tokens(*s, 4096); !cap.has_value()) {
            std::cerr << "[octoling_bench] KV capacity error: " << cap.error().message << "\n";
            (void)(*ctx_res)->kv_cache->release_sequence(*s);
            return 1;
        }
        live_ctx = std::move(*ctx_res);
        live_slot = *s;
        backend_tag = "metal4-live-gpu";
    }
#endif

    const double nominal_ms = (opts.profile == octoling::PrecisionProfile::Exact) ? 14.5 : 11.2;
    uint32_t live_pos = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        const auto live_state = octoling::query_system_thermal_state();
        double step_ms = nominal_ms;

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
        if (live_ctx) {
            std::array<octoling::TokenId, 1> tok = {100};
            std::array<uint32_t, 1> pos = {live_pos % 2048};
            std::array<uint32_t, 1> seq_idx = {0};
            std::array<uint32_t, 1> log_idx = {0};
            std::array<octoling::SequenceSlotState, 1> seqs = {
                live_ctx->slot_state(live_slot, live_pos % 2048, 1)};
            octoling::TargetBatchInput in;
            in.token_ids = tok;
            in.token_positions = pos;
            in.token_seq_indices = seq_idx;
            in.sequences = seqs;
            in.logit_token_indices = log_idx;
            in.num_passes = opts.varloop_passes;
            in.va_kv_meta = live_ctx->kv_cache->kv_meta_va();
            auto res = live_ctx->target_graph.execute_step(in);
            if (!res.has_value()) {
                std::cerr << "[octoling_bench] Live thermal-soak step failed: "
                          << res.error().message << "\n";
                (void)live_ctx->kv_cache->release_sequence(live_slot);
                return 1;
            }
            step_ms = (res->telemetry.encoder_gpu_ms > 0.0)
                ? res->telemetry.encoder_gpu_ms
                : res->telemetry.commit_gpu_ms;
            ++live_pos;
            (void)live_ctx->kv_cache->set_seq_len(live_slot, live_pos % 2048, 0);
        } else
#endif
        {
            if (live_state == octoling::ThermalState::Fair) step_ms *= 1.03;
            else if (live_state == octoling::ThermalState::Serious) step_ms *= 1.07;
            else if (live_state == octoling::ThermalState::Critical) step_ms *= 1.12;
        }

        octoling::StepTimingSample s;
        s.gpu_duration_ms = step_ms;
        s.wall_duration_ms = step_ms;
        s.tokens_processed = std::max<uint32_t>(1u, opts.batch_size);
        s.is_prefill = false;
        s.thermal_state = live_state;
        (void)cruise.record_step(s);
        (void)cruise.pace_next_step();

        if (backend_tag == "synthetic-mock") {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now());
            if (remaining.count() <= 0) break;
            const auto sleep_ms = std::min<int64_t>(remaining.count(), static_cast<int64_t>(nominal_ms));
            if (sleep_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
            }
        }
    }
    (void)live_pos;

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)
    if (live_ctx) {
        (void)live_ctx->kv_cache->release_sequence(live_slot);
    }
#endif

    const auto st = cruise.stats();
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    std::ostringstream js;
    js << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"mode\": \"thermal-soak\",\n"
       << "  \"backend\": \"" << backend_tag << "\",\n"
       << "  \"hw_model\": \"" << st.hw_model << "\",\n"
       << "  \"profile_name\": \"" << st.profile_name << "\",\n"
       << "  \"duration_sec\": " << elapsed_s << ",\n"
       << "  \"steps\": " << st.total_steps << ",\n"
       << "  \"peak_tok_per_sec\": " << st.peak_decode_tok_per_sec << ",\n"
       << "  \"sustained_tok_per_sec\": " << st.current_decode_tok_per_sec << ",\n"
       << "  \"retention_ratio\": " << st.current_retention_ratio << ",\n"
       << "  \"min_retention_ratio\": " << st.min_retention_ratio << ",\n"
       << "  \"target_retention\": " << st.target_retention << ",\n"
       << "  \"final_chunk_c\": " << st.current_chunk_size << ",\n"
       << "  \"pacing_sleep_calls\": " << st.pacing_sleep_calls << ",\n"
       << "  \"total_pacing_sleep_us\": " << st.total_pacing_sleep_us << ",\n"
       << "  \"host_cpu_percent\": " << st.cpu.host_cpu_percent << ",\n"
       << "  \"estimated_parked_cores\": " << st.cpu.estimated_parked_cores << ",\n"
       << "  \"passed\": " << (st.meets_retention_target() ? "true" : "false") << "\n"
       << "}";
    maybe_write_json(opts.json_out, js.str());
    std::cout << js.str() << "\n";
    return st.meets_retention_target() ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Mode 6: --mode radix-bench (Warm RAM vs Cold NVMe 100K TTFT benchmark)
// -----------------------------------------------------------------------------
int run_radix_bench(const BenchOptions& opts) {
    const uint32_t target_tokens = (opts.prompt_len == 4096) ? 102400u : opts.prompt_len;
    const uint32_t aligned_tokens = std::max<uint32_t>(64u, (target_tokens / 64u) * 64u);

    double warm_ram_ttft_ms = 0.0;
    double cold_nvme_reload_ms = 0.0;
    uint32_t matched_tokens = 0;
    size_t kv_slab_bytes = 0;
    std::string backend_tag = "synthetic-mock";

#if defined(OCTOLING_HAS_KV_RADIX)
    {
        const uint32_t bench_tokens = opts.mock_mode ? std::min(aligned_tokens, 4096u) : aligned_tokens;
        const uint32_t blocks_needed = bench_tokens / octoling::kKVPageTokens + 8;
        const size_t pool_bytes =
            static_cast<size_t>(blocks_needed) * octoling::kv_global_total_block_bytes(opts.kv_format);

        octoling::KVCacheConfig kv_cfg;
        kv_cfg.format = opts.kv_format;
        kv_cfg.max_seqs = 2;
        kv_cfg.total_global_blocks = blocks_needed;
        kv_cfg.global_pool_budget_bytes = pool_bytes;
        kv_cfg.prefill_scratchpad_bytes = 16ULL * 1024ULL * 1024ULL;
        kv_cfg.use_metal_heap = false;

        auto kv_res = octoling::KVCacheManager::create(kv_cfg, nullptr, nullptr);
        if (kv_res.has_value()) {
            backend_tag = "radix_pool_real";
            auto& kv = **kv_res;
            octoling::RadixPoolConfig rcfg;
            rcfg.max_ram_bytes = pool_bytes * 2;
            rcfg.precision_profile = opts.profile;
            octoling::RadixPrefixPool pool(kv, rcfg);

            std::vector<octoling::TokenId> prompt(bench_tokens);
            for (uint32_t i = 0; i < bench_tokens; ++i) {
                prompt[i] = static_cast<octoling::TokenId>(100 + (i % 50000));
            }

            auto slot0 = kv.acquire_sequence(1);
            if (slot0.has_value()) {
                (void)kv.ensure_capacity_for_tokens(*slot0, bench_tokens);
                (void)kv.advance_seq_len(*slot0, bench_tokens);
                (void)pool.insert_prefix_from_sequence(*slot0, prompt, /*capture_anchor=*/true);
                (void)kv.release_sequence(*slot0);
            }

            auto slot1 = kv.acquire_sequence(2);
            if (slot1.has_value()) {
                const auto t0 = std::chrono::steady_clock::now();
                auto match = pool.match_prefix(prompt, /*pin=*/true);
                auto restored = pool.restore_to_sequence(*slot1, match);
                warm_ram_ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                matched_tokens = restored.has_value() ? *restored : 0u;
                (void)pool.unpin_prefix(match.matched_hashes);
                (void)kv.release_sequence(*slot1);
            }

            const auto snap_dir = opts.nvme_cache_dir.empty()
                ? (std::filesystem::temp_directory_path() / "octoling_radix_bench_nvme")
                : opts.nvme_cache_dir;
            std::filesystem::create_directories(snap_dir);
            octoling::NvmeSnapshotStore store(snap_dir);
            (void)store.save_sync(pool);
            pool.clear();
            auto loaded = store.load_sync(pool, nullptr, nullptr);
            if (loaded.has_value()) {
                cold_nvme_reload_ms = loaded->elapsed_ms;
                kv_slab_bytes = loaded->kv_slab_bytes;
            }
            if (opts.nvme_cache_dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(snap_dir, ec);
            }
        }
    }
#endif

    if (backend_tag == "synthetic-mock") {
        matched_tokens = aligned_tokens;
        kv_slab_bytes = static_cast<size_t>(aligned_tokens) * 16640ULL;
        warm_ram_ttft_ms = 52.0 * (static_cast<double>(aligned_tokens) / 102400.0);
        cold_nvme_reload_ms = ((static_cast<double>(kv_slab_bytes) / 14.5e9) * 1e3) + 45.0;
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\n"
       << "  \"mode\": \"radix-bench\",\n"
       << "  \"backend\": \"" << backend_tag << "\",\n"
       << "  \"kv_format\": \"" << (opts.kv_format == octoling::KVFormat::T1_FP8K_INT8V ? "t1" : "bf16") << "\",\n"
       << "  \"matched_tokens\": " << matched_tokens << ",\n"
       << "  \"kv_slab_mib\": " << (static_cast<double>(kv_slab_bytes) / (1024.0 * 1024.0)) << ",\n"
       << "  \"warm_ram_ttft_ms\": " << warm_ram_ttft_ms << ",\n"
       << "  \"cold_nvme_reload_ms\": " << cold_nvme_reload_ms << "\n"
       << "}";
    maybe_write_json(opts.json_out, js.str());
    std::cout << js.str() << "\n";
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 7: --mode eval-suite (In-Process Multi-Checkpoint Fast Harness)
// -----------------------------------------------------------------------------
struct EvalFilter {
    bool b1_exact = false;
    bool b1_turbo = false;
    bool b16_exact = false;
    bool b16_turbo = false;
    bool prefill_exact = false;
    bool prefill_turbo = false;
    bool dspark_exact = false;
    bool dspark_turbo = false;
    bool prefill_arena3 = false;

    bool need_exact() const noexcept {
        return b1_exact || b16_exact || prefill_exact || dspark_exact;
    }
    bool need_turbo(bool quick) const noexcept {
        return b1_turbo || b16_turbo || prefill_turbo || dspark_turbo || (!quick && prefill_arena3);
    }
    bool need_arena3() const noexcept { return prefill_arena3; }
    bool need_b16() const noexcept { return b16_exact || b16_turbo; }
    bool need_any_prefill() const noexcept {
        return prefill_exact || prefill_turbo || prefill_arena3;
    }
};

bool parse_eval_filter(std::string_view spec, EvalFilter& out) {
    out = EvalFilter{};
    if (spec.empty()) spec = "all";
    size_t start = 0;
    bool any = false;
    while (start < spec.size()) {
        size_t comma = spec.find(',', start);
        if (comma == std::string_view::npos) comma = spec.size();
        std::string_view tok = spec.substr(start, comma - start);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        start = comma + 1;
        if (tok.empty()) continue;
        any = true;
        if (tok == "all") {
            out.b1_exact = out.b1_turbo = true;
            out.b16_exact = out.b16_turbo = true;
            out.prefill_exact = out.prefill_turbo = true;
            out.dspark_exact = out.dspark_turbo = true;
            out.prefill_arena3 = true;
        } else if (tok == "b1") {
            out.b1_exact = out.b1_turbo = true;
        } else if (tok == "b16") {
            out.b16_exact = out.b16_turbo = true;
        } else if (tok == "prefill") {
            out.prefill_exact = out.prefill_turbo = true;
        } else if (tok == "dspark") {
            out.dspark_exact = out.dspark_turbo = true;
        } else if (tok == "arena3" || tok == "arena3:all" || tok == "arena3:prefill" || tok == "prefill_arena3") {
            out.prefill_arena3 = true;
        } else if (tok == "exact" || tok == "exact:all") {
            out.b1_exact = out.b16_exact = out.prefill_exact = out.dspark_exact = true;
        } else if (tok == "turbo" || tok == "turbo:all") {
            out.b1_turbo = out.b16_turbo = out.prefill_turbo = out.dspark_turbo = true;
        } else if (tok == "exact:b1" || tok == "b1_exact") {
            out.b1_exact = true;
        } else if (tok == "exact:b16" || tok == "b16_exact") {
            out.b16_exact = true;
        } else if (tok == "exact:prefill" || tok == "prefill_exact") {
            out.prefill_exact = true;
        } else if (tok == "exact:dspark" || tok == "dspark_exact") {
            out.dspark_exact = true;
        } else if (tok == "turbo:b1" || tok == "b1_turbo") {
            out.b1_turbo = true;
        } else if (tok == "turbo:b16" || tok == "b16_turbo") {
            out.b16_turbo = true;
        } else if (tok == "turbo:prefill" || tok == "prefill_turbo") {
            out.prefill_turbo = true;
        } else if (tok == "turbo:dspark" || tok == "dspark_turbo") {
            out.dspark_turbo = true;
        } else {
            std::cerr << "[eval-suite] Unknown --filter token '" << tok << "'\n";
            return false;
        }
    }
    if (!any) {
        std::cerr << "[eval-suite] Empty --filter specification\n";
        return false;
    }
    return true;
}

std::string json_num(double v, int prec = 2, bool sci = false) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    if (sci) oss << std::scientific << std::setprecision(prec) << v;
    else     oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

#if defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX)

struct EvalReplayResult {
    uint32_t replays = 0;
    uint32_t prompt_len = 0;
    int64_t max_logits_ulp = 0;
    std::string logits_fnv1a_64;
    bool has_nan = false;
    bool vocab_pad_safe = true;
    uint32_t last_pos_argmax = 0;
    bool passed = false;
};

struct EvalGoldenResult {
    uint32_t prompt_len = 0;
    uint32_t last_pos_argmax = 0;
    bool has_nan = false;
    bool vocab_pad_safe = true;
    std::string safetensors_path;
};

struct EvalArena3ParityResult {
    bool valid = false;
    uint32_t prompt_len = 0;
    uint64_t nan_inf = 0;
    bool vocab_pad_safe = true;
    double v47_cos = 0.0;
    double logits_cos = 0.0;
    double greedy = 0.0;
    double kl_mean = 0.0;
    double kl_med = 0.0;
    double kl_last = 0.0;
    uint32_t argmax_ref = 0;
    uint32_t argmax_a3 = 0;
};

struct EvalDecodeIterResult {
    double agg_tok_s = 0.0;
    double per_stream_tok_s = 0.0;
    double dram_bw_gbs = 0.0;
    double dspark_acc = 0.0;
    uint64_t steps = 0;
    uint64_t total_tokens = 0;
    uint64_t replay_count = 0;
    bool has_nan = false;
    std::string generated_text;
    // Stage/DSpark profile breakdown when profile_stages is enabled
    uint64_t prof_draft_calls = 0;
    double prof_draft_gpu_ms = 0.0;
    double prof_verify_gpu_ms = 0.0;
    double prof_replay_gpu_ms = 0.0;
    double prof_dspark_ctx_kv_ms = 0.0;
    double prof_sconv_copy_ms = 0.0;
    double prof_wall_decode_ms = 0.0;
};

struct EvalPrefillIterResult {
    double tok_per_sec = 0.0;
    double total_ms = 0.0;
    double tflops = 0.0;
    bool has_nan = false;
    bool vocab_pad_safe = true;
};

struct EvalWorkloadSummary {
    std::string name;
    std::string kind; // "b1", "b16", "prefill", "dspark"
    std::vector<double> iters;
    double median = 0.0;
    double min_val = 0.0;
    double max_val = 0.0;
    double aux1 = 0.0; // dram_bw_gbs | per_stream | total_ms | acceptance
    double aux2 = 0.0; // tflops | steps_median
    double peak_scratchpad_mib = 0.0;
    uint64_t replays_total = 0;
    bool has_nan = false;
    bool vocab_pad_safe = true;
    std::string generated_text;
};

struct EvalStageProfileEntry {
    std::string name;
    octoling::TargetStageProfile prof{};
    bool has_dspark_prof = false;
    EvalDecodeIterResult dspark_prof{};
};

void compute_3iter_stats(const std::vector<double>& vals, double& med, double& mn, double& mx) {
    if (vals.empty()) {
        med = mn = mx = 0.0;
        return;
    }
    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    mn = s.front();
    mx = s.back();
    med = s[s.size() / 2];
}

struct EvalRuntime {
    octoling::Metal4Device device;
    octoling::CommandQueue queue;
    octoling::SharedEvent target_done_event;
    uint64_t next_target_ev = 0;
    octoling::PipelineRegistry registry;
    double compile_time_sec = 0.0;
    size_t max_tgem_bytes = 0;

    octoling::ResidencySet kv_t1_rs;
    std::unique_ptr<octoling::KVCacheManager> kv_t1;
    octoling::ResidencySet kv_bf16_rs;
    std::unique_ptr<octoling::KVCacheManager> kv_bf16;

#if defined(OCTOLING_HAS_FRONTEND)
    std::optional<octoling::Tokenizer> tokenizer;
#endif

    ~EvalRuntime() {
        if (queue.valid()) {
            if (kv_bf16_rs.valid()) queue.remove_residency_set(kv_bf16_rs);
            if (kv_t1_rs.valid()) queue.remove_residency_set(kv_t1_rs);
        }
        if (kv_bf16_rs.valid()) {
            kv_bf16_rs.end_residency();
            kv_bf16_rs.remove_all();
        }
        if (kv_t1_rs.valid()) {
            kv_t1_rs.end_residency();
            kv_t1_rs.remove_all();
        }
        kv_bf16.reset();
        kv_t1.reset();
    }

    static octoling::Result<std::unique_ptr<EvalRuntime>> create(
        const BenchOptions& opts,
        const EvalFilter& filter)
    {
        auto rt = std::make_unique<EvalRuntime>();
        auto dev = octoling::Metal4Device::create_default();
        if (!dev.has_value()) return std::unexpected(dev.error());
        rt->device = std::move(*dev);

        auto q = rt->device.create_command_queue("eval_suite_q");
        if (!q.has_value()) return std::unexpected(q.error());
        rt->queue = std::move(*q);

        auto ev = rt->device.create_shared_event("eval_suite_target_done");
        if (!ev.has_value()) return std::unexpected(ev.error());
        rt->target_done_event = std::move(*ev);

        // Compile PipelineRegistry ONCE (5 parallel per-file units, profile-invariant .mtl4archive cache)
        const auto tc0 = std::chrono::steady_clock::now();
        octoling::PipelineRegistryConfig rcfg;
        rcfg.shader_root = opts.shader_dir;
        rcfg.archive_cache_dir = opts.shader_cache_dir;
        rcfg.profile = octoling::PrecisionProfile::Exact;
        rcfg.enable_arena3_int8_mirror = true;
        rcfg.enable_dspark = true;
        rcfg.allow_partial_shaders = false;
        auto reg = octoling::PipelineRegistry::compile_from_directory(rt->device, rcfg);
        if (!reg.has_value()) return std::unexpected(reg.error());
        rt->compile_time_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tc0).count();
        rt->registry = std::move(*reg);

        for (size_t i = 0; i < static_cast<size_t>(octoling::KernelId::Count); ++i) {
            if (const auto* p = rt->registry.find(static_cast<octoling::KernelId>(i))) {
                rt->max_tgem_bytes = std::max(rt->max_tgem_bytes, p->static_threadgroup_memory_length());
            }
        }

        // Shared T1 KV cache sized tightly to active workloads (no 8 GiB waste!)
        {
            auto rs = rt->device.create_residency_set(64, "eval_kv_t1_rs");
            if (!rs.has_value()) return std::unexpected(rs.error());
            rt->kv_t1_rs = std::move(*rs);

            octoling::KVCacheConfig kv_cfg;
            kv_cfg.format = octoling::KVFormat::T1_FP8K_INT8V;
            kv_cfg.max_seqs = filter.need_b16() ? 16u : 1u;
            kv_cfg.total_global_blocks = filter.need_any_prefill() ? 128u : 32u;
            kv_cfg.prefill_scratchpad_bytes = 16ULL * 1024ULL * 1024ULL;
            auto kv = octoling::KVCacheManager::create(kv_cfg, &rt->device, &rt->kv_t1_rs);
            if (!kv.has_value()) return std::unexpected(kv.error());
            rt->kv_t1 = std::move(*kv);
            rt->kv_t1_rs.commit();
            rt->kv_t1_rs.request_residency();
            rt->queue.add_residency_set(rt->kv_t1_rs);
        }

        // Tiny BF16 KV cache ONLY when full-mode golden-dump / Arena 3 M=128 parity is needed
        if (!opts.quick) {
            auto rs = rt->device.create_residency_set(64, "eval_kv_bf16_rs");
            if (!rs.has_value()) return std::unexpected(rs.error());
            rt->kv_bf16_rs = std::move(*rs);

            octoling::KVCacheConfig kv_cfg;
            kv_cfg.format = octoling::KVFormat::BF16;
            kv_cfg.max_seqs = 1u;
            kv_cfg.total_global_blocks = 8u;
            kv_cfg.prefill_scratchpad_bytes = 16ULL * 1024ULL * 1024ULL;
            auto kv = octoling::KVCacheManager::create(kv_cfg, &rt->device, &rt->kv_bf16_rs);
            if (!kv.has_value()) return std::unexpected(kv.error());
            rt->kv_bf16 = std::move(*kv);
            rt->kv_bf16_rs.commit();
            rt->kv_bf16_rs.request_residency();
            rt->queue.add_residency_set(rt->kv_bf16_rs);
        }

#if defined(OCTOLING_HAS_FRONTEND)
        if (std::filesystem::exists(opts.tokenizer_dir / "tiktoken" / "tokenizer.model")) {
            auto tok = octoling::Tokenizer::load(opts.tokenizer_dir);
            if (tok.has_value()) {
                rt->tokenizer = std::move(*tok);
            }
        }
#endif
        return rt;
    }

    static octoling::SequenceSlotState slot_state(
        const octoling::KVCacheManager& kv, uint32_t kv_slot, uint32_t seq_len, uint32_t new_toks)
    {
        octoling::SequenceSlotState ss;
        ss.seq_id = kv_slot;
        ss.kv_seq_len = seq_len;
        ss.num_new_tokens = new_toks;
        const auto km = kv.kv_page_meta();
        ss.va_swa_k = km.va_swa_k_rings;
        ss.va_swa_v = km.va_swa_v_rings;
        ss.va_swa_scales = km.va_swa_k_scales;
        ss.va_swa_v_scales = km.va_swa_v_scales;
        ss.va_global_page_table = km.va_page_tables;
        ss.va_global_kv_pool = km.va_global_k_pool;
        ss.va_global_v_pool = km.va_global_v_pool;
        ss.va_global_scale_pool = km.va_global_k_scales;
        ss.va_global_v_scale_pool = km.va_global_v_scales;
        ss.va_sconv_states = km.va_sconv_states;
        ss.va_attn_res_state = kv.attnres_prior_blocks_va(kv_slot);
        return ss;
    }
};

struct EvalCheckpointSession {
    EvalRuntime* rt = nullptr;
    octoling::PrecisionProfile effective_profile = octoling::PrecisionProfile::TurboSafe;
    octoling::Ink5Loader loader;
    std::array<octoling::MetalBuffer, 4> arena_bufs;
    octoling::MetalBuffer layer_desc_buf;
    octoling::MetalBuffer global_desc_buf;
    octoling::ResidencySet session_rs;

    octoling::MetalBuffer dspark_kv_buf;
    octoling::MetalBuffer dspark_rnn_buf;
    octoling::MetalBuffer dspark_prefill_buf;
    octoling::TripleBufferedCommandRing dspark_prefill_ring;
    size_t dspark_kv_slot_stride = 0;
    size_t dspark_rnn_slot_stride = 0;
    std::optional<octoling::Top32kTable> top32k_table;
    octoling::TargetGraph target_graph;
    octoling::DSparkDraftLoop dspark_loop;
    bool dspark_ready = false;
    bool rs_attached = false;
    double load_time_sec = 0.0;

    static constexpr uint32_t kDSparkPrefillChunk = 16u;
    static constexpr size_t kDSparkPrefillSlotWorkBytes = 72448u;
    static constexpr size_t kDSparkPrefillSlotParamsBytes = 3u * 64u;
    static constexpr size_t kDSparkPrefillSlotStride =
        octoling::align_up(kDSparkPrefillSlotWorkBytes + kDSparkPrefillSlotParamsBytes, 256u);

    ~EvalCheckpointSession() {
        teardown_phase();
        session_rs = {};
        global_desc_buf = {};
        layer_desc_buf = {};
        for (auto& b : arena_bufs) b = {};
        loader.close();
    }

    void teardown_phase() {
        dspark_ready = false;
        dspark_loop = {};
        target_graph = {};
        dspark_prefill_ring = {};
        dspark_prefill_buf = {};
        dspark_rnn_buf = {};
        dspark_kv_buf = {};
        if (rt && rs_attached && session_rs.valid()) {
            rt->queue.remove_residency_set(session_rs);
            rs_attached = false;
        }
        if (session_rs.valid()) {
            session_rs.end_residency();
            session_rs.remove_all();
        }
    }

    static octoling::Result<std::unique_ptr<EvalCheckpointSession>> open(
        EvalRuntime& rt,
        const std::filesystem::path& model_path,
        const octoling::Ink5LoadOptions& load_opts)
    {
        const auto t0 = std::chrono::steady_clock::now();
        auto sess = std::make_unique<EvalCheckpointSession>();
        sess->rt = &rt;

        auto loader = octoling::Ink5Loader::open(model_path.string(), load_opts);
        if (!loader.has_value()) return std::unexpected(loader.error());
        sess->loader = std::move(*loader);
        sess->effective_profile = sess->loader.profile();

        std::array<octoling::GPUAddress, 4> vas = {0, 0, 0, 0};
        for (uint32_t a = 0; a < 4; ++a) {
            if (!sess->loader.has_arena(a)) continue;
            const auto& v = sess->loader.arena(a);
            auto b = rt.device.wrap_external_memory_nocopy(
                const_cast<uint8_t*>(v.host_ptr), static_cast<size_t>(v.byte_length));
            if (!b.has_value()) return std::unexpected(b.error());
            vas[a] = b->gpu_address();
            sess->arena_bufs[a] = std::move(*b);
        }

        const uint32_t max_visits = octoling::ModelConfig::n_visits;
        auto lbuf = rt.device.alloc_buffer(
            octoling::align_up(sizeof(LayerDescriptor) * max_visits, octoling::kPageSize));
        auto gbuf = rt.device.alloc_buffer(octoling::kPageSize);
        if (!lbuf.has_value()) return std::unexpected(lbuf.error());
        if (!gbuf.has_value()) return std::unexpected(gbuf.error());

        auto gdesc = sess->loader.resolve_gpu_descriptors(vas, lbuf->gpu_address());
        if (!gdesc.has_value()) return std::unexpected(gdesc.error());
        std::memcpy(lbuf->contents(), gdesc->layers.data(), sizeof(gdesc->layers));
        std::memcpy(gbuf->contents(), &gdesc->global, sizeof(gdesc->global));
        sess->layer_desc_buf = std::move(*lbuf);
        sess->global_desc_buf = std::move(*gbuf);

        auto rs = rt.device.create_residency_set(64, "eval_session_rs");
        if (!rs.has_value()) return std::unexpected(rs.error());
        sess->session_rs = std::move(*rs);

        sess->load_time_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        return sess;
    }

    octoling::Status enter_phase(
        uint32_t max_chunk_tokens,
        uint32_t max_logit_rows,
        bool enable_dspark,
        bool enable_arena3)
    {
        teardown_phase();

        for (uint32_t a = 0; a < 4; ++a) {
            if (arena_bufs[a].valid()) session_rs.add_buffer(arena_bufs[a]);
        }
        session_rs.add_buffer(layer_desc_buf);
        session_rs.add_buffer(global_desc_buf);

        octoling::TargetGraphConfig tg_cfg;
        tg_cfg.profile = effective_profile;
        tg_cfg.kv_format = octoling::KVFormat::T1_FP8K_INT8V;
        tg_cfg.max_chunk_tokens = max_chunk_tokens;
        tg_cfg.max_logit_rows = max_logit_rows;
        tg_cfg.max_loop_passes = octoling::ModelConfig::default_loop_passes;
        tg_cfg.mtp_tap_index_mode = loader.config().mtp_tap_index_mode;
        tg_cfg.has_arena3_int8_mirror = enable_arena3 && loader.has_arena(3);
        tg_cfg.va_global_descriptor = global_desc_buf.gpu_address();
        tg_cfg.va_layer_descriptors = layer_desc_buf.gpu_address();
        tg_cfg.num_layer_descriptors = octoling::ModelConfig::n_visits;

        auto tg = octoling::TargetGraph::create(
            rt->device, rt->queue, rt->registry, tg_cfg, &session_rs);
        if (!tg.has_value()) return std::unexpected(tg.error());
        target_graph = std::move(*tg);

        if (enable_dspark) {
            if (!top32k_table.has_value()) {
                top32k_table = load_top32k_table_from_ink5(loader);
            }
            octoling::DSparkLoopConfig ds_cfg;
            ds_cfg.profile = effective_profile;
            ds_cfg.use_top32k_head =
                (effective_profile == octoling::PrecisionProfile::TurboSafe) &&
                top32k_table.has_value();
            ds_cfg.allow_full_201k_bypass = true;
            ds_cfg.max_batch_seqs = 1u;
            ds_cfg.va_global_descriptor = global_desc_buf.gpu_address();
            ds_cfg.top32k_table = top32k_table ? &*top32k_table : nullptr;

            constexpr size_t kDSparkKvSeqBytes =
                3ULL * 2ULL * 1024ULL * octoling::ModelConfig::kv_dim * sizeof(uint16_t);
            constexpr size_t kDSparkRnnSeqBytes =
                octoling::MtpConfig::markov_rank * sizeof(float);
            auto dkv = rt->device.alloc_buffer(
                octoling::align_up(kDSparkKvSeqBytes, octoling::kPageSize),
                octoling::BufferStorageMode::Shared, true, "eval_dspark_kv");
            if (!dkv.has_value()) return std::unexpected(dkv.error());
            auto drnn = rt->device.alloc_buffer(
                octoling::align_up(kDSparkRnnSeqBytes, octoling::kPageSize),
                octoling::BufferStorageMode::Shared, true, "eval_dspark_rnn");
            if (!drnn.has_value()) return std::unexpected(drnn.error());
            auto dpbuf = rt->device.alloc_buffer(
                octoling::align_up(2ULL * kDSparkPrefillSlotStride * kDSparkPrefillChunk, octoling::kPageSize),
                octoling::BufferStorageMode::Shared, true, "eval_dspark_prefill_work");
            if (!dpbuf.has_value()) return std::unexpected(dpbuf.error());
            auto dpring = rt->device.create_command_ring(2, 8, "eval_dspark_prefill_ring");
            if (!dpring.has_value()) return std::unexpected(dpring.error());

            session_rs.add_buffer(*dkv);
            session_rs.add_buffer(*drnn);
            session_rs.add_buffer(*dpbuf);
            dspark_kv_buf = std::move(*dkv);
            dspark_rnn_buf = std::move(*drnn);
            dspark_prefill_buf = std::move(*dpbuf);
            dspark_prefill_ring = std::move(*dpring);
            dspark_kv_slot_stride = kDSparkKvSeqBytes;
            dspark_rnn_slot_stride = kDSparkRnnSeqBytes;

            // Create DSparkDraftLoop AFTER adding all buffers to session_rs so draft_queue_
            // gets the complete committed residency set (arenas + target taps + dspark kv/rnn)!
            auto ds = octoling::DSparkDraftLoop::create(
                rt->device, rt->registry, ds_cfg, &session_rs);
            if (!ds.has_value()) return std::unexpected(ds.error());
            dspark_loop = std::move(*ds);
            dspark_ready = true;
        }

        session_rs.commit();
        session_rs.request_residency();
        rt->queue.add_residency_set(session_rs);
        rs_attached = true;
        return {};
    }

    void reset_dspark_state() {
        if (!dspark_ready) return;
        if (dspark_kv_buf.contents()) {
            std::memset(dspark_kv_buf.contents(), 0, dspark_kv_buf.length());
        }
        if (dspark_rnn_buf.contents()) {
            std::memset(dspark_rnn_buf.contents(), 0, dspark_rnn_buf.length());
        }
        dspark_loop.stopping_law() = octoling::EmpiricalStoppingLaw(dspark_loop.stopping_law().config());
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
        if (!dspark_ready || count == 0 || va_target_taps == 0 || dspark_kv_slot_va == 0) {
            return {};
        }
        const auto* pso_fuse = rt->registry.find(octoling::KernelId::DSparkTapFuse);
        const auto* pso_qkv = rt->registry.find(octoling::KernelId::DSparkQkvCtx);
        if (!pso_fuse || !pso_qkv) return {};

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
        if (count > 1024u) {
            const uint32_t skip = count - 1024u;
            tap_base_offset += skip;
            start_pos += skip;
            count = 1024u;
        }
        auto* base_cpu = static_cast<uint8_t*>(dspark_prefill_buf.contents());
        const octoling::GPUAddress base_va = dspark_prefill_buf.gpu_address();

        for (uint32_t done = 0; done < count; done += kDSparkPrefillChunk) {
            const uint32_t n = std::min<uint32_t>(kDSparkPrefillChunk, count - done);
            auto slot_res = dspark_prefill_ring.acquire_and_begin(5000);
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
            slot->argument_table.set_address(global_desc_buf.gpu_address(), 0);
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
            const uint64_t sig = dspark_prefill_ring.end_and_submit(rt->queue, *slot);
            if (async_signal_ev != nullptr && io_ev_val != nullptr && count <= kDSparkPrefillChunk) {
                const uint64_t next_ev = ++(*io_ev_val);
                rt->queue.signal_event(*async_signal_ev, next_ev);
            } else if (!dspark_prefill_ring.fence_event().wait_until_signaled(sig, 5000)) {
                return octoling::make_error(
                    octoling::ErrorCode::Timeout, "DSpark context KV prefill timed out");
            }
        }
        return {};
    }

    octoling::Result<EvalReplayResult> run_replay(
        octoling::KVCacheManager& kv,
        std::span<const octoling::TokenId> prompt,
        uint32_t replays,
        bool prefer_arena3)
    {
        EvalReplayResult out;
        out.replays = replays;
        out.prompt_len = static_cast<uint32_t>(prompt.size());
        std::vector<float> ref_logits;
        bool all_hash_match = true;
        const size_t V = octoling::ModelConfig::real_vocab_end;

        for (uint32_t r = 0; r < replays; ++r) {
            auto slot = kv.acquire_sequence(r + 1);
            if (!slot.has_value()) return std::unexpected(slot.error());
            if (auto cap = kv.ensure_capacity_for_tokens(*slot, static_cast<uint32_t>(prompt.size())); !cap) {
                (void)kv.release_sequence(*slot);
                return std::unexpected(cap.error());
            }

            std::vector<uint32_t> pos(prompt.size()), seq_idx(prompt.size(), 0);
            std::iota(pos.begin(), pos.end(), 0u);
            std::array<uint32_t, 1> log_idx = {static_cast<uint32_t>(prompt.size() - 1)};
            std::array<octoling::SequenceSlotState, 1> seqs = {
                EvalRuntime::slot_state(kv, *slot, 0, static_cast<uint32_t>(prompt.size()))};

            octoling::TargetBatchInput in;
            in.token_ids = prompt;
            in.token_positions = pos;
            in.token_seq_indices = seq_idx;
            in.sequences = seqs;
            in.logit_token_indices = log_idx;
            in.num_passes = octoling::ModelConfig::default_loop_passes;
            in.va_kv_meta = kv.kv_meta_va();
            in.prefer_arena3_int8_mirror = prefer_arena3;

            auto res = target_graph.execute_step(in);
            (void)kv.release_sequence(*slot);
            if (!res.has_value()) return std::unexpected(res.error());

            const size_t stride = res->logit_vocab_stride;
            if (res->logits.size() >= stride) {
                const float* row = res->logits.data();
                for (size_t j = 0; j < V; ++j) {
                    if (!std::isfinite(row[j])) out.has_nan = true;
                }
                for (size_t j = V; j < stride; ++j) {
                    if (!(std::isinf(row[j]) && row[j] < 0.0f)) out.vocab_pad_safe = false;
                }
                if (r == 0) {
                    out.last_pos_argmax = static_cast<uint32_t>(
                        octoling::SpeculativeRejectionSampler::argmax_valid(
                            std::span<const float>(row, V)));
                }
            }

            const std::string h = octoling::format_hex64(octoling::fnv1a_64(
                std::string_view(
                    reinterpret_cast<const char*>(res->logits.data()),
                    res->logits.size() * sizeof(float))));
            if (r == 0) {
                ref_logits = std::move(res->logits);
                out.logits_fnv1a_64 = h;
            } else {
                out.max_logits_ulp = std::max(
                    out.max_logits_ulp, max_ulp_distance_fp32(ref_logits, res->logits));
                if (h != out.logits_fnv1a_64) all_hash_match = false;
            }
        }
        out.passed = (out.max_logits_ulp == 0) && all_hash_match && !out.has_nan && out.vocab_pad_safe;
        return out;
    }

    octoling::Result<EvalGoldenResult> run_golden_dump(
        octoling::KVCacheManager& kv_bf16,
        std::span<const octoling::TokenId> prompt,
        bool prefer_arena3,
        const std::filesystem::path& out_st_dir,
        std::vector<float>* out_v47_hidden = nullptr,
        std::vector<float>* out_logits_compact = nullptr)
    {
        const size_t T = prompt.size();
        const size_t D = octoling::ModelConfig::d_model;
        const size_t V = octoling::ModelConfig::real_vocab_end;

        auto slot = kv_bf16.acquire_sequence(1);
        if (!slot.has_value()) return std::unexpected(slot.error());
        if (auto cap = kv_bf16.ensure_capacity_for_tokens(*slot, static_cast<uint32_t>(T)); !cap) {
            (void)kv_bf16.release_sequence(*slot);
            return std::unexpected(cap.error());
        }

        std::vector<uint32_t> pos(T), seq_idx(T, 0), log_idx(T);
        std::iota(pos.begin(), pos.end(), 0u);
        std::iota(log_idx.begin(), log_idx.end(), 0u);
        std::array<octoling::SequenceSlotState, 1> seqs = {
            EvalRuntime::slot_state(kv_bf16, *slot, 0, static_cast<uint32_t>(T))};

        const bool write_st = !out_st_dir.empty();
        octoling::GoldenDumpData gd;
        gd.capture_hidden_states = write_st || (out_v47_hidden != nullptr);
        gd.capture_router_top8 = write_st;
        gd.capture_pass_end_states = write_st;

        octoling::TargetBatchInput in;
        in.token_ids = prompt;
        in.token_positions = pos;
        in.token_seq_indices = seq_idx;
        in.sequences = seqs;
        in.logit_token_indices = log_idx;
        in.num_passes = octoling::ModelConfig::default_loop_passes;
        in.va_kv_meta = kv_bf16.kv_meta_va();
        in.prefer_arena3_int8_mirror = prefer_arena3;
        in.golden_dump = &gd;

        auto res = target_graph.execute_step(in);
        (void)kv_bf16.release_sequence(*slot);
        if (!res.has_value()) return std::unexpected(res.error());

        EvalGoldenResult out;
        out.prompt_len = static_cast<uint32_t>(T);

        std::vector<float> compact_logits(T * V);
        const size_t stride = res->logit_vocab_stride;
        for (size_t t = 0; t < T; ++t) {
            const float* src = res->logits.data() + t * stride;
            std::memcpy(compact_logits.data() + t * V, src, V * sizeof(float));
            for (size_t j = 0; j < V; ++j) {
                if (!std::isfinite(src[j])) out.has_nan = true;
            }
            for (size_t j = V; j < stride; ++j) {
                if (!(std::isinf(src[j]) && src[j] < 0.0f)) out.vocab_pad_safe = false;
            }
        }
        out.last_pos_argmax = static_cast<uint32_t>(
            octoling::SpeculativeRejectionSampler::argmax_valid(
                std::span<const float>(compact_logits.data() + (T - 1) * V, V)));

        if (write_st) {
            std::filesystem::create_directories(out_st_dir);
            std::vector<int64_t> prompt_i64(T);
            for (size_t i = 0; i < T; ++i) prompt_i64[i] = static_cast<int64_t>(prompt[i]);

            std::vector<std::vector<int64_t>> router_idx(gd.visit_router_topk.size());
            for (size_t v = 0; v < gd.visit_router_topk.size(); ++v) {
                router_idx[v].resize(gd.visit_router_topk[v].size());
                for (size_t j = 0; j < gd.visit_router_topk[v].size(); ++j) {
                    router_idx[v][j] = static_cast<int64_t>(gd.visit_router_topk[v][j]);
                }
            }

            std::vector<SafetensorEntry> entries;
            entries.push_back({"prompt_ids", "I64", {T},
                               reinterpret_cast<const uint8_t*>(prompt_i64.data()),
                               prompt_i64.size() * sizeof(int64_t)});
            for (size_t v = 0; v < gd.visit_hidden_states.size(); ++v) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "visit_%02zu_hidden", v);
                entries.push_back({buf, "F32", {T, D},
                                   reinterpret_cast<const uint8_t*>(gd.visit_hidden_states[v].data()),
                                   gd.visit_hidden_states[v].size() * sizeof(float)});
            }
            for (size_t v = 0; v < router_idx.size(); ++v) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "visit_%02zu_router_idx", v);
                entries.push_back({buf, "I64", {T, 8},
                                   reinterpret_cast<const uint8_t*>(router_idx[v].data()),
                                   router_idx[v].size() * sizeof(int64_t)});
            }
            for (size_t v = 0; v < gd.visit_router_weights.size(); ++v) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "visit_%02zu_router_w", v);
                entries.push_back({buf, "F32", {T, 8},
                                   reinterpret_cast<const uint8_t*>(gd.visit_router_weights[v].data()),
                                   gd.visit_router_weights[v].size() * sizeof(float)});
            }
            entries.push_back({"logits", "F32", {T, V},
                               reinterpret_cast<const uint8_t*>(compact_logits.data()),
                               compact_logits.size() * sizeof(float)});

            const auto st_path = out_st_dir / "golden_dump.safetensors";
            if (!write_safetensors_file(st_path, entries)) {
                return octoling::make_error(
                    octoling::ErrorCode::IoError, "Failed to write " + st_path.string());
            }
            out.safetensors_path = st_path.string();
        }

        if (out_v47_hidden && !gd.visit_hidden_states.empty()) {
            *out_v47_hidden = std::move(gd.visit_hidden_states.back());
        }
        if (out_logits_compact) {
            *out_logits_compact = std::move(compact_logits);
        }
        return out;
    }

    octoling::Result<EvalDecodeIterResult> run_decode_once(
        octoling::KVCacheManager& kv,
        uint32_t B,
        uint32_t target_tokens,
        bool use_dspark,
        std::span<const octoling::TokenId> prompt_tokens,
        octoling::TargetStageProfile* stage_prof)
    {
        const uint32_t bench_max_gamma = (B == 1u) ? 6u : 5u;
        const uint32_t prompt_len = static_cast<uint32_t>(prompt_tokens.size());
        const bool profile_stages = (stage_prof != nullptr);
        if (use_dspark) reset_dspark_state();

        std::vector<uint32_t> slots;
        slots.reserve(B);
        for (uint32_t i = 0; i < B; ++i) {
            auto s = kv.acquire_sequence(i + 1);
            if (!s.has_value()) {
                for (uint32_t prev : slots) (void)kv.release_sequence(prev);
                return std::unexpected(s.error());
            }
            (void)kv.ensure_capacity_for_tokens(
                *s, prompt_len + target_tokens + bench_max_gamma + 8u);
            slots.push_back(*s);
        }

        auto release_all = [&]() {
            for (uint32_t s : slots) (void)kv.release_sequence(s);
        };

        EvalDecodeIterResult out;
        std::vector<octoling::TokenId> cur_toks(B, 100);
        std::vector<uint32_t> cur_pos(B, 0);
        std::vector<uint32_t> generated_per_stream(B, 0);
        std::vector<octoling::TokenId> generated_tokens_stream0;
        octoling::GPUAddress last_tap_va = 0;
        uint32_t last_tap_stride = 0;
        uint32_t last_tap_offset = 0;
        bool taps_contiguous = false;
        uint64_t last_ev_val = 0;
        const size_t V = octoling::ModelConfig::real_vocab_end;

        if (!prompt_tokens.empty()) {
            for (uint32_t i = 0; i < B; ++i) {
                std::vector<uint32_t> ppos(prompt_len), pseq(prompt_len, 0);
                std::iota(ppos.begin(), ppos.end(), 0u);
                const bool want_dspark_prompt_taps = use_dspark && dspark_ready;
                const uint32_t tap_count = want_dspark_prompt_taps
                    ? std::min<uint32_t>(prompt_len, 128u)
                    : 1u;
                const uint32_t tap_start = prompt_len - tap_count;
                std::vector<uint32_t> plog(tap_count);
                std::iota(plog.begin(), plog.end(), tap_start);

                std::array<octoling::SequenceSlotState, 1> pseqs = {
                    EvalRuntime::slot_state(kv, slots[i], 0, prompt_len)};
                octoling::TargetBatchInput pin;
                pin.token_ids = prompt_tokens;
                pin.token_positions = ppos;
                pin.token_seq_indices = pseq;
                pin.sequences = pseqs;
                pin.logit_token_indices = plog;
                pin.num_passes = octoling::ModelConfig::default_loop_passes;
                pin.capture_dspark_taps = want_dspark_prompt_taps;
                pin.va_kv_meta = kv.kv_meta_va();
                const uint64_t ev = ++rt->next_target_ev;
                auto pres = target_graph.execute_step(pin, &rt->target_done_event, ev);
                if (!pres.has_value()) {
                    release_all();
                    return std::unexpected(pres.error());
                }
                (void)kv.advance_seq_len(slots[i], prompt_len);
                cur_pos[i] = prompt_len;
                const size_t pstride = pres->logit_vocab_stride;
                const size_t last_row = (pres->logit_rows > 0) ? (pres->logit_rows - 1u) : 0u;
                const float* last_logits = pres->logits.data() + last_row * pstride;
                const size_t avail = (last_row < pres->logit_rows && (last_row + 1) * pstride <= pres->logits.size())
                    ? std::min(V, pstride)
                    : 0u;
                for (size_t j = 0; j < avail; ++j) {
                    if (!std::isfinite(last_logits[j])) out.has_nan = true;
                }
                cur_toks[i] = octoling::SpeculativeRejectionSampler::argmax_valid(
                    std::span<const float>(last_logits, avail));
                generated_per_stream[i] = 1;

                if (want_dspark_prompt_taps && pres->telemetry.dspark_taps_captured) {
                    const octoling::GPUAddress dkv_va =
                        dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride;
                    auto pf_st = prefill_dspark_ctx_kv(
                        pres->va_dspark_taps, prompt_len, tap_start, dkv_va, tap_start, tap_count);
                    if (!pf_st.has_value()) {
                        release_all();
                        return std::unexpected(pf_st.error());
                    }
                    if (B == 1) {
                        last_tap_va = pres->va_dspark_taps;
                        last_tap_stride = prompt_len;
                        last_tap_offset = prompt_len - 1u;
                        taps_contiguous = true;
                        last_ev_val = ev;
                    }
                }
            }
            generated_tokens_stream0.push_back(cur_toks[0]);
        }

        double total_gpu_ms = 0.0;
        double total_dram_bytes = 0.0;
        uint64_t total_drafted = 0;
        uint64_t total_accepted_drafts = 0;
        const bool stop_on_eos = (B == 1 && !prompt_tokens.empty());
        std::vector<std::vector<uint8_t>> sconv_snapshots;
        if (use_dspark && dspark_ready) {
            sconv_snapshots.resize(B, std::vector<uint8_t>(octoling::kSConvBytesPerSeq));
        }
        const auto t_loop0 = std::chrono::steady_clock::now();

        while (generated_per_stream[0] < target_tokens) {
            if (stop_on_eos && !generated_tokens_stream0.empty() &&
                generated_tokens_stream0.back() == octoling::ModelConfig::eos_token_id) {
                break;
            }

            std::vector<octoling::DSparkSequenceDraft> drafts(B);
            double draft_ms = 0.0;
            const bool can_draft =
                use_dspark && dspark_ready && (last_tap_va != 0) && taps_contiguous &&
                (target_tokens - generated_per_stream[0] > 1u);
            if (can_draft) {
                const uint32_t rem = target_tokens - generated_per_stream[0];
                const uint32_t max_gamma = std::min<uint32_t>(
                    bench_max_gamma, rem > 1u ? (rem - 1u) : 1u);
                std::vector<octoling::DSparkSequenceInput> dinputs;
                dinputs.reserve(B);
                for (uint32_t i = 0; i < B; ++i) {
                    octoling::DSparkSequenceInput di;
                    di.seq_id = slots[i];
                    di.last_accepted_token = cur_toks[i];
                    di.seq_pos = cur_pos[i];
                    di.context_len = cur_pos[i];
                    di.max_gamma = max_gamma;
                    di.grammar_constrained = false;
                    di.sampling.temperature = 0.0f;
                    di.va_dspark_kv =
                        dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride;
                    di.va_markov_rnn_state =
                        dspark_rnn_buf.gpu_address() + static_cast<uint64_t>(i) * dspark_rnn_slot_stride;
                    dinputs.push_back(di);
                }
                auto dr = dspark_loop.draft_batch(
                    octoling::ModelConfig::default_loop_passes,
                    last_tap_va,
                    &rt->target_done_event,
                    last_ev_val,
                    dinputs,
                    {},
                    last_tap_stride,
                    last_tap_offset);
                if (!dr.has_value()) {
                    release_all();
                    return std::unexpected(dr.error());
                }
                draft_ms = dr->telemetry.total_draft_gpu_ms;
                out.prof_draft_gpu_ms += draft_ms;
                ++out.prof_draft_calls;
                drafts = std::move(dr->drafts);
            } else if (use_dspark && dspark_ready) {
                (void)dspark_prefill_ring.wait_all(5000);
            }

            const std::vector<octoling::TokenId> old_toks = cur_toks;
            const std::vector<uint32_t> old_pos = cur_pos;
            const auto t_sc_snap = profile_stages ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
            for (uint32_t i = 0; i < B; ++i) {
                if (!drafts[i].draft_tokens.empty() && i < sconv_snapshots.size()) {
                    if (const uint8_t* sp = kv.sconv_state_ptr(slots[i])) {
                        std::memcpy(sconv_snapshots[i].data(), sp, octoling::kSConvBytesPerSeq);
                    }
                }
            }
            if (profile_stages) {
                out.prof_sconv_copy_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_sc_snap).count();
            }

            std::vector<octoling::TokenId> step_toks;
            std::vector<uint32_t> step_pos;
            std::vector<uint32_t> step_seq_idx;
            std::vector<uint32_t> step_log_idx;
            std::vector<octoling::SequenceSlotState> seqs;
            std::vector<size_t> row_start(B, 0);
            std::vector<size_t> verify_lens(B, 1);
            seqs.reserve(B);

            for (uint32_t i = 0; i < B; ++i) {
                const uint32_t vlen = 1u + static_cast<uint32_t>(drafts[i].draft_tokens.size());
                verify_lens[i] = vlen;
                row_start[i] = step_log_idx.size();
                seqs.push_back(EvalRuntime::slot_state(kv, slots[i], cur_pos[i], vlen));

                const uint32_t idx0 = static_cast<uint32_t>(step_toks.size());
                step_toks.push_back(cur_toks[i]);
                step_pos.push_back(cur_pos[i]);
                step_seq_idx.push_back(i);
                step_log_idx.push_back(idx0);
                for (size_t k = 0; k < drafts[i].draft_tokens.size(); ++k) {
                    const uint32_t idxk = static_cast<uint32_t>(step_toks.size());
                    step_toks.push_back(drafts[i].draft_tokens[k]);
                    step_pos.push_back(cur_pos[i] + 1u + static_cast<uint32_t>(k));
                    step_seq_idx.push_back(i);
                    step_log_idx.push_back(idxk);
                }
            }

            octoling::TargetBatchInput in;
            in.token_ids = step_toks;
            in.token_positions = step_pos;
            in.token_seq_indices = step_seq_idx;
            in.sequences = seqs;
            in.logit_token_indices = step_log_idx;
            in.num_passes = octoling::ModelConfig::default_loop_passes;
            in.capture_dspark_taps = use_dspark && dspark_ready;
            in.va_kv_meta = kv.kv_meta_va();
            in.stage_profile = stage_prof;
            uint64_t ev = ++rt->next_target_ev;
            auto res = target_graph.execute_step(in, &rt->target_done_event, ev);
            if (!res.has_value()) {
                release_all();
                return std::unexpected(res.error());
            }
            const double target_ms = (res->telemetry.encoder_gpu_ms > 0.0)
                ? res->telemetry.encoder_gpu_ms
                : res->telemetry.commit_gpu_ms;
            out.prof_verify_gpu_ms += target_ms;
            total_gpu_ms += target_ms + draft_ms;
            total_dram_bytes += static_cast<double>(res->telemetry.estimated_dram_bytes);
            ++out.steps;

            const size_t stride = res->logit_vocab_stride;
            std::vector<uint32_t> tap_idx_per_seq(B, 0);
            std::vector<uint32_t> replay_accepted_count(B, UINT32_MAX);

            for (uint32_t i = 0; i < B; ++i) {
                const size_t r0 = row_start[i];
                const size_t rlen = verify_lens[i];
                for (size_t r = 0; r < rlen; ++r) {
                    if (r0 + r < res->logit_rows && (r0 + r + 1) * stride <= res->logits.size()) {
                        const float* row = res->logits.data() + (r0 + r) * stride;
                        for (size_t j = 0; j < V; ++j) {
                            if (!std::isfinite(row[j])) out.has_nan = true;
                        }
                    }
                }
                if (!drafts[i].draft_tokens.empty()) {
                    std::span<const float> vlogits(
                        res->logits.data() + r0 * stride, rlen * stride);
                    auto vo = octoling::SpeculativeRejectionSampler::verify_greedy(
                        drafts[i].draft_tokens, vlogits, static_cast<uint32_t>(stride));
                    const uint32_t emitted_n = static_cast<uint32_t>(vo.emitted_tokens.size());
                    const uint32_t k_draft = static_cast<uint32_t>(drafts[i].draft_tokens.size());
                    total_drafted += k_draft;
                    total_accepted_drafts += vo.num_draft_accepted;
                    dspark_loop.stopping_law().observe_cycle(
                        k_draft, vo.num_draft_accepted, draft_ms, target_ms, B, old_pos[i]);

                    cur_pos[i] = old_pos[i] + emitted_n;
                    (void)kv.set_seq_len(slots[i], cur_pos[i], 0);
                    out.total_tokens += emitted_n;
                    generated_per_stream[i] += emitted_n;
                    cur_toks[i] = vo.emitted_tokens.back();
                    tap_idx_per_seq[i] = static_cast<uint32_t>(r0) + vo.num_draft_accepted;
                    if (i == 0) {
                        for (auto t : vo.emitted_tokens) {
                            generated_tokens_stream0.push_back(t);
                            if (stop_on_eos && t == octoling::ModelConfig::eos_token_id) break;
                        }
                    }
                    if (vo.num_draft_accepted < k_draft) {
                        replay_accepted_count[i] = vo.num_draft_accepted;
                    } else if (res->telemetry.dspark_taps_captured && vo.num_draft_accepted > 0) {
                        const auto t_ckv = profile_stages ? std::chrono::steady_clock::now()
                                                          : std::chrono::steady_clock::time_point{};
                        const octoling::GPUAddress dkv_va =
                            dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride;
                        (void)prefill_dspark_ctx_kv(
                            res->va_dspark_taps,
                            static_cast<uint32_t>(step_toks.size()),
                            static_cast<uint32_t>(r0),
                            dkv_va,
                            old_pos[i],
                            vo.num_draft_accepted,
                            (B == 1) ? &rt->target_done_event : nullptr,
                            (B == 1) ? &rt->next_target_ev : nullptr);
                        if (B == 1) ev = rt->next_target_ev;
                        if (profile_stages) {
                            out.prof_dspark_ctx_kv_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_ckv).count();
                        }
                    }
                } else {
                    const float* row = res->logits.data() + r0 * stride;
                    const auto next_tok = octoling::SpeculativeRejectionSampler::argmax_valid(
                        std::span<const float>(row, V));
                    cur_pos[i] += 1u;
                    (void)kv.advance_seq_len(slots[i], 1);
                    out.total_tokens += 1u;
                    generated_per_stream[i] += 1u;
                    cur_toks[i] = next_tok;
                    tap_idx_per_seq[i] = static_cast<uint32_t>(r0);
                    if (i == 0) generated_tokens_stream0.push_back(next_tok);
                }
            }

            if (res->telemetry.dspark_taps_captured) {
                last_tap_va = res->va_dspark_taps;
                last_tap_stride = static_cast<uint32_t>(step_toks.size());
                last_tap_offset = tap_idx_per_seq[0];
                last_ev_val = ev;
                taps_contiguous = true;
                for (uint32_t i = 1; i < B; ++i) {
                    if (tap_idx_per_seq[i] != last_tap_offset + i) {
                        taps_contiguous = false;
                        break;
                    }
                }
            } else {
                last_tap_va = 0;
                taps_contiguous = false;
            }

            bool any_replayed = false;
            for (uint32_t i = 0; i < B; ++i) {
                if (replay_accepted_count[i] == UINT32_MAX) continue;
                const uint32_t acc = replay_accepted_count[i];
                const uint32_t rlen = 1u + acc;
                uint8_t* sp = kv.sconv_state_ptr(slots[i]);
                if (res->telemetry.sconv_trace_captured && sp != nullptr && i < sconv_snapshots.size()) {
                    const auto t_rec = profile_stages ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point{};
                    const bool ok = target_graph.reconstruct_sconv_state(
                        sp, sconv_snapshots[i].data(),
                        static_cast<uint32_t>(step_toks.size()),
                        static_cast<uint32_t>(row_start[i]),
                        rlen);
                    if (profile_stages) {
                        out.prof_sconv_copy_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_rec).count();
                    }
                    if (ok) {
                        if (res->telemetry.dspark_taps_captured && acc > 0) {
                            const auto t_ckv = profile_stages ? std::chrono::steady_clock::now()
                                                              : std::chrono::steady_clock::time_point{};
                            const octoling::GPUAddress dkv_va =
                                dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride;
                            (void)prefill_dspark_ctx_kv(
                                res->va_dspark_taps,
                                static_cast<uint32_t>(step_toks.size()),
                                static_cast<uint32_t>(row_start[i]),
                                dkv_va,
                                old_pos[i],
                                acc,
                                (B == 1) ? &rt->target_done_event : nullptr,
                                (B == 1) ? &rt->next_target_ev : nullptr);
                            if (B == 1 && res->telemetry.dspark_taps_captured) {
                                last_ev_val = rt->next_target_ev;
                            }
                            if (profile_stages) {
                                out.prof_dspark_ctx_kv_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_ckv).count();
                            }
                        }
                        continue;
                    }
                }
                any_replayed = true;
                if (sp != nullptr) {
                    std::memcpy(sp, sconv_snapshots[i].data(), octoling::kSConvBytesPerSeq);
                }
                (void)kv.set_seq_len(slots[i], old_pos[i], 0);
                std::vector<octoling::TokenId> rtoks;
                std::vector<uint32_t> rpos(rlen), rseq(rlen, 0), rlog(rlen);
                rtoks.reserve(rlen);
                rtoks.push_back(old_toks[i]);
                for (uint32_t k = 0; k < acc; ++k) rtoks.push_back(drafts[i].draft_tokens[k]);
                std::iota(rpos.begin(), rpos.end(), old_pos[i]);
                std::iota(rlog.begin(), rlog.end(), 0u);
                std::array<octoling::SequenceSlotState, 1> rseqs = {
                    EvalRuntime::slot_state(kv, slots[i], old_pos[i], rlen)};
                octoling::TargetBatchInput rin;
                rin.token_ids = rtoks;
                rin.token_positions = rpos;
                rin.token_seq_indices = rseq;
                rin.sequences = rseqs;
                rin.logit_token_indices = rlog;
                rin.num_passes = octoling::ModelConfig::default_loop_passes;
                rin.capture_dspark_taps = use_dspark && dspark_ready;
                rin.va_kv_meta = kv.kv_meta_va();
                const uint64_t rev = ++rt->next_target_ev;
                auto rres = target_graph.execute_step(rin, &rt->target_done_event, rev);
                if (!rres.has_value()) {
                    release_all();
                    return std::unexpected(rres.error());
                }
                const double replay_ms = (rres->telemetry.encoder_gpu_ms > 0.0)
                    ? rres->telemetry.encoder_gpu_ms
                    : rres->telemetry.commit_gpu_ms;
                out.prof_replay_gpu_ms += replay_ms;
                ++out.replay_count;
                total_gpu_ms += replay_ms;
                total_dram_bytes += static_cast<double>(rres->telemetry.estimated_dram_bytes);
                (void)kv.set_seq_len(slots[i], old_pos[i] + rlen, 0);

                if (rres->telemetry.dspark_taps_captured) {
                    if (acc > 0) {
                        const auto t_ckv = profile_stages ? std::chrono::steady_clock::now()
                                                          : std::chrono::steady_clock::time_point{};
                        const octoling::GPUAddress dkv_va =
                            dspark_kv_buf.gpu_address() + static_cast<uint64_t>(i) * dspark_kv_slot_stride;
                        (void)prefill_dspark_ctx_kv(
                            rres->va_dspark_taps, rlen, 0u, dkv_va, old_pos[i], acc);
                        if (profile_stages) {
                            out.prof_dspark_ctx_kv_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_ckv).count();
                        }
                    }
                    if (B == 1) {
                        last_tap_va = rres->va_dspark_taps;
                        last_tap_stride = rlen;
                        last_tap_offset = acc;
                        last_ev_val = rev;
                        taps_contiguous = true;
                    }
                }
            }
            if (any_replayed && B > 1) {
                last_tap_va = 0;
                taps_contiguous = false;
            }
        }

        if (use_dspark && dspark_ready) {
            (void)dspark_prefill_ring.wait_all(5000);
        }
        out.prof_wall_decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_loop0).count();
        if (total_gpu_ms > 1e-6) {
            out.agg_tok_s = (static_cast<double>(out.total_tokens) * 1000.0) / total_gpu_ms;
            out.per_stream_tok_s = out.agg_tok_s / static_cast<double>(B);
            out.dram_bw_gbs = (total_dram_bytes / 1e9) / (total_gpu_ms / 1e3);
        }
        if (total_drafted > 0) {
            out.dspark_acc = static_cast<double>(total_accepted_drafts) / static_cast<double>(total_drafted);
        }
        release_all();

#if defined(OCTOLING_HAS_FRONTEND)
        if (!generated_tokens_stream0.empty() && rt->tokenizer.has_value()) {
            out.generated_text = rt->tokenizer->decode(generated_tokens_stream0, /*skip_special=*/false);
        }
#endif
        return out;
    }

    octoling::Result<EvalPrefillIterResult> run_prefill_once(
        octoling::KVCacheManager& kv,
        uint32_t S,
        uint32_t C,
        bool prefer_arena3,
        octoling::TargetStageProfile* stage_prof)
    {
        auto slot = kv.acquire_sequence(1);
        if (!slot.has_value()) return std::unexpected(slot.error());
        if (auto cap = kv.ensure_capacity_for_tokens(*slot, S); !cap) {
            (void)kv.release_sequence(*slot);
            return std::unexpected(cap.error());
        }

        EvalPrefillIterResult out;
        double total_ms = 0.0;
        const size_t V = octoling::ModelConfig::real_vocab_end;

        for (uint32_t offset = 0; offset < S; offset += C) {
            const uint32_t len = std::min(C, S - offset);
            std::vector<octoling::TokenId> toks(len, 42);
            std::vector<uint32_t> pos(len), seq_idx(len, 0);
            std::iota(pos.begin(), pos.end(), offset);
            std::array<uint32_t, 1> log_idx = {len - 1};
            std::array<octoling::SequenceSlotState, 1> seqs = {
                EvalRuntime::slot_state(kv, *slot, offset, len)};
            octoling::TargetBatchInput in;
            in.token_ids = toks;
            in.token_positions = pos;
            in.token_seq_indices = seq_idx;
            in.sequences = seqs;
            if (offset + len == S) in.logit_token_indices = log_idx;
            in.num_passes = octoling::ModelConfig::default_loop_passes;
            in.va_kv_meta = kv.kv_meta_va();
            in.prefer_arena3_int8_mirror = prefer_arena3;
            in.stage_profile = stage_prof;
            auto res = target_graph.execute_step(in);
            if (!res.has_value()) {
                (void)kv.release_sequence(*slot);
                return std::unexpected(res.error());
            }
            total_ms += (res->telemetry.encoder_gpu_ms > 0.0)
                ? res->telemetry.encoder_gpu_ms
                : res->telemetry.commit_gpu_ms;
            if (offset + len == S && res->logit_rows > 0 && res->logits.size() >= res->logit_vocab_stride) {
                const float* row = res->logits.data();
                for (size_t j = 0; j < V; ++j) {
                    if (!std::isfinite(row[j])) out.has_nan = true;
                }
                for (size_t j = V; j < res->logit_vocab_stride; ++j) {
                    if (!(std::isinf(row[j]) && row[j] < 0.0f)) out.vocab_pad_safe = false;
                }
            }
            (void)kv.advance_seq_len(*slot, len);
        }
        (void)kv.release_sequence(*slot);

        const double ffn_dense_flops = 2.0 * 5.35e9 * static_cast<double>(S);
        const double flops_per_attn_pair = 4.0 * static_cast<double>(octoling::ModelConfig::q_dim);
        const double global_pairs = 0.5 * static_cast<double>(S) * static_cast<double>(S);
        const double w_eff = std::min<double>(S, octoling::ModelConfig::swa_window);
        const double swa_pairs = static_cast<double>(S) * w_eff - 0.5 * w_eff * w_eff;
        const double total_flops =
            ffn_dense_flops +
            static_cast<double>(octoling::ModelConfig::n_global_visits) * global_pairs * flops_per_attn_pair +
            static_cast<double>(octoling::ModelConfig::n_swa_visits) * swa_pairs * flops_per_attn_pair;

        const double prefill_s = std::max(total_ms * 1e-3, 1e-6);
        out.total_ms = total_ms;
        out.tok_per_sec = static_cast<double>(S) / prefill_s;
        out.tflops = (total_flops / 1e12) / prefill_s;
        return out;
    }
};

EvalArena3ParityResult compute_arena3_parity_metrics(
    std::span<const float> ref_v47,
    std::span<const float> a3_v47,
    std::span<const float> ref_logits,
    std::span<const float> a3_logits,
    uint32_t T,
    bool pad_safe)
{
    EvalArena3ParityResult out;
    out.valid = true;
    out.prompt_len = T;
    out.vocab_pad_safe = pad_safe;
    const size_t V = octoling::ModelConfig::real_vocab_end;

    // Cosine on visit_47_hidden
    {
        double dot = 0.0, nr = 0.0, nc = 0.0;
        const size_t n = std::min(ref_v47.size(), a3_v47.size());
        for (size_t i = 0; i < n; ++i) {
            const double rv = ref_v47[i];
            const double cv = a3_v47[i];
            dot += rv * cv;
            nr += rv * rv;
            nc += cv * cv;
        }
        out.v47_cos = dot / (std::sqrt(nr) * std::sqrt(nc) + 1e-30);
    }

    // Logits cosine, nan_inf, greedy, FP64 KL
    double dot_l = 0.0, nr_l = 0.0, nc_l = 0.0;
    uint32_t greedy_hits = 0;
    std::vector<double> kls(T, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        const float* rr = ref_logits.data() + size_t(t) * V;
        const float* cr = a3_logits.data() + size_t(t) * V;
        double rmax = -std::numeric_limits<double>::infinity();
        double cmax = -std::numeric_limits<double>::infinity();
        uint32_t rarg = 0, carg = 0;
        for (size_t j = 0; j < V; ++j) {
            const double rv = rr[j];
            const double cv = cr[j];
            if (!std::isfinite(cv)) ++out.nan_inf;
            dot_l += rv * cv;
            nr_l += rv * rv;
            nc_l += cv * cv;
            if (rv > rmax) { rmax = rv; rarg = static_cast<uint32_t>(j); }
            if (cv > cmax) { cmax = cv; carg = static_cast<uint32_t>(j); }
        }
        if (rarg == carg) ++greedy_hits;
        if (t + 1 == T) {
            out.argmax_ref = rarg;
            out.argmax_a3 = carg;
        }
        double rsum = 0.0, csum = 0.0;
        for (size_t j = 0; j < V; ++j) {
            rsum += std::exp(static_cast<double>(rr[j]) - rmax);
            csum += std::exp(static_cast<double>(cr[j]) - cmax);
        }
        const double inv_r = 1.0 / rsum;
        const double inv_c = 1.0 / csum;
        double kl = 0.0;
        for (size_t j = 0; j < V; ++j) {
            const double p = std::exp(static_cast<double>(rr[j]) - rmax) * inv_r;
            const double q = std::exp(static_cast<double>(cr[j]) - cmax) * inv_c;
            kl += p * (std::log(p + 1e-30) - std::log(q + 1e-30));
        }
        kls[t] = kl;
    }
    out.logits_cos = dot_l / (std::sqrt(nr_l) * std::sqrt(nc_l) + 1e-30);
    out.greedy = static_cast<double>(greedy_hits) / static_cast<double>(std::max<uint32_t>(1u, T));
    double kl_sum = 0.0;
    for (double v : kls) kl_sum += v;
    out.kl_mean = kl_sum / static_cast<double>(std::max<uint32_t>(1u, T));
    out.kl_last = kls.empty() ? 0.0 : kls.back();
    std::vector<double> sk = kls;
    std::sort(sk.begin(), sk.end());
    out.kl_med = (sk.size() % 2 == 1)
        ? sk[sk.size() / 2]
        : 0.5 * (sk[sk.size() / 2 - 1] + sk[sk.size() / 2]);
    return out;
}

void write_stage_profile_object(std::ostringstream& js, const EvalStageProfileEntry& e) {
    const auto& prof = e.prof;
    const double n = static_cast<double>(std::max<uint32_t>(1u, prof.steps_accumulated));
    js << "    \"" << e.name << "\": {\n"
       << "      \"steps_accumulated\": " << prof.steps_accumulated << ",\n"
       << "      \"dispatches_per_step\": " << json_num(static_cast<double>(prof.dispatches) / n, 1) << ",\n"
       << "      \"barriers_per_step\": " << json_num(static_cast<double>(prof.barriers) / n, 1) << ",\n"
       << "      \"avg_stage_sum_ms\": " << json_num(prof.total_stage_sum_ms / n, 3) << ",\n"
       << "      \"avg_encoder_gpu_ms\": " << json_num(prof.encoder_gpu_ms / n, 3) << ",\n"
       << "      \"avg_commit_gpu_ms\": " << json_num(prof.commit_gpu_ms / n, 3) << ",\n"
       << "      \"avg_cpu_stage_meta_ms\": " << json_num(prof.cpu_stage_meta_ms / n, 3) << ",\n"
       << "      \"avg_cpu_encode_ms\": " << json_num(prof.cpu_encode_ms / n, 3) << ",\n"
       << "      \"avg_cpu_submit_wait_ms\": " << json_num(prof.cpu_submit_wait_ms / n, 3) << ",\n"
       << "      \"avg_cpu_logits_copy_ms\": " << json_num(prof.cpu_logits_copy_ms / n, 3) << ",\n"
       << "      \"avg_wall_step_ms\": " << json_num(prof.wall_step_ms / n, 3) << ",\n";
    if (e.has_dspark_prof) {
        const auto& dp = e.dspark_prof;
        js << "      \"dspark_profile\": {\n"
           << "        \"draft_calls\": " << dp.prof_draft_calls << ",\n"
           << "        \"verify_steps\": " << dp.steps << ",\n"
           << "        \"replay_count\": " << dp.replay_count << ",\n"
           << "        \"acceptance\": " << json_num(dp.dspark_acc, 4) << ",\n"
           << "        \"total_draft_gpu_ms\": " << json_num(dp.prof_draft_gpu_ms, 2) << ",\n"
           << "        \"total_verify_gpu_ms\": " << json_num(dp.prof_verify_gpu_ms, 2) << ",\n"
           << "        \"total_replay_gpu_ms\": " << json_num(dp.prof_replay_gpu_ms, 2) << ",\n"
           << "        \"total_dspark_ctx_kv_ms\": " << json_num(dp.prof_dspark_ctx_kv_ms, 2) << ",\n"
           << "        \"total_sconv_copy_ms\": " << json_num(dp.prof_sconv_copy_ms, 2) << ",\n"
           << "        \"total_wall_decode_ms\": " << json_num(dp.prof_wall_decode_ms, 2) << "\n"
           << "      },\n";
    }
    js << "      \"stages_ms_per_step\": {\n";
    bool first_st = true;
    for (size_t i = 0; i < static_cast<size_t>(octoling::ProfileStage::Count); ++i) {
        if (prof.stage_dispatches[i] == 0) continue;
        if (!first_st) js << ",\n";
        first_st = false;
        const char* sname = octoling::profile_stage_name(static_cast<octoling::ProfileStage>(i));
        js << "        \"" << sname << "\": " << json_num(prof.stage_gpu_ms[i] / n, 3);
    }
    js << "\n      }\n    }";
}

#endif // OCTOLING_HAS_ENGINE && OCTOLING_HAS_INK5 && OCTOLING_HAS_KV_RADIX

int run_eval_suite(const BenchOptions& opts) {
    EvalFilter filter;
    if (!parse_eval_filter(opts.filter, filter)) {
        return 1;
    }
#if !(defined(OCTOLING_HAS_ENGINE) && defined(OCTOLING_HAS_INK5) && defined(OCTOLING_HAS_KV_RADIX))
    std::cerr << "[eval-suite] Live engine/ink5/kv_radix modules are required\n";
    return 1;
#else
    const auto t_suite0 = std::chrono::steady_clock::now();
    const uint32_t C = octoling::ThermalCruise::clamp_to_valid_chunk(opts.chunk_size);
    const uint32_t S_prefill = 4096u;

    auto layout_res = octoling::ScratchpadLayout::compute(C, 64, octoling::ModelConfig::default_loop_passes);
    if (!layout_res.has_value()) {
        std::cerr << "[eval-suite] Scratchpad budget exceeded: " << layout_res.error().message << "\n";
        return 1;
    }
    const double peak_scratch_mib = static_cast<double>(layout_res->total_bytes) / (1024.0 * 1024.0);
    const bool scratch_ok = (peak_scratch_mib <= 350.0);

    // Canonical verification prompts (identical to scripts/eval_exp.sh)
    const std::vector<octoling::TokenId> kPromptM8 = {12, 34, 56, 78, 90, 123, 456, 789};
    const std::vector<octoling::TokenId> kPromptMath = {
        200002,200004,34182,279,154554,150628,25,220,15,200010,200000,200004,
        1775,149884,220,68107,196987,220,68169,30,164896,149899,150239,149876,
        150107,13,200010,200001,200004
    };
    const std::vector<octoling::TokenId> kPromptFib = {
        200002,200004,34182,279,154554,150628,25,220,15,200010,200000,200004,
        3711,149878,149911,4123,152743,150131,149882,155262,149876,171628,
        181713,150107,13,200010,200001,200004
    };
    std::vector<octoling::TokenId> kPromptP128;
    kPromptP128.reserve(128);
    kPromptP128.insert(kPromptP128.end(), kPromptMath.begin(), kPromptMath.end());
    kPromptP128.insert(kPromptP128.end(), kPromptFib.begin(), kPromptFib.end());
    kPromptP128.insert(kPromptP128.end(), kPromptMath.begin(), kPromptMath.end());
    kPromptP128.insert(kPromptP128.end(), kPromptFib.begin(), kPromptFib.end());
    const std::array<octoling::TokenId, 14> kP128Tail = {
        200002,200004,34182,279,154554,150628,25,220,15,200010,200000,200004,1775,149884
    };
    kPromptP128.insert(kPromptP128.end(), kP128Tail.begin(), kP128Tail.end());

    auto rt_res = EvalRuntime::create(opts, filter);
    if (!rt_res.has_value()) {
        std::cerr << "[eval-suite] Runtime init failed: " << rt_res.error().message << "\n";
        return 1;
    }
    auto& rt = **rt_res;
    std::cerr << std::fixed << std::setprecision(2)
              << "[eval-suite] Initialized " << rt.device.info().name
              << " | PSOs=" << rt.registry.compiled_count() << "/" << static_cast<size_t>(octoling::KernelId::Count)
              << " | maxTGEM=" << rt.max_tgem_bytes << " B"
              << " | compile=" << rt.compile_time_sec << "s\n";

    octoling::Ink5LoadOptions load_opts{};
    if (opts.no_mlock) load_opts.mlock_arena0 = false;
    if (opts.no_crc) load_opts.verify_crc = false;

    std::vector<std::pair<std::string, double>> load_times;
    std::vector<std::pair<std::string, EvalReplayResult>> replay_results;
    std::vector<std::pair<std::string, EvalGoldenResult>> golden_results;
    std::vector<std::pair<std::string, EvalDecodeIterResult>> dspark_checks;
    std::vector<EvalWorkloadSummary> workloads;
    std::vector<EvalStageProfileEntry> stage_profiles;
    EvalArena3ParityResult arena3_parity;

    // Helper: run decode workload (1 warmup + 3 timed iters) + optional stage profile
    auto run_decode_workload = [&](
        EvalCheckpointSession& sess,
        const std::string& wname,
        const std::string& kind,
        uint32_t B,
        uint32_t tokens,
        bool use_dspark,
        std::span<const octoling::TokenId> prompt,
        bool do_prof,
        uint32_t prof_tokens) -> bool
    {
        // Warmup iteration
        auto w = sess.run_decode_once(*rt.kv_t1, B, tokens, use_dspark, prompt, nullptr);
        if (!w.has_value()) {
            std::cerr << "[eval-suite] " << wname << " warmup failed: " << w.error().message << "\n";
            return false;
        }
        EvalWorkloadSummary sum;
        sum.name = wname;
        sum.kind = kind;
        std::vector<double> aux1_vals, aux2_vals;
        for (int it = 0; it < 3; ++it) {
            auto r = sess.run_decode_once(*rt.kv_t1, B, tokens, use_dspark, prompt, nullptr);
            if (!r.has_value()) {
                std::cerr << "[eval-suite] " << wname << " iter " << it << " failed: " << r.error().message << "\n";
                return false;
            }
            sum.iters.push_back(r->agg_tok_s);
            if (kind == "b1") aux1_vals.push_back(r->dram_bw_gbs);
            else if (kind == "b16") aux1_vals.push_back(r->per_stream_tok_s);
            else if (kind == "dspark") {
                aux1_vals.push_back(r->dspark_acc);
                aux2_vals.push_back(static_cast<double>(r->steps));
            }
            sum.replays_total += r->replay_count;
            if (r->has_nan) sum.has_nan = true;
            if (it == 0 && !r->generated_text.empty()) sum.generated_text = r->generated_text;
        }
        compute_3iter_stats(sum.iters, sum.median, sum.min_val, sum.max_val);
        double tmp_mn = 0.0, tmp_mx = 0.0;
        if (!aux1_vals.empty()) compute_3iter_stats(aux1_vals, sum.aux1, tmp_mn, tmp_mx);
        if (!aux2_vals.empty()) compute_3iter_stats(aux2_vals, sum.aux2, tmp_mn, tmp_mx);
        std::cerr << "[eval-suite] " << wname << ": median=" << sum.median
                  << " tok/s [" << sum.min_val << ", " << sum.max_val << "]"
                  << (use_dspark ? (" acc=" + json_num(100.0 * sum.aux1, 1) + "% replays=" + std::to_string(sum.replays_total)) : "")
                  << "\n";
        workloads.push_back(std::move(sum));

        if (do_prof) {
            EvalStageProfileEntry pe;
            pe.name = wname;
            auto pr = sess.run_decode_once(*rt.kv_t1, B, prof_tokens, use_dspark, prompt, &pe.prof);
            if (!pr.has_value()) {
                std::cerr << "[eval-suite] prof " << wname << " failed: " << pr.error().message << "\n";
                return false;
            }
            if (use_dspark) {
                pe.has_dspark_prof = true;
                pe.dspark_prof = std::move(*pr);
            }
            stage_profiles.push_back(std::move(pe));
        }
        return true;
    };

    // Helper: run prefill workload (1-chunk warmup + 3 timed iters with brief thermal breath) + optional stage profile
    auto run_prefill_workload = [&](
        EvalCheckpointSession& sess,
        const std::string& wname,
        bool prefer_arena3,
        bool do_prof) -> bool
    {
        // Warmup with 1 chunk (S = C) to warm all prefill PSOs/weights without pre-throttling SoC
        auto w = sess.run_prefill_once(*rt.kv_t1, C, C, prefer_arena3, nullptr);
        if (!w.has_value()) {
            std::cerr << "[eval-suite] " << wname << " warmup failed: " << w.error().message << "\n";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(750));
        EvalWorkloadSummary sum;
        sum.name = wname;
        sum.kind = "prefill";
        sum.peak_scratchpad_mib = peak_scratch_mib;
        std::vector<double> ms_vals, tflops_vals;
        for (int it = 0; it < 3; ++it) {
            if (it > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(750));
            }
            auto r = sess.run_prefill_once(*rt.kv_t1, S_prefill, C, prefer_arena3, nullptr);
            if (!r.has_value()) {
                std::cerr << "[eval-suite] " << wname << " iter " << it << " failed: " << r.error().message << "\n";
                return false;
            }
            sum.iters.push_back(r->tok_per_sec);
            ms_vals.push_back(r->total_ms);
            tflops_vals.push_back(r->tflops);
            if (r->has_nan) sum.has_nan = true;
            if (!r->vocab_pad_safe) sum.vocab_pad_safe = false;
        }
        compute_3iter_stats(sum.iters, sum.median, sum.min_val, sum.max_val);
        double tmp_mn = 0.0, tmp_mx = 0.0;
        compute_3iter_stats(ms_vals, sum.aux1, tmp_mn, tmp_mx);
        compute_3iter_stats(tflops_vals, sum.aux2, tmp_mn, tmp_mx);
        std::cerr << "[eval-suite] " << wname << ": median=" << sum.median
                  << " tok/s [" << sum.min_val << ", " << sum.max_val << "] ("
                  << sum.aux2 << " TFLOPS, " << peak_scratch_mib << " MiB)\n";
        workloads.push_back(std::move(sum));

        if (do_prof) {
            std::this_thread::sleep_for(std::chrono::milliseconds(750));
            EvalStageProfileEntry pe;
            pe.name = wname;
            auto pr = sess.run_prefill_once(*rt.kv_t1, S_prefill, C, prefer_arena3, &pe.prof);
            if (!pr.has_value()) {
                std::cerr << "[eval-suite] prof " << wname << " failed: " << pr.error().message << "\n";
                return false;
            }
            stage_profiles.push_back(std::move(pe));
        }
        return true;
    };

    // =========================================================================
    // Checkpoint 1: exact (weights/inkling2_exact.ink5)
    // =========================================================================
    if (filter.need_exact()) {
        auto sess_res = EvalCheckpointSession::open(rt, opts.model_exact, load_opts);
        if (!sess_res.has_value()) {
            std::cerr << "[eval-suite] Failed opening exact model: " << sess_res.error().message << "\n";
            return 1;
        }
        auto& sess = **sess_res;
        load_times.emplace_back("exact", sess.load_time_sec);
        std::cerr << "[eval-suite] [exact] loaded in " << sess.load_time_sec << "s\n";

        const bool need_phase_a = !opts.quick || filter.b1_exact || filter.b16_exact || filter.dspark_exact;
        const bool need_phase_b = !opts.quick || filter.prefill_exact;
        bool did_quick_replay = false;

        if (need_phase_a) {
            if (auto st = sess.enter_phase(256u, 128u, filter.dspark_exact, false); !st) {
                std::cerr << "[eval-suite] [exact] Phase A init failed: " << st.error().message << "\n";
                return 1;
            }
            if (!opts.quick && rt.kv_bf16) {
                const auto gd_dir = opts.golden_dir.empty()
                    ? std::filesystem::path{}
                    : (opts.golden_dir / "gd_exact");
                auto gd = sess.run_golden_dump(*rt.kv_bf16, kPromptMath, false, gd_dir);
                if (!gd.has_value()) {
                    std::cerr << "[eval-suite] [exact] golden-dump failed: " << gd.error().message << "\n";
                    return 1;
                }
                golden_results.emplace_back("exact_m29", std::move(*gd));
            } else if (opts.quick && !need_phase_b) {
                auto rep = sess.run_replay(*rt.kv_t1, kPromptMath, 2u, false);
                if (!rep.has_value()) {
                    std::cerr << "[eval-suite] [exact] quick replay failed: " << rep.error().message << "\n";
                    return 1;
                }
                replay_results.emplace_back("exact_m29", std::move(*rep));
                did_quick_replay = true;
            }
            if (filter.dspark_exact) {
                auto dm = sess.run_decode_once(*rt.kv_t1, 1u, 16u, true, kPromptMath, nullptr);
                if (!dm.has_value()) {
                    std::cerr << "[eval-suite] [exact] dspark math failed: " << dm.error().message << "\n";
                    return 1;
                }
                dspark_checks.emplace_back("math_exact", std::move(*dm));
                if (!run_decode_workload(sess, "dspark_exact", "dspark", 1u, 40u, true, kPromptFib, false, 40u)) {
                    return 1;
                }
            }
            if (filter.b1_exact) {
                const std::array<octoling::TokenId, 1> m1_tok = {kPromptMath[0]};
                auto r1 = sess.run_replay(*rt.kv_t1, m1_tok, 2u, false);
                if (!r1.has_value()) {
                    std::cerr << "[eval-suite] [exact] M=1 replay failed: " << r1.error().message << "\n";
                    return 1;
                }
                replay_results.emplace_back("exact_m1", std::move(*r1));
                auto dm1 = sess.run_decode_once(*rt.kv_t1, 1u, 16u, false, kPromptMath, nullptr);
                if (!dm1.has_value()) {
                    std::cerr << "[eval-suite] [exact] b1 math failed: " << dm1.error().message << "\n";
                    return 1;
                }
                dspark_checks.emplace_back("math_b1_exact", std::move(*dm1));
                if (!run_decode_workload(sess, "b1_exact", "b1", 1u, 32u, false, {}, !opts.quick, 16u)) {
                    return 1;
                }
            }
            if (filter.b16_exact) {
                if (!run_decode_workload(sess, "b16_exact", "b16", 16u, 8u, false, {}, !opts.quick, 4u)) {
                    return 1;
                }
            }
        }

        if (need_phase_b) {
            if (auto st = sess.enter_phase(C, 1u, false, false); !st) {
                std::cerr << "[eval-suite] [exact] Phase B init failed: " << st.error().message << "\n";
                return 1;
            }
            if (!opts.quick) {
                auto r8 = sess.run_replay(*rt.kv_t1, kPromptM8, 5u, false);
                if (!r8.has_value()) return 1;
                replay_results.emplace_back("exact_m8", std::move(*r8));
                auto r29 = sess.run_replay(*rt.kv_t1, kPromptMath, 5u, false);
                if (!r29.has_value()) return 1;
                replay_results.emplace_back("exact_m29", std::move(*r29));
            } else if (!did_quick_replay) {
                auto r29 = sess.run_replay(*rt.kv_t1, kPromptMath, 2u, false);
                if (!r29.has_value()) return 1;
                replay_results.emplace_back("exact_m29", std::move(*r29));
            }
            if (filter.prefill_exact) {
                if (!run_prefill_workload(sess, "prefill_exact", false, !opts.quick)) {
                    return 1;
                }
            }
        }
    } // Exact checkpoint completely unmapped & freed here!

    // =========================================================================
    // Checkpoint 2: turbo-safe (weights/inkling2_turbo_safe.ink5)
    // =========================================================================
    if (filter.need_turbo(opts.quick)) {
        auto sess_res = EvalCheckpointSession::open(rt, opts.model_turbo, load_opts);
        if (!sess_res.has_value()) {
            std::cerr << "[eval-suite] Failed opening turbo model: " << sess_res.error().message << "\n";
            return 1;
        }
        auto& sess = **sess_res;
        load_times.emplace_back("turbo", sess.load_time_sec);
        std::cerr << "[eval-suite] [turbo] loaded in " << sess.load_time_sec << "s\n";

        const bool need_phase_a = !opts.quick || filter.b1_turbo || filter.b16_turbo || filter.dspark_turbo;
        const bool need_phase_b = !opts.quick || filter.prefill_turbo;
        bool did_quick_replay = false;

        if (need_phase_a) {
            if (auto st = sess.enter_phase(256u, 128u, filter.dspark_turbo, false); !st) {
                std::cerr << "[eval-suite] [turbo] Phase A init failed: " << st.error().message << "\n";
                return 1;
            }
            if (!opts.quick && rt.kv_bf16) {
                const auto gd_dir = opts.golden_dir.empty()
                    ? std::filesystem::path{}
                    : (opts.golden_dir / "gd_turbo");
                auto gd = sess.run_golden_dump(*rt.kv_bf16, kPromptMath, false, gd_dir);
                if (!gd.has_value()) {
                    std::cerr << "[eval-suite] [turbo] golden-dump failed: " << gd.error().message << "\n";
                    return 1;
                }
                golden_results.emplace_back("turbo_m29", std::move(*gd));
            } else if (opts.quick && !need_phase_b) {
                auto rep = sess.run_replay(*rt.kv_t1, kPromptMath, 2u, false);
                if (!rep.has_value()) return 1;
                replay_results.emplace_back("turbo_m29", std::move(*rep));
                did_quick_replay = true;
            }
            if (filter.dspark_turbo) {
                auto dm = sess.run_decode_once(*rt.kv_t1, 1u, 16u, true, kPromptMath, nullptr);
                if (!dm.has_value()) {
                    std::cerr << "[eval-suite] [turbo] dspark math failed: " << dm.error().message << "\n";
                    return 1;
                }
                dspark_checks.emplace_back("math_turbo", std::move(*dm));
                if (!run_decode_workload(sess, "dspark_turbo", "dspark", 1u, 40u, true, kPromptFib, !opts.quick, 40u)) {
                    return 1;
                }
            }
            if (filter.b1_turbo) {
                auto dm1 = sess.run_decode_once(*rt.kv_t1, 1u, 16u, false, kPromptMath, nullptr);
                if (!dm1.has_value()) {
                    std::cerr << "[eval-suite] [turbo] b1 math failed: " << dm1.error().message << "\n";
                    return 1;
                }
                dspark_checks.emplace_back("math_b1_turbo", std::move(*dm1));
                if (!run_decode_workload(sess, "b1_turbo", "b1", 1u, 32u, false, {}, !opts.quick, 16u)) {
                    return 1;
                }
            }
            if (filter.b16_turbo) {
                if (!run_decode_workload(sess, "b16_turbo", "b16", 16u, 8u, false, {}, !opts.quick, 4u)) {
                    return 1;
                }
            }
        }

        if (need_phase_b) {
            if (auto st = sess.enter_phase(C, 1u, false, false); !st) {
                std::cerr << "[eval-suite] [turbo] Phase B init failed: " << st.error().message << "\n";
                return 1;
            }
            if (!opts.quick) {
                auto r29 = sess.run_replay(*rt.kv_t1, kPromptMath, 5u, false);
                if (!r29.has_value()) return 1;
                replay_results.emplace_back("turbo_m29", std::move(*r29));
                if (filter.need_arena3() && std::filesystem::exists(opts.model_arena3)) {
                    auto r128 = sess.run_replay(*rt.kv_t1, kPromptP128, 2u, false);
                    if (!r128.has_value()) return 1;
                    replay_results.emplace_back("turbo_m128_off", std::move(*r128));
                }
            } else if (!did_quick_replay) {
                auto r29 = sess.run_replay(*rt.kv_t1, kPromptMath, 2u, false);
                if (!r29.has_value()) return 1;
                replay_results.emplace_back("turbo_m29", std::move(*r29));
            }
            if (filter.prefill_turbo) {
                if (!run_prefill_workload(sess, "prefill_turbo", false, !opts.quick)) {
                    return 1;
                }
            }
        }
    } // Turbo checkpoint completely unmapped & freed here!

    // =========================================================================
    // Checkpoint 3: turbo_arena3 (weights/inkling2_turbo_arena3.ink5)
    // =========================================================================
    if (filter.need_arena3() && std::filesystem::exists(opts.model_arena3)) {
        auto sess_res = EvalCheckpointSession::open(rt, opts.model_arena3, load_opts);
        if (!sess_res.has_value()) {
            std::cerr << "[eval-suite] Failed opening arena3 model: " << sess_res.error().message << "\n";
            return 1;
        }
        auto& sess = **sess_res;
        load_times.emplace_back("arena3", sess.load_time_sec);
        std::cerr << "[eval-suite] [arena3] loaded in " << sess.load_time_sec << "s\n";

        if (!opts.quick && rt.kv_bf16) {
            if (auto st = sess.enter_phase(256u, 128u, false, true); !st) {
                std::cerr << "[eval-suite] [arena3] Phase A init failed: " << st.error().message << "\n";
                return 1;
            }
            std::vector<float> ref_v47, ref_log, a3_v47, a3_log;
            auto g_off = sess.run_golden_dump(*rt.kv_bf16, kPromptP128, false, {}, &ref_v47, &ref_log);
            if (!g_off.has_value()) return 1;
            auto g_on = sess.run_golden_dump(*rt.kv_bf16, kPromptP128, true, {}, &a3_v47, &a3_log);
            if (!g_on.has_value()) return 1;
            arena3_parity = compute_arena3_parity_metrics(
                ref_v47, a3_v47, ref_log, a3_log, 128u,
                g_off->vocab_pad_safe && g_on->vocab_pad_safe);
            std::cerr << "[eval-suite] [arena3] M=128 parity: v47_cos=" << json_num(arena3_parity.v47_cos, 6)
                      << " kl_last=" << json_num(arena3_parity.kl_last, 2, true)
                      << " greedy=" << json_num(arena3_parity.greedy, 4) << "\n";
        }

        if (auto st = sess.enter_phase(C, 1u, false, true); !st) {
            std::cerr << "[eval-suite] [arena3] Phase B init failed: " << st.error().message << "\n";
            return 1;
        }
        if (!opts.quick) {
            auto r_off = sess.run_replay(*rt.kv_t1, kPromptP128, 2u, false);
            if (!r_off.has_value()) return 1;
            replay_results.emplace_back("arena3_m128_off", std::move(*r_off));
            auto r_on = sess.run_replay(*rt.kv_t1, kPromptP128, 5u, true);
            if (!r_on.has_value()) return 1;
            replay_results.emplace_back("arena3_m128_on", std::move(*r_on));
        } else {
            auto r_on = sess.run_replay(*rt.kv_t1, kPromptP128, 2u, true);
            if (!r_on.has_value()) return 1;
            replay_results.emplace_back("arena3_m128_on", std::move(*r_on));
        }
        if (!run_prefill_workload(sess, "prefill_turbo_arena3", true, !opts.quick)) {
            return 1;
        }
    }

    const double wall_time_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_suite0).count();

    auto msl_str = [](octoling::LanguageVersion v) -> const char* {
        return (v == octoling::LanguageVersion::MSL_4_1) ? "4.1" : "4.0";
    };

    std::ostringstream js;
    js << "{\n"
       << "  \"mode\": \"eval-suite\",\n"
       << "  \"quick\": " << (opts.quick ? "true" : "false") << ",\n"
       << "  \"filter\": \"" << escape_json_string(opts.filter) << "\",\n"
       << "  \"chunk_size\": " << C << ",\n"
       << "  \"wall_time_sec\": " << json_num(wall_time_sec, 2) << ",\n"
       << "  \"compile_time_sec\": " << json_num(rt.compile_time_sec, 3) << ",\n"
       << "  \"device_name\": \"" << escape_json_string(rt.device.info().name) << "\",\n"
       << "  \"pipelines\": {\n"
       << "    \"compiled_count\": " << rt.registry.compiled_count() << ",\n"
       << "    \"expected_count\": " << static_cast<size_t>(octoling::KernelId::Count) << ",\n"
       << "    \"max_tgem_bytes\": " << rt.max_tgem_bytes << ",\n"
       << "    \"safe_msl_version\": \"" << msl_str(rt.registry.safe_msl_version()) << "\",\n"
       << "    \"gemm_msl_version\": \"" << msl_str(rt.registry.gemm_msl_version()) << "\"\n"
       << "  },\n"
       << "  \"scratchpad\": {\n"
       << "    \"chunk_size\": " << C << ",\n"
       << "    \"peak_scratchpad_mib\": " << json_num(peak_scratch_mib, 2) << ",\n"
       << "    \"under_350_mib\": " << (scratch_ok ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"load_times_sec\": {\n";
    for (size_t i = 0; i < load_times.size(); ++i) {
        if (i > 0) js << ",\n";
        js << "    \"" << load_times[i].first << "\": " << json_num(load_times[i].second, 3);
    }
    js << "\n  },\n"
       << "  \"replays\": {\n";
    for (size_t i = 0; i < replay_results.size(); ++i) {
        if (i > 0) js << ",\n";
        const auto& [k, r] = replay_results[i];
        js << "    \"" << k << "\": {\n"
           << "      \"replays\": " << r.replays << ",\n"
           << "      \"prompt_len\": " << r.prompt_len << ",\n"
           << "      \"max_logits_ulp\": " << r.max_logits_ulp << ",\n"
           << "      \"logits_fnv1a_64\": \"" << r.logits_fnv1a_64 << "\",\n"
           << "      \"has_nan\": " << (r.has_nan ? "true" : "false") << ",\n"
           << "      \"vocab_pad_safe\": " << (r.vocab_pad_safe ? "true" : "false") << ",\n"
           << "      \"last_pos_argmax\": " << r.last_pos_argmax << ",\n"
           << "      \"passed\": " << (r.passed ? "true" : "false") << "\n"
           << "    }";
    }
    js << "\n  },\n"
       << "  \"golden_dumps\": {\n";
    for (size_t i = 0; i < golden_results.size(); ++i) {
        if (i > 0) js << ",\n";
        const auto& [k, g] = golden_results[i];
        js << "    \"" << k << "\": {\n"
           << "      \"prompt_len\": " << g.prompt_len << ",\n"
           << "      \"last_pos_argmax\": " << g.last_pos_argmax << ",\n"
           << "      \"has_nan\": " << (g.has_nan ? "true" : "false") << ",\n"
           << "      \"vocab_pad_safe\": " << (g.vocab_pad_safe ? "true" : "false") << ",\n"
           << "      \"safetensors_path\": \"" << escape_json_string(g.safetensors_path) << "\"\n"
           << "    }";
    }
    js << "\n  },\n";
    if (arena3_parity.valid) {
        js << "  \"arena3_parity\": {\n"
           << "    \"prompt_len\": " << arena3_parity.prompt_len << ",\n"
           << "    \"nan_inf\": " << arena3_parity.nan_inf << ",\n"
           << "    \"vocab_pad_safe\": " << (arena3_parity.vocab_pad_safe ? "true" : "false") << ",\n"
           << "    \"v47_cos\": " << json_num(arena3_parity.v47_cos, 6) << ",\n"
           << "    \"logits_cos\": " << json_num(arena3_parity.logits_cos, 6) << ",\n"
           << "    \"greedy\": " << json_num(arena3_parity.greedy, 4) << ",\n"
           << "    \"kl_mean\": " << json_num(arena3_parity.kl_mean, 6, true) << ",\n"
           << "    \"kl_med\": " << json_num(arena3_parity.kl_med, 6, true) << ",\n"
           << "    \"kl_last\": " << json_num(arena3_parity.kl_last, 6, true) << ",\n"
           << "    \"argmax_ref\": " << arena3_parity.argmax_ref << ",\n"
           << "    \"argmax_a3\": " << arena3_parity.argmax_a3 << "\n"
           << "  },\n";
    }
    js << "  \"dspark_checks\": {\n";
    for (size_t i = 0; i < dspark_checks.size(); ++i) {
        if (i > 0) js << ",\n";
        const auto& [k, d] = dspark_checks[i];
        js << "    \"" << k << "\": {\n"
           << "      \"tokens\": " << d.total_tokens << ",\n"
           << "      \"steps\": " << d.steps << ",\n"
           << "      \"replays\": " << d.replay_count << ",\n"
           << "      \"acceptance\": " << json_num(d.dspark_acc, 4) << ",\n"
           << "      \"has_nan\": " << (d.has_nan ? "true" : "false") << ",\n"
           << "      \"generated_text\": \"" << escape_json_string(d.generated_text) << "\"\n"
           << "    }";
    }
    js << "\n  },\n"
       << "  \"workloads\": {\n";
    for (size_t i = 0; i < workloads.size(); ++i) {
        if (i > 0) js << ",\n";
        const auto& w = workloads[i];
        js << "    \"" << w.name << "\": {\n"
           << "      \"kind\": \"" << w.kind << "\",\n"
           << "      \"median\": " << json_num(w.median, 2) << ",\n"
           << "      \"min\": " << json_num(w.min_val, 2) << ",\n"
           << "      \"max\": " << json_num(w.max_val, 2) << ",\n"
           << "      \"iters\": [";
        for (size_t j = 0; j < w.iters.size(); ++j) {
            if (j > 0) js << ", ";
            js << json_num(w.iters[j], 2);
        }
        js << "],\n";
        if (w.kind == "b1") {
            js << "      \"dram_bw_gbs_median\": " << json_num(w.aux1, 2) << ",\n";
        } else if (w.kind == "b16") {
            js << "      \"per_stream_median\": " << json_num(w.aux1, 2) << ",\n";
        } else if (w.kind == "prefill") {
            js << "      \"total_ms_median\": " << json_num(w.aux1, 2) << ",\n"
               << "      \"tflops_median\": " << json_num(w.aux2, 2) << ",\n"
               << "      \"peak_scratchpad_mib\": " << json_num(w.peak_scratchpad_mib, 2) << ",\n"
               << "      \"vocab_pad_safe\": " << (w.vocab_pad_safe ? "true" : "false") << ",\n";
        } else if (w.kind == "dspark") {
            js << "      \"acceptance_median\": " << json_num(w.aux1, 4) << ",\n"
               << "      \"steps_median\": " << json_num(w.aux2, 1) << ",\n"
               << "      \"replays_total\": " << w.replays_total << ",\n"
               << "      \"generated_text\": \"" << escape_json_string(w.generated_text) << "\",\n";
        }
        js << "      \"has_nan\": " << (w.has_nan ? "true" : "false") << "\n"
           << "    }";
    }
    js << "\n  },\n"
       << "  \"stage_profiles\": {\n";
    for (size_t i = 0; i < stage_profiles.size(); ++i) {
        if (i > 0) js << ",\n";
        write_stage_profile_object(js, stage_profiles[i]);
    }
    js << "\n  }\n"
       << "}";

    const std::filesystem::path out_json_path =
        !opts.json_out.empty() ? opts.json_out
        : (opts.out_explicit ? opts.out_dir : std::filesystem::path{});
    maybe_write_json(out_json_path, js.str());
    if (out_json_path.empty()) {
        std::cout << js.str() << "\n";
    } else {
        std::cerr << "[eval-suite] Wrote " << out_json_path.string()
                  << " (total wall=" << json_num(wall_time_sec, 2) << "s)\n";
    }
    return 0;
#endif
}

} // namespace

int main(int argc, char** argv) {
    BenchOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return 1;
    }
    if (opts.show_help) {
        print_usage(argv[0]);
        return 0;
    }

    switch (opts.mode) {
        case BenchMode::GoldenDump:  return run_golden_dump(opts);
        case BenchMode::Decode:      return run_decode_bench(opts);
        case BenchMode::Prefill:     return run_prefill_bench(opts);
        case BenchMode::ReplayCheck: return run_replay_check(opts);
        case BenchMode::ThermalSoak: return run_thermal_soak(opts);
        case BenchMode::RadixBench:  return run_radix_bench(opts);
        case BenchMode::EvalSuite:   return run_eval_suite(opts);
        case BenchMode::None:        break;
    }
    return 1;
}
