#include "octoling/kv_cache.hpp"
#include "octoling/radix_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <vector>

using namespace octoling;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void test_geometry_and_zero_4bit_policy() {
    std::printf("[TEST] 1M KV geometry, exact 16 KiB sizing, and zero 4-bit KV policy...\n");

    // T1: 16.25 KiB/tok = 16.25 GiB @ 1M tokens across 8 Global streams
    CHECK(kv_global_k_page_bytes(KVFormat::T1_FP8K_INT8V) == 65536u, "T1 K page = 64 KiB");
    CHECK(kv_global_v_page_bytes(KVFormat::T1_FP8K_INT8V) == 65536u, "T1 V page = 64 KiB");
    CHECK(kv_global_scale_page_bytes(KVFormat::T1_FP8K_INT8V) == 1024u, "T1 scale page = 1 KiB");
    CHECK(kv_global_k_block_bytes(KVFormat::T1_FP8K_INT8V) == 524288u, "T1 8-stream K block = 512 KiB");
    CHECK(kv_global_v_block_bytes(KVFormat::T1_FP8K_INT8V) == 524288u, "T1 8-stream V block = 512 KiB");
    CHECK(2u * kv_global_scale_block_bytes(KVFormat::T1_FP8K_INT8V) == kPageSize,
          "T1 K+V scale block across 8 Global streams = exact 16 KiB");
    CHECK(kv_bytes_per_token(KVFormat::T1_FP8K_INT8V) == 16640u, "T1 = exact 16.25 KiB/tok");
    CHECK(kv_1m_context_bytes(KVFormat::T1_FP8K_INT8V) == 17448304640ULL, "T1 @ 1M = 16.25 GiB");

    // BF16: 32.0 KiB/tok = 32.0 GiB @ 1M tokens
    CHECK(kv_global_k_page_bytes(KVFormat::BF16) == 131072u, "BF16 K page = 128 KiB");
    CHECK(kv_global_scale_page_bytes(KVFormat::BF16) == 0u, "BF16 scale page = 0 B");
    CHECK(kv_bytes_per_token(KVFormat::BF16) == 32768u, "BF16 = exact 32.0 KiB/tok");
    CHECK(kv_1m_context_bytes(KVFormat::BF16) == 34359738368ULL, "BF16 @ 1M = 32.0 GiB");

    // Pinned per-agent SWA (40 x 1,024) + 192x SConv (1,872 KiB) + AttnRes (2 x 2304 FP32)
    CHECK(2u * kv_swa_plane_bytes_per_seq(KVFormat::T1_FP8K_INT8V) == 80ULL * 1024ULL * 1024ULL,
          "T1 SWA K+V = 80 MiB/seq");
    CHECK(2u * kv_swa_scale_plane_bytes_per_seq(KVFormat::T1_FP8K_INT8V) == 1280ULL * 1024ULL,
          "T1 SWA scales = 1.25 MiB/seq");
    CHECK(2u * kv_swa_plane_bytes_per_seq(KVFormat::BF16) == 160ULL * 1024ULL * 1024ULL,
          "BF16 SWA K+V = 160 MiB/seq");
    CHECK(kNumSConvStatesPerSeq == 192u, "48 visits x 4 SConvs = 192 states");
    CHECK(kSConvBytesPerSeq == 1916928u, "192x SConv BF16 = 1,872 KiB (117 x 16 KiB)");
    CHECK(kAttnResPriorPassBytes == 18432u, "AttnRes prior pass = 2 x 2304 FP32 = 18,432 B");

    // Verify deleted T2/T3 4-bit formats are strictly rejected
    KVCacheConfig bad_fmt{};
    bad_fmt.format = static_cast<KVFormat>(2);
    bad_fmt.max_seqs = 2;
    bad_fmt.total_global_blocks = 4;
    bad_fmt.prefill_scratchpad_bytes = 16ULL * 1024ULL * 1024ULL;
    auto bad_res = KVCacheManager::create(bad_fmt);
    CHECK(!bad_res && bad_res.error().code == ErrorCode::Unsupported,
          "Invalid / deleted 4-bit KVFormat strictly rejected");
}

void test_t1_fp8_int8_numerics_no_nan() {
    std::printf("[TEST] T1 Scaled K-FP8 E4M3 + V-INT8 quantization (zero E4M3 NaN)...\n");

    // 1. Adversarial E4M3 clamp check: never emit 0x7F or 0xFF (NaN)
    const std::array<float, 10> extremes = {
        0.0f, -0.0f, 448.0f, -448.0f, 448.5f, -99999.0f, 1e30f, -1e30f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    for (float x : extremes) {
        const uint8_t q = fp32_to_e4m3_clamped(x);
        CHECK((q & 0x7Fu) != 0x7Fu, "fp32_to_e4m3_clamped never produces NaN 0x7F/0xFF");
        const float dq = e4m3_to_fp32(q);
        CHECK(std::isfinite(dq), "dequantized E4M3 is always finite");
    }

    // 2. Round-trip every finite E4M3 byte [0..255] except NaN codes 0x7F and 0xFF
    for (uint32_t b = 0; b < 256u; ++b) {
        if ((b & 0x7Fu) == 0x7Fu) continue;
        const float f = e4m3_to_fp32(static_cast<uint8_t>(b));
        const uint8_t r = fp32_to_e4m3_clamped(f);
        if ((b & 0x7Fu) == 0u) {
            CHECK((r & 0x7Fu) == 0u, "E4M3 zero round-trip");
        } else {
            CHECK(r == static_cast<uint8_t>(b), "Exact round-trip for every finite E4M3 value");
        }
    }

    // 3. Per-head K-FP8 E4M3 & V-INT8 quantization with strong 11.31x outlier
    std::array<float, kHeadDim> k_in{}, k_out{}, v_in{}, v_out{};
    std::array<uint8_t, kHeadDim> k_q{};
    std::array<int8_t, kHeadDim> v_q{};
    for (size_t i = 0; i < kHeadDim; ++i) {
        k_in[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.5f;
        v_in[i] = std::cos(static_cast<float>(i) * 0.29f) * 2.0f;
    }
    k_in[17] = 612.75f;  // Exceeds raw E4M3 448.0 without scaling!
    k_in[91] = -511.25f;
    v_in[42] = 22.62f;   // 11.31x ValueNorm-style outlier

    const uint16_t ks = quantize_k_head_t1(k_in, k_q);
    for (uint8_t b : k_q) {
        CHECK((b & 0x7Fu) != 0x7Fu, "Quantized K-FP8 has zero NaN bytes");
    }
    dequantize_k_head_t1(k_q, ks, k_out);

    const uint16_t vs = quantize_v_head_t1(v_in, v_q);
    dequantize_v_head_t1(v_q, vs, v_out);

    auto cosine = [](const std::array<float, kHeadDim>& a, const std::array<float, kHeadDim>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < kHeadDim; ++i) {
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        return dot / (std::sqrt(na) * std::sqrt(nb));
    };

    const double k_cos = cosine(k_in, k_out);
    const double v_cos = cosine(v_in, v_out);
    std::printf("  T1 head cosine parity: K-FP8=%.6f V-INT8=%.6f\n", k_cos, v_cos);
    CHECK(k_cos > 0.999, "T1 K-FP8 cosine > 0.999 even with >448 outliers");
    CHECK(v_cos > 0.9995, "T1 V-INT8 cosine > 0.9995 even with 11.31x outlier");
}

void test_prefill_scratchpad_350mib_cap() {
    std::printf("[TEST] Zero-spike prefill scratchpad <= 350 MiB hard cap...\n");

    const auto b_solo = compute_prefill_scratchpad_budget(1024, 1, KVFormat::T1_FP8K_INT8V);
    const auto b_multi = compute_prefill_scratchpad_budget(256, 16, KVFormat::T1_FP8K_INT8V);
    const auto b_huge = compute_prefill_scratchpad_budget(4096, 16, KVFormat::T1_FP8K_INT8V);

    std::printf("  Budget C=1024,B=1: %.2f MiB | C=256,B=16: %.2f MiB | cap: %.2f MiB\n",
                double(b_solo.total_bytes) / (1024.0 * 1024.0),
                double(b_multi.total_bytes) / (1024.0 * 1024.0),
                double(kMaxPrefillScratchpadBytes) / (1024.0 * 1024.0));

    CHECK(b_solo.within_budget(), "C=1024 solo fits within 350 MiB");
    CHECK(b_multi.within_budget(), "C=256 multi-agent (B=16) fits within 350 MiB");
    CHECK(!b_huge.within_budget(), "Excessive C=4096 properly flagged above 350 MiB");

    // Reject > 350 MiB creation
    auto over = PrefillScratchpad::create(kMaxPrefillScratchpadBytes + kPageSize);
    CHECK(!over && over.error().code == ErrorCode::OutOfMemory,
          "PrefillScratchpad rejects capacity > 350 MiB");

    // Valid allocation + slice bounds enforcement
    auto pad_res = PrefillScratchpad::create(1024 * 1024); // 1 MiB
    CHECK(pad_res.has_value(), "Create 1 MiB PrefillScratchpad");
    if (pad_res) {
        auto s1 = pad_res->allocate_slice(512 * 1024, kPageSize);
        auto s2 = pad_res->allocate_slice(256 * 1024, kCachelineSize);
        auto s3 = pad_res->allocate_slice(512 * 1024, kPageSize); // Should overflow!
        CHECK(s1.has_value() && is_aligned(s1->gpu_va, kPageSize), "Slice 1 16 KiB aligned");
        CHECK(s2.has_value() && is_aligned(s2->gpu_va, kCachelineSize), "Slice 2 128 B aligned");
        CHECK(!s3 && s3.error().code == ErrorCode::OutOfMemory, "Slice 3 rejected at cap");
        CHECK(pad_res->peak_bytes() == 768 * 1024, "Peak bytes tracked accurately");
        pad_res->reset();
        CHECK(pad_res->used_bytes() == 0 && pad_res->peak_bytes() == 768 * 1024, "Reset preserves peak");
    }
}

void test_kv_manager_16_agents_and_cow() {
    std::printf("[TEST] KVCacheManager 16 pinned agents, KvPageMeta ABI, and CoW...\n");

    KVCacheConfig cfg{};
    cfg.format = KVFormat::T1_FP8K_INT8V;
    cfg.max_seqs = 16;                  // Full 16 concurrent pinned agents
    cfg.max_pages_per_seq = kMaxPagesPerSeq1M; // Full 1M page-table width (16,384)
    cfg.total_global_blocks = 32;       // 32 * 64 = 2,048 tokens for fast unit test
    cfg.prefill_scratchpad_bytes = 4ULL * 1024ULL * 1024ULL;

    auto kv_res = KVCacheManager::create(cfg);
    CHECK(kv_res.has_value(), kv_res ? "ok" : kv_res.error().message.c_str());
    if (!kv_res) return;
    KVCacheManager& kv = **kv_res;

    // Verify KvPageMeta matches include/octoling/ink5_gpu_defs.h ABI verbatim
    const KvPageMeta meta = kv.kv_page_meta();
    CHECK(meta.va_global_k_pool != 0 && is_aligned(meta.va_global_k_pool, kPageSize), "va_global_k_pool aligned");
    CHECK(meta.va_global_v_pool != 0 && is_aligned(meta.va_global_v_pool, kPageSize), "va_global_v_pool aligned");
    CHECK(meta.va_global_k_scales != 0 && is_aligned(meta.va_global_k_scales, kPageSize), "va_global_k_scales aligned");
    CHECK(meta.va_global_v_scales != 0 && is_aligned(meta.va_global_v_scales, kPageSize), "va_global_v_scales aligned");
    CHECK(meta.va_swa_k_rings != 0 && meta.va_swa_v_rings != 0, "SWA ring VAs non-zero");
    CHECK(meta.va_sconv_states != 0 && is_aligned(meta.va_sconv_states, kPageSize), "192x SConv VA aligned");
    CHECK(meta.kv_format == INK5_KV_FMT_T1_FP8K_INT8V, "KvPageMeta format = T1");
    CHECK(meta.page_tokens == 64u && meta.swa_window == 1024u, "KvPageMeta page/window");
    CHECK(meta.max_pages_per_seq == 16384u, "KvPageMeta max_pages_per_seq = 16,384 (1M)");
    CHECK(meta.page_stride_k_bytes == 65536u && meta.page_stride_v_bytes == 65536u, "T1 page strides = 64 KiB");
    CHECK(meta.scale_page_stride_bytes == 1024u, "T1 scale stride = 1,024 B");
    CHECK(meta.sconv_seq_stride_bytes == 1916928u, "192x SConv seq stride = 1,916,928 B");
    CHECK(kv.kv_meta_va() != 0, "kv_meta_va non-zero");

    // Acquire all 16 concurrent agents simultaneously (zero eviction!)
    std::array<uint32_t, 16> slots{};
    for (uint32_t i = 0; i < 16; ++i) {
        auto s = kv.acquire_sequence(1000u + i);
        CHECK(s.has_value(), "Acquire pinned agent slot");
        slots[i] = s.value_or(0);
        CHECK(kv.attnres_prior_blocks_va(slots[i]) != 0, "AttnRes prior blocks VA valid");
    }
    auto overflow_slot = kv.acquire_sequence(9999);
    CHECK(!overflow_slot && overflow_slot.error().code == ErrorCode::OutOfMemory, "17th slot rejected cleanly");

    // Allocate 3 logical pages (192 tokens) for agent 0 and write synthetic KV data
    CHECK(kv.ensure_capacity_for_tokens(slots[0], 192).has_value(), "Ensure 192 tokens");
    CHECK(kv.advance_seq_len(slots[0], 192).has_value(), "Advance seq_len to 192");
    auto info0 = kv.sequence_info(slots[0]);
    CHECK(info0.has_value() && info0->block_ids.size() == 3u, "3 blocks allocated");

    const int32_t b0 = info0->block_ids[0];
    const int32_t b2 = info0->block_ids[2];
    for (uint32_t s = 0; s < kNumGlobalStreams; ++s) {
        const int32_t* pt = kv.page_table_ptr(slots[0], s);
        CHECK(pt[0] == KVCacheManager::block_to_stream_page(b0, s), "GPU page table stream mapping exact");
        CHECK(pt[2] == KVCacheManager::block_to_stream_page(b2, s), "GPU page table page 2 exact");
    }

    // Write pattern into block b2
    std::memset(kv.global_k_block_ptr(b2), 0xAB, 4096);
    std::memset(kv.global_v_block_ptr(b2), 0xCD, 4096);

    // Share prefix blocks with agent 1 (zero-copy!)
    CHECK(kv.attach_shared_prefix_blocks(slots[1], info0->block_ids, 192).has_value(),
          "Zero-copy share blocks with agent 1");
    CHECK(kv.block_refcount(b2) == 2u, "Shared block refcount == 2");

    // Trigger CoW on logical page 2 for agent 1
    auto cow_res = kv.cow_block_if_shared(slots[1], 2);
    CHECK(cow_res.has_value() && *cow_res != b2, "CoW allocated new private block");
    if (cow_res) {
        const int32_t b2_priv = *cow_res;
        CHECK(kv.block_refcount(b2) == 1u && kv.block_refcount(b2_priv) == 1u, "Refcounts split 1/1");
        CHECK(std::memcmp(kv.global_k_block_ptr(b2_priv), kv.global_k_block_ptr(b2), 4096) == 0,
              "CoW preserved K bytes");
        CHECK(std::memcmp(kv.global_v_block_ptr(b2_priv), kv.global_v_block_ptr(b2), 4096) == 0,
              "CoW preserved V bytes");
        kv.global_k_block_ptr(b2_priv)[0] = 0x55;
        CHECK(kv.global_k_block_ptr(b2)[0] == 0xAB, "Mutating CoW block leaves original untouched");
    }

    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(kv.release_sequence(slots[i]).has_value(), "Release agent slot");
    }
    CHECK(kv.free_blocks() == cfg.total_global_blocks, "All Global KV blocks cleanly returned to free list");

    // Also test BF16 reference mode creation & overflow/bounds guards (#58 Fix 6)
    {
        KVCacheConfig over_blk = cfg;
        over_blk.total_global_blocks = static_cast<uint32_t>(INT32_MAX);
        auto r = KVCacheManager::create(over_blk);
        CHECK(!r && r.error().code == ErrorCode::InvalidArgument,
              "Explicit total_global_blocks > INT32_MAX/8 rejected");
    }
    {
        auto s = kv.acquire_sequence(8888);
        CHECK(s.has_value(), "Acquire slot for overflow checks");
        if (s) {
            auto ov1 = kv.ensure_capacity_for_tokens(*s, UINT32_MAX);
            CHECK(!ov1 && ov1.error().code == ErrorCode::OutOfMemory,
                  "ensure_capacity_for_tokens(UINT32_MAX) does not overflow uint32");
            auto ov2 = kv.set_seq_len(*s, cfg.max_pages_per_seq * kKVPageTokens + 1u, 0);
            CHECK(!ov2 && ov2.error().code == ErrorCode::OutOfMemory,
                  "set_seq_len beyond max_pages_per_seq * 64 rejected");
            CHECK(kv.release_sequence(*s).has_value(), "Release overflow check slot");
        }
    }

    KVCacheConfig bf16_cfg{};
    bf16_cfg.format = KVFormat::BF16;
    bf16_cfg.max_seqs = 2;
    bf16_cfg.max_pages_per_seq = 256;
    bf16_cfg.total_global_blocks = 8;
    bf16_cfg.prefill_scratchpad_bytes = 2ULL * 1024ULL * 1024ULL;
    auto bf16_kv = KVCacheManager::create(bf16_cfg);
    CHECK(bf16_kv.has_value(), "BF16 KVCacheManager created");
    if (bf16_kv) {
        const KvPageMeta bm = (*bf16_kv)->kv_page_meta();
        CHECK(bm.kv_format == INK5_KV_FMT_BF16, "BF16 meta format");
        CHECK(bm.page_stride_k_bytes == 131072u && bm.scale_page_stride_bytes == 0u, "BF16 strides");
        CHECK(bm.va_global_k_scales == 0u && bm.va_global_v_scales == 0u, "BF16 has no scale slabs");
    }
}

void test_radix_pool_anchors_lru_and_nvme_reboot() {
    std::printf("[TEST] RadixPrefixPool (SHA-256, Anchors, Pin-Safe LRU) & NVMe Cold-Reboot Persistence...\n");

    // 1. Verify chain hash sensitivity (tokens, parent, format, precision profile, fingerprint)
    std::array<TokenId, kKVPageTokens> blk_a{}, blk_b{};
    for (uint32_t i = 0; i < kKVPageTokens; ++i) {
        blk_a[i] = static_cast<TokenId>(100 + i);
        blk_b[i] = static_cast<TokenId>(100 + i);
    }
    blk_b[63] = 9999;

    const BlockHash zero{};
    const BlockHash h1 = compute_block_hash(zero, blk_a, KVFormat::T1_FP8K_INT8V, PrecisionProfile::TurboSafe, 42);
    const BlockHash h1_dup = compute_block_hash(zero, blk_a, KVFormat::T1_FP8K_INT8V, PrecisionProfile::TurboSafe, 42);
    const BlockHash h_tok = compute_block_hash(zero, blk_b, KVFormat::T1_FP8K_INT8V, PrecisionProfile::TurboSafe, 42);
    const BlockHash h_fmt = compute_block_hash(zero, blk_a, KVFormat::BF16, PrecisionProfile::TurboSafe, 42);
    const BlockHash h_prof = compute_block_hash(zero, blk_a, KVFormat::T1_FP8K_INT8V, PrecisionProfile::Exact, 42);
    const BlockHash h_fp = compute_block_hash(zero, blk_a, KVFormat::T1_FP8K_INT8V, PrecisionProfile::TurboSafe, 99);
    const BlockHash h_child = compute_block_hash(h1, blk_a, KVFormat::T1_FP8K_INT8V, PrecisionProfile::TurboSafe, 42);

    CHECK(h1 == h1_dup && !h1.is_zero(), "Deterministic non-zero SHA-256 BlockHash");
    CHECK(h1 != h_tok, "Hash changes on single token change");
    CHECK(h1 != h_fmt, "Hash changes across KVFormat (T1 vs BF16)");
    CHECK(h1 != h_prof, "Hash changes across PrecisionProfile (TurboSafe vs Exact)");
    CHECK(h1 != h_fp, "Hash changes across model fingerprint");
    CHECK(h1 != h_child, "Hash chains parent_hash");

    // 2. Build KVCacheManager + RadixPrefixPool with tight budget to test Anchor restore & Pin-Safe LRU
    KVCacheConfig kv_cfg{};
    kv_cfg.format = KVFormat::T1_FP8K_INT8V;
    kv_cfg.max_seqs = 4;
    kv_cfg.max_pages_per_seq = 256;
    kv_cfg.total_global_blocks = 24;
    kv_cfg.prefill_scratchpad_bytes = 2ULL * 1024ULL * 1024ULL;

    // Try attaching live Metal4Device if available outside sandbox (else mock host mode cleanly)
    auto dev_res = Metal4Device::create_default();
    Metal4Device* live_dev = dev_res ? &(*dev_res) : nullptr;
    Result<MetalIOQueue> ioq_res = live_dev ? live_dev->create_io_queue({}) : make_error(ErrorCode::DeviceUnavailable, "mock");
    MetalIOQueue* live_ioq = (live_dev && ioq_res) ? &(*ioq_res) : nullptr;
    std::printf("  Backend mode: %s\n", live_dev ? "Live Metal 4 GPU + MTLIOCommandQueue" : "Sandboxed Host Mock");

    auto kv_res = KVCacheManager::create(kv_cfg, live_dev);
    CHECK(kv_res.has_value(), "Create KVCacheManager for Radix tests");
    if (!kv_res) return;
    KVCacheManager& kv = **kv_res;

    RadixPoolConfig rcfg{};
    rcfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB
    rcfg.max_anchor_bytes = 256ULL * 1024ULL * 1024ULL;
    rcfg.precision_profile = PrecisionProfile::TurboSafe;
    rcfg.model_fingerprint = 0xCAFEBABE12345678ULL;
    RadixPrefixPool pool(kv, rcfg);

    // Prepare branch A (3 blocks = 192 tokens) and branch B (shared 2 blocks + divergent 3rd block)
    std::vector<TokenId> seq_a(192), seq_b(192);
    for (uint32_t i = 0; i < 192; ++i) {
        seq_a[i] = static_cast<TokenId>(1000 + i);
        seq_b[i] = (i < 128) ? static_cast<TokenId>(1000 + i) : static_cast<TokenId>(5000 + i);
    }

    auto slot_a = kv.acquire_sequence(1);
    CHECK(slot_a.has_value(), "Acquire seq A");
    CHECK(kv.ensure_capacity_for_tokens(*slot_a, 192).has_value(), "Alloc blocks for A");
    CHECK(kv.advance_seq_len(*slot_a, 192).has_value(), "Advance seq A");
    auto info_a = *kv.sequence_info(*slot_a);

    // Fill deterministic patterns into A's Global KV blocks, SWA rings, 192x SConv, and AttnRes!
    for (size_t i = 0; i < info_a.block_ids.size(); ++i) {
        const int32_t bid = info_a.block_ids[i];
        std::memset(kv.global_k_block_ptr(bid), static_cast<int>(0x10 + i), kv_global_k_block_bytes(kv.format()));
        std::memset(kv.global_v_block_ptr(bid), static_cast<int>(0x20 + i), kv_global_v_block_bytes(kv.format()));
        std::memset(kv.global_k_scale_block_ptr(bid), static_cast<int>(0x30 + i), kv_global_scale_block_bytes(kv.format()));
        std::memset(kv.global_v_scale_block_ptr(bid), static_cast<int>(0x40 + i), kv_global_scale_block_bytes(kv.format()));
    }
    // Spot-pattern SWA K/V + scales + ALL 192 SConv states + AttnRes
    uint8_t* swa_k_a = kv.swa_k_ring_ptr(*slot_a);
    uint8_t* swa_v_a = kv.swa_v_ring_ptr(*slot_a);
    uint8_t* swa_ks_a = kv.swa_k_scale_ptr(*slot_a);
    uint8_t* swa_vs_a = kv.swa_v_scale_ptr(*slot_a);
    uint8_t* sconv_a = kv.sconv_state_ptr(*slot_a);
    float*   ar_a    = kv.attnres_state_ptr(*slot_a);

    swa_k_a[0] = 0x71; swa_k_a[1024 * 1024] = 0x72; swa_k_a[kv_swa_plane_bytes_per_seq(kv.format()) - 1] = 0x73;
    swa_v_a[0] = 0x81; swa_v_a[kv_swa_plane_bytes_per_seq(kv.format()) - 1] = 0x83;
    swa_ks_a[0] = 0x91; swa_ks_a[kv_swa_scale_plane_bytes_per_seq(kv.format()) - 1] = 0x92;
    swa_vs_a[0] = 0xA1; swa_vs_a[kv_swa_scale_plane_bytes_per_seq(kv.format()) - 1] = 0xA2;
    for (size_t i = 0; i < kSConvBytesPerSeq; ++i) {
        sconv_a[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    for (size_t i = 0; i < kAttnResPriorPassBlocks * ModelConfig::d_model; ++i) {
        ar_a[i] = static_cast<float>(i) * 0.0125f - 10.0f;
    }

    auto ins_a = pool.insert_prefix_from_sequence(*slot_a, seq_a, /*capture_anchor=*/true);
    CHECK(ins_a.has_value(), ins_a ? "ok" : ins_a.error().message.c_str());
    CHECK(kv.release_sequence(*slot_a).has_value(), "Release seq A (Radix still retains blocks)");
    CHECK(kv.used_blocks() == 3u, "3 Global KV blocks remain pinned in Radix RAM pool");

    // Warm RAM multi-turn hit on seq_a + suffix tokens -> restore into a fresh agent slot!
    std::vector<TokenId> turn2 = seq_a;
    turn2.push_back(7777);
    turn2.push_back(8888);
    auto match = pool.match_prefix(turn2, /*pin_matched_nodes=*/true);
    CHECK(match.matched_blocks == 3u && match.matched_tokens == 192u, "Matched all 3 full blocks (192 tok)");
    CHECK(match.has_exact_anchor(), "Exact CoW AnchorSnapshot hit at 192-tok boundary");

    auto slot_warm = kv.acquire_sequence(2);
    CHECK(slot_warm.has_value(), "Acquire warm turn2 sequence");
    auto warm_restored = pool.restore_to_sequence(*slot_warm, match);
    CHECK(warm_restored.has_value() && *warm_restored == 192u,
          "Restore warm Radix prefix + Anchor returns exact 192 restored tokens");
    {
        auto winfo = *kv.sequence_info(*slot_warm);
        CHECK(winfo.seq_len == 192u && winfo.radix_prefix_len == 192u, "Warm seq_len & radix_prefix_len restored");
        CHECK(winfo.block_ids == match.physical_block_ids, "Zero-copy shared Global KV blocks attached");
        CHECK(kv.swa_k_ring_ptr(*slot_warm)[0] == 0x71 &&
              kv.swa_k_ring_ptr(*slot_warm)[kv_swa_plane_bytes_per_seq(kv.format()) - 1] == 0x73,
              "SWA K tail restored bit-exact");
        CHECK(kv.swa_v_ring_ptr(*slot_warm)[kv_swa_plane_bytes_per_seq(kv.format()) - 1] == 0x83,
              "SWA V tail restored bit-exact");
        CHECK(kv.swa_k_scale_ptr(*slot_warm)[0] == 0x91 &&
              kv.swa_v_scale_ptr(*slot_warm)[kv_swa_scale_plane_bytes_per_seq(kv.format()) - 1] == 0xA2,
              "SWA T1 scale slabs restored bit-exact");
        bool sconv_ok = true;
        const uint8_t* sc_w = kv.sconv_state_ptr(*slot_warm);
        for (size_t i = 0; i < kSConvBytesPerSeq; ++i) {
            if (sc_w[i] != static_cast<uint8_t>((i * 131u + 17u) & 0xFFu)) { sconv_ok = false; break; }
        }
        CHECK(sconv_ok, "ALL 1,916,928 B (192x SConv BF16) restored bit-exact");
        const float* ar_w = kv.attnres_state_ptr(*slot_warm);
        bool ar_ok = true;
        for (size_t i = 0; i < kAttnResPriorPassBlocks * ModelConfig::d_model; ++i) {
            if (ar_w[i] != static_cast<float>(i) * 0.0125f - 10.0f) { ar_ok = false; break; }
        }
        CHECK(ar_ok, "AttnRes prior-pass blocks (2x2304 FP32) restored bit-exact");
    }

    // Insert divergent branch B sharing first 2 blocks of A (no anchor at block 2)
    auto slot_b = kv.acquire_sequence(3);
    auto m_b = pool.match_prefix(seq_b, false);
    CHECK(m_b.matched_blocks == 2u && m_b.anchor == nullptr, "Branch B shares 2 prefix blocks (128 tok, no anchor)");
    // Default require_anchor=true strictly rejects anchorless restore to prevent stale SWA/192xSConv!
    auto deny_anchorless = pool.restore_to_sequence(*slot_b, m_b);
    CHECK(!deny_anchorless && deny_anchorless.error().code == ErrorCode::InvalidArgument,
          "Default require_anchor=true rejects anchorless restore");
    // Explicit require_anchor=false attaches Global KV, zeros SWA/SConv, and returns exact 128 tokens
    auto ok_anchorless = pool.restore_to_sequence(*slot_b, m_b, /*require_anchor=*/false);
    CHECK(ok_anchorless.has_value() && *ok_anchorless == 128u,
          "Explicit require_anchor=false restores 128 Global KV tokens");
    CHECK(kv.ensure_capacity_for_tokens(*slot_b, 192).has_value(), "Alloc 3rd block for B");
    // Verify #58 Fix 1: inserting at non-multiple-of-64 seq_len (e.g. 150) does NOT capture a misaligned anchor!
    CHECK(kv.advance_seq_len(*slot_b, 22).has_value(), "Advance B to non-multiple 150");
    auto info_b = *kv.sequence_info(*slot_b);
    std::memset(kv.global_k_block_ptr(info_b.block_ids[2]), 0xEE, kv_global_k_block_bytes(kv.format()));
    std::memset(kv.global_v_block_ptr(info_b.block_ids[2]), 0xDD, kv_global_v_block_bytes(kv.format()));
    CHECK(pool.insert_prefix_from_sequence(*slot_b, seq_b, /*capture_anchor=*/true).has_value(),
          "Insert B at seq_len=150 caches 2 full blocks without misaligned anchor");
    CHECK(pool.match_prefix(seq_b, false).anchor == nullptr,
          "Non-multiple-of-64 seq_len=150 did NOT attach out-of-phase AnchorSnapshot");
    // Now advance B to exact boundary 192 and insert without anchor
    CHECK(kv.advance_seq_len(*slot_b, 42).has_value(), "Advance B to exact 192");
    auto ins_b = pool.insert_prefix_from_sequence(*slot_b, seq_b, /*capture_anchor=*/false);
    CHECK(ins_b.has_value(), "Insert branch B into Radix tree");
    CHECK(kv.release_sequence(*slot_b).has_value(), "Release seq B");
    CHECK(pool.stats().num_nodes == 4u, "Radix tree has 4 total nodes (2 shared + A2 + B2)");

    // Verify #58 Fix 3A: PinnedRadixSnapshot protects physical blocks even if concurrent LRU evicts a node!
    {
        auto pinned_snap = pool.export_pinned_snapshot();
        CHECK(pinned_snap.views().size() == 4u, "PinnedRadixSnapshot exported all 4 nodes");
        const int32_t b2_phys = info_b.block_ids[2];
        CHECK(kv.block_refcount(b2_phys) == 2u, "PinnedRadixSnapshot retains refcount=2 on B2");
        const size_t evicted_during_snap = pool.evict_lru_blocks(4);
        CHECK(evicted_during_snap == 1u, "Only unpinned leaf B2 evicted; pinned branch A strictly protected!");
        CHECK(kv.block_refcount(b2_phys) == 1u, "Evicted B2 block stays retained while PinnedRadixSnapshot lives");
    }
    CHECK(kv.block_refcount(info_b.block_ids[2]) == 0u,
          "B2 block returned to free list immediately when PinnedRadixSnapshot destructs");
    CHECK(pool.stats().num_nodes == 3u, "3 pinned nodes of branch A survive eviction");
    CHECK(pool.unpin_prefix(match.matched_hashes).has_value(), "Unpin branch A");
    CHECK(kv.release_sequence(*slot_warm).has_value(), "Release warm seq");

    // 3. Cold-Reboot NVMe Persistence Test (save_async -> destroy/new pool -> load_async -> byte-exact verify)
    const std::filesystem::path snap_dir = std::filesystem::temp_directory_path() / "octoling_nvme_snap_test";
    std::error_code ec;
    std::filesystem::remove_all(snap_dir, ec);

    {
        NvmeSnapshotStore store(snap_dir);
        auto save_res = store.save_async(pool).get();
        CHECK(save_res.has_value(), save_res ? "ok" : save_res.error().message.c_str());
        if (save_res) {
            std::printf("  NVMe save: nodes=%zu anchors=%zu slab=%llu B elapsed=%.2f ms\n",
                        save_res->nodes_processed, save_res->anchors_processed,
                        static_cast<unsigned long long>(save_res->kv_slab_bytes), save_res->elapsed_ms);
            CHECK(save_res->nodes_processed == 3u && save_res->anchors_processed == 1u, "Saved 3 nodes + 1 anchor");
            CHECK(is_aligned(save_res->kv_slab_bytes, kPageSize), "kv_slab.bin exact 16 KiB multiple");
        }
        CHECK(store.has_valid_snapshot(), "Snapshot files atomically committed");
    }

    // Simulate cold process reboot: completely fresh KVCacheManager + RadixPrefixPool!
    auto kv_cold_res = KVCacheManager::create(kv_cfg, live_dev);
    CHECK(kv_cold_res.has_value(), "Create fresh cold-reboot KVCacheManager");
    if (kv_cold_res) {
        KVCacheManager& kv_cold = **kv_cold_res;
        RadixPrefixPool pool_cold(kv_cold, rcfg);
        NvmeSnapshotStore store(snap_dir);

        auto load_res = store.load_async(pool_cold, live_dev, live_ioq).get();
        CHECK(load_res.has_value(), load_res ? "ok" : load_res.error().message.c_str());
        if (load_res) {
            std::printf("  NVMe cold reload: nodes=%zu anchors=%zu metal_io=%d elapsed=%.2f ms\n",
                        load_res->nodes_processed, load_res->anchors_processed,
                        load_res->used_metal_io_queue ? 1 : 0, load_res->elapsed_ms);
            CHECK(load_res->nodes_processed == 3u && load_res->anchors_processed == 1u,
                  "Reloaded 3 nodes + 1 anchor");
            if (live_dev && live_ioq) {
                CHECK(load_res->used_metal_io_queue, "Used GPU-direct MTLIOCommandQueue on live Metal 4");
            }
        }

        // Verify cold-reloaded prefix matches and restores byte-for-byte identically!
        auto m_cold = pool_cold.match_prefix(seq_a, false);
        CHECK(m_cold.matched_blocks == 3u && m_cold.has_exact_anchor(), "Cold-reloaded prefix + anchor hit");
        auto s_cold = kv_cold.acquire_sequence(99);
        auto cold_rest = s_cold ? pool_cold.restore_to_sequence(*s_cold, m_cold)
                                : make_error(ErrorCode::RuntimeError, "no slot");
        CHECK(cold_rest.has_value() && *cold_rest == 192u,
              "Restore cold-reloaded prefix returns exact 192 tokens");

        auto ci = *kv_cold.sequence_info(*s_cold);
        for (size_t i = 0; i < ci.block_ids.size(); ++i) {
            const int32_t bid = ci.block_ids[i];
            const uint8_t exp_k = static_cast<uint8_t>(0x10 + i);
            const uint8_t exp_v = static_cast<uint8_t>(0x20 + i);
            const uint8_t exp_ks = static_cast<uint8_t>(0x30 + i);
            const uint8_t exp_vs = static_cast<uint8_t>(0x40 + i);
            CHECK(kv_cold.global_k_block_ptr(bid)[0] == exp_k &&
                  kv_cold.global_k_block_ptr(bid)[kv_global_k_block_bytes(kv_cold.format()) - 1] == exp_k,
                  "Cold-reloaded Global K block byte-exact");
            CHECK(kv_cold.global_v_block_ptr(bid)[0] == exp_v &&
                  kv_cold.global_v_block_ptr(bid)[kv_global_v_block_bytes(kv_cold.format()) - 1] == exp_v,
                  "Cold-reloaded Global V block byte-exact");
            CHECK(kv_cold.global_k_scale_block_ptr(bid)[0] == exp_ks &&
                  kv_cold.global_v_scale_block_ptr(bid)[kv_global_scale_block_bytes(kv_cold.format()) - 1] == exp_vs,
                  "Cold-reloaded Global T1 scale slabs byte-exact");
        }
        CHECK(kv_cold.swa_k_ring_ptr(*s_cold)[kv_swa_plane_bytes_per_seq(kv_cold.format()) - 1] == 0x73,
              "Cold-reloaded SWA K anchor byte-exact");
        CHECK(kv_cold.sconv_state_ptr(*s_cold)[kSConvBytesPerSeq - 1] ==
                  static_cast<uint8_t>(((kSConvBytesPerSeq - 1) * 131u + 17u) & 0xFFu),
              "Cold-reloaded 192x SConv anchor byte-exact");
        CHECK(kv_cold.attnres_state_ptr(*s_cold)[4607] == 4607.0f * 0.0125f - 10.0f,
              "Cold-reloaded AttnRes anchor byte-exact");

        // Verify truncated kv_slab.bin detection BEFORE allocation (#58 Fix 3B)
        {
            const std::filesystem::path trunc_dir = snap_dir / "trunc_test";
            std::filesystem::create_directories(trunc_dir, ec);
            std::filesystem::copy_file(snap_dir / "radix_index.bin", trunc_dir / "radix_index.bin",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            std::filesystem::copy_file(snap_dir / "anchors.bin", trunc_dir / "anchors.bin",
                                       std::filesystem::copy_options::overwrite_existing, ec);
            {
                std::ofstream ofs(trunc_dir / "kv_slab.bin", std::ios::binary | std::ios::trunc);
                ofs.write("short", 5);
            }
            NvmeSnapshotStore trunc_store(trunc_dir);
            RadixPrefixPool pool_trunc(kv_cold, rcfg);
            const uint32_t free_before = kv_cold.free_blocks();
            auto tr = trunc_store.load_sync(pool_trunc, live_dev, live_ioq);
            CHECK(!tr && tr.error().code == ErrorCode::IoError, "Truncated kv_slab.bin rejected cleanly");
            CHECK(kv_cold.free_blocks() == free_before, "Failed load leaked zero KV blocks");
        }

        // Verify CRC-64 corruption detection
        {
            std::fstream fs(snap_dir / "radix_index.bin", std::ios::in | std::ios::out | std::ios::binary);
            fs.seekp(16);
            char bad = 0x5A;
            fs.write(&bad, 1);
        }
        RadixPrefixPool pool_bad(kv_cold, rcfg);
        auto corrupt_res = store.load_sync(pool_bad, live_dev, live_ioq);
        CHECK(!corrupt_res && corrupt_res.error().code == ErrorCode::IoError,
              "Corrupted radix_index.bin rejected by CRC-64 check");
    }

    std::filesystem::remove_all(snap_dir, ec);
}

} // namespace

int main() {
    test_geometry_and_zero_4bit_policy();
    test_t1_fp8_int8_numerics_no_nan();
    test_prefill_scratchpad_350mib_cap();
    test_kv_manager_16_agents_and_cow();
    test_radix_pool_anchors_lru_and_nvme_reboot();

    if (g_failures == 0) {
        std::printf("ALL KV & RADIX TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "KV & RADIX TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
